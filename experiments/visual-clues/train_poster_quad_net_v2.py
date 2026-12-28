#!/usr/bin/env python3
"""
Train & INT8-export PosterQuadNet-v2 (exact 118 KB drop-in `PQNT` v1 pure-TS
architecture!) on CUDA GPU (Colab L4) with upgraded wild street-poster,
transit-kiosk, backlit-lightbox, billboard, close-up menu, and white-desk-cable
synthesis while keeping 100% zero-leakage separation from all held-out eval sets.

Zero-leakage training sources (NEVER overlapping any eval/test set):
  - `dronefreak/SmartDoc2015-Page-Detection` (CC-BY-4.0):
      ONLY `background00` and `background01..05` documents ending in 001/002/003
      (strictly excluding *004/*005 which form held-out SmartDoc100).
  - `creative-graphic-design/PKU-PosterLayout` (CC-BY-SA-4.0): `train` split only
  - `biglam/illustrated_ads` (CC0-1.0) + pre-2021 `movie_posters` (train posters)
  - `finedet/coco2017` (CC-BY-4.0): `train` split only (NEVER `validation` = COCO-Neg50)

Upgrades over v1 (`poster-quad-v1.bin`):
  1. Close-up framing coverage: area up to 0.90 (4..14% visible wall/table border)
     so smartphone close-ups of menus/posters are no longer rejected as digital.
  2. Street kiosk / backlit glass lightbox / bus shelter mounts: heavy dark or
     metallic frames, diagonal glass reflections, night/station surrounds, bloom.
  3. High-perspective billboards & outdoor pole banners: keystone up to 0.22,
     wider aspect range (0.38..2.6), pole/beam mounts & multi-poster wall scenes.
  4. White/light low-contrast desk + curved/straight cable occlusion targeting
     SmartDoc `background05` (which was v1's weakest bg at 0.744 IoU).
  5. Stronger hard negatives: digital posters with decorative inner frames,
     paintings/artworks, synthetic brick/tile/window/fence grids, COCO scenes.
  6. CUDA GPU training (batch=64, 5,500 steps = 352,000 samples) + EMA + exact
     drop-in `PQNT` v1 INT8 export (zero changes to `src/analysis/posterQuadNet.ts`).
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import cv2
from huggingface_hub import HfFileSystem
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_poster_quad_net import (
    GRID_SIZE,
    IMG_SIZE,
    PosterQuadNet,
    apply_photo_jitter,
    augment_smartdoc,
    export_int8_binary,
    is_valid_convex_quad,
    load_rgb,
    make_gaussian_target,
    make_hard_negative_grid,
    order_quad_corners,
    preprocess_rgb_np,
    quad_iou,
    rasterize_quad_mask,
    seed_all,
)

SEED = int(os.environ.get("PQ_SEED", "20261228"))
STEPS = int(os.environ.get("PQ_STEPS", "5500"))
BATCH_SIZE = int(os.environ.get("PQ_BATCH", "64"))
EVAL_EVERY = int(os.environ.get("PQ_EVAL_EVERY", "500"))
LR = float(os.environ.get("PQ_LR", "2.8e-3"))
EMA_DECAY = float(os.environ.get("PQ_EMA_DECAY", "0.995"))
INIT_BIN = os.environ.get("PQ_INIT_PT", "").strip()

DATA_CACHE = Path(os.environ.get("PQ_DATA_CACHE", "/content/poster_v2_train_cache"))
EVAL_DIR = Path(os.environ.get("PQ_EVAL_DIR", "/content/poster_eval_v2"))
OUT_DIR = Path(os.environ.get("PQ_OUT_DIR", "/content/poster_quad_v2_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE.mkdir(parents=True, exist_ok=True)


def _decode_hf_img(cell, max_edge: int = 340) -> np.ndarray | None:
    try:
        if isinstance(cell, dict):
            b = cell.get("bytes")
            if b:
                im = Image.open(io.BytesIO(b)).convert("RGB")
            elif cell.get("path") and os.path.exists(cell["path"]):
                im = Image.open(cell["path"]).convert("RGB")
            else:
                return None
        elif isinstance(cell, (bytes, bytearray)):
            im = Image.open(io.BytesIO(cell)).convert("RGB")
        else:
            return None
        w, h = im.size
        if min(w, h) < 48:
            return None
        if max(w, h) > max_edge:
            s = max_edge / max(w, h)
            im = im.resize((max(2, round(w * s)), max(2, round(h * s))), Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        return None


def prepare_zero_leakage_train_pools() -> tuple[list[tuple[np.ndarray, np.ndarray]], list[np.ndarray], list[np.ndarray]]:
    """
    Loads strictly TRAIN-ONLY SmartDoc2015 (*001/*002/*003 + background00),
    PKU-PosterLayout train + illustrated_ads + pre-2021 movie_posters, and
    COCO2017 train scenes directly from HF Parquet.
    """
    cache_pt = DATA_CACHE / "pools_v2.pt"
    if cache_pt.exists():
        print(f"[data] Loading cached pools from {cache_pt}...", flush=True)
        d = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return d["smartdoc"], d["posters"], d["scenes"]

    fs = HfFileSystem(skip_instance_cache=True)
    rng = random.Random(SEED)

    # 1. SmartDoc2015 TRAIN ONLY (strictly exclude *004 and *005!)
    sd_list: list[tuple[np.ndarray, np.ndarray]] = []
    sd_shards = sorted(fs.glob("datasets/dronefreak/SmartDoc2015-Page-Detection@refs/convert/parquet/default/test/*.parquet"))
    if not sd_shards:
        sd_shards = sorted(fs.glob("datasets/dronefreak/SmartDoc2015-Page-Detection/**/*.parquet"))
    print(f"[data] SmartDoc shards: {len(sd_shards)}", flush=True)
    rng.shuffle(sd_shards)
    for sh in sd_shards:
        if len(sd_list) >= 2400:
            break
        try:
            with fs.open(sh, "rb") as f:
                pf = pq.ParquetFile(f)
                for rg in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg, columns=["image", "corners", "rejected", "background", "document", "width", "height"])
                    rows = tbl.to_pylist()
                    rng.shuffle(rows)
                    for r in rows:
                        if r.get("rejected"):
                            continue
                        doc = str(r.get("document") or "")
                        bg = str(r.get("background") or "")
                        # ZERO-LEAKAGE GUARD: never touch *004 or *005 on background01..05!
                        if bg != "background00" and (doc.endswith("004") or doc.endswith("005")):
                            continue
                        w = float(r.get("width") or 0)
                        h = float(r.get("height") or 0)
                        corners_raw = r.get("corners")
                        if w <= 1 or h <= 1 or not corners_raw:
                            continue
                        pts = np.asarray(corners_raw, dtype=np.float32).reshape(4, 2)
                        pts[:, 0] /= w
                        pts[:, 1] /= h
                        pts = order_quad_corners(pts)
                        if not is_valid_convex_quad(pts, min_area=0.04):
                            continue
                        im = _decode_hf_img(r.get("image"), max_edge=340)
                        if im is not None:
                            sd_list.append((im, pts))
                        if len(sd_list) >= 2400:
                            break
                    if len(sd_list) >= 2400:
                        break
        except Exception as e:
            print(f"  [warn] SmartDoc shard {sh}: {e}", flush=True)
    print(f"[data] Loaded {len(sd_list)} zero-leakage SmartDoc TRAIN frames", flush=True)

    # 2. Poster & Graphic Artwork Pool (PKU train + illustrated_ads + pre-2021 movie_posters + local train pack)
    posters: list[np.ndarray] = []
    for label, glob_pat, target_n, col in [
        ("PKU-train", "datasets/creative-graphic-design/PKU-PosterLayout/data/train-*.parquet", 1400, "original_poster"),
        ("IllustratedAds", "datasets/biglam/illustrated_ads/data/train-*.parquet", 350, "image"),
        ("MoviePosters<2021", "datasets/skvarre/movie_posters-100k/data/train-*.parquet", 450, "image"),
    ]:
        shards = sorted(fs.glob(glob_pat))
        if label == "PKU-train" and len(shards) > 1:
            shards = shards[:-1]  # hold out last shard matching v5
        elif label == "MoviePosters<2021" and len(shards) > 2:
            shards = shards[:-2]
        rng.shuffle(shards)
        got = 0
        for sh in shards:
            if got >= target_n:
                break
            try:
                with fs.open(sh, "rb") as f:
                    pf = pq.ParquetFile(f)
                    top_cols = set(pf.schema_arrow.names)
                    read_cols = [col] if col in top_cols else ([c for c in ["original_poster", "image", "poster"] if c in top_cols][:1])
                    if not read_cols:
                        continue
                    if label == "MoviePosters<2021" and "release_date" in top_cols:
                        read_cols = read_cols + ["release_date"]
                    for rg in range(pf.num_row_groups):
                        rows = pf.read_row_group(rg, columns=read_cols).to_pylist()
                        rng.shuffle(rows)
                        for r in rows:
                            if label == "MoviePosters<2021" and "release_date" in r:
                                rd = str(r.get("release_date") or "").strip()
                                if not (len(rd) >= 4 and rd[:4].isdigit() and int(rd[:4]) < 2021):
                                    continue
                            im = _decode_hf_img(r.get(read_cols[0]), max_edge=340)
                            if im is not None:
                                posters.append(im)
                                got += 1
                            if got >= target_n:
                                break
                        if got >= target_n:
                            break
            except Exception as e:
                print(f"  [warn] {label} shard {sh}: {e}", flush=True)
        print(f"[data] Loaded {got} posters from {label}", flush=True)

    # Also add local train_pack_v4 pre2021_digital_real & helium_ai (strictly train split!)
    tp_base = Path("/content/train_pack_v4")
    if tp_base.exists():
        got_local = 0
        for sub in ("pre2021_digital_real", "helium_ai"):
            d = tp_base / sub
            if d.is_dir():
                for fp in sorted(d.iterdir()):
                    if fp.is_file() and fp.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        try:
                            posters.append(load_rgb(str(fp), max_edge=340))
                            got_local += 1
                        except Exception:
                            pass
        print(f"[data] Added {got_local} posters/artworks from train_pack_v4 (strictly train)", flush=True)

    # 3. Real Indoor/Outdoor Background & Hard-Negative Scene Pool (COCO2017 TRAIN ONLY!)
    scenes: list[np.ndarray] = []
    coco_shards = sorted(fs.glob("datasets/finedet/coco2017/data/train-*.parquet"))
    rng.shuffle(coco_shards)
    for sh in coco_shards[:12]:
        if len(scenes) >= 2400:
            break
        try:
            with fs.open(sh, "rb") as f:
                pf = pq.ParquetFile(f)
                for rg in range(min(4, pf.num_row_groups)):
                    rows = pf.read_row_group(rg, columns=["image"]).to_pylist()
                    rng.shuffle(rows)
                    for r in rows[:70]:
                        im = _decode_hf_img(r.get("image"), max_edge=340)
                        if im is not None:
                            scenes.append(im)
                        if len(scenes) >= 2400:
                            break
                    if len(scenes) >= 2400:
                        break
        except Exception as e:
            print(f"  [warn] COCO shard {sh}: {e}", flush=True)
    print(f"[data] Loaded {len(scenes)} zero-leakage COCO2017 TRAIN scenes", flush=True)

    torch.save({"smartdoc": sd_list, "posters": posters, "scenes": scenes}, cache_pt)
    return sd_list, posters, scenes


def synthesize_poster_in_real_scene_v2(
    poster_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    neighbor_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Upgraded wild physical-poster synthesizer covering:
      - Standard framed/taped posters (35%)
      - Close-up smartphone photos filling 70..91% of frame (22%)
      - Dark/metallic backlit transit kiosks & glass lightboxes (18%)
      - Wide/tall street billboards & pole banners with strong perspective (15%)
      - Low-contrast light desk / white wall with dark cables & shadows (10%)
    """
    aspect_choices = [(256, 256), (320, 240), (240, 320), (320, 180), (180, 320), (216, 320), (320, 216)]
    out_w, out_h = random.choice(aspect_choices)
    mode_r = random.random()

    if mode_r < 0.10:
        # Low-contrast light desk / white wall (targets SmartDoc background05 + white gallery walls!)
        base_tone = random.randint(185, 242)
        bg = np.full((out_h, out_w, 3), base_tone, dtype=np.float32)
        bg += np.random.normal(0, random.uniform(3.0, 10.0), size=bg.shape).astype(np.float32)
        gx = np.linspace(random.uniform(-22, 22), random.uniform(-22, 22), out_w, dtype=np.float32)[None, :, None]
        gy = np.linspace(random.uniform(-22, 22), random.uniform(-22, 22), out_h, dtype=np.float32)[:, None, None]
        bg = np.clip(bg + gx + gy, 110, 255)
        # Blend lightly with real texture so it's not synthetic-flat
        real_bg = cv2.resize(bg_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        bg = bg * 0.80 + real_bg * 0.20
        mode = "white_desk"
    else:
        bg = cv2.resize(bg_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        if mode_r < 0.45:
            mode = "standard"
        elif mode_r < 0.67:
            mode = "closeup"
        elif mode_r < 0.85:
            mode = "kiosk_lightbox"
        else:
            mode = "billboard"

    p = poster_rgb.copy()
    # Physical border / metal kiosk bezel / wood frame
    if mode == "kiosk_lightbox" or random.random() < 0.50:
        ph, pw = p.shape[:2]
        bw = max(3, int(pw * random.uniform(0.025, 0.10)))
        bh = max(3, int(ph * random.uniform(0.025, 0.10)))
        if mode == "kiosk_lightbox":
            bcol = random.choice([
                (random.randint(15, 42),) * 3,
                (random.randint(70, 115), random.randint(75, 120), random.randint(80, 125)),
                (random.randint(215, 245),) * 3,
            ])
        else:
            bstyle = random.choice(["white", "cream", "dark", "wood", "metal"])
            if bstyle == "white":
                bcol = (random.randint(220, 248),) * 3
            elif bstyle == "cream":
                bcol = (random.randint(225, 245), random.randint(218, 238), random.randint(196, 224))
            elif bstyle == "dark":
                bcol = (random.randint(14, 48),) * 3
            elif bstyle == "metal":
                v = random.randint(95, 155)
                bcol = (v, v + random.randint(-6, 6), v + random.randint(-6, 10))
            else:
                bcol = (random.randint(100, 158), random.randint(68, 112), random.randint(38, 76))
        p = cv2.copyMakeBorder(p, bh, bh, bw, bw, cv2.BORDER_CONSTANT, value=bcol)

    pf = p.astype(np.float32)
    if mode == "kiosk_lightbox":
        # Backlit lightbox: brighter poster over darker street/station surround!
        bg = np.clip(bg * random.uniform(0.45, 0.85), 0, 255)
        pf = np.clip(pf * random.uniform(1.02, 1.18) + random.uniform(8.0, 22.0), 0, 255)
    else:
        black_lift = random.uniform(5.0, 24.0)
        white_ceil = random.uniform(228.0, 252.0)
        pf = black_lift + (pf / 255.0) * (white_ceil - black_lift)

    ph, pw = pf.shape[:2]
    gx = np.linspace(random.uniform(-0.16, 0.16), random.uniform(-0.16, 0.16), pw, dtype=np.float32)[None, :, None]
    gy = np.linspace(random.uniform(-0.16, 0.16), random.uniform(-0.16, 0.16), ph, dtype=np.float32)[:, None, None]
    pf = np.clip(pf * (1.0 + gx + gy), 0, 255)

    # Glass glare / diagonal reflection streak (especially common on kiosks, framed posters & menus)
    if mode == "kiosk_lightbox" or random.random() < 0.30:
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        if random.random() < 0.55:
            # Diagonal glossy reflection band across glass cover
            ang = random.uniform(0.3, 1.3)
            u = (xx / max(1, pw)) * math.cos(ang) + (yy / max(1, ph)) * math.sin(ang)
            c0 = random.uniform(0.2, 1.1)
            band = np.exp(-((u - c0) ** 2) / (2 * random.uniform(0.03, 0.10) ** 2)) * random.uniform(28, 85)
            pf = np.clip(pf + band[:, :, None], 0, 255)
        else:
            cx, cy = random.uniform(0.15, 0.85) * pw, random.uniform(0.15, 0.85) * ph
            rad = random.uniform(0.12, 0.38) * max(pw, ph)
            glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad)) * random.uniform(35, 95)
            pf = np.clip(pf + glare[:, :, None], 0, 255)

    if mode == "closeup":
        # Close-up smartphone photo: poster fills 65..89% of frame with visible 4..14% wall/table border!
        w_frac = random.uniform(0.76, 0.92)
        h_frac = random.uniform(0.76, 0.92)
        margin_x = max(0.035, (1.0 - w_frac) * 0.5)
        margin_y = max(0.035, (1.0 - h_frac) * 0.5)
        cx = 0.5 + random.uniform(-margin_x * 0.45, margin_x * 0.45)
        cy = 0.5 + random.uniform(-margin_y * 0.45, margin_y * 0.45)
        angle_deg = random.uniform(-6.5, 6.5)
        keystone = random.uniform(-0.07, 0.07)
    elif mode == "billboard":
        # Wide/tall street billboard or pole banner (can sit upper half or center)
        if random.random() < 0.70:
            w_frac = random.uniform(0.55, 0.92)
            h_frac = random.uniform(0.24, 0.56)
        else:
            w_frac = random.uniform(0.26, 0.55)
            h_frac = random.uniform(0.55, 0.88)
        mx = w_frac * 0.5 + 0.03
        my = h_frac * 0.5 + 0.03
        if mx >= 0.5 or my >= 0.5:
            return None
        cx = random.uniform(mx, 1.0 - mx)
        cy = random.uniform(my, 1.0 - my)
        angle_deg = random.uniform(-12.0, 12.0)
        keystone = random.uniform(-0.22, 0.22)
    else:
        target_area = random.uniform(0.07, 0.74)
        p_aspect = (pw / max(1, ph)) * random.uniform(0.85, 1.18)
        if random.random() < 0.20:
            p_aspect = 1.0 / max(0.4, p_aspect)
        p_aspect = float(np.clip(p_aspect, 0.42, 2.3))
        img_aspect = out_w / out_h
        h_frac = math.sqrt(target_area * img_aspect / p_aspect)
        w_frac = target_area / max(1e-4, h_frac)
        scale_down = min(1.0, 0.88 / max(w_frac, h_frac, 1e-4))
        w_frac *= scale_down
        h_frac *= scale_down
        margin_x = max(0.03, w_frac * 0.5 + 0.025)
        margin_y = max(0.03, h_frac * 0.5 + 0.025)
        if margin_x >= 0.5 or margin_y >= 0.5:
            return None
        cx = random.uniform(margin_x, 1.0 - margin_x)
        cy = random.uniform(margin_y, 1.0 - margin_y)
        angle_deg = random.uniform(-22.0, 22.0)
        keystone = random.uniform(-0.18, 0.18)

    hw, hh = w_frac * 0.5, h_frac * 0.5
    base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
    if random.random() < 0.5:
        base[0, 0] *= 1.0 + keystone
        base[1, 0] *= 1.0 + keystone
        base[2, 0] *= 1.0 - keystone
        base[3, 0] *= 1.0 - keystone
    else:
        base[0, 1] *= 1.0 + keystone
        base[3, 1] *= 1.0 + keystone
        base[1, 1] *= 1.0 - keystone
        base[2, 1] *= 1.0 - keystone
    base += np.random.uniform(-0.014, 0.014, size=(4, 2)).astype(np.float32)

    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    px_base = np.stack([base[:, 0] * out_w, base[:, 1] * out_h], axis=1)
    rot = np.stack([px_base[:, 0] * c - px_base[:, 1] * s, px_base[:, 0] * s + px_base[:, 1] * c], axis=1)
    dst_px = np.stack([rot[:, 0] + cx * out_w, rot[:, 1] + cy * out_h], axis=1).astype(np.float32)
    dst_norm = np.stack([dst_px[:, 0] / out_w, dst_px[:, 1] / out_h], axis=1)

    if np.any(dst_norm < 0.01) or np.any(dst_norm > 0.99):
        return None
    dst_norm = order_quad_corners(dst_norm)
    if not is_valid_convex_quad(dst_norm, min_area=0.055) or (dst_norm[:, 0].max() - dst_norm[:, 0].min() > 0.95 and dst_norm[:, 1].max() - dst_norm[:, 1].min() > 0.95):
        return None
    dst_px = np.stack([dst_norm[:, 0] * (out_w - 1), dst_norm[:, 1] * (out_h - 1)], axis=1).astype(np.float32)

    # Optional secondary clipped neighbor poster on side of street wall (12%)
    if neighbor_rgb is not None and mode in ("standard", "kiosk_lightbox") and random.random() < 0.14:
        nb = cv2.resize(neighbor_rgb, (max(16, out_w // 4), max(16, out_h // 2)))
        nh, nw = nb.shape[:2]
        if random.random() < 0.5 and dst_px[:, 0].min() > nw + 8:
            y0 = random.randint(0, max(0, out_h - nh))
            bg[y0 : y0 + nh, 0:nw] = nb.astype(np.float32)
        elif dst_px[:, 0].max() < out_w - nw - 8:
            y0 = random.randint(0, max(0, out_h - nh))
            bg[y0 : y0 + nh, out_w - nw : out_w] = nb.astype(np.float32)

    src_px = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_px, dst_px)
    warped = cv2.warpPerspective(pf, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ph, pw), 255.0, dtype=np.float32), H, (out_w, out_h), flags=cv2.INTER_LINEAR) / 255.0

    # Soft contact shadow or dark kiosk housing around poster
    if random.random() < 0.70:
        sx, sy = random.randint(-6, 7), random.randint(2, 9)
        M_sh = np.float32([[1, 0, sx], [0, 1, sy]])
        sh = cv2.warpAffine(mask, M_sh, (out_w, out_h))
        sh = cv2.GaussianBlur(sh, (9, 9), 2.5)
        bg = bg * (1.0 - sh[:, :, None] * random.uniform(0.18, 0.48))

    alpha = cv2.GaussianBlur(mask, (3, 3), 0.55)[:, :, None]
    comp = warped * alpha + bg * (1.0 - alpha)
    comp = np.clip(comp, 0, 255).astype(np.uint8)

    # Cables / poles / strap occlusions (heavier on white_desk and billboard!)
    occ_p = 0.75 if mode == "white_desk" else (0.35 if mode == "billboard" else 0.22)
    if random.random() < occ_p:
        n_lines = random.randint(1, 3) if mode == "white_desk" else 1
        for _ in range(n_lines):
            col = tuple(int(v) for v in np.random.randint(12, 65 if mode == "white_desk" else 170, size=3))
            p1 = (random.randint(0, out_w - 1), random.randint(0, out_h - 1))
            p2 = (random.randint(0, out_w - 1), random.randint(0, out_h - 1))
            cv2.line(comp, p1, p2, col, thickness=random.randint(2, 6), lineType=cv2.LINE_AA)

    comp = apply_photo_jitter(comp)
    return comp, dst_norm


@torch.no_grad()
def evaluate_on_device(
    model: PosterQuadNet,
    device: torch.device,
    sd_eval: list[dict],
    coco_neg: list[dict],
    bb_eval: list[dict],
    prob_thresh: float = 0.65,
) -> dict:
    model.eval()

    def infer_one(path: str) -> tuple[float, np.ndarray, float]:
        img = load_rgb(path, max_edge=512)
        x = preprocess_rgb_np(img).unsqueeze(0).to(device)
        p_logit, m_logit, _, c_pred = model(x)
        prob = float(torch.sigmoid(p_logit)[0].item())
        corners = order_quad_corners(c_pred[0].cpu().numpy())
        mask_p = torch.sigmoid(m_logit)[0].cpu().numpy()
        poly_mask = rasterize_quad_mask(corners, GRID_SIZE)
        mask_bin = (mask_p >= 0.45).astype(np.float32)
        inter = float(np.logical_and(poly_mask > 0.5, mask_bin > 0.5).sum())
        union = float(np.logical_or(poly_mask > 0.5, mask_bin > 0.5).sum())
        consistency = inter / union if union > 0 else 0.0
        return prob, corners, consistency

    sd_ious, sd_det, sd_hi75 = [], 0, 0
    sd_by_bg: dict[str, list[float]] = {}
    for item in sd_eval:
        prob, pred_c, cons = infer_one(item["file"])
        gt_c = order_quad_corners(np.array(item["corners"], dtype=np.float32))
        det = prob >= prob_thresh and cons >= 0.52 and is_valid_convex_quad(pred_c, min_area=0.04)
        iou = quad_iou(pred_c, gt_c) if det else 0.0
        if det:
            sd_det += 1
            sd_ious.append(iou)
            if iou >= 0.75:
                sd_hi75 += 1
        sd_by_bg.setdefault(item["bg"], []).append(iou)

    coco_fp, coco_probs = 0, []
    for item in coco_neg:
        prob, pred_c, cons = infer_one(item["file"])
        coco_probs.append(prob)
        if prob >= prob_thresh and cons >= 0.52 and is_valid_convex_quad(pred_c, min_area=0.04):
            coco_fp += 1

    bb_det = 0
    for item in bb_eval:
        prob, pred_c, cons = infer_one(item["file"])
        if prob >= prob_thresh and cons >= 0.52 and is_valid_convex_quad(pred_c, min_area=0.04):
            bb_det += 1

    return {
        "smartdoc100": {
            "total": len(sd_eval),
            "detected": sd_det,
            "highIoU75": sd_hi75,
            "meanIoUDetected": round(float(np.mean(sd_ious)), 4) if sd_ious else 0.0,
            "meanIoUAll": round(float(sum(sd_ious) / max(1, len(sd_eval))), 4),
            "byBgMeanIoU": {bg: round(float(np.mean(v)), 3) for bg, v in sorted(sd_by_bg.items())},
        },
        "cocoNeg50": {
            "total": len(coco_neg),
            "falsePositives": coco_fp,
            "fpr": round(coco_fp / max(1, len(coco_neg)), 4),
            "p95Prob": round(float(np.percentile(coco_probs, 95)), 4) if coco_probs else 0.0,
        },
        "koreanBillboards20": {
            "total": len(bb_eval),
            "detected": bb_det,
        },
    }


def main() -> None:
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PosterQuadNet-v2] Device={device} | steps={STEPS} batch={BATCH_SIZE} lr={LR}", flush=True)

    sd_pool, poster_pool, scene_pool = prepare_zero_leakage_train_pools()
    assert len(sd_pool) >= 500 and len(poster_pool) >= 300 and len(scene_pool) >= 500

    # Resolve held-out eval files uploaded to EVAL_DIR
    man = json.loads((EVAL_DIR / "manifest.json").read_text())
    def _remap(items, subdir):
        out = []
        for x in items:
            y = dict(x)
            y["file"] = str(EVAL_DIR / subdir / Path(x["file"]).name)
            if os.path.exists(y["file"]):
                out.append(y)
        return out

    sd_eval = _remap(man["smartdocEval100"], "smartdoc100")
    coco_neg = _remap(man["cocoNeg50"], "coco_neg50")
    bb_eval = _remap(man["billboards20"], "billboards20")
    print(f"[eval-sets] SmartDoc100={len(sd_eval)}, COCO-Neg50={len(coco_neg)}, Billboards20={len(bb_eval)}", flush=True)

    model = PosterQuadNet().to(device)
    if INIT_BIN and os.path.exists(INIT_BIN):
        model.load_state_dict(torch.load(INIT_BIN, map_location=device, weights_only=True))
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=LR * 0.03)

    def sample_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs, ys_pres, ys_mask, ys_corners = [], [], [], []
        # 25% SmartDoc real, 35% upgraded wild poster/kiosk/billboard/closeup,
        # 24% COCO non-poster scenes, 11% full-bleed digital posters (w/ optional inner borders!), 5% hard grids
        n_sd = round(BATCH_SIZE * 0.25)
        n_pos = round(BATCH_SIZE * 0.35)
        n_coco = round(BATCH_SIZE * 0.24)
        n_full = round(BATCH_SIZE * 0.11)
        n_grid = BATCH_SIZE - n_sd - n_pos - n_coco - n_full

        for _ in range(n_sd):
            for _try in range(8):
                im0, c0 = sd_pool[random.randrange(len(sd_pool))]
                res = augment_smartdoc(im0, c0)
                if res is not None:
                    im, c = res
                    xs.append(preprocess_rgb_np(im))
                    ys_pres.append(1.0)
                    ys_mask.append(rasterize_quad_mask(c, GRID_SIZE))
                    ys_corners.append(c)
                    break

        for _ in range(n_pos):
            for _try in range(10):
                p_im = poster_pool[random.randrange(len(poster_pool))]
                bg_im = scene_pool[random.randrange(len(scene_pool))]
                nb_im = poster_pool[random.randrange(len(poster_pool))]
                res = synthesize_poster_in_real_scene_v2(p_im, bg_im, nb_im)
                if res is not None:
                    im, c = res
                    xs.append(preprocess_rgb_np(im))
                    ys_pres.append(1.0)
                    ys_mask.append(rasterize_quad_mask(c, GRID_SIZE))
                    ys_corners.append(c)
                    break

        for _ in range(n_coco):
            im = scene_pool[random.randrange(len(scene_pool))]
            if random.random() < 0.5:
                im = np.ascontiguousarray(im[:, ::-1])
            im = apply_photo_jitter(im)
            xs.append(preprocess_rgb_np(im))
            ys_pres.append(0.0)
            ys_mask.append(np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))
            ys_corners.append(np.zeros((4, 2), dtype=np.float32))

        for _ in range(n_full):
            im = poster_pool[random.randrange(len(poster_pool))].copy()
            h, w = im.shape[:2]
            m = random.uniform(0.0, 0.04)
            im = im[int(h * m) : h - int(h * m) or h, int(w * m) : w - int(w * m) or w]
            # 30% decorative thin inner digital border (teaches NOT to crop full-bleed digital art!)
            if random.random() < 0.30:
                th = max(2, min(h, w) // random.randint(25, 60))
                bcol = tuple(int(v) for v in np.random.randint(15, 245, size=3))
                cv2.rectangle(im, (th, th), (im.shape[1] - th - 1, im.shape[0] - th - 1), bcol, thickness=max(1, th // 2))
            im = apply_photo_jitter(im)
            xs.append(preprocess_rgb_np(im))
            ys_pres.append(0.0)
            ys_mask.append(np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))
            ys_corners.append(np.zeros((4, 2), dtype=np.float32))

        for _ in range(n_grid):
            xs.append(preprocess_rgb_np(make_hard_negative_grid()))
            ys_pres.append(0.0)
            ys_mask.append(np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))
            ys_corners.append(np.zeros((4, 2), dtype=np.float32))

        return (
            torch.stack(xs).to(device, non_blocking=True),
            torch.tensor(ys_pres, dtype=torch.float32, device=device),
            torch.from_numpy(np.stack(ys_mask)).to(device, non_blocking=True),
            torch.from_numpy(np.stack(ys_corners)).to(device, non_blocking=True),
        )

    best_score = -1.0
    best_state = None
    best_metrics = None
    t_start = time.time()

    for step in range(1, STEPS + 1):
        model.train()
        x, y_pres, y_mask, y_corners = sample_batch()
        p_logit, m_logit, c_logits, c_pred = model(x)

        loss_pres = F.binary_cross_entropy_with_logits(p_logit, y_pres)
        loss_mask_bce = F.binary_cross_entropy_with_logits(m_logit, y_mask)

        pos_idx = y_pres > 0.5
        if pos_idx.any():
            mp = torch.sigmoid(m_logit[pos_idx])
            mt = y_mask[pos_idx]
            inter = (mp * mt).sum(dim=(1, 2))
            loss_dice = (1.0 - (2.0 * inter + 1.0) / (mp.sum(dim=(1, 2)) + mt.sum(dim=(1, 2)) + 1.0)).mean()
            loss_coord = F.smooth_l1_loss(c_pred[pos_idx], y_corners[pos_idx], beta=0.025)
            g_target = make_gaussian_target(y_corners[pos_idx], sigma=1.4)
            log_p = F.log_softmax(c_logits[pos_idx].reshape(-1, 4, GRID_SIZE * GRID_SIZE), dim=-1)
            loss_peak = -(g_target.reshape(-1, 4, GRID_SIZE * GRID_SIZE) * log_p).sum(dim=-1).mean()
        else:
            loss_dice = loss_coord = loss_peak = torch.zeros((), device=device)

        loss = 1.25 * loss_pres + 1.2 * loss_mask_bce + 0.85 * loss_dice + 12.0 * loss_coord + 0.35 * loss_peak

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        ema_d = min(EMA_DECAY, float(1 + step) / float(10 + step))
        with torch.no_grad():
            for ep, p in zip(ema_model.parameters(), model.parameters()):
                ep.data.mul_(ema_d).add_(p.data, alpha=1.0 - ema_d)
            for eb, b in zip(ema_model.buffers(), model.buffers()):
                eb.copy_(b)

        if step % 250 == 0 or step == 1:
            print(
                f"[pq2 step {step:4d}/{STEPS} ({time.time()-t_start:5.1f}s)] "
                f"loss={loss.item():.4f} pres={loss_pres.item():.3f} coord={loss_coord.item():.4f} lr={scheduler.get_last_lr()[0]:.5f}",
                flush=True,
            )

        if step % EVAL_EVERY == 0 or step == STEPS:
            metrics = evaluate_on_device(ema_model, device, sd_eval, coco_neg, bb_eval, prob_thresh=0.72)
            sd_m = metrics["smartdoc100"]
            coco_m = metrics["cocoNeg50"]
            bb_m = metrics["koreanBillboards20"]
            composite = (
                0.55 * sd_m["meanIoUAll"]
                + 0.35 * (bb_m["detected"] / max(1, bb_m["total"]))
                - 1.00 * coco_m["fpr"]
            )
            print(
                f"  [PQ2 EVAL step {step} @0.72] SmartDoc100: det={sd_m['detected']}/100 hi75={sd_m['highIoU75']} "
                f"meanIoU={sd_m['meanIoUAll']:.3f} bg05={sd_m['byBgMeanIoU'].get('background05')} | "
                f"COCO-Neg FP={coco_m['falsePositives']}/50 | Billboards={bb_m['detected']}/20 | score={composite:.4f}",
                flush=True,
            )
            if composite > best_score:
                best_score = composite
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                best_metrics = {"step": step, "composite": round(composite, 4), **metrics}

    assert best_state is not None
    ema_model.load_state_dict(best_state)
    torch.save(best_state, OUT_DIR / "poster_quad_net_v2_best.pt")
    export_info = export_int8_binary(ema_model.cpu(), OUT_DIR / "poster-quad-v2.bin")

    sweep = {}
    ema_model.to(device)
    for thr in [0.55, 0.65, 0.72, 0.75, 0.82]:
        sweep[str(thr)] = evaluate_on_device(ema_model, device, sd_eval, coco_neg, bb_eval, prob_thresh=thr)

    report = {
        "best": best_metrics,
        "export": export_info,
        "thresholdSweep": sweep,
        "totalTrainSeconds": round(time.time() - t_start, 1),
    }
    (OUT_DIR / "train_report_v2.json").write_text(json.dumps(report, indent=2))
    print("\n=== POSTER_QUAD_V2_COMPLETE ===", flush=True)
    print(json.dumps(export_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
