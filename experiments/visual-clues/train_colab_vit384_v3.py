#!/usr/bin/env python3
"""
Streaming Colab GPU Print-Recapture-Invariant Fine-Tuning & WiSE-FT Soup Exporter
(v3) for Slop Check's primary ViT-Small/384 browser visual AI detector.

Directly targets the real-world physical-print domain gap discovered by auditing
51 real camera/smartphone photographs of physically printed posters, exhibition
stands, street signs, banners, and menus (kept 100% untouched & held out):

  1. Wild Camera-Print-Recapture Physics (Mode 2 = 50% of every batch, 100%
     class-symmetric across Real & Fake):
       - 3 framing regimes: (A) distance optical downscale (150..380px) +
         perspective tilt + inverse bicubic rectification blur; (B) exhibition/
         framed poster with white/cream margins (6..18%), thin frame & outer
         sliver; (C) backlit LED signage / street banner / scene border + text.
       - 3 physical print substrates: sub-pixel distance-resolved print (35%,
         zero visible halftone dots!), AM CMYK halftone rosettes (40%), FM
         stochastic inkjet micro-dither (25%), plus paper/vinyl micro-grain.
       - Class-symmetric real glass/acrylic reflection synthesis (40%: heavy-
         blurred Fresnel blend of a label-agnostic random image from the batch),
         cast shadow bands (35%), backlit LED bloom (18%), white-balance casts.
       - Smartphone camera ISP pipeline: lateral chromatic aberration, optical
         defocus / motion blur, fast GPU bilateral multi-frame denoising (wipes
         high-freq diffusion residuals!), aggressive unsharp-mask edge halos,
         HDR tone-curve knee, ISO luma/chroma noise, exact ITU-T T.81 8x8 DCT
         JPEG (Q56..Q92) + 4:2:0 subsampling, and 50% CUDA 2D rFFT notch.

  2. Dual-View Clean-to-Recapture Consistency Distillation (L_feat + L_logit):
       - Every Mode 2 sample carries its paired clean artwork crop.
       - Aligns normalized penultimate ViT features of the camera-recaptured
         view to the EMA model's clean-view features (`1 - cos_sim`) and
         preserves confident clean logits so printed AI posters stop collapsing
         into the inconclusive zone when high-freq pixels are wiped by ISP blur.
       - Keeps selective frozen-teacher digital logit anchoring on Modes 0 & 1
         so digital accuracy (~0.995 AUC, 100% modern AI recall) never regresses.

  3. Automatic WiSE-FT Souping & Verified FP16 ONNX Export:
       - Evaluates alpha in {0.35, 0.50, 0.65, 0.80, 1.00} on the self-contained
         held-out 9-bucket validation suite (including Wild Camera-Print), fits
         class-balanced Platt calibration per alpha, and exports verified FP16
         ONNX candidates for local zero-leakage benchmarking.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import gc
import hashlib
import inspect
import io
import json
import math
import queue
import random
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from huggingface_hub import HfFileSystem, hf_hub_download
from safetensors.torch import load_file as load_safetensors

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
Image.MAX_IMAGE_PIXELS = 80_000_000


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_REPO = "Thermostatic/community-forensics-low-quality-detector-2026-08"
BASE_REV = "6fca3e7f4365363ee5c0fdb1a17d73917d54413d"
BASE_SAFETENSORS = "model.safetensors"
BASE_ONNX = "community_forensics_low_quality_fp16.onnx"

BASE_PLATT_SLOPE = 0.6352260751077209
BASE_PLATT_INTERCEPT = -0.2643220522904507

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_vit384_v3_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "vit384_print_v3")
CARTOONSET_DIR = Path(os.environ.get("SLOP_CARTOONSET_DIR", "/content/cartoonset10k"))

SEED = int(os.environ.get("SLOP_SEED", "20261231"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1000"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "80"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "200"))
PEAK_LR = float(os.environ.get("SLOP_PEAK_LR", "5.5e-6"))
HEAD_LR_MULT = float(os.environ.get("SLOP_HEAD_LR_MULT", "2.0"))
MIN_LR = float(os.environ.get("SLOP_MIN_LR", "4.0e-7"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.025"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "1.2e-4"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.9955"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.40"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.35"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.25"))
KD_DIGITAL_WEIGHT = float(os.environ.get("SLOP_KD_DIGITAL_WEIGHT", "0.25"))
KD_MARGIN = float(os.environ.get("SLOP_KD_MARGIN", "2.5"))
PARQUET_BATCH_ROWS = int(os.environ.get("SLOP_PARQUET_BATCH_ROWS", "4"))
TEXT_OVERLAY_PROB = float(os.environ.get("SLOP_TEXT_OVERLAY_PROB", "0.14"))

REDDIT_PURE_REAL_SUFFIXES = (
    "-00003.parquet",
    "-00004.parquet",
    "-00005.parquet",
    "-00010.parquet",
    "-00011.parquet",
    "-00012.parquet",
    "-00015.parquet",
    "-00020.parquet",
    "-00025.parquet",
    "-00026.parquet",
)
REDDIT_FAKE_RICH_SUFFIXES = (
    "-00000.parquet",
    "-00001.parquet",
    "-00002.parquet",
    "-00007.parquet",
    "-00008.parquet",
    "-00009.parquet",
    "-00014.parquet",
    "-00016.parquet",
    "-00017.parquet",
    "-00019.parquet",
    "-00021.parquet",
    "-00022.parquet",
    "-00024.parquet",
)

# ITU-T T.81 Annex K standard JPEG 8x8 quantization tables
JPEG_LUMA_Q = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)
JPEG_CHROMA_Q = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float32,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rss_mb() -> int:
    return psutil.Process().memory_info().rss // (1024 * 1024)


def ensure_cartoonset10k() -> list[Path]:
    try:
        if not CARTOONSET_DIR.is_dir() or len(list(CARTOONSET_DIR.glob("*.png"))) < 9000:
            print("[data] Downloading & extracting cgarciae/cartoonset10k...", flush=True)
            tgz_path = hf_hub_download("cgarciae/cartoonset", "data/cartoonset10k.tgz", repo_type="dataset")
            CARTOONSET_DIR.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz_path, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.name.endswith(".png"):
                        m.name = os.path.basename(m.name)
                        tf.extract(m, CARTOONSET_DIR)
        paths = sorted(CARTOONSET_DIR.glob("*.png"))
        print(f"[data] CartoonSet10k ready: {len(paths)} PNGs", flush=True)
        return paths
    except Exception as exc:
        print(f"[data] CartoonSet10k unavailable ({exc}); continuing with MMSVG vector stream.", flush=True)
        return []


# ---------------------------------------------------------------------------
# Exact production browser preprocessing (Pillow-parity bicubic 440 -> 384)
# ---------------------------------------------------------------------------


def to_rgb_pil(
    img: Any,
    *,
    draft_max_edge: int | None = None,
    randomize_alpha_bg: random.Random | None = None,
) -> Image.Image | None:
    if img is None:
        return None
    try:
        if isinstance(img, Image.Image):
            im = img
        elif isinstance(img, dict) and img.get("bytes"):
            raw = img["bytes"]
            if len(raw) > 5_500_000:
                return None
            im = Image.open(io.BytesIO(raw))
            if im.width * im.height > 35_000_000 or max(im.width, im.height) > 8192:
                return None
            if draft_max_edge is not None and im.format == "JPEG":
                im.draft("RGB", (draft_max_edge, draft_max_edge))
        elif isinstance(img, (bytes, bytearray)):
            if len(img) > 5_500_000:
                return None
            im = Image.open(io.BytesIO(img))
            if im.width * im.height > 35_000_000 or max(im.width, im.height) > 8192:
                return None
            if draft_max_edge is not None and im.format == "JPEG":
                im.draft("RGB", (draft_max_edge, draft_max_edge))
        else:
            return None
        if im.width * im.height > 35_000_000 or max(im.width, im.height) > 8192:
            return None
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                if randomize_alpha_bg is not None and randomize_alpha_bg.random() < 0.6:
                    bg_c = (
                        randomize_alpha_bg.randint(25, 245),
                        randomize_alpha_bg.randint(25, 245),
                        randomize_alpha_bg.randint(25, 245),
                    )
                else:
                    bg_c = (255, 255, 255)
                bg = Image.new("RGB", rgba.size, bg_c)
                bg.paste(rgba, mask=rgba.split()[3])
                im = bg
            else:
                im = im.convert("RGB")
        if im.width < 32 or im.height < 32:
            return None
        return im
    except Exception:
        return None


def composite_cartoon_avatar(rgba_path: Path, rng: random.Random) -> Image.Image | None:
    try:
        with Image.open(rgba_path) as raw:
            rgba = raw.convert("RGBA")
    except Exception:
        return None
    w, h = rgba.size
    style = rng.random()
    c1 = np.array([rng.randint(20, 245), rng.randint(20, 245), rng.randint(20, 245)], dtype=np.float32)
    if style < 0.35:
        c2 = np.clip(c1 + np.array([rng.randint(-75, 75), rng.randint(-75, 75), rng.randint(-75, 75)], dtype=np.float32), 10, 250)
        t = (
            np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            if rng.random() < 0.5
            else np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        )
        bg = Image.fromarray(np.broadcast_to((c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t), (h, w, 3)).astype(np.uint8), mode="RGB")
    elif style < 0.60:
        bg_c = (rng.randint(235, 255), rng.randint(235, 255), rng.randint(235, 255)) if rng.random() < 0.15 else (int(c1[0]), int(c1[1]), int(c1[2]))
        bg = Image.new("RGB", (w, h), bg_c)
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * rng.uniform(0.42, 0.58), h * rng.uniform(0.42, 0.58)
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.65 * max(w, h))
        t = np.clip(r, 0.0, 1.0)[:, :, None]
        c2 = np.clip(c1 * rng.uniform(0.55, 0.85), 8, 250)
        bg = Image.fromarray((c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t).astype(np.uint8), mode="RGB")

    scale = rng.uniform(0.84, 1.14)
    nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    scaled = rgba.resize((nw, nh), Image.Resampling.BICUBIC)
    ox = (w - nw) // 2 + rng.randint(-int(w * 0.05), int(w * 0.05))
    oy = (h - nh) // 2 + rng.randint(-int(h * 0.04), int(h * 0.05))
    bg.paste(scaled, (ox, oy), mask=scaled.split()[3])
    return bg


_POSTER_WORDS = (
    "SPECIAL", "LIVE", "FESTIVAL", "MENU", "EDITION", "GALLERY", "SHOWCASE",
    "AUTUMN", "SUMMER", "WINTER", "NIGHT", "MARKET", "CLASSIC", "ORIGINAL",
    "THEATER", "CONCERT", "DESIGN", "STUDIO", "EXHIBITION", "OPEN DAILY",
    "LIMITED", "FRESH", "LOCAL", "GRAND", "SERIES", "VOL. 04", "$12.50", "$18",
    "FRIDAY NIGHT", "STREET FOOD", "NOW OPEN", "ADMISSION FREE", "MUSEUM",
)
_FONT_CACHE: dict[int, Any] = {}


def _load_bold_font(size: int) -> Any:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ):
        if os.path.exists(path):
            try:
                f = ImageFont.truetype(path, size)
                _FONT_CACHE[size] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


def add_poster_typography(img: Image.Image, rng: random.Random) -> Image.Image:
    im = img.copy()
    w, h = im.size
    if min(w, h) < 128:
        return im
    draw = ImageDraw.Draw(im, "RGBA")
    place_top = rng.random() < 0.5
    band_h = max(24, int(round(h * rng.uniform(0.10, 0.20))))
    y0 = rng.randint(0, max(0, int(h * 0.06))) if place_top else max(0, h - band_h - rng.randint(0, max(0, int(h * 0.06))))

    dark_bg = rng.random() < 0.55
    alpha = rng.randint(155, 238) if rng.random() < 0.70 else 0
    if alpha > 0:
        bar_c = (
            (rng.randint(10, 42), rng.randint(10, 42), rng.randint(14, 48), alpha)
            if dark_bg
            else (rng.randint(230, 255), rng.randint(226, 250), rng.randint(218, 246), alpha)
        )
        x_pad = rng.randint(0, int(w * 0.08))
        draw.rectangle([x_pad, y0, w - x_pad, min(h, y0 + band_h)], fill=bar_c)

    text_c = (248, 246, 240, 255) if (dark_bg or alpha == 0) else (24, 24, 28, 255)
    if alpha == 0 and rng.random() < 0.35:
        text_c = (rng.randint(220, 255), rng.randint(195, 245), rng.randint(40, 120), 255)
    font_sz = max(14, int(round(band_h * rng.uniform(0.45, 0.68))))
    font = _load_bold_font(font_sz)
    phrase = " ".join(rng.sample(_POSTER_WORDS, k=rng.choice([2, 3])))
    tx = rng.randint(int(w * 0.05), max(int(w * 0.05) + 1, int(w * 0.18)))
    ty = y0 + max(2, (band_h - font_sz) // 2)
    if alpha == 0:
        draw.text((tx + 2, ty + 2), phrase, fill=(0, 0, 0, 195), font=font)
    draw.text((tx, ty), phrase, fill=text_c, font=font)
    return im


def randomize_svg_white_bg(img: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() > 0.55:
        return img
    arr = np.asarray(img, dtype=np.uint8).copy()
    mask = (arr[:, :, 0] >= 248) & (arr[:, :, 1] >= 248) & (arr[:, :, 2] >= 248)
    if np.mean(mask) < 0.10:
        return img
    h, w, _ = arr.shape
    c1 = np.array([rng.randint(30, 240), rng.randint(30, 240), rng.randint(30, 240)], dtype=np.float32)
    c2 = np.clip(c1 + np.array([rng.randint(-45, 45), rng.randint(-45, 45), rng.randint(-45, 45)], dtype=np.float32), 15, 248)
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = (c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t).astype(np.uint8)
    arr[mask] = np.broadcast_to(bg, (h, w, 3))[mask]
    return Image.fromarray(arr, mode="RGB")


def resize_and_crop_384_uint8(
    img: Image.Image,
    *,
    jitter_crop: bool = False,
    rng: random.Random | None = None,
) -> np.ndarray:
    w, h = img.size
    if w <= h:
        new_w = 440
        new_h = max(384, int(round(h * (440.0 / w))))
    else:
        new_h = 440
        new_w = max(384, int(round(w * (440.0 / h))))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    max_x = max(0, new_w - 384)
    max_y = max(0, new_h - 384)
    if jitter_crop and rng is not None and (max_x > 0 or max_y > 0) and rng.random() < 0.5:
        cx, cy = max_x // 2, max_y // 2
        left = min(max_x, max(0, cx + rng.randint(-min(24, cx), min(24, max_x - cx))))
        top = min(max_y, max(0, cy + rng.randint(-min(24, cy), min(24, max_y - cy))))
    else:
        left = max_x // 2
        top = max_y // 2
    arr = np.asarray(resized.crop((left, top, left + 384, top + 384)), dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1)).copy()


def preprocess_pil_to_chw(img: Image.Image) -> np.ndarray:
    u8 = resize_and_crop_384_uint8(img, jitter_crop=False)
    arr = u8.astype(np.float32) * (1.0 / 255.0)
    return (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


# ---------------------------------------------------------------------------
# Wild Camera-Print Geometry Prep (CPU) + Smartphone ISP & Glass Physics (GPU)
# ---------------------------------------------------------------------------


def _jpeg_or_webp_reencode(img: Image.Image, fmt: str, quality: int) -> Image.Image:
    buf = io.BytesIO()
    if fmt == "WEBP":
        img.save(buf, format="WEBP", quality=quality, method=2)
    else:
        img.save(buf, format="JPEG", quality=quality, subsampling=2 if quality < 85 else 0)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def _find_perspective_coeffs(src_pts: list[tuple[float, float]], dst_pts: list[tuple[float, float]]) -> list[float]:
    matrix, rhs = [], []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    return np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64)).tolist()


def _apply_perspective_roundtrip(
    im: Image.Image,
    rng: random.Random,
    *,
    optical_short_range: tuple[int, int],
    tilt_frac_range: tuple[float, float],
    simulate_rectify_roundtrip: bool,
) -> Image.Image:
    """
    Simulates real smartphone distance optical resolution + 3D perspective
    foreshortening + optional inverse bicubic perspective rectification
    (exact anisotropic interpolation blur produced by `rectifyPosterRegion`!).
    """
    w, h = im.size
    opt_short = rng.randint(*optical_short_range)
    if min(w, h) > opt_short:
        if w <= h:
            sw, sh = opt_short, max(64, int(round(h * (opt_short / w))))
        else:
            sh, sw = opt_short, max(64, int(round(w * (opt_short / h))))
        im = im.resize((sw, sh), rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]))
        w, h = im.size

    # Perspective warp
    tf = rng.uniform(*tilt_frac_range)
    dx, dy = w * tf, h * tf
    quad = [
        (rng.uniform(0.0, dx), rng.uniform(0.0, dy)),
        (w - rng.uniform(0.0, dx), rng.uniform(0.0, dy)),
        (w - rng.uniform(0.0, dx), h - rng.uniform(0.0, dy)),
        (rng.uniform(0.0, dx), h - rng.uniform(0.0, dy)),
    ]
    rect = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    try:
        # Forward camera tilt (warps poster into perspective trapezoid on sensor)
        if simulate_rectify_roundtrip:
            c_fwd = _find_perspective_coeffs(rect, quad)
            tilted = im.transform((w, h), Image.Transform.PERSPECTIVE, c_fwd, resample=Image.Resampling.BILINEAR)
            # Slight imperfect user/auto-crop jitter (0..3% corner error) when rectifying back!
            err = rng.uniform(0.0, 0.028)
            est_quad = [
                (qx + rng.uniform(-w * err, w * err), qy + rng.uniform(-h * err, h * err))
                for (qx, qy) in quad
            ]
            c_inv = _find_perspective_coeffs(est_quad, rect)
            im = tilted.transform((w, h), Image.Transform.PERSPECTIVE, c_inv, resample=Image.Resampling.BICUBIC)
        else:
            # Residual perspective tilt without full rectification
            c_res = _find_perspective_coeffs(quad, rect)
            im = im.transform((w, h), Image.Transform.PERSPECTIVE, c_res, resample=Image.Resampling.BICUBIC)
    except np.linalg.LinAlgError:
        pass
    return im


def _wrap_in_poster_mount(im: Image.Image, rng: random.Random, *, strong_scene_border: bool = False) -> Image.Image:
    """
    Wraps artwork in a realistic physical exhibition/street poster mount:
      - White / off-white / cream / muted colored paper margin (6..18%)
      - Optional small exhibition caption bar below artwork
      - Optional thin dark aluminum/wood display frame (2..8px)
      - Optional outer wall / sky / pavement matte surround (simulates imperfect
        auto-crop or uncropped poster photo like ashdod-eye / street signage!)
    Applied 100% symmetrically to BOTH Real and Fake images.
    """
    w, h = im.size
    short = min(w, h)
    # 1. Paper margin around artwork
    mx = max(4, int(round(w * rng.uniform(0.04, 0.14))))
    my_top = max(4, int(round(h * rng.uniform(0.04, 0.14))))
    my_bot = max(4, int(round(h * rng.uniform(0.06, 0.20))))  # wider bottom margin for poster caption!
    style = rng.random()
    if style < 0.62:
        # White / warm-cream exhibition board (exact ashdod-eye / gallery poster look!)
        v = rng.randint(222, 248)
        paper_c = (v, v - rng.randint(0, 5), v - rng.randint(0, 10))
    elif style < 0.82:
        # Soft pastel / warm kraft / yellow poster stock (like monz-1990!)
        paper_c = (rng.randint(195, 242), rng.randint(185, 236), rng.randint(135, 222))
    else:
        # Dark gallery / matte black poster frame
        v = rng.randint(18, 48)
        paper_c = (v, v + rng.randint(0, 4), v + rng.randint(0, 6))

    canvas = Image.new("RGB", (w + 2 * mx, h + my_top + my_bot), paper_c)
    canvas.paste(im, (mx, my_top))

    # Optional tiny exhibition caption text in the bottom margin
    if rng.random() < 0.45 and my_bot >= 18:
        draw = ImageDraw.Draw(canvas)
        txt_c = (45, 45, 50) if sum(paper_c) > 360 else (215, 215, 220)
        font = _load_bold_font(max(10, min(18, int(my_bot * 0.34))))
        caption = " ".join(rng.sample(_POSTER_WORDS, k=2))
        draw.text((mx + rng.randint(2, max(3, int(w * 0.15))), my_top + h + max(3, int(my_bot * 0.28))), caption, fill=txt_c, font=font)

    # 2. Optional thin metal/wood poster frame
    if rng.random() < 0.55:
        fw = max(2, int(round(short * rng.uniform(0.012, 0.035))))
        frame_c = rng.choice([(24, 26, 30), (52, 54, 58), (92, 68, 48), (168, 172, 178), (30, 55, 95)])
        framed = Image.new("RGB", (canvas.width + 2 * fw, canvas.height + 2 * fw), frame_c)
        framed.paste(canvas, (fw, fw))
        canvas = framed

    # 3. Optional outer wall/sky/pavement surround (imperfect auto-crop or uncropped poster shot!)
    if strong_scene_border or rng.random() < 0.55:
        frac = rng.uniform(0.08, 0.20) if strong_scene_border else rng.uniform(0.03, 0.11)
        ox = max(4, int(round(canvas.width * frac)))
        oy = max(4, int(round(canvas.height * frac)))
        # Textured synthetic wall/sky/concrete gradient surround
        sw, sh = canvas.width + 2 * ox, canvas.height + 2 * oy
        bg_type = rng.random()
        if bg_type < 0.35:
            # Outdoor blue/grey sky gradient
            c1 = np.array([rng.randint(105, 175), rng.randint(145, 205), rng.randint(195, 245)], dtype=np.float32)
            c2 = np.array([rng.randint(170, 225), rng.randint(185, 230), rng.randint(205, 242)], dtype=np.float32)
        elif bg_type < 0.70:
            # Concrete / stucco / gallery wall
            base = rng.randint(85, 195)
            c1 = np.array([base, base - rng.randint(0, 8), base - rng.randint(0, 14)], dtype=np.float32)
            c2 = np.clip(c1 + rng.randint(-35, 35), 25, 235)
        else:
            # Dim indoor / urban street shadow backdrop
            base = rng.randint(25, 78)
            c1 = np.array([base, base + rng.randint(0, 8), base + rng.randint(0, 12)], dtype=np.float32)
            c2 = np.clip(c1 + rng.randint(-20, 28), 10, 120)
        t = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None, None]
        wall = np.broadcast_to(c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t, (sh, sw, 3)).astype(np.uint8)
        outer = Image.fromarray(wall, mode="RGB")
        outer.paste(canvas, (ox, oy))
        canvas = outer

    return canvas


def cpu_prepare_sample_paired(img: Image.Image, rng: random.Random) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Class-symmetric CPU stage returning `(u8_input, u8_clean_pair, mode)`:
      - mode 0 (28%): Clean / mild web
      - mode 1 (22%): Social / low-Q laundering (downscale + JPEG/WebP + bars)
      - mode 2 (50%): Wild Camera Print-and-Recapture with paired clean crop!
          * 45% Regime 2A: Rectified close-up print (optical downscale + perspective roundtrip blur)
          * 35% Regime 2B: Exhibition / framed / white-border poster + optical downscale + tilt
          * 20% Regime 2C: Backlit menu / street sign / uncropped poster-in-scene + bold text
    """
    if max(img.width, img.height) > 960:
        img = img.copy()
        img.thumbnail((960, 960), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if TEXT_OVERLAY_PROB > 0.0 and rng.random() < TEXT_OVERLAY_PROB:
        img = add_poster_typography(img, rng)

    u = rng.random()
    if u < 0.28:
        im = img
        if rng.random() < 0.30:
            w, h = im.size
            scale = rng.uniform(0.86, 0.99)
            cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.35:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(85, 98))
        u8 = resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng)
        return u8, u8, 0

    if u < 0.50:
        im = img
        w, h = im.size
        if rng.random() < 0.45:
            scale = rng.uniform(0.75, 0.98)
            cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
            w, h = im.size
        target_short = int(round(math.exp(rng.uniform(math.log(64.0), math.log(340.0)))))
        if min(w, h) > target_short:
            if w <= h:
                nw, nh = target_short, max(32, int(round(h * (target_short / w))))
            else:
                nh, nw = target_short, max(32, int(round(w * (target_short / h))))
            im = im.resize(
                (nw, nh),
                rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX]),
            )
        if rng.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
        elif rng.random() < 0.25:
            im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(0.8, 1.6), percent=rng.randint(60, 130), threshold=3))
        if rng.random() < 0.12:
            bw, bh = im.size
            bar = max(6, int(round(bh * rng.uniform(0.05, 0.12))))
            bg_c = rng.choice([(0, 0, 0), (20, 20, 24), (245, 245, 248), (255, 255, 255)])
            canvas = Image.new("RGB", (bw, bh + 2 * bar), bg_c)
            canvas.paste(im, (0, bar))
            im = canvas
        fmt = "WEBP" if rng.random() < 0.30 else "JPEG"
        im = _jpeg_or_webp_reencode(im, fmt, rng.randint(46, 92))
        if rng.random() < 0.25:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(58, 90))
        u8 = resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng)
        return u8, u8, 1

    # Mode 2: Wild Camera Print-and-Recapture (paired with clean center crop!)
    base_art = img
    if rng.random() < 0.32:
        w, h = base_art.size
        scale = rng.uniform(0.72, 0.96)
        cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        base_art = base_art.crop((x0, y0, x0 + cw, y0 + ch))

    # Clean reference view (exact artwork before physical print + camera capture)
    u8_clean = resize_and_crop_384_uint8(base_art, jitter_crop=False)

    sub = rng.random()
    im = base_art
    if sub < 0.45:
        # Regime 2A: Close-up / rectified print artwork (simulates PosterQuadNet + rectifyPosterRegion!)
        if rng.random() < 0.25:
            im = _wrap_in_poster_mount(im, rng, strong_scene_border=False)
        im = _apply_perspective_roundtrip(
            im,
            rng,
            optical_short_range=(155, 385),
            tilt_frac_range=(0.03, 0.14),
            simulate_rectify_roundtrip=(rng.random() < 0.65),
        )
    elif sub < 0.80:
        # Regime 2B: Exhibition stand / framed / white-border poster (ashdod-eye / monz-1990 / torii-menu!)
        im = _wrap_in_poster_mount(im, rng, strong_scene_border=False)
        im = _apply_perspective_roundtrip(
            im,
            rng,
            optical_short_range=(160, 355),
            tilt_frac_range=(0.03, 0.16),
            simulate_rectify_roundtrip=(rng.random() < 0.55),
        )
    else:
        # Regime 2C: Street signage / backlit menu / uncropped scene poster
        if rng.random() < 0.45:
            im = add_poster_typography(im, rng)
        im = _wrap_in_poster_mount(im, rng, strong_scene_border=True)
        im = _apply_perspective_roundtrip(
            im,
            rng,
            optical_short_range=(140, 330),
            tilt_frac_range=(0.04, 0.18),
            simulate_rectify_roundtrip=(rng.random() < 0.40),
        )

    u8_recap = resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng)
    return u8_recap, u8_clean, 2


def cpu_wild_print_recapture_for_val(img: Image.Image, rng: random.Random, *, ref_reflection: Image.Image | None = None) -> Image.Image:
    """
    Deterministic realistic wild smartphone camera print-recapture simulator for
    held-out validation (includes optical distance downscale, perspective
    rectification blur, exhibition borders, glass reflection, color temperature,
    smartphone denoise + unsharp mask halos, ISO grain, and real JPEG).
    """
    im = img
    if rng.random() < 0.50:
        im = _wrap_in_poster_mount(im, rng, strong_scene_border=(rng.random() < 0.30))
    im = _apply_perspective_roundtrip(
        im,
        rng,
        optical_short_range=(165, 360),
        tilt_frac_range=(0.03, 0.15),
        simulate_rectify_roundtrip=(rng.random() < 0.60),
    )

    work_short = 440
    w, h = im.size
    if w <= h:
        nw, nh = work_short, min(680, max(work_short, int(round(h * (work_short / w)))))
    else:
        nh, nw = work_short, min(680, max(work_short, int(round(w * (work_short / h)))))
    im = im.resize((nw, nh), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32)

    # Ink gamut + paper black floor / white cap
    black_floor = rng.uniform(10.0, 26.0)
    white_cap = rng.uniform(226.0, 248.0)
    arr = black_floor + (arr / 255.0) * (white_cap - black_floor)

    # 55% AM halftone / 45% sub-pixel distance-resolved matte print
    if rng.random() < 0.55:
        norm = arr / 255.0
        k = 0.65 * (1.0 - np.max(norm, axis=2))
        inv_1mk = 1.0 / np.maximum(1e-3, 1.0 - k)
        c = np.clip((1.0 - norm[:, :, 0] - k) * inv_1mk, 0.0, 1.0)
        m = np.clip((1.0 - norm[:, :, 1] - k) * inv_1mk, 0.0, 1.0)
        y_ink = np.clip((1.0 - norm[:, :, 2] - k) * inv_1mk, 0.0, 1.0)
        base_ang = rng.uniform(0.0, 90.0)
        freq = (2.0 * math.pi) / rng.uniform(2.8, 5.8)
        amp = rng.uniform(0.12, 0.28)
        xx = np.arange(nw, dtype=np.float32)[None, :]
        yy = np.arange(nh, dtype=np.float32)[:, None]

        def spot(deg: float) -> np.ndarray:
            r = math.radians(base_ang + deg)
            return 0.5 * (np.cos((xx * math.cos(r) + yy * math.sin(r)) * freq) + np.cos((-xx * math.sin(r) + yy * math.cos(r)) * freq))

        c = np.clip(c + 2.8 * amp * c * (1.0 - c) * spot(15.0), 0.0, 1.0)
        m = np.clip(m + 2.8 * amp * m * (1.0 - m) * spot(75.0), 0.0, 1.0)
        y_ink = np.clip(y_ink + 2.4 * amp * y_ink * (1.0 - y_ink) * spot(0.0), 0.0, 1.0)
        k = np.clip(k + 2.6 * amp * k * (1.0 - k) * spot(45.0), 0.0, 1.0)
        arr = np.stack([(1.0 - c) * (1.0 - k), (1.0 - m) * (1.0 - k), (1.0 - y_ink) * (1.0 - k)], axis=2) * 255.0

    # Ambient illuminant tint + directional gradient
    wb = rng.choice([(1.06, 0.99, 0.89), (0.95, 1.03, 0.96), (0.91, 0.98, 1.08), (1.0, 1.0, 1.0)])
    arr[:, :, 0] *= wb[0]
    arr[:, :, 1] *= wb[1]
    arr[:, :, 2] *= wb[2]
    gy = np.linspace(-1.0, 1.0, nh, dtype=np.float32)[:, None]
    gx = np.linspace(-1.0, 1.0, nw, dtype=np.float32)[None, :]
    ang = rng.uniform(0.0, 2.0 * math.pi)
    light = 1.0 + rng.uniform(0.06, 0.18) * (gx * math.cos(ang) + gy * math.sin(ang))
    arr = np.clip(arr * light[:, :, None], 0.0, 255.0)

    # Glass reflection overlay from a real reference image (40%)
    if ref_reflection is not None and rng.random() < 0.40:
        ref = ref_reflection.resize((nw, nh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=rng.uniform(4.0, 9.0)))
        ref_arr = np.asarray(ref, dtype=np.float32)
        alpha = rng.uniform(0.06, 0.18) * np.clip(0.5 + 0.5 * (gx * math.cos(ang + 1.1) + gy * math.sin(ang + 1.1)), 0.15, 1.0)
        arr = 255.0 - (255.0 - arr) * (1.0 - alpha[:, :, None] * (ref_arr / 255.0))

    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    # Optical defocus + smartphone ISP unsharp mask halo!
    im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))
    if rng.random() < 0.65:
        im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(0.9, 1.8), percent=rng.randint(70, 155), threshold=2))

    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr = np.asarray(im, dtype=np.float32) + np_rng.normal(0.0, rng.uniform(2.0, 6.5), size=(nh, nw, 3)).astype(np.float32)
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    return _jpeg_or_webp_reencode(im, "JPEG", rng.randint(60, 88))


class GpuWildCameraPrintAugmenter(nn.Module):
    """
    Full wild physical-print + smartphone ISP CUDA pipeline (< 4.5ms per 64-img batch on L4):
      1. Ink & Substrate Physics:
           - 35% distance-resolved sub-pixel print (zero visible halftone dots!) + paper/vinyl grain
           - 40% AM angled CMYK halftone rosettes
           - 25% FM stochastic inkjet micro-dither
      2. Lighting, White Balance, Cast Shadows, Backlit LED Bloom & Glass Reflections:
           - 40% class-symmetric glass/acrylic reflection (heavily blurred batch permutation, Fresnel screen blend)
           - 35% soft cast shadow band
           - 18% backlit lightbox glow bloom
           - 2700K/4200K/7000K illuminant color cast + directional lighting ramp
      3. Smartphone Camera Optics & ISP:
           - 35% lateral chromatic aberration (±1px R/B shift)
           - Lens defocus OR directional handheld motion blur
           - 55% fast vectorized GPU bilateral multi-frame denoising (wipes high-freq pixel clues!)
           - 65% aggressive smartphone unsharp-mask edge sharpening (halos!)
           - Smartphone HDR S-curve + highlight knee + ISO luma/chroma noise
      4. Exact ITU-T T.81 8x8 Block-DCT JPEG (Q56..Q92) + 4:2:0 chroma subsampling
      5. 50% CUDA 2D rFFT selective halftone notch (matching browser `descreenHalftone`)
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        yy, xx = torch.meshgrid(
            torch.arange(384, device=device, dtype=torch.float32),
            torch.arange(384, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("xx", xx[None, :, :])
        self.register_buffer("yy", yy[None, :, :])
        self.register_buffer("u_norm", (xx / 384.0)[None, :, :])
        self.register_buffer("v_norm", (yy / 384.0)[None, :, :])

        fy = torch.fft.fftfreq(384, device=device, dtype=torch.float32)[:, None] * 2.0
        fx = torch.fft.rfftfreq(384, device=device, dtype=torch.float32)[None, :] * 2.0
        r_fft = torch.sqrt(fy * fy + fx * fx)
        self.register_buffer("fft_annulus", (r_fft >= 0.18) & (r_fft <= 0.92))

        k_idx = np.arange(8, dtype=np.float32)[:, None]
        n_idx = np.arange(8, dtype=np.float32)[None, :]
        dct = np.cos(math.pi * (2.0 * n_idx + 1.0) * k_idx / 16.0)
        dct[0, :] *= math.sqrt(1.0 / 8.0)
        dct[1:, :] *= math.sqrt(2.0 / 8.0)
        self.register_buffer("dct8", torch.from_numpy(dct).to(device))
        self.register_buffer("q_luma", torch.from_numpy(JPEG_LUMA_Q).to(device))
        self.register_buffer("q_chroma", torch.from_numpy(JPEG_CHROMA_Q).to(device))

        k1d = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("blur_k2d", k2d)

        k5_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=torch.float32) / 16.0
        k5_2d = (k5_1d[:, None] * k5_1d[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        self.register_buffer("blur_k5", k5_2d)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def normalize(self, x_u8: torch.Tensor) -> torch.Tensor:
        return (x_u8.float().mul_(1.0 / 255.0) - self.mean) / self.std

    def _block_dct_quantize(self, plane: torch.Tensor, q_mat: torch.Tensor) -> torch.Tensor:
        n = plane.shape[0]
        blocks = plane.view(n, 48, 8, 48, 8).permute(0, 1, 3, 2, 4).contiguous()
        d = self.dct8
        coeffs = torch.einsum("ij,nabjk,lk->nabil", d, blocks, d)
        coeffs_q = torch.round(coeffs / q_mat) * q_mat
        rec = torch.einsum("ji,nabjk,kl->nabil", d, coeffs_q, d)
        return rec.permute(0, 1, 3, 2, 4).contiguous().view(n, 384, 384)

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor, modes: torch.Tensor) -> torch.Tensor:
        x = x_u8.float().mul_(1.0 / 255.0)
        print_idx = torch.nonzero(modes == 2, as_tuple=False).squeeze(-1)
        if print_idx.numel() > 0:
            p = x[print_idx]
            n = p.shape[0]
            dev = p.device

            r, g, b = p[:, 0], p[:, 1], p[:, 2]

            # 1. CMYK gamut saturation compression + pigment crosstalk + GCR + optical dot gain
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            sat = torch.empty((n, 1, 1), device=dev).uniform_(0.80, 0.97)
            r = (luma + (r - luma) * sat).clamp_(0.0, 1.0)
            g = (luma + (g - luma) * sat).clamp_(0.0, 1.0)
            b = (luma + (b - luma) * sat).clamp_(0.0, 1.0)

            r_in = (0.96 * r + 0.03 * g + 0.01 * b).clamp_(0.0, 1.0)
            g_in = (0.02 * r + 0.94 * g + 0.04 * b).clamp_(0.0, 1.0)
            b_in = (0.01 * r + 0.05 * g + 0.91 * b + 0.03 * luma).clamp_(0.0, 1.0)

            max_rgb = torch.maximum(torch.maximum(r_in, g_in), b_in)
            k = 0.65 * (1.0 - max_rgb)
            inv_1mk = 1.0 / (1.0 - k).clamp_min(1e-3)
            c = ((1.0 - r_in - k) * inv_1mk).clamp_(0.0, 1.0)
            m = ((1.0 - g_in - k) * inv_1mk).clamp_(0.0, 1.0)
            yl = ((1.0 - b_in - k) * inv_1mk).clamp_(0.0, 1.0)

            c = (c + 0.08 * c * (1.0 - c)).clamp_(0.0, 1.0)
            m = (m + 0.08 * m * (1.0 - m)).clamp_(0.0, 1.0)
            yl = (yl + 0.08 * yl * (1.0 - yl)).clamp_(0.0, 1.0)
            k = (k + 0.06 * k * (1.0 - k)).clamp_(0.0, 1.0)

            # 2. Three realistic print regimes:
            #    35% sub-pixel distance-resolved (zero halftone dots!), 40% AM CMYK halftone, 25% FM inkjet
            reg_u = torch.rand((n, 1, 1), device=dev)
            is_am = (reg_u < 0.40).float()
            is_fm = ((reg_u >= 0.40) & (reg_u < 0.65)).float()

            base_deg = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 90.0)
            period = torch.empty((n, 1, 1), device=dev).uniform_(2.4, 6.4)
            freq = (2.0 * math.pi) / period
            amp = torch.empty((n, 1, 1), device=dev).uniform_(0.10, 0.34)
            px = self.xx + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
            py = self.yy + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)

            def am_spot(offset_deg: float) -> torch.Tensor:
                rad = (base_deg + offset_deg) * (math.pi / 180.0)
                ca, sa = torch.cos(rad), torch.sin(rad)
                return 0.5 * (torch.cos((px * ca + py * sa) * freq) + torch.cos((-px * sa + py * ca) * freq))

            white = torch.empty((n, 1, 384, 384), device=dev).uniform_(-1.0, 1.0)
            fm = (white - F.avg_pool2d(white, kernel_size=3, stride=1, padding=1)).squeeze(1).mul_(1.35).clamp_(-1.0, 1.0)
            fm_amp = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.26)

            spot_c = is_am * (amp * am_spot(15.0)) + is_fm * (fm_amp * fm)
            spot_m = is_am * (amp * am_spot(75.0)) + is_fm * (fm_amp * (-0.8 * fm))
            spot_y = is_am * (amp * 0.85 * am_spot(0.0)) + is_fm * (fm_amp * (0.7 * fm))
            spot_k = is_am * (amp * 0.90 * am_spot(45.0)) + is_fm * (fm_amp * fm)

            c = (c + 3.0 * c * (1.0 - c) * spot_c).clamp_(0.0, 1.0)
            m = (m + 3.0 * m * (1.0 - m) * spot_m).clamp_(0.0, 1.0)
            yl = (yl + 2.8 * yl * (1.0 - yl) * spot_y).clamp_(0.0, 1.0)
            k = (k + 2.9 * k * (1.0 - k) * spot_k).clamp_(0.0, 1.0)

            ref_r = (1.0 - c) * (1.0 - k)
            ref_g = (1.0 - m) * (1.0 - k)
            ref_b = (1.0 - yl) * (1.0 - k)

            # 3. Paper tone lift + white cap + fine matte/vinyl substrate micro-texture
            black_floor = torch.empty((n, 1, 1), device=dev).uniform_(8.0 / 255.0, 28.0 / 255.0)
            white_cap = torch.empty((n, 1, 1), device=dev).uniform_(224.0 / 255.0, 250.0 / 255.0)
            rng_scale = white_cap - black_floor
            grain_lo = F.interpolate(torch.randn((n, 1, 96, 96), device=dev), size=(384, 384), mode="bilinear", align_corners=False).squeeze(1)
            grain = grain_lo * torch.empty((n, 1, 1), device=dev).uniform_(0.004, 0.018)

            pr = (black_floor + ref_r * rng_scale + grain).clamp_(0.0, 1.0)
            pg = (black_floor + ref_g * rng_scale * torch.empty((n, 1, 1), device=dev).uniform_(0.96, 1.02) + grain).clamp_(0.0, 1.0)
            pb = (black_floor + ref_b * rng_scale * torch.empty((n, 1, 1), device=dev).uniform_(0.93, 1.02) + grain).clamp_(0.0, 1.0)

            # 4. Ambient illuminant white-balance + uneven lighting + cast shadow band + glossy sheen
            wb_r = torch.empty((n, 1, 1), device=dev).uniform_(0.89, 1.11)
            wb_g = torch.empty((n, 1, 1), device=dev).uniform_(0.94, 1.06)
            wb_b = torch.empty((n, 1, 1), device=dev).uniform_(0.86, 1.12)

            ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            slope = torch.empty((n, 1, 1), device=dev).uniform_(0.05, 0.22)
            grad = 1.0 + slope * ((self.u_norm - 0.5) * torch.cos(ang) + (self.v_norm - 0.5) * torch.sin(ang))

            # Soft cast shadow strip across 35% of posters (awning/frame/pole/tree shadow)
            sh_on = (torch.rand((n, 1, 1), device=dev) < 0.35).float()
            sh_ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            sh_pos = torch.empty((n, 1, 1), device=dev).uniform_(-0.35, 0.35)
            sh_coord = (self.u_norm - 0.5) * torch.cos(sh_ang) + (self.v_norm - 0.5) * torch.sin(sh_ang)
            sh_mask = torch.sigmoid((sh_coord - sh_pos) * torch.empty((n, 1, 1), device=dev).uniform_(6.0, 18.0))
            sh_depth = sh_on * torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.32)
            grad = grad * (1.0 - sh_depth * sh_mask)

            sheen_on = (torch.rand((n, 1, 1), device=dev) < 0.45).float()
            sx = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.88)
            sy = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.88)
            ssig = torch.empty((n, 1, 1), device=dev).uniform_(0.16, 0.44)
            samp = sheen_on * torch.empty((n, 1, 1), device=dev).uniform_(0.04, 0.18)
            sheen = samp * torch.exp(-((self.u_norm - sx) ** 2 + (self.v_norm - sy) ** 2) / (2.0 * ssig * ssig))

            p = torch.stack(
                [pr * wb_r * grad + sheen, pg * wb_g * grad + sheen * 0.99, pb * wb_b * grad + sheen * 0.96],
                dim=1,
            ).clamp_(0.0, 1.0)

            # 4b. Backlit LED lightbox bloom on 18% of prints (subway/stall glowing posters!)
            bloom_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.18).float()
            if bloom_on.sum() > 0:
                bright = (p - 0.55).clamp_min(0.0)
                glow = F.interpolate(F.avg_pool2d(bright, 8, 8), size=(384, 384), mode="bilinear", align_corners=False)
                p = (p + bloom_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.15, 0.35) * glow).clamp_(0.0, 1.0)

            # 4c. Class-symmetric REAL glass/acrylic reflection overlay (40%) using random batch permutation!
            refl_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.40).float()
            if refl_on.sum() > 0 and x.shape[0] > 1:
                perm = torch.randint(0, x.shape[0], (n,), device=dev)
                refl_src = x[perm]
                if torch.rand(1, device=dev).item() < 0.5:
                    refl_src = torch.flip(refl_src, dims=[3])
                # Heavy optical out-of-focus reflection blur (objects reflected in glass are far behind!)
                refl_blur = F.interpolate(F.avg_pool2d(refl_src, 12, 12), size=(384, 384), mode="bilinear", align_corners=False)
                r_ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
                fresnel = (0.55 + 0.45 * ((self.u_norm - 0.5) * torch.cos(r_ang) + (self.v_norm - 0.5) * torch.sin(r_ang))).clamp_(0.15, 1.0).unsqueeze(1)
                r_alpha = refl_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.05, 0.22) * fresnel
                # Screen blend: 1 - (1 - p) * (1 - alpha * refl)
                p = (1.0 - (1.0 - p) * (1.0 - r_alpha * refl_blur)).clamp_(0.0, 1.0)

            # 5. Smartphone Camera Optics + ISP Pipeline!
            # 5a. Lateral chromatic aberration (35%: subtle ±1px R/B misalignment)
            ca_sel = torch.nonzero(torch.rand(n, device=dev) < 0.35, as_tuple=False).squeeze(-1)
            if ca_sel.numel() > 0:
                sub = p[ca_sel]
                sub_r = torch.roll(sub[:, 0], shifts=1, dims=2)
                sub_b = torch.roll(sub[:, 2], shifts=-1, dims=2)
                p[ca_sel] = torch.stack([0.5 * sub[:, 0] + 0.5 * sub_r, sub[:, 1], 0.5 * sub[:, 2] + 0.5 * sub_b], dim=1)

            # 5b. Optical lens defocus (3x3 or stronger 5x5 blur)
            blur3 = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
            blur5 = F.conv2d(F.pad(p, (2, 2, 2, 2), mode="reflect"), self.blur_k5, groups=3)
            use5 = (torch.rand((n, 1, 1, 1), device=dev) < 0.45).float()
            opt_blur = blur3 * (1.0 - use5) + blur5 * use5
            blur_alpha = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.20, 0.90)
            p = p * (1.0 - blur_alpha) + opt_blur * blur_alpha

            # 5c. Smartphone multi-frame edge-preserving denoising (fast GPU bilateral filter, 55%!)
            den_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.55).float()
            if den_on.sum() > 0:
                p_smooth = F.conv2d(F.pad(p, (2, 2, 2, 2), mode="reflect"), self.blur_k5, groups=3)
                diff2 = torch.mean((p - p_smooth) ** 2, dim=1, keepdim=True)
                sigma2 = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.0015, 0.012)
                edge_keep = torch.exp(-diff2 / sigma2)  # 1 on flat/texture areas, ~0 on sharp edges!
                den_str = den_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.35, 0.85) * edge_keep
                p = p * (1.0 - den_str) + p_smooth * den_str

            # 5d. Aggressive smartphone Unsharp Mask / halo sharpening (65%!)
            usm_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.65).float()
            if usm_on.sum() > 0:
                p_low = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
                usm_amt = usm_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.30, 1.35)
                p = (p + usm_amt * (p - p_low)).clamp_(0.0, 1.0)

            # 5e. Smartphone HDR local tone S-curve + highlight knee + ISO luma/chroma sensor noise
            hdr_amt = torch.empty((n, 1, 1, 1), device=dev).uniform_(-0.08, 0.22)
            p = (p + hdr_amt * p * (1.0 - p) * (p - 0.5) * 4.0).clamp_(0.0, 1.0)
            knee = 236.0 / 255.0
            p = torch.where(p > knee, knee + (19.0 / 255.0) * torch.tanh((p - knee) / (24.0 / 255.0)), p).clamp_(0.0, 1.0)

            luma_sig = torch.empty((n, 1, 1, 1), device=dev).uniform_(1.5 / 255.0, 7.5 / 255.0)
            chroma_sig = torch.empty((n, 1, 1, 1), device=dev).uniform_(1.0 / 255.0, 3.8 / 255.0)
            p = (p + torch.randn((n, 1, 384, 384), device=dev) * luma_sig + torch.randn_like(p) * chroma_sig).clamp_(0.0, 1.0)

            # 6. EXACT ITU-T T.81 8x8 Block-DCT JPEG quantization (Q56..Q92) + 4:2:0 subsampling
            qual = torch.empty((n, 1, 1, 1, 1), device=dev).uniform_(56.0, 92.0)
            q_scale = 200.0 - 2.0 * qual
            q_y = torch.floor((self.q_luma.view(1, 1, 1, 8, 8) * q_scale + 50.0) / 100.0).clamp_(1.0, 255.0)
            q_c = torch.floor((self.q_chroma.view(1, 1, 1, 8, 8) * q_scale + 50.0) / 100.0).clamp_(1.0, 255.0)

            p255 = p * 255.0
            y_ch = 0.299 * p255[:, 0] + 0.587 * p255[:, 1] + 0.114 * p255[:, 2] - 128.0
            cb = -0.168736 * p255[:, 0] - 0.331264 * p255[:, 1] + 0.5 * p255[:, 2]
            cr = 0.5 * p255[:, 0] - 0.418688 * p255[:, 1] - 0.081312 * p255[:, 2]

            cb_sub = F.interpolate(F.avg_pool2d(cb.unsqueeze(1), 2, 2), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)
            cr_sub = F.interpolate(F.avg_pool2d(cr.unsqueeze(1), 2, 2), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)

            y_q = self._block_dct_quantize(y_ch, q_y) + 128.0
            cb_q = self._block_dct_quantize(cb_sub, q_c)
            cr_q = self._block_dct_quantize(cr_sub, q_c)

            p = torch.stack(
                [y_q + 1.402 * cr_q, y_q - 0.344136 * cb_q - 0.714136 * cr_q, y_q + 1.772 * cb_q],
                dim=1,
            ).mul_(1.0 / 255.0).clamp_(0.0, 1.0)

            # 7. On 50% of print samples, apply CUDA selective 2D rFFT halftone notch AFTER JPEG
            notch_sel = torch.nonzero(torch.rand(n, device=dev) < 0.50, as_tuple=False).squeeze(-1)
            if notch_sel.numel() > 0:
                sub = p[notch_sel]
                y_sub = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
                f = torch.fft.rfft2(y_sub)
                mag = torch.abs(f)
                med = torch.median(mag[:, self.fft_annulus], dim=1).values.view(-1, 1, 1)
                peaks = self.fft_annulus.unsqueeze(0) & (mag > med * 6.0)
                atten = torch.empty((notch_sel.numel(), 1, 1), device=dev).uniform_(0.20, 0.55)
                y_clean = torch.fft.irfft2(torch.where(peaks, f * atten, f), s=(384, 384))
                p[notch_sel] = (sub + (y_clean - y_sub).unsqueeze(1)).clamp_(0.0, 1.0)

            x[print_idx] = p

        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Ultra-low-RAM HF Parquet Streaming Pool (Paired Clean + Wild-Recapture)
# ---------------------------------------------------------------------------


def iter_parquet_rows(
    shard_paths: list[str],
    columns: list[str],
    rng: random.Random,
    stop_event: threading.Event | None = None,
    *,
    infinite: bool = True,
    max_rgs_per_shard: int | None = 3,
    on_error: Any = None,
) -> Iterator[dict[str, Any]]:
    fs = HfFileSystem(skip_instance_cache=True)
    while True:
        shards = list(shard_paths)
        rng.shuffle(shards)
        for path in shards:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                with fs.open(path, "rb") as f:
                    pf = pq.ParquetFile(f, pre_buffer=False)
                    rgs = list(range(pf.num_row_groups))
                    rng.shuffle(rgs)
                    if max_rgs_per_shard is not None:
                        rgs = rgs[:max_rgs_per_shard]
                    for rg_idx in rgs:
                        if stop_event is not None and stop_event.is_set():
                            return
                        for batch in pf.iter_batches(
                            batch_size=PARQUET_BATCH_ROWS,
                            row_groups=[rg_idx],
                            columns=columns,
                            use_threads=False,
                        ):
                            if stop_event is not None and stop_event.is_set():
                                return
                            cols = batch.to_pydict()
                            n = len(cols[columns[0]])
                            order = list(range(n))
                            rng.shuffle(order)
                            for i in order:
                                if stop_event is not None and stop_event.is_set():
                                    return
                                yield {c: cols[c][i] for c in columns}
                            del cols, batch
                            pa.default_memory_pool().release_unused()
                        pa.default_memory_pool().release_unused()
            except Exception as exc:
                if on_error is not None:
                    on_error(exc)
                time.sleep(1.5)
        if not infinite:
            return


def _put_with_stop(q: queue.Queue, item: Any, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.5)
            return
        except queue.Full:
            continue


class StrictQuotaStreamingPoolV4:
    """
    Balanced per-32-sample quotas (prevents v5's graphic-poster downward bias!):
      Real (16): 9 openfake_core, 3 openfake_reddit, 1 wikiart, 1 vector_cartoon, 2 posters (PKU+pre2021 movies)
      Fake (16): 6 frontier_2026, 3 openfake_core, 3 openfake_reddit, 4 openfake_civitai (AI art/illustrations/posters!)
    """

    def __init__(self, seed: int, shard_map: dict[str, list[str]], cartoon_train_paths: list[Path]) -> None:
        self.stop_event = threading.Event()
        self.seed = seed
        self.shard_map = shard_map
        self.cartoon_train_paths = cartoon_train_paths
        self.real_queues: dict[str, queue.Queue] = {
            "openfake_core": queue.Queue(maxsize=48),
            "openfake_reddit": queue.Queue(maxsize=24),
            "wikiart": queue.Queue(maxsize=16),
            "vector_cartoon": queue.Queue(maxsize=16),
            "posters": queue.Queue(maxsize=20),
        }
        self.fake_queues: dict[str, queue.Queue] = {
            "frontier_2026": queue.Queue(maxsize=36),
            "openfake_core": queue.Queue(maxsize=36),
            "openfake_reddit": queue.Queue(maxsize=24),
            "openfake_civitai": queue.Queue(maxsize=28),
        }
        self.counts: dict[str, int] = {}
        self.errors: dict[str, int] = {}
        self._lock = threading.Lock()
        self.threads: list[threading.Thread] = []

    def _inc(self, store: dict[str, int], key: str) -> None:
        with self._lock:
            store[key] = store.get(key, 0) + 1

    def start(self) -> None:
        specs = [
            ("of_core_1", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 101)),
            ("of_core_2", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 202)),
            ("of_core_3", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 303)),
            ("frontier_1", self._stream_frontier, (404,)),
            ("frontier_2", self._stream_frontier, (505,)),
            ("reddit_real", self._stream_reddit_single, ("openfake_reddit_real", "real", 606)),
            ("reddit_fake", self._stream_reddit_single, ("openfake_reddit_fake", "fake", 707)),
            ("civitai_1", self._stream_openfake_fake_only, ("openfake_supp_civitai", "openfake_civitai", 808)),
            ("civitai_2", self._stream_openfake_fake_only, ("openfake_supp_civitai", "openfake_civitai", 858)),
            ("wikiart", self._stream_wikiart, (909,)),
            ("mmsvg", self._stream_mmsvg, (1010,)),
            ("cartoonset", self._stream_cartoonset, (1060,)),
            ("pku_posters", self._stream_pku_posters, (1111,)),
            ("movie_posters", self._stream_movie_posters, (1212,)),
        ]
        for idx, (name, fn, args) in enumerate(specs):
            t = threading.Thread(target=self._staggered_start, args=(idx * 0.2, fn, args), name=f"stream-{name}", daemon=True)
            t.start()
            self.threads.append(t)

    def _staggered_start(self, delay: float, fn: Any, args: tuple[Any, ...]) -> None:
        if delay > 0 and self.stop_event.wait(delay):
            return
        fn(*args)

    def stop(self) -> None:
        self.stop_event.set()

    def _enqueue(self, raw_img: Any, target_q: queue.Queue, tag: str, rng: random.Random, *, is_svg: bool = False) -> None:
        im = to_rgb_pil(raw_img, draft_max_edge=640, randomize_alpha_bg=(rng if is_svg else None))
        if im is None:
            return
        if is_svg:
            im = randomize_svg_white_bg(im, rng)
        u8_in, u8_clean, mode = cpu_prepare_sample_paired(im, rng)
        _put_with_stop(target_q, (u8_in, u8_clean, mode), self.stop_event)
        self._inc(self.counts, tag)

    def _stream_openfake_dual(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}"),
        ):
            lbl = str(row.get("label", "")).lower().strip()
            if lbl == "real" and not self.real_queues[queue_key].full():
                self._enqueue(row.get("image"), self.real_queues[queue_key], f"real:{queue_key}", rng)
            elif lbl == "fake" and not self.fake_queues[queue_key].full():
                self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)
            if self.real_queues[queue_key].full() and self.fake_queues[queue_key].full():
                self.stop_event.wait(0.05)

    def _stream_frontier(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["frontier_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"frontier:{type(e).__name__}"),
        ):
            self._enqueue(row.get("image"), self.fake_queues["frontier_2026"], "fake:frontier_2026", rng)

    def _stream_reddit_single(self, shard_key: str, target_label: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        target_q = self.real_queues["openfake_reddit"] if target_label == "real" else self.fake_queues["openfake_reddit"]
        tag = f"{target_label}:openfake_reddit"
        for row in iter_parquet_rows(
            self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3,
            on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}"),
        ):
            if str(row.get("label", "")).lower().strip() == target_label:
                self._enqueue(row.get("image"), target_q, tag, rng)

    def _stream_openfake_fake_only(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3,
            on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}"),
        ):
            if str(row.get("label", "")).lower().strip() == "fake":
                self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)

    def _stream_wikiart(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["wikiart_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=3,
            on_error=lambda e: self._inc(self.errors, f"wikiart:{type(e).__name__}"),
        ):
            self._enqueue(row.get("image"), self.real_queues["wikiart"], "real:wikiart", rng)

    def _stream_mmsvg(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["mmsvg_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"mmsvg:{type(e).__name__}"),
        ):
            self._enqueue(row.get("image"), self.real_queues["vector_cartoon"], "real:mmsvg", rng, is_svg=True)

    def _stream_cartoonset(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        paths = list(self.cartoon_train_paths)
        while not self.stop_event.is_set() and paths:
            rng.shuffle(paths)
            for p in paths:
                if self.stop_event.is_set():
                    return
                im = composite_cartoon_avatar(p, rng)
                if im is None:
                    continue
                u8_in, u8_clean, mode = cpu_prepare_sample_paired(im, rng)
                _put_with_stop(self.real_queues["vector_cartoon"], (u8_in, u8_clean, mode), self.stop_event)
                self._inc(self.counts, "real:cartoonset")

    def _stream_pku_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["pku_train"], ["original_poster"], rng, self.stop_event, max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"pku_posters:{type(e).__name__}"),
        ):
            self._enqueue(row.get("original_poster"), self.real_queues["posters"], "real:pku_posters", rng)

    def _stream_movie_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["movie_posters"], ["image", "release_date"], rng, self.stop_event, max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"movie_posters:{type(e).__name__}"),
        ):
            rdate = str(row.get("release_date") or "").strip()
            if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
                self._enqueue(row.get("image"), self.real_queues["posters"], "real:movie_posters", rng)

    def next_strict_batch(
        self, batch_size: int, rng: random.Random
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert batch_size % 32 == 0
        mult = batch_size // 32
        real_plan = [
            ("openfake_core", 9 * mult),
            ("openfake_reddit", 3 * mult),
            ("wikiart", 1 * mult),
            ("vector_cartoon", 1 * mult),
            ("posters", 2 * mult),
        ]
        fake_plan = [
            ("frontier_2026", 6 * mult),
            ("openfake_core", 3 * mult),
            ("openfake_reddit", 3 * mult),
            ("openfake_civitai", 4 * mult),
        ]
        xs_in, xs_clean, modes, ys = [], [], [], []
        for k, cnt in real_plan:
            for _ in range(cnt):
                u8_in, u8_clean, m = self.real_queues[k].get(timeout=180.0)
                xs_in.append(u8_in)
                xs_clean.append(u8_clean)
                modes.append(m)
                ys.append(0.0)
        for k, cnt in fake_plan:
            for _ in range(cnt):
                u8_in, u8_clean, m = self.fake_queues[k].get(timeout=180.0)
                xs_in.append(u8_in)
                xs_clean.append(u8_clean)
                modes.append(m)
                ys.append(1.0)
        order = list(range(len(xs_in)))
        rng.shuffle(order)
        return (
            torch.from_numpy(np.stack([xs_in[i] for i in order], axis=0)),
            torch.from_numpy(np.stack([xs_clean[i] for i in order], axis=0)),
            torch.from_numpy(np.array([modes[i] for i in order], dtype=np.int64)),
            torch.from_numpy(np.array([ys[i] for i in order], dtype=np.float32)),
        )


# ---------------------------------------------------------------------------
# Self-Contained Held-Out 9-Bucket Validation Suite (384x384, incl. Wild Print!)
# ---------------------------------------------------------------------------


@dataclass
class ValSuiteV3:
    openfake_clean_x: torch.Tensor
    openfake_clean_y: np.ndarray
    wild_print_x: torch.Tensor
    wild_print_y: np.ndarray
    reddit_wild_x: torch.Tensor
    reddit_wild_y: np.ndarray
    frontier_clean_x: torch.Tensor
    frontier_wild_print_x: torch.Tensor
    wikiart_real_x: torch.Tensor
    posters_real_x: torch.Tensor
    posters_wild_print_x: torch.Tensor
    svg_real_x: torch.Tensor
    cartoon_real_x: torch.Tensor


def discover_all_shards() -> dict[str, list[str]]:
    print("[shards] Resolving HF Parquet shard lists...", flush=True)
    fs = HfFileSystem(skip_instance_cache=True)
    wikiart_all = sorted(fs.glob("datasets/huggan/wikiart/data/train-*.parquet"))
    pku_all = sorted(fs.glob("datasets/creative-graphic-design/PKU-PosterLayout/data/train-*.parquet"))
    movie_all = sorted(fs.glob("datasets/skvarre/movie_posters-100k/data/train-*.parquet"))
    supp_reddit_all = sorted(fs.glob("datasets/ComplexDataLab/OpenFake/supplement/reddit/**/*.parquet"))
    frontier_all = sorted(fs.glob("datasets/Thermostatic/frontier-synthetic-images-2026/data/train-*.parquet"))
    mmsvg_all = sorted(fs.glob("datasets/OmniSVG/MMSVG-Illustration/data/train-*.parquet"))

    val_frontier_idx = set(range(0, len(frontier_all), max(1, len(frontier_all) // 12))[:12])
    shard_map = {
        "openfake_core_train": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/core/train-*.parquet")),
        "openfake_core_val": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/core/validation-*.parquet")),
        "openfake_reddit_test": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/reddit/test-*.parquet")),
        "openfake_reddit_real": [p for p in supp_reddit_all if p.endswith(REDDIT_PURE_REAL_SUFFIXES)] or supp_reddit_all,
        "openfake_reddit_fake": [p for p in supp_reddit_all if p.endswith(REDDIT_FAKE_RICH_SUFFIXES)] or supp_reddit_all,
        "openfake_supp_civitai": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/supplement/civitai/**/*.parquet")),
        "frontier_train": [p for i, p in enumerate(frontier_all) if i not in val_frontier_idx],
        "frontier_val": [p for i, p in enumerate(frontier_all) if i in val_frontier_idx],
        "wikiart_train": wikiart_all[:-2],
        "wikiart_val": wikiart_all[-2:],
        "mmsvg_train": mmsvg_all[:-1],
        "mmsvg_val": mmsvg_all[-1:],
        "pku_train": pku_all[:-1],
        "pku_val": pku_all[-1:],
        "movie_posters": movie_all[:-2],
        "movie_posters_val": movie_all[-2:],
    }
    print(f"[shards] Resolved: { {k: len(v) for k, v in shard_map.items()} } | RSS={rss_mb()}MB", flush=True)
    return shard_map


def build_or_load_val_suite_v3(shard_map: dict[str, list[str]], cartoon_val_paths: list[Path]) -> ValSuiteV3:
    path = OUT_DIR / "val_suite_v3_384.pt"
    if path.exists():
        print(f"[val] Loading cached 9-bucket 384x384 val suite from {path}...", flush=True)
        return ValSuiteV3(**torch.load(path, map_location="cpu", weights_only=False))

    print("[val] Building self-contained held-out 9-bucket 384x384 validation suite (~1,450 imgs)...", flush=True)
    val_rng = random.Random(20261231)

    # Collect a small pool of real held-out photos first to serve as authentic glass reflections
    refl_pool: list[Image.Image] = []

    # 1. OpenFake core/validation (150 real + 150 fake, clean + wild camera-print!)
    of_c_x, of_c_y, wp_x, wp_y = [], [], [], []
    n_r = n_f = 0
    for row in iter_parquet_rows(shard_map["openfake_core_val"], ["image", "label"], random.Random(101), infinite=False, max_rgs_per_shard=2):
        lbl = str(row.get("label", "")).lower().strip()
        if lbl == "real" and n_r < 150:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                if len(refl_pool) < 40:
                    refl_pool.append(im.copy())
                ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
                of_c_x.append(preprocess_pil_to_chw(im).astype(np.float16))
                of_c_y.append(0)
                wp_x.append(preprocess_pil_to_chw(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
                wp_y.append(0)
                n_r += 1
        elif lbl == "fake" and n_f < 150:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
                of_c_x.append(preprocess_pil_to_chw(im).astype(np.float16))
                of_c_y.append(1)
                wp_x.append(preprocess_pil_to_chw(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
                wp_y.append(1)
                n_f += 1
        if n_r >= 150 and n_f >= 150:
            break
    print(f"[val] openfake_core_val: {n_r}R / {n_f}F (clean + wild-print) | RSS={rss_mb()}MB", flush=True)

    # 2. OpenFake reddit/test (120 real + 120 fake)
    rd_x, rd_y = [], []
    nr = nf = 0
    for row in iter_parquet_rows(shard_map["openfake_reddit_test"], ["image", "label"], random.Random(202), infinite=False, max_rgs_per_shard=4):
        lbl = str(row.get("label", "")).lower().strip()
        if lbl == "real" and nr < 120:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                rd_x.append(preprocess_pil_to_chw(im).astype(np.float16))
                rd_y.append(0)
                nr += 1
        elif lbl == "fake" and nf < 120:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                rd_x.append(preprocess_pil_to_chw(im).astype(np.float16))
                rd_y.append(1)
                nf += 1
        if nr >= 120 and nf >= 120:
            break
    print(f"[val] openfake_reddit_test: {nr}R / {nf}F | RSS={rss_mb()}MB", flush=True)

    # 3. Frontier-2026 held-out 12 shards (120 clean + 120 wild camera-print!)
    fr_c, fr_wp = [], []
    for row in iter_parquet_rows(shard_map["frontier_val"], ["image"], random.Random(303), infinite=False, max_rgs_per_shard=2):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
            fr_c.append(preprocess_pil_to_chw(im).astype(np.float16))
            fr_wp.append(preprocess_pil_to_chw(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
        if len(fr_c) >= 120:
            break
    print(f"[val] frontier_val: {len(fr_c)}F (clean + wild-print) | RSS={rss_mb()}MB", flush=True)

    # 4. WikiArt (120R), Posters (80 PKU + 50 pre-2021 movies -> BOTH digital AND wild camera-print!), MMSVG (100R), CartoonSet (100R)
    wa_x = []
    for row in iter_parquet_rows(shard_map["wikiart_val"], ["image"], random.Random(401), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            wa_x.append(preprocess_pil_to_chw(im).astype(np.float16))
        if len(wa_x) >= 120:
            break

    pk_x, pk_wp = [], []
    for row in iter_parquet_rows(shard_map["pku_val"], ["original_poster"], random.Random(402), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("original_poster"))
        if im is not None:
            ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
            pk_x.append(preprocess_pil_to_chw(im).astype(np.float16))
            pk_wp.append(preprocess_pil_to_chw(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
        if len(pk_x) >= 80:
            break
    for row in iter_parquet_rows(shard_map["movie_posters_val"], ["image", "release_date"], random.Random(403), infinite=False, max_rgs_per_shard=4):
        rdate = str(row.get("release_date") or "").strip()
        if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
                pk_x.append(preprocess_pil_to_chw(im).astype(np.float16))
                pk_wp.append(preprocess_pil_to_chw(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
        if len(pk_x) >= 130:
            break

    svg_x, svg_rng = [], random.Random(404)
    for row in iter_parquet_rows(shard_map["mmsvg_val"], ["image"], random.Random(404), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("image"), randomize_alpha_bg=svg_rng)
        if im is not None:
            svg_x.append(preprocess_pil_to_chw(randomize_svg_white_bg(im, svg_rng)).astype(np.float16))
        if len(svg_x) >= 100:
            break

    cart_x, cart_rng = [], random.Random(202699)
    for p in cartoon_val_paths[:100]:
        im = composite_cartoon_avatar(p, cart_rng)
        if im is not None:
            cart_x.append(preprocess_pil_to_chw(im).astype(np.float16))
    if not cart_x:
        cart_x = svg_x[:20]

    d = {
        "openfake_clean_x": torch.from_numpy(np.stack(of_c_x, axis=0)),
        "openfake_clean_y": np.array(of_c_y, dtype=np.int32),
        "wild_print_x": torch.from_numpy(np.stack(wp_x, axis=0)),
        "wild_print_y": np.array(wp_y, dtype=np.int32),
        "reddit_wild_x": torch.from_numpy(np.stack(rd_x, axis=0)),
        "reddit_wild_y": np.array(rd_y, dtype=np.int32),
        "frontier_clean_x": torch.from_numpy(np.stack(fr_c, axis=0)),
        "frontier_wild_print_x": torch.from_numpy(np.stack(fr_wp, axis=0)),
        "wikiart_real_x": torch.from_numpy(np.stack(wa_x, axis=0)),
        "posters_real_x": torch.from_numpy(np.stack(pk_x, axis=0)),
        "posters_wild_print_x": torch.from_numpy(np.stack(pk_wp, axis=0)),
        "svg_real_x": torch.from_numpy(np.stack(svg_x, axis=0)),
        "cartoon_real_x": torch.from_numpy(np.stack(cart_x, axis=0)),
    }
    torch.save(d, path)
    del refl_pool
    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"[val] Saved 9-bucket 384x384 val suite -> {path} | RSS={rss_mb()}MB", flush=True)
    return ValSuiteV3(**d)


# ---------------------------------------------------------------------------
# Metrics, Calibration, Feature-Aware Forward & Verified FP16 ONNX Export
# ---------------------------------------------------------------------------


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return (float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))) / float(len(pos) * len(neg))


def compute_tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    pos, neg = scores[y_true == 1], np.sort(scores[y_true == 0])
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    idx = min(len(neg) - 1, max(0, int(math.floor((1.0 - max_fpr) * len(neg)))))
    return float(np.mean(pos > neg[idx]))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -60.0, 60.0)
    return np.where(c >= 0, 1.0 / (1.0 + np.exp(-c)), np.exp(c) / (1.0 + np.exp(c)))


def forward_vit_with_features(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(logits [B], pooled_features [B, D])` using exact timm ViT forward path."""
    tokens = model.forward_features(x)
    pooled = model.forward_head(tokens, pre_logits=True)
    logits = model.head(pooled).squeeze(-1)
    return logits, pooled


@torch.no_grad()
def predict_logits(model: nn.Module, x_cpu: torch.Tensor, device: torch.device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    outs = []
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for i in range(0, len(x_cpu), batch_size):
        xb = x_cpu[i : i + batch_size].to(device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(xb).squeeze(-1)
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def fit_balanced_platt(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(y_true, dtype=torch.float64)
    n_pos, n_neg = float(np.sum(y_true == 1)), float(np.sum(y_true == 0))
    w = torch.where(
        y > 0.5,
        torch.tensor(0.5 / max(1.0, n_pos), dtype=torch.float64),
        torch.tensor(0.5 / max(1.0, n_neg), dtype=torch.float64),
    )
    log_s = torch.tensor(math.log(0.65), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_s, b], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.sum(F.binary_cross_entropy_with_logits(torch.exp(log_s) * x + b, y, reduction="none") * w)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_s).item()), float(b.item())


def evaluate_suite(model: nn.Module, suite: ValSuiteV3, device: torch.device) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    of_c = predict_logits(model, suite.openfake_clean_x, device)
    wp = predict_logits(model, suite.wild_print_x, device)
    rd = predict_logits(model, suite.reddit_wild_x, device)
    fr_c = predict_logits(model, suite.frontier_clean_x, device)
    fr_wp = predict_logits(model, suite.frontier_wild_print_x, device)
    wa = predict_logits(model, suite.wikiart_real_x, device)
    pku = predict_logits(model, suite.posters_real_x, device)
    pku_wp = predict_logits(model, suite.posters_wild_print_x, device)
    svg = predict_logits(model, suite.svg_real_x, device)
    cart = predict_logits(model, suite.cartoon_real_x, device)

    auc_clean = compute_roc_auc(suite.openfake_clean_y, of_c)
    tpr5_clean = compute_tpr_at_fpr(suite.openfake_clean_y, of_c, 0.05)

    # Wild camera-print benchmark: real OpenFake wild-print + real PKU/movie posters wild-print vs AI OpenFake + Frontier wild-print!
    wp_real = np.concatenate([wp[suite.wild_print_y == 0], pku_wp], axis=0)
    wp_fake = np.concatenate([wp[suite.wild_print_y == 1], fr_wp], axis=0)
    wp_y = np.array([0] * len(wp_real) + [1] * len(wp_fake), dtype=np.int32)
    wp_l = np.concatenate([wp_real, wp_fake], axis=0)
    auc_wild_print = compute_roc_auc(wp_y, wp_l)
    tpr5_wild_print = compute_tpr_at_fpr(wp_y, wp_l, 0.05)

    # Printed poster subset only (Real printed posters vs Frontier printed AI!)
    pp_y = np.array([0] * len(pku_wp) + [1] * len(fr_wp), dtype=np.int32)
    pp_l = np.concatenate([pku_wp, fr_wp], axis=0)
    auc_poster_print = compute_roc_auc(pp_y, pp_l)
    tpr5_poster_print = compute_tpr_at_fpr(pp_y, pp_l, 0.05)

    auc_reddit = compute_roc_auc(suite.reddit_wild_y, rd)
    tpr5_reddit = compute_tpr_at_fpr(suite.reddit_wild_y, rd, 0.05)

    all_fake = np.concatenate([of_c[suite.openfake_clean_y == 1], rd[suite.reddit_wild_y == 1], fr_c], axis=0)
    all_real = np.concatenate([of_c[suite.openfake_clean_y == 0], rd[suite.reddit_wild_y == 0], wa, pku, svg, cart], axis=0)
    dig_y = np.array([0] * len(all_real) + [1] * len(all_fake), dtype=np.int32)
    dig_l = np.concatenate([all_real, all_fake], axis=0)
    auc_dig = compute_roc_auc(dig_y, dig_l)
    tpr5_dig = compute_tpr_at_fpr(dig_y, dig_l, 0.05)

    fr_y = np.array([0] * len(all_real) + [1] * len(fr_c), dtype=np.int32)
    auc_fr = compute_roc_auc(fr_y, np.concatenate([all_real, fr_c], axis=0))

    art_r = np.concatenate([wa, pku, svg, cart], axis=0)
    auc_art = compute_roc_auc(np.array([0] * len(art_r) + [1] * len(all_fake), dtype=np.int32), np.concatenate([art_r, all_fake], axis=0))

    platt_s, platt_b = fit_balanced_platt(dig_l, dig_y)
    pku_fpr78 = float(np.mean(sigmoid_np(platt_s * pku + platt_b) >= 0.78))
    svg_fpr78 = float(np.mean(sigmoid_np(platt_s * svg + platt_b) >= 0.78))
    wp_fpr94 = float(np.mean(sigmoid_np(platt_s * wp_real + platt_b) >= 0.94))
    wp_rec94 = float(np.mean(sigmoid_np(platt_s * wp_fake + platt_b) >= 0.94))

    # Composite prioritizes Wild Camera-Print + Poster-Print + Digital Clean/Frontier/Reddit/Art jointly!
    composite = (
        0.16 * auc_clean
        + 0.16 * auc_fr
        + 0.14 * auc_reddit
        + 0.22 * auc_wild_print
        + 0.14 * auc_poster_print
        + 0.08 * auc_art
        + 0.05 * tpr5_wild_print
        + 0.05 * tpr5_poster_print
    )

    metrics = {
        "composite": round(composite, 5),
        "auc_all_digital": round(auc_dig, 5),
        "tpr5_all_digital": round(tpr5_dig, 5),
        "auc_clean": round(auc_clean, 5),
        "tpr5_clean": round(tpr5_clean, 5),
        "auc_frontier": round(auc_fr, 5),
        "auc_reddit": round(auc_reddit, 5),
        "tpr5_reddit": round(tpr5_reddit, 5),
        "auc_wild_print": round(auc_wild_print, 5),
        "tpr5_wild_print": round(tpr5_wild_print, 5),
        "auc_poster_print": round(auc_poster_print, 5),
        "tpr5_poster_print": round(tpr5_poster_print, 5),
        "auc_art_vs_ai": round(auc_art, 5),
        "posters_fpr78": round(pku_fpr78, 4),
        "svg_fpr78": round(svg_fpr78, 4),
        "wp_rec94": round(wp_rec94, 4),
        "wp_fpr94": round(wp_fpr94, 4),
        "platt_s": round(platt_s, 6),
        "platt_b": round(platt_b, 6),
    }
    return metrics, {"dig_l": dig_l, "dig_y": dig_y, "wp_l": wp_l, "wp_y": wp_y}


def load_base_model(device: torch.device) -> nn.Module:
    print(f"[model] Downloading base safetensors from {BASE_REPO}@{BASE_REV[:10]}...", flush=True)
    st_path = hf_hub_download(BASE_REPO, BASE_SAFETENSORS, revision=BASE_REV)
    onnx_ref_path = hf_hub_download(BASE_REPO, BASE_ONNX, revision=BASE_REV)

    model = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1)
    sd = load_safetensors(st_path)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f"[model] Loaded vit_small_patch16_384 strictly (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.to(device).eval()

    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_ref_path, providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    test_x = np.random.default_rng(42).normal(0.0, 1.0, size=(4, 3, 384, 384)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_x).to(device)).float().cpu().numpy().reshape(-1)
    ort_out = sess.run([out_name], {in_name: test_x})[0].reshape(-1)
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[parity] Step-0 PyTorch vs CommFor ONNX: max_abs_diff={max_diff:.5f}", flush=True)
    assert max_diff < 0.05, f"Step-0 parity failed: {max_diff}"
    del sess, test_x
    gc.collect()
    return model


def export_verified_fp16_onnx(model: nn.Module, out_path: Path, sample_x: torch.Tensor) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    class Fp16ModelWithFp32Io(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner.half()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.inner(images.to(torch.float16)).to(torch.float32)

    model_fp32 = copy.deepcopy(model).cpu().float().eval()
    wrapped = Fp16ModelWithFp32Io(copy.deepcopy(model).cpu().float().eval()).cuda().eval()
    dummy = torch.randn(1, 3, 384, 384, dtype=torch.float32, device="cuda")

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["images"],
        "output_names": ["logits"],
        "dynamic_axes": {"images": {0: "batch"}, "logits": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapped, dummy, str(out_path), **export_kwargs)
    onnx.checker.check_model(str(out_path))

    test_batch = sample_x[:8].float().cpu()
    with torch.no_grad():
        pt_logits = model_fp32(test_batch).numpy().reshape(-1)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    in_name, out_name = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    ort_logits = sess.run([out_name], {in_name: test_batch.numpy()})[0].reshape(-1)
    if not np.all(np.isfinite(ort_logits)):
        raise RuntimeError(f"Non-finite ONNX logits: {ort_logits}")
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    raw_bytes = out_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    print(
        f"[export] {out_path.name}: {len(raw_bytes):,} B ({len(raw_bytes)/1048576:.2f} MiB) | "
        f"sha256={sha256[:12]}… | max_diff={max_diff:.5f} mean_diff={mean_diff:.5f}",
        flush=True,
    )
    assert max_diff < 0.05, f"FP16 ONNX parity drift too high: {max_diff}"
    del sess, model_fp32, wrapped
    gc.collect()
    return {
        "onnx_path": str(out_path),
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "parity_max_abs_diff": round(max_diff, 6),
        "parity_mean_abs_diff": round(mean_diff, 6),
    }


def main() -> None:
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()

    micro_batch, grad_accum = (64, 1) if vram_gb >= 20.0 else (32, 2)
    eff_batch = micro_batch * grad_accum
    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | bf16={use_bf16} | "
        f"batch={micro_batch}x{grad_accum}={eff_batch} | steps={TOTAL_STEPS} ({TOTAL_STEPS*eff_batch:,} imgs) | "
        f"lr={PEAK_LR:.1e} feat_align={FEAT_ALIGN_WEIGHT} logit_cons={LOGIT_CONS_WEIGHT} kd_dig={KD_DIGITAL_WEIGHT}",
        flush=True,
    )

    model = load_base_model(device)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    teacher_model = copy.deepcopy(model).eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gpu_aug = GpuWildCameraPrintAugmenter(device)
    t_aug = time.time()
    test_out = gpu_aug(
        torch.randint(0, 256, (32, 3, 384, 384), device=device, dtype=torch.uint8),
        torch.full((32,), 2, device=device, dtype=torch.int64),
    )
    torch.cuda.synchronize()
    assert torch.isfinite(test_out).all(), "Non-finite GPU wild camera-print output!"
    print(f"[gpu_aug] Wild Camera-Print + Glass + Smartphone ISP self-check PASS ({(time.time()-t_aug)*1000:.1f} ms / 32 imgs)", flush=True)
    del test_out

    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []

    shard_map = discover_all_shards()
    suite = build_or_load_val_suite_v3(shard_map, cartoon_val)

    step0_metrics, _ = evaluate_suite(ema_model, suite, device)
    print(f"[val step=   0 BASELINE] {json.dumps(step0_metrics)}", flush=True)

    best_composite = step0_metrics["composite"]
    best_step = 0
    best_metrics = dict(step0_metrics)
    best_ckpt_path = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt_path)

    pool = StrictQuotaStreamingPoolV4(seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train)
    pool.start()
    print("[stream] Warming up v4 paired streaming queues (20s)...", flush=True)
    time.sleep(20.0)

    head_decay, head_no_decay, bb_decay, bb_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("head.")
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "cls_token" in name or "gamma" in name
        if is_head and is_no_decay:
            head_no_decay.append(p)
        elif is_head:
            head_decay.append(p)
        elif is_no_decay:
            bb_no_decay.append(p)
        else:
            bb_decay.append(p)

    param_groups = [
        {"params": bb_decay, "weight_decay": WEIGHT_DECAY, "lr_mult": 1.0},
        {"params": bb_no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": head_decay, "weight_decay": 0.0, "lr_mult": HEAD_LR_MULT},
        {"params": head_no_decay, "weight_decay": 0.0, "lr_mult": HEAD_LR_MULT},
    ]
    param_groups = [g for g in param_groups if g["params"]]
    try:
        optimizer = torch.optim.AdamW(param_groups, lr=PEAK_LR, betas=(0.9, 0.999), fused=True)
    except Exception:
        optimizer = torch.optim.AdamW(param_groups, lr=PEAK_LR, betas=(0.9, 0.999))

    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    def lr_for_step(step: int) -> float:
        if step < WARMUP_STEPS:
            return PEAK_LR * float(step + 1) / float(max(1, WARMUP_STEPS))
        prog = float(step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
        return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    history: list[dict[str, Any]] = [{"step": 0, "val": step0_metrics}]
    train_rng = random.Random(SEED + 9999)
    t_train_start = time.time()
    r_bce, r_feat, r_cons, r_n = 0.0, 0.0, 0.0, 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            lr = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_bce, step_feat, step_cons = 0.0, 0.0, 0.0

            for _ in range(grad_accum):
                xb_in_u8, xb_clean_u8, mb, yb = pool.next_strict_batch(micro_batch, train_rng)
                xb_in_u8 = xb_in_u8.to(device, non_blocking=True)
                xb_clean_u8 = xb_clean_u8.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                xb = gpu_aug(xb_in_u8, mb)
                is_print = mb == 2

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, feats = forward_vit_with_features(model, xb)
                    bce_ex = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    if FOCAL_GAMMA > 0.0:
                        pt = torch.exp(-bce_ex)
                        bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex

                    # Upweight wild camera-print samples so print invariance gets strong gradient!
                    sample_w = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                    bce = (bce_ex * sample_w).mean()

                    # Selective frozen-teacher digital logit anchor (Modes 0 & 1) -> zero digital regression!
                    kd_dig = torch.zeros((), device=device, dtype=torch.float32)
                    dig_idx = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
                    if KD_DIGITAL_WEIGHT > 0.0 and dig_idx.numel() > 0:
                        with torch.no_grad():
                            t_dig = teacher_model(xb[dig_idx]).squeeze(-1).float()
                        y_dig = yb[dig_idx]
                        kd_mask = (((y_dig > 0.5) & (t_dig > KD_MARGIN)) | ((y_dig < 0.5) & (t_dig < -KD_MARGIN))).float()
                        kd_dig = KD_DIGITAL_WEIGHT * (
                            F.smooth_l1_loss(logits[dig_idx].float(), t_dig.clamp(-10.0, 10.0), beta=1.0, reduction="none") * kd_mask
                        ).mean()

                    # Dual-View Clean-to-Recapture Representation & Logit Consistency (Mode 2!)
                    feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                    cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                    pr_idx = torch.nonzero(is_print, as_tuple=False).squeeze(-1)
                    if pr_idx.numel() > 0:
                        with torch.no_grad():
                            xc_norm = gpu_aug.normalize(xb_clean_u8[pr_idx])
                            clean_logits, clean_feats = forward_vit_with_features(ema_model, xc_norm)
                            clean_logits = clean_logits.float()
                            clean_feats_n = F.normalize(clean_feats.float(), dim=-1)

                        recap_feats_n = F.normalize(feats[pr_idx].float(), dim=-1)
                        feat_loss = FEAT_ALIGN_WEIGHT * (1.0 - torch.sum(recap_feats_n * clean_feats_n, dim=-1)).mean()

                        y_pr = yb[pr_idx]
                        conf_mask = (((y_pr > 0.5) & (clean_logits > 2.0)) | ((y_pr < 0.5) & (clean_logits < -2.0))).float()
                        cons_loss = LOGIT_CONS_WEIGHT * (
                            F.smooth_l1_loss(logits[pr_idx].float(), clean_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * conf_mask
                        ).mean()

                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
                    if L2SP_LAMBDA > 0.0:
                        for name, p in model.named_parameters():
                            if p.requires_grad and p.ndim > 1:
                                l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                        l2sp = 0.5 * L2SP_LAMBDA * l2sp

                    loss = (bce + kd_dig + feat_loss + cons_loss + l2sp) / float(grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_bce += float(bce.item()) / float(grad_accum)
                step_feat += float(feat_loss.item()) / float(grad_accum)
                step_cons += float(cons_loss.item()) / float(grad_accum)

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            with torch.no_grad():
                for ema_p, p in zip(ema_model.parameters(), model.parameters()):
                    ema_p.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)

            r_bce += step_bce
            r_feat += step_feat
            r_cons += step_cons
            r_n += 1

            if step % 50 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

            if step % 25 == 0 or step == 1:
                elapsed = time.time() - t_train_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                q_r = {k: q.qsize() for k, q in pool.real_queues.items()}
                q_f = {k: q.qsize() for k, q in pool.fake_queues.items()}
                print(
                    f"[step {step:4d}/{TOTAL_STEPS}] bce={r_bce/max(1,r_n):.4f} feat={r_feat/max(1,r_n):.4f} "
                    f"cons={r_cons/max(1,r_n):.4f} lr={lr:.2e} speed={ips:.1f} img/s "
                    f"elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB qR={q_r} qF={q_f}",
                    flush=True,
                )
                r_bce = r_feat = r_cons = 0.0
                r_n = 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                val_metrics, _ = evaluate_suite(ema_model, suite, device)
                torch.save(ema_model.state_dict(), OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt")
                improved = val_metrics["composite"] > best_composite
                if improved:
                    best_composite = val_metrics["composite"]
                    best_step = step
                    best_metrics = dict(val_metrics)
                    torch.save(ema_model.state_dict(), best_ckpt_path)
                tag = "NEW BEST!" if improved else f"best@{best_step}={best_composite:.5f}"
                print(f"[val step={step:4d}] ({tag}) {json.dumps(val_metrics)}", flush=True)
                history.append({"step": step, "val": val_metrics, "is_best": improved})
    finally:
        pool.stop()

    # Evaluate WiSE-FT soups across alpha = 0.35, 0.50, 0.65, 0.80, 1.00 and export verified FP16 ONNX!
    print(f"\n[wise-ft] Evaluating WiSE-FT soups from best_step={best_step} (composite={best_composite:.5f})...", flush=True)
    best_sd_cpu = {k: v.cpu() for k, v in torch.load(best_ckpt_path, map_location="cpu", weights_only=True).items()}
    soup_results: list[dict[str, Any]] = []
    export_alphas = {0.50, 0.75, 1.00}
    for alpha in (0.35, 0.50, 0.65, 0.75, 0.85, 1.00):
        blended = {k: ((1.0 - alpha) * base_sd_cpu[k].float() + alpha * best_sd_cpu[k].float()).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}
        ema_model.load_state_dict(blended, strict=True)
        m, _ = evaluate_suite(ema_model, suite, device)
        print(f"[soup alpha={alpha:.2f}] {json.dumps(m)}", flush=True)
        entry: dict[str, Any] = {"alpha": alpha, "val": m}
        if alpha in export_alphas:
            tag_a = f"a{int(round(alpha * 100)):03d}"
            onnx_path = Path(f"/content/slop_check_{RUN_TAG}_{tag_a}_fp16.onnx")
            entry["export"] = export_verified_fp16_onnx(ema_model, onnx_path, suite.openfake_clean_x)
        soup_results.append(entry)

    report = {
        "run_tag": RUN_TAG,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "base_repo": BASE_REPO,
        "base_rev": BASE_REV,
        "seed": SEED,
        "total_steps": TOTAL_STEPS,
        "effective_batch_size": eff_batch,
        "samples_seen": TOTAL_STEPS * eff_batch,
        "peak_lr": PEAK_LR,
        "print_bce_weight": PRINT_BCE_WEIGHT,
        "feat_align_weight": FEAT_ALIGN_WEIGHT,
        "logit_cons_weight": LOGIT_CONS_WEIGHT,
        "kd_digital_weight": KD_DIGITAL_WEIGHT,
        "duration_seconds": round(time.time() - t_train_start, 1),
        "stream_counts": pool.counts,
        "stream_errors": pool.errors,
        "step0_baseline": step0_metrics,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "soups": soup_results,
        "history": history,
    }
    out_report = Path(f"/content/train_metrics_{RUN_TAG}.json")
    out_report.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE:{RUN_TAG}] Saved report -> {out_report}", flush=True)


if __name__ == "__main__":
    main()
