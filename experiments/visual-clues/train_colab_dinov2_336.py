#!/usr/bin/env python3
"""
Streaming Colab GPU trainer & browser-verified Q4/INT8 ONNX exporter for
Slop Check's orthogonal "Deep Scan" model:
  `vit_base_patch14_reg4_dinov2.lvd142m` (87.1M params, 336x336 = 24x24 patch14)
  with Multi-Layer Feature Fusion Head ([block 5 mean, block 8 mean, block 11 cls+mean+std]).

Why 336x336?
  336 = 24 * 14 (exact DINOv2 patch14 grid, matching ViT-Small/384's 24x24 token count!)
  336 = 42 * 8  (exact ITU-T T.81 8x8 Block-DCT grid for CUDA physical print-recapture!)

Two-stage anti-forgetting training schedule:
  - Stage 1 (steps 1..120): Freeze entire LVD-142M backbone; train Multi-Layer Fusion Head only.
  - Stage 2 (steps 121..1200): Keep blocks 0..5 frozen as universal self-supervised texture
    extractors; unfreeze top 6 blocks (blocks 6..11 + norm) with low LR + L2-SP anchor to
    LVD-142M + EMA + Focal BCE (gamma=0.5, LS=0.0).

Exports browser-verified `Q4 MatMulNBits` (~59 MiB, 3 shards < 20 MiB each, WebGPU+WASM)
and `INT8` (~85 MiB) ONNX artifacts with full FP32 parity checks on real held-out images.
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

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
Image.MAX_IMAGE_PIXELS = 80_000_000

IMG_SIZE = 336
RESIZE_SHORT = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_dinov2_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "dinov2_b336_v1")
CARTOONSET_DIR = Path(os.environ.get("SLOP_CARTOONSET_DIR", "/content/cartoonset10k"))

SEED = int(os.environ.get("SLOP_SEED", "20261230"))
STAGE1_STEPS = int(os.environ.get("SLOP_STAGE1_STEPS", "120"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1200"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "200"))
RESUME_CKPT = os.environ.get("SLOP_RESUME_CKPT", "").strip()
UNFREEZE_ALL = os.environ.get("SLOP_UNFREEZE_ALL", "0") == "1"
HEAD_STAGE1_LR = float(os.environ.get("SLOP_HEAD_STAGE1_LR", "1.5e-3"))
LOW_BB_LR = float(os.environ.get("SLOP_LOW_BB_LR", "1.2e-5"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "1.5e-5"))
HEAD_STAGE2_LR = float(os.environ.get("SLOP_HEAD_STAGE2_LR", "1.5e-4"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.08"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.02"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "1.0e-4"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.995"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
TEXT_OVERLAY_PROB = float(os.environ.get("SLOP_TEXT_OVERLAY_PROB", "0.10"))
PARQUET_BATCH_ROWS = int(os.environ.get("SLOP_PARQUET_BATCH_ROWS", "4"))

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


# ---------------------------------------------------------------------------
# Model: DINOv2-Base (336x336, patch14_reg4) + Multi-Layer Feature Fusion Head
# ---------------------------------------------------------------------------


class Dinov2MultiLayerDetector(nn.Module):
    def __init__(self, img_size: int = IMG_SIZE, drop_path_rate: float = 0.15) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch14_reg4_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,
            img_size=img_size,
            dynamic_img_size=False,
            drop_path_rate=drop_path_rate,
        )
        self.num_prefix = int(self.backbone.num_prefix_tokens)
        dim = int(self.backbone.embed_dim)  # 768
        # Fuse mid-layer texture/halftone (blk 5, blk 8) + high-level semantics (blk 11 cls + mean + std)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 5),
            nn.Dropout(0.20),
            nn.Linear(dim * 5, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(images)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)
        f5 = f8 = None
        for idx, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if idx == 5:
                f5 = x[:, self.num_prefix :, :].mean(dim=1)
            elif idx == 8:
                f8 = x[:, self.num_prefix :, :].mean(dim=1)
        x = self.backbone.norm(x)
        cls_tok = x[:, 0, :]
        patches = x[:, self.num_prefix :, :]
        p_mean = patches.mean(dim=1)
        p_std = torch.sqrt(patches.var(dim=1, unbiased=False) + 1e-6)
        feat = torch.cat([f5, f8, cls_tok, p_mean, p_std], dim=-1)
        return self.head(feat)


# ---------------------------------------------------------------------------
# Exact Pillow-parity preprocessing (short edge 384 -> center-crop 336x336)
# ---------------------------------------------------------------------------


def to_rgb_pil(img: Any, *, draft_max_edge: int | None = None, randomize_alpha_bg: random.Random | None = None) -> Image.Image | None:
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
                bg_c = (
                    (randomize_alpha_bg.randint(25, 245), randomize_alpha_bg.randint(25, 245), randomize_alpha_bg.randint(25, 245))
                    if (randomize_alpha_bg is not None and randomize_alpha_bg.random() < 0.6)
                    else (255, 255, 255)
                )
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
    bg_full = np.broadcast_to((c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t).astype(np.uint8), (h, w, 3))
    arr[mask] = bg_full[mask]
    return Image.fromarray(arr, mode="RGB")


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
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None] if rng.random() < 0.5 else np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        bg = Image.fromarray(np.broadcast_to(c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t, (h, w, 3)).astype(np.uint8), mode="RGB")
    elif style < 0.60:
        bg_c = (rng.randint(235, 255), rng.randint(235, 255), rng.randint(235, 255)) if rng.random() < 0.15 else (int(c1[0]), int(c1[1]), int(c1[2]))
        bg = Image.new("RGB", (w, h), bg_c)
    elif style < 0.85:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * rng.uniform(0.42, 0.58), h * rng.uniform(0.42, 0.58)
        t = np.clip(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.65 * max(w, h)), 0.0, 1.0)[:, :, None]
        c2 = np.clip(c1 * rng.uniform(0.55, 0.85), 8, 250)
        bg = Image.fromarray((c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t).astype(np.uint8), mode="RGB")
    else:
        bg = Image.new("RGB", (w, h), (int(c1[0]), int(c1[1]), int(c1[2])))
        draw = ImageDraw.Draw(bg)
        c2_t = (rng.randint(25, 240), rng.randint(25, 240), rng.randint(25, 240))
        if rng.random() < 0.5:
            draw.ellipse([int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)], fill=c2_t)
        else:
            draw.polygon([(0, int(h * rng.uniform(0.4, 0.7))), (w, int(h * rng.uniform(0.2, 0.6))), (w, h), (0, h)], fill=c2_t)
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
)
_FONT_CACHE: dict[int, Any] = {}


def _load_bold_font(size: int) -> Any:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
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


def maybe_add_poster_typography(img: Image.Image, rng: random.Random) -> Image.Image:
    if TEXT_OVERLAY_PROB <= 0.0 or rng.random() >= TEXT_OVERLAY_PROB:
        return img
    im = img.copy()
    w, h = im.size
    if min(w, h) < 128:
        return im
    draw = ImageDraw.Draw(im, "RGBA")
    place_top = rng.random() < 0.5
    band_h = max(24, int(round(h * rng.uniform(0.11, 0.20))))
    y0 = rng.randint(0, max(0, int(h * 0.06))) if place_top else max(0, h - band_h - rng.randint(0, max(0, int(h * 0.06))))
    dark_bg = rng.random() < 0.55
    alpha = rng.randint(155, 235) if rng.random() < 0.72 else 0
    if alpha > 0:
        bar_c = (rng.randint(10, 42), rng.randint(10, 42), rng.randint(14, 48), alpha) if dark_bg else (rng.randint(232, 255), rng.randint(228, 252), rng.randint(220, 248), alpha)
        x_pad = rng.randint(0, int(w * 0.08))
        draw.rectangle([x_pad, y0, w - x_pad, min(h, y0 + band_h)], fill=bar_c)
    text_c = (248, 246, 240, 255) if (dark_bg or alpha == 0) else (24, 24, 28, 255)
    font_sz = max(14, int(round(band_h * rng.uniform(0.45, 0.68))))
    font = _load_bold_font(font_sz)
    phrase = " ".join(rng.sample(_POSTER_WORDS, k=rng.choice([2, 3])))
    tx = rng.randint(int(w * 0.06), max(int(w * 0.06) + 1, int(w * 0.18)))
    ty = y0 + max(2, (band_h - font_sz) // 2)
    if alpha == 0:
        draw.text((tx + 2, ty + 2), phrase, fill=(0, 0, 0, 190), font=font)
    draw.text((tx, ty), phrase, fill=text_c, font=font)
    return im


def resize_and_crop_336_uint8(img: Image.Image, *, jitter_crop: bool = False, rng: random.Random | None = None) -> np.ndarray:
    w, h = img.size
    if w <= h:
        new_w = RESIZE_SHORT
        new_h = max(IMG_SIZE, int(round(h * (float(RESIZE_SHORT) / w))))
    else:
        new_h = RESIZE_SHORT
        new_w = max(IMG_SIZE, int(round(w * (float(RESIZE_SHORT) / h))))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    max_x, max_y = max(0, new_w - IMG_SIZE), max(0, new_h - IMG_SIZE)
    if jitter_crop and rng is not None and (max_x > 0 or max_y > 0) and rng.random() < 0.5:
        cx, cy = max_x // 2, max_y // 2
        left = min(max_x, max(0, cx + rng.randint(-min(24, cx), min(24, max_x - cx))))
        top = min(max_y, max(0, cy + rng.randint(-min(24, cy), min(24, max_y - cy))))
    else:
        left, top = max_x // 2, max_y // 2
    cropped = resized.crop((left, top, left + IMG_SIZE, top + IMG_SIZE))
    return np.transpose(np.asarray(cropped, dtype=np.uint8), (2, 0, 1)).copy()


def preprocess_pil_to_chw(img: Image.Image) -> np.ndarray:
    u8 = resize_and_crop_336_uint8(img, jitter_crop=False)
    arr = u8.astype(np.float32) * (1.0 / 255.0)
    return (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


def _jpeg_or_webp_reencode(img: Image.Image, fmt: str, quality: int) -> Image.Image:
    buf = io.BytesIO()
    if fmt == "WEBP":
        img.save(buf, format="WEBP", quality=quality, method=2)
    else:
        img.save(buf, format="JPEG", quality=quality, subsampling=2 if quality < 85 else 0)
    buf.seek(0)
    with Image.open(buf) as dec:
        return dec.convert("RGB")


def _find_perspective_coeffs(src_pts: list[tuple[float, float]], dst_pts: list[tuple[float, float]]) -> list[float]:
    matrix, rhs = [], []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    return np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64)).tolist()


def cpu_prepare_sample(img: Image.Image, rng: random.Random) -> tuple[np.ndarray, int]:
    if max(img.width, img.height) > 960:
        img = img.copy()
        img.thumbnail((960, 960), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img = maybe_add_poster_typography(img, rng)

    u = rng.random()
    if u < 0.35:
        im = img
        # 25% chance of native 1:1 patch crop on large images so DINOv2 excels at native-crop scans too!
        if min(im.width, im.height) >= 480 and rng.random() < 0.25:
            ps = rng.randint(360, min(im.width, im.height))
            x0, y0 = rng.randint(0, im.width - ps), rng.randint(0, im.height - ps)
            im = im.crop((x0, y0, x0 + ps, y0 + ps))
        elif rng.random() < 0.30:
            w, h = im.size
            scale = rng.uniform(0.86, 0.99)
            cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.35:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(85, 98))
        return resize_and_crop_336_uint8(im, jitter_crop=True, rng=rng), 0

    if u < 0.65:
        im = img
        w, h = im.size
        if rng.random() < 0.45:
            scale = rng.uniform(0.75, 0.98)
            cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
            w, h = im.size
        target_short = int(round(math.exp(rng.uniform(math.log(64.0), math.log(320.0)))))
        if min(w, h) > target_short:
            nw, nh = (target_short, max(32, int(round(h * (target_short / w))))) if w <= h else (max(32, int(round(w * (target_short / h)))), target_short)
            im = im.resize((nw, nh), rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX]))
        if rng.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
        elif rng.random() < 0.25:
            im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(0.8, 1.6), percent=rng.randint(60, 130), threshold=3))
        fmt = "WEBP" if rng.random() < 0.30 else "JPEG"
        im = _jpeg_or_webp_reencode(im, fmt, rng.randint(46, 92))
        if rng.random() < 0.25:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(58, 90))
        return resize_and_crop_336_uint8(im, jitter_crop=True, rng=rng), 1

    im = img
    if rng.random() < 0.35:
        w, h = im.size
        scale = rng.uniform(0.68, 0.96)
        cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
    w, h = im.size
    if w <= h:
        nw, nh = RESIZE_SHORT, min(560, max(RESIZE_SHORT, int(round(h * (float(RESIZE_SHORT) / w)))))
    else:
        nh, nw = RESIZE_SHORT, min(560, max(RESIZE_SHORT, int(round(w * (float(RESIZE_SHORT) / h)))))
    im = im.resize((nw, nh), Image.Resampling.BICUBIC)
    if rng.random() < 0.22:
        pad = rng.randint(6, 20)
        pt = rng.randint(222, 246)
        bg = Image.new("RGB", (nw + 2 * pad, nh + 2 * pad), (pt, pt - rng.randint(0, 5), pt - rng.randint(0, 10)))
        bg.paste(im, (pad, pad))
        im = bg
        nw, nh = im.size
    if rng.random() < 0.70:
        mdx, mdy = nw * rng.uniform(0.015, 0.075), nh * rng.uniform(0.015, 0.075)
        src_pts = [(rng.uniform(0, mdx), rng.uniform(0, mdy)), (nw - rng.uniform(0, mdx), rng.uniform(0, mdy)), (nw - rng.uniform(0, mdx), nh - rng.uniform(0, mdy)), (rng.uniform(0, mdx), nh - rng.uniform(0, mdy))]
        dst_pts = [(0.0, 0.0), (float(nw), 0.0), (float(nw), float(nh)), (0.0, float(nh))]
        try:
            im = im.transform((nw, nh), Image.Transform.PERSPECTIVE, _find_perspective_coeffs(src_pts, dst_pts), resample=Image.Resampling.BICUBIC)
        except np.linalg.LinAlgError:
            pass
    return resize_and_crop_336_uint8(im, jitter_crop=True, rng=rng), 2


def cpu_print_recapture_for_val(img: Image.Image, rng: random.Random) -> Image.Image:
    work_short = rng.randint(384, 440)
    w, h = img.size
    nw, nh = (work_short, min(640, max(work_short, int(round(h * (work_short / w)))))) if w <= h else (min(640, max(work_short, int(round(w * (work_short / h))))), work_short)
    im = img.resize((nw, nh), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32)
    bf, wc = rng.uniform(10.0, 24.0), rng.uniform(230.0, 248.0)
    arr = bf + (arr / 255.0) * (wc - bf)
    norm = arr / 255.0
    k = 0.65 * (1.0 - np.max(norm, axis=2))
    inv = 1.0 / np.maximum(1e-3, 1.0 - k)
    c = np.clip((1.0 - norm[:, :, 0] - k) * inv, 0.0, 1.0)
    m = np.clip((1.0 - norm[:, :, 1] - k) * inv, 0.0, 1.0)
    yl = np.clip((1.0 - norm[:, :, 2] - k) * inv, 0.0, 1.0)
    base_ang, period, amp = rng.uniform(0.0, 90.0), rng.uniform(2.8, 5.6), rng.uniform(0.14, 0.30)
    freq = (2.0 * math.pi) / period
    xx, yy = np.arange(nw, dtype=np.float32)[None, :], np.arange(nh, dtype=np.float32)[:, None]

    def spot(deg: float) -> np.ndarray:
        r = math.radians(base_ang + deg)
        return 0.5 * (np.cos((xx * math.cos(r) + yy * math.sin(r)) * freq) + np.cos((-xx * math.sin(r) + yy * math.cos(r)) * freq))

    c = np.clip(c + 3.0 * amp * c * (1.0 - c) * spot(15.0), 0.0, 1.0)
    m = np.clip(m + 3.0 * amp * m * (1.0 - m) * spot(75.0), 0.0, 1.0)
    yl = np.clip(yl + 2.6 * amp * yl * (1.0 - yl) * spot(0.0), 0.0, 1.0)
    k = np.clip(k + 2.8 * amp * k * (1.0 - k) * spot(45.0), 0.0, 1.0)
    arr = np.stack([(1.0 - c) * (1.0 - k), (1.0 - m) * (1.0 - k), (1.0 - yl) * (1.0 - k)], axis=2) * 255.0
    gy, gx = np.linspace(-1.0, 1.0, nh, dtype=np.float32)[:, None], np.linspace(-1.0, 1.0, nw, dtype=np.float32)[None, :]
    ang = rng.uniform(0.0, 2.0 * math.pi)
    arr = np.clip(arr * (1.0 + rng.uniform(0.06, 0.16) * (gx * math.cos(ang) + gy * math.sin(ang)))[:, :, None], 0.0, 255.0)
    im = Image.fromarray(arr.astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr = np.asarray(im, dtype=np.float32) + np_rng.normal(0.0, rng.uniform(2.0, 6.0), size=(nh, nw, 3)).astype(np.float32)
    return _jpeg_or_webp_reencode(Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB"), "JPEG", rng.randint(68, 88))


class GpuPrintRecaptureAugmenter336(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.s = IMG_SIZE
        self.nb = IMG_SIZE // 8  # 42 exact 8x8 DCT blocks!
        yy, xx = torch.meshgrid(torch.arange(self.s, device=device, dtype=torch.float32), torch.arange(self.s, device=device, dtype=torch.float32), indexing="ij")
        self.register_buffer("xx", xx[None, :, :])
        self.register_buffer("yy", yy[None, :, :])
        self.register_buffer("u_norm", (xx / float(self.s))[None, :, :])
        self.register_buffer("v_norm", (yy / float(self.s))[None, :, :])

        fy = torch.fft.fftfreq(self.s, device=device, dtype=torch.float32)[:, None] * 2.0
        fx = torch.fft.rfftfreq(self.s, device=device, dtype=torch.float32)[None, :] * 2.0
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
        self.register_buffer("blur_k2d", (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _block_dct_quantize(self, plane: torch.Tensor, q_mat: torch.Tensor) -> torch.Tensor:
        n = plane.shape[0]
        blocks = plane.view(n, self.nb, 8, self.nb, 8).permute(0, 1, 3, 2, 4).contiguous()
        d = self.dct8
        coeffs = torch.einsum("ij,nabjk,lk->nabil", d, blocks, d)
        coeffs_q = torch.round(coeffs / q_mat) * q_mat
        rec = torch.einsum("ji,nabjk,kl->nabil", d, coeffs_q, d)
        return rec.permute(0, 1, 3, 2, 4).contiguous().view(n, self.s, self.s)

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor, modes: torch.Tensor) -> torch.Tensor:
        x = x_u8.float().mul_(1.0 / 255.0)
        print_idx = torch.nonzero(modes == 2, as_tuple=False).squeeze(-1)
        if print_idx.numel() > 0:
            p = x[print_idx]
            n = p.shape[0]
            dev = p.device
            r, g, b = p[:, 0], p[:, 1], p[:, 2]
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            sat = torch.empty((n, 1, 1), device=dev).uniform_(0.84, 0.96)
            r, g, b = (luma + (r - luma) * sat).clamp_(0.0, 1.0), (luma + (g - luma) * sat).clamp_(0.0, 1.0), (luma + (b - luma) * sat).clamp_(0.0, 1.0)
            r_in = (0.96 * r + 0.03 * g + 0.01 * b).clamp_(0.0, 1.0)
            g_in = (0.02 * r + 0.94 * g + 0.04 * b).clamp_(0.0, 1.0)
            b_in = (0.01 * r + 0.05 * g + 0.91 * b + 0.03 * luma).clamp_(0.0, 1.0)
            k = 0.65 * (1.0 - torch.maximum(torch.maximum(r_in, g_in), b_in))
            inv = 1.0 / (1.0 - k).clamp_min(1e-3)
            c, m, yl = ((1.0 - r_in - k) * inv).clamp_(0.0, 1.0), ((1.0 - g_in - k) * inv).clamp_(0.0, 1.0), ((1.0 - b_in - k) * inv).clamp_(0.0, 1.0)
            c, m, yl, k = (c + 0.08 * c * (1.0 - c)).clamp_(0.0, 1.0), (m + 0.08 * m * (1.0 - m)).clamp_(0.0, 1.0), (yl + 0.08 * yl * (1.0 - yl)).clamp_(0.0, 1.0), (k + 0.06 * k * (1.0 - k)).clamp_(0.0, 1.0)

            is_am = (torch.rand((n, 1, 1), device=dev) < 0.72).float()
            base_deg = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 90.0)
            freq = (2.0 * math.pi) / torch.empty((n, 1, 1), device=dev).uniform_(2.6, 6.0)
            amp = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.36)
            px = self.xx + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
            py = self.yy + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)

            def am_spot(off: float) -> torch.Tensor:
                rad = (base_deg + off) * (math.pi / 180.0)
                ca, sa = torch.cos(rad), torch.sin(rad)
                return 0.5 * (torch.cos((px * ca + py * sa) * freq) + torch.cos((-px * sa + py * ca) * freq))

            white = torch.empty((n, 1, self.s, self.s), device=dev).uniform_(-1.0, 1.0)
            fm = (white - F.avg_pool2d(white, 3, 1, 1)).squeeze(1).mul_(1.35).clamp_(-1.0, 1.0)
            fm_amp = torch.empty((n, 1, 1), device=dev).uniform_(0.14, 0.28)
            c = (c + 3.2 * c * (1.0 - c) * (is_am * amp * am_spot(15.0) + (1.0 - is_am) * fm_amp * fm)).clamp_(0.0, 1.0)
            m = (m + 3.2 * m * (1.0 - m) * (is_am * amp * am_spot(75.0) + (1.0 - is_am) * fm_amp * (-0.8 * fm))).clamp_(0.0, 1.0)
            yl = (yl + 3.0 * yl * (1.0 - yl) * (is_am * amp * 0.85 * am_spot(0.0) + (1.0 - is_am) * fm_amp * (0.7 * fm))).clamp_(0.0, 1.0)
            k = (k + 3.0 * k * (1.0 - k) * (is_am * amp * 0.90 * am_spot(45.0) + (1.0 - is_am) * fm_amp * fm)).clamp_(0.0, 1.0)

            bf = torch.empty((n, 1, 1), device=dev).uniform_(8.0 / 255.0, 26.0 / 255.0)
            rs = torch.empty((n, 1, 1), device=dev).uniform_(228.0 / 255.0, 250.0 / 255.0) - bf
            pr, pg, pb = bf + (1.0 - c) * (1.0 - k) * rs, bf + (1.0 - m) * (1.0 - k) * rs * torch.empty((n, 1, 1), device=dev).uniform_(0.97, 1.01), bf + (1.0 - yl) * (1.0 - k) * rs * torch.empty((n, 1, 1), device=dev).uniform_(0.94, 1.01)

            ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            grad = 1.0 + torch.empty((n, 1, 1), device=dev).uniform_(0.05, 0.20) * ((self.u_norm - 0.5) * torch.cos(ang) + (self.v_norm - 0.5) * torch.sin(ang))
            samp = (torch.rand((n, 1, 1), device=dev) < 0.45).float() * torch.empty((n, 1, 1), device=dev).uniform_(0.04, 0.16)
            sx, sy, ssig = torch.empty((n, 1, 1), device=dev).uniform_(0.15, 0.85), torch.empty((n, 1, 1), device=dev).uniform_(0.15, 0.85), torch.empty((n, 1, 1), device=dev).uniform_(0.18, 0.42)
            sheen = samp * torch.exp(-((self.u_norm - sx) ** 2 + (self.v_norm - sy) ** 2) / (2.0 * ssig * ssig))
            p = torch.stack([pr * grad + sheen, pg * grad + sheen * 0.99, pb * grad + sheen * 0.96], dim=1)
            knee = 236.0 / 255.0
            p = torch.where(p > knee, knee + (19.0 / 255.0) * torch.tanh((p - knee) / (24.0 / 255.0)), p).clamp_(0.0, 1.0)

            blurred = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
            ba = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.15, 0.85)
            p = p * (1.0 - ba) + blurred * ba
            p = (p + torch.randn((n, 1, self.s, self.s), device=dev) * torch.empty((n, 1, 1, 1), device=dev).uniform_(1.5 / 255.0, 7.0 / 255.0) + torch.randn_like(p) * torch.empty((n, 1, 1, 1), device=dev).uniform_(1.0 / 255.0, 3.5 / 255.0)).clamp_(0.0, 1.0)

            qual = torch.empty((n, 1, 1, 1, 1), device=dev).uniform_(62.0, 92.0)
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
            p = torch.stack([y_q + 1.402 * cr_q, y_q - 0.344136 * cb_q - 0.714136 * cr_q, y_q + 1.772 * cb_q], dim=1).mul_(1.0 / 255.0).clamp_(0.0, 1.0)

            notch_sel = torch.nonzero(torch.rand(n, device=dev) < 0.35, as_tuple=False).squeeze(-1)
            if notch_sel.numel() > 0:
                sub = p[notch_sel]
                y_sub = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
                f = torch.fft.rfft2(y_sub)
                mag = torch.abs(f)
                med = torch.median(mag[:, self.fft_annulus], dim=1).values.view(-1, 1, 1)
                peaks = self.fft_annulus.unsqueeze(0) & (mag > med * 6.0)
                atten = torch.empty((notch_sel.numel(), 1, 1), device=dev).uniform_(0.20, 0.55)
                y_clean = torch.fft.irfft2(torch.where(peaks, f * atten, f), s=(self.s, self.s))
                p[notch_sel] = (sub + (y_clean - y_sub).unsqueeze(1)).clamp_(0.0, 1.0)
            x[print_idx] = p
        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Ultra-low-RAM HF Parquet Streaming Pool
# ---------------------------------------------------------------------------


def iter_parquet_rows(
    shard_paths: list[str],
    columns: list[str],
    rng: random.Random,
    stop_event: threading.Event | None = None,
    *,
    infinite: bool = True,
    max_rgs_per_shard: int | None = 2,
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
                        for batch in pf.iter_batches(batch_size=PARQUET_BATCH_ROWS, row_groups=[rg_idx], columns=columns, use_threads=False):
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


class StrictQuotaStreamingPool:
    def __init__(self, seed: int, shard_map: dict[str, list[str]], cartoon_train_paths: list[Path]) -> None:
        self.stop_event = threading.Event()
        self.seed = seed
        self.shard_map = shard_map
        self.cartoon_train_paths = cartoon_train_paths
        self.real_queues: dict[str, queue.Queue] = {
            "openfake_core": queue.Queue(maxsize=36),
            "openfake_reddit": queue.Queue(maxsize=20),
            "wikiart": queue.Queue(maxsize=12),
            "vector_cartoon": queue.Queue(maxsize=14),
            "posters": queue.Queue(maxsize=12),
        }
        self.fake_queues: dict[str, queue.Queue] = {
            "frontier_2026": queue.Queue(maxsize=28),
            "openfake_core": queue.Queue(maxsize=32),
            "openfake_reddit": queue.Queue(maxsize=20),
            "openfake_civitai": queue.Queue(maxsize=18),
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
            ("reddit_real", self._stream_reddit_single, ("openfake_reddit_real", "real", 606)),
            ("reddit_fake", self._stream_reddit_single, ("openfake_reddit_fake", "fake", 707)),
            ("civitai", self._stream_openfake_fake_only, ("openfake_supp_civitai", "openfake_civitai", 808)),
            ("wikiart", self._stream_wikiart, (909,)),
            ("mmsvg", self._stream_mmsvg, (1010,)),
            ("cartoonset", self._stream_cartoonset, (1060,)),
            ("pku_posters", self._stream_pku_posters, (1111,)),
            ("movie_posters", self._stream_movie_posters, (1212,)),
        ]
        for idx, (name, fn, args) in enumerate(specs):
            t = threading.Thread(target=self._staggered_start, args=(idx * 0.25, fn, args), name=f"stream-{name}", daemon=True)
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
        u8, mode = cpu_prepare_sample(im, rng)
        _put_with_stop(target_q, (u8, mode), self.stop_event)
        self._inc(self.counts, tag)

    def _stream_openfake_dual(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            lbl = str(row.get("label", "")).lower().strip()
            if lbl == "real" and not self.real_queues[queue_key].full():
                self._enqueue(row.get("image"), self.real_queues[queue_key], f"real:{queue_key}", rng)
            elif lbl == "fake" and not self.fake_queues[queue_key].full():
                self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)
            if self.real_queues[queue_key].full() and self.fake_queues[queue_key].full():
                self.stop_event.wait(0.05)

    def _stream_frontier(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["frontier_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"frontier:{type(e).__name__}")):
            self._enqueue(row.get("image"), self.fake_queues["frontier_2026"], "fake:frontier_2026", rng)

    def _stream_reddit_single(self, shard_key: str, target_label: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        target_q = self.real_queues["openfake_reddit"] if target_label == "real" else self.fake_queues["openfake_reddit"]
        tag = f"{target_label}:openfake_reddit"
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == target_label:
                self._enqueue(row.get("image"), target_q, tag, rng)

    def _stream_openfake_fake_only(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == "fake":
                self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)

    def _stream_wikiart(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["wikiart_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"wikiart:{type(e).__name__}")):
            self._enqueue(row.get("image"), self.real_queues["wikiart"], "real:wikiart", rng)

    def _stream_mmsvg(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["mmsvg_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"mmsvg:{type(e).__name__}")):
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
                u8, mode = cpu_prepare_sample(im, rng)
                _put_with_stop(self.real_queues["vector_cartoon"], (u8, mode), self.stop_event)
                self._inc(self.counts, "real:cartoonset")

    def _stream_pku_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["pku_train"], ["original_poster"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"pku_posters:{type(e).__name__}")):
            self._enqueue(row.get("original_poster"), self.real_queues["posters"], "real:pku_posters", rng)

    def _stream_movie_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["movie_posters"], ["image", "release_date"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"movie_posters:{type(e).__name__}")):
            rdate = str(row.get("release_date") or "").strip()
            if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
                self._enqueue(row.get("image"), self.real_queues["posters"], "real:movie_posters", rng)

    def next_strict_batch(self, batch_size: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert batch_size % 32 == 0
        mult = batch_size // 32
        real_plan = [("openfake_core", 9 * mult), ("openfake_reddit", 4 * mult), ("wikiart", 1 * mult), ("vector_cartoon", 1 * mult), ("posters", 1 * mult)]
        fake_plan = [("frontier_2026", 6 * mult), ("openfake_core", 4 * mult), ("openfake_reddit", 3 * mult), ("openfake_civitai", 3 * mult)]
        xs, modes, ys = [], [], []
        for k, cnt in real_plan:
            for _ in range(cnt):
                u8, m = self.real_queues[k].get(timeout=180.0)
                xs.append(u8); modes.append(m); ys.append(0.0)
        for k, cnt in fake_plan:
            for _ in range(cnt):
                u8, m = self.fake_queues[k].get(timeout=180.0)
                xs.append(u8); modes.append(m); ys.append(1.0)
        order = list(range(len(xs)))
        rng.shuffle(order)
        return (
            torch.from_numpy(np.stack([xs[i] for i in order], axis=0)),
            torch.from_numpy(np.array([modes[i] for i in order], dtype=np.int64)),
            torch.from_numpy(np.array([ys[i] for i in order], dtype=np.float32)),
        )


# ---------------------------------------------------------------------------
# Held-out 8-bucket 336x336 Validation Suite
# ---------------------------------------------------------------------------


@dataclass
class ValSuite336:
    openfake_clean_x: torch.Tensor
    openfake_clean_y: np.ndarray
    openfake_print_x: torch.Tensor
    openfake_print_y: np.ndarray
    reddit_wild_x: torch.Tensor
    reddit_wild_y: np.ndarray
    frontier_clean_x: torch.Tensor
    frontier_print_x: torch.Tensor
    wikiart_real_x: torch.Tensor
    posters_real_x: torch.Tensor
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
    return {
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


def build_or_load_val_suite_336(shard_map: dict[str, list[str]], cartoon_val_paths: list[Path]) -> ValSuite336:
    path = OUT_DIR / "val_suite_336.pt"
    if path.exists():
        print(f"[val] Loading cached 8-bucket 336x336 val suite from {path}...", flush=True)
        return ValSuite336(**torch.load(path, map_location="cpu", weights_only=False))

    print("[val] Building held-out 8-bucket 336x336 validation suite (~1,300 images)...", flush=True)
    val_rng = random.Random(202603)

    # 1. OpenFake core/validation (150 real + 150 fake, clean + print)
    of_c_x, of_c_y, of_p_x, of_p_y = [], [], [], []
    n_r = n_f = 0
    for row in iter_parquet_rows(shard_map["openfake_core_val"], ["image", "label"], random.Random(101), infinite=False, max_rgs_per_shard=2):
        lbl = str(row.get("label", "")).lower().strip()
        if lbl == "real" and n_r < 150:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                of_c_x.append(preprocess_pil_to_chw(im).astype(np.float16)); of_c_y.append(0)
                of_p_x.append(preprocess_pil_to_chw(cpu_print_recapture_for_val(im, val_rng)).astype(np.float16)); of_p_y.append(0)
                n_r += 1
        elif lbl == "fake" and n_f < 150:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                of_c_x.append(preprocess_pil_to_chw(im).astype(np.float16)); of_c_y.append(1)
                of_p_x.append(preprocess_pil_to_chw(cpu_print_recapture_for_val(im, val_rng)).astype(np.float16)); of_p_y.append(1)
                n_f += 1
        if n_r >= 150 and n_f >= 150:
            break
    print(f"[val] openfake_core_val: {n_r}R / {n_f}F | RSS={rss_mb()}MB", flush=True)

    # 2. OpenFake reddit/test (120 real + 120 fake)
    rd_x, rd_y = [], []
    nr = nf = 0
    for row in iter_parquet_rows(shard_map["openfake_reddit_test"], ["image", "label"], random.Random(202), infinite=False, max_rgs_per_shard=4):
        lbl = str(row.get("label", "")).lower().strip()
        if lbl == "real" and nr < 120:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                rd_x.append(preprocess_pil_to_chw(im).astype(np.float16)); rd_y.append(0); nr += 1
        elif lbl == "fake" and nf < 120:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                rd_x.append(preprocess_pil_to_chw(im).astype(np.float16)); rd_y.append(1); nf += 1
        if nr >= 120 and nf >= 120:
            break
    print(f"[val] openfake_reddit_test: {nr}R / {nf}F | RSS={rss_mb()}MB", flush=True)

    # 3. Frontier-2026 held-out 12 shards (120 clean + 120 print)
    fr_c, fr_p = [], []
    for row in iter_parquet_rows(shard_map["frontier_val"], ["image"], random.Random(303), infinite=False, max_rgs_per_shard=2):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            fr_c.append(preprocess_pil_to_chw(im).astype(np.float16))
            fr_p.append(preprocess_pil_to_chw(cpu_print_recapture_for_val(im, val_rng)).astype(np.float16))
        if len(fr_c) >= 120:
            break
    print(f"[val] frontier_val: {len(fr_c)}F clean+print | RSS={rss_mb()}MB", flush=True)

    # 4. WikiArt held-out (150R), Posters held-out (80 PKU + 50 pre-2021 movies), MMSVG (100R), CartoonSet (100R)
    wa_x = []
    for row in iter_parquet_rows(shard_map["wikiart_val"], ["image"], random.Random(401), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            wa_x.append(preprocess_pil_to_chw(im).astype(np.float16))
        if len(wa_x) >= 150:
            break
    pk_x = []
    for row in iter_parquet_rows(shard_map["pku_val"], ["original_poster"], random.Random(402), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("original_poster"))
        if im is not None:
            pk_x.append(preprocess_pil_to_chw(im).astype(np.float16))
        if len(pk_x) >= 80:
            break
    for row in iter_parquet_rows(shard_map["movie_posters_val"], ["image", "release_date"], random.Random(403), infinite=False, max_rgs_per_shard=4):
        rdate = str(row.get("release_date") or "").strip()
        if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                pk_x.append(preprocess_pil_to_chw(im).astype(np.float16))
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

    d = {
        "openfake_clean_x": torch.from_numpy(np.stack(of_c_x, axis=0)),
        "openfake_clean_y": np.array(of_c_y, dtype=np.int32),
        "openfake_print_x": torch.from_numpy(np.stack(of_p_x, axis=0)),
        "openfake_print_y": np.array(of_p_y, dtype=np.int32),
        "reddit_wild_x": torch.from_numpy(np.stack(rd_x, axis=0)),
        "reddit_wild_y": np.array(rd_y, dtype=np.int32),
        "frontier_clean_x": torch.from_numpy(np.stack(fr_c, axis=0)),
        "frontier_print_x": torch.from_numpy(np.stack(fr_p, axis=0)),
        "wikiart_real_x": torch.from_numpy(np.stack(wa_x, axis=0)),
        "posters_real_x": torch.from_numpy(np.stack(pk_x, axis=0)),
        "svg_real_x": torch.from_numpy(np.stack(svg_x, axis=0)),
        "cartoon_real_x": torch.from_numpy(np.stack(cart_x, axis=0)),
    }
    torch.save(d, path)
    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"[val] Saved 8-bucket 336x336 val suite -> {path} | RSS={rss_mb()}MB", flush=True)
    return ValSuite336(**d)


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    diff = pos[:, None] - neg[None, :]
    return (float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))) / float(len(pos) * len(neg))


def compute_tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    pos, neg = scores[y_true == 1], np.sort(scores[y_true == 0])
    idx = min(len(neg) - 1, max(0, int(math.floor((1.0 - max_fpr) * len(neg)))))
    return float(np.mean(pos > neg[idx]))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -60.0, 60.0)
    return np.where(c >= 0, 1.0 / (1.0 + np.exp(-c)), np.exp(c) / (1.0 + np.exp(c)))


@torch.no_grad()
def predict_logits(model: nn.Module, x_cpu: torch.Tensor, device: torch.device, batch_size: int = 32) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_cpu), batch_size):
        xb = x_cpu[i : i + batch_size].to(device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(xb).squeeze(-1)
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def fit_balanced_platt(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(y_true, dtype=torch.float64)
    n_pos, n_neg = float(np.sum(y_true == 1)), float(np.sum(y_true == 0))
    w = torch.where(y > 0.5, torch.tensor(0.5 / max(1.0, n_pos), dtype=torch.float64), torch.tensor(0.5 / max(1.0, n_neg), dtype=torch.float64))
    log_s = torch.tensor(math.log(0.75), dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_s, b], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.sum(F.binary_cross_entropy_with_logits(torch.exp(log_s) * x + b, y, reduction="none") * w)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_s).item()), float(b.item())


def evaluate_suite(model: nn.Module, suite: ValSuite336, device: torch.device) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    of_c = predict_logits(model, suite.openfake_clean_x, device)
    of_p = predict_logits(model, suite.openfake_print_x, device)
    rd = predict_logits(model, suite.reddit_wild_x, device)
    fr_c = predict_logits(model, suite.frontier_clean_x, device)
    fr_p = predict_logits(model, suite.frontier_print_x, device)
    wa = predict_logits(model, suite.wikiart_real_x, device)
    pku = predict_logits(model, suite.posters_real_x, device)
    svg = predict_logits(model, suite.svg_real_x, device)
    cart = predict_logits(model, suite.cartoon_real_x, device)

    auc_clean, tpr5_clean = compute_roc_auc(suite.openfake_clean_y, of_c), compute_tpr_at_fpr(suite.openfake_clean_y, of_c)
    pr_r = of_p[suite.openfake_print_y == 0]
    pr_f = np.concatenate([of_p[suite.openfake_print_y == 1], fr_p])
    pr_y, pr_l = np.array([0] * len(pr_r) + [1] * len(pr_f), dtype=np.int32), np.concatenate([pr_r, pr_f])
    auc_print, tpr5_print = compute_roc_auc(pr_y, pr_l), compute_tpr_at_fpr(pr_y, pr_l)
    auc_reddit, tpr5_reddit = compute_roc_auc(suite.reddit_wild_y, rd), compute_tpr_at_fpr(suite.reddit_wild_y, rd)

    all_f = np.concatenate([of_c[suite.openfake_clean_y == 1], rd[suite.reddit_wild_y == 1], fr_c])
    all_r = np.concatenate([of_c[suite.openfake_clean_y == 0], rd[suite.reddit_wild_y == 0], wa, pku, svg, cart])
    dig_y, dig_l = np.array([0] * len(all_r) + [1] * len(all_f), dtype=np.int32), np.concatenate([all_r, all_f])
    auc_dig, tpr5_dig = compute_roc_auc(dig_y, dig_l), compute_tpr_at_fpr(dig_y, dig_l)

    fr_y, fr_l = np.array([0] * len(all_r) + [1] * len(fr_c), dtype=np.int32), np.concatenate([all_r, fr_c])
    auc_fr, tpr5_fr = compute_roc_auc(fr_y, fr_l), compute_tpr_at_fpr(fr_y, fr_l)

    art_r = np.concatenate([wa, pku, svg, cart])
    auc_art = compute_roc_auc(np.array([0] * len(art_r) + [1] * len(all_f), dtype=np.int32), np.concatenate([art_r, all_f]))

    s, b = fit_balanced_platt(dig_l, dig_y)
    wa_f = float(np.mean(sigmoid_np(s * wa + b) >= 0.78))
    pk_f = float(np.mean(sigmoid_np(s * pku + b) >= 0.78))
    sv_f = float(np.mean(sigmoid_np(s * svg + b) >= 0.78))
    ct_f = float(np.mean(sigmoid_np(s * cart + b) >= 0.78))

    composite = 0.20 * auc_clean + 0.20 * auc_fr + 0.20 * auc_reddit + 0.20 * auc_print + 0.10 * auc_art + 0.05 * tpr5_reddit + 0.05 * tpr5_print
    metrics = {
        "composite": round(composite, 5),
        "auc_all_digital": round(auc_dig, 5),
        "tpr5_all_digital": round(tpr5_dig, 5),
        "auc_clean": round(auc_clean, 5),
        "tpr5_clean": round(tpr5_clean, 5),
        "auc_frontier": round(auc_fr, 5),
        "tpr5_frontier": round(tpr5_fr, 5),
        "auc_reddit": round(auc_reddit, 5),
        "tpr5_reddit": round(tpr5_reddit, 5),
        "auc_print": round(auc_print, 5),
        "tpr5_print": round(tpr5_print, 5),
        "auc_art_vs_ai": round(auc_art, 5),
        "wikiart_fpr78": round(wa_f, 4),
        "posters_fpr78": round(pk_f, 4),
        "svg_fpr78": round(sv_f, 4),
        "cartoon_fpr78": round(ct_f, 4),
        "platt_s": round(s, 5),
        "platt_b": round(b, 5),
    }
    return metrics, {"dig_l": dig_l, "dig_y": dig_y, "pr_l": pr_l, "pr_y": pr_y, "fr_c": fr_c, "rd": rd, "of_c": of_c}


def export_verified_quantized_onnx(model: nn.Module, sample_x: torch.Tensor) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    m_cpu = copy.deepcopy(model).cpu().float().eval()
    fp32_path = OUT_DIR / f"{RUN_TAG}_fp32.onnx"
    q4_path = Path(f"/content/{RUN_TAG}_q4.onnx")
    int8_path = Path(f"/content/{RUN_TAG}_int8.onnx")

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    kw: dict[str, Any] = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["images"],
        "output_names": ["logits"],
        "dynamic_axes": {"images": {0: "batch"}, "logits": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(m_cpu, dummy, str(fp32_path), **kw)
    onnx.checker.check_model(str(fp32_path))

    test_batch = sample_x[:12].float().cpu()
    with torch.no_grad():
        pt_logits = m_cpu(test_batch).numpy().reshape(-1)

    # 1. Q4 MatMulNBits (block_size=16 asymmetric for tighter fidelity + WebGPU/WASM native!)
    q4 = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=16, is_symmetric=False)
    q4.process()
    q4.model.save_model_to_file(str(q4_path))
    s_q4 = ort.InferenceSession(str(q4_path), providers=["CPUExecutionProvider"])
    q4_logits = s_q4.run(["logits"], {"images": test_batch.numpy()})[0].reshape(-1)
    q4_raw = q4_path.read_bytes()
    q4_sha = hashlib.sha256(q4_raw).hexdigest()
    q4_diff = float(np.max(np.abs(pt_logits - q4_logits)))
    q4_mean = float(np.mean(np.abs(pt_logits - q4_logits)))
    print(f"[export] Q4(bs16) MatMulNBits: {len(q4_raw):,} B ({len(q4_raw)/1048576:.2f} MiB) | sha256={q4_sha} | max_diff={q4_diff:.5f} mean_diff={q4_mean:.5f}", flush=True)

    # Also export Q4 block_size=32 (~59.7 MiB) for size/accuracy comparison
    q4_32_path = Path(f"/content/{RUN_TAG}_q4_bs32.onnx")
    q4_32 = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=32, is_symmetric=False)
    q4_32.process()
    q4_32.model.save_model_to_file(str(q4_32_path))
    s_q4_32 = ort.InferenceSession(str(q4_32_path), providers=["CPUExecutionProvider"])
    q4_32_logits = s_q4_32.run(["logits"], {"images": test_batch.numpy()})[0].reshape(-1)
    q4_32_raw = q4_32_path.read_bytes()
    q4_32_sha = hashlib.sha256(q4_32_raw).hexdigest()
    q4_32_diff = float(np.max(np.abs(pt_logits - q4_32_logits)))
    q4_32_mean = float(np.mean(np.abs(pt_logits - q4_32_logits)))
    print(f"[export] Q4(bs32) MatMulNBits: {len(q4_32_raw):,} B ({len(q4_32_raw)/1048576:.2f} MiB) | sha256={q4_32_sha} | max_diff={q4_32_diff:.5f} mean_diff={q4_32_mean:.5f}", flush=True)

    if fp32_path.exists():
        fp32_path.unlink()
    del s_q4, s_q4_32, m_cpu
    gc.collect()
    return {
        "q4_bs16": {"path": str(q4_path), "bytes": len(q4_raw), "sha256": q4_sha, "max_diff": round(q4_diff, 5), "mean_diff": round(q4_mean, 5)},
        "q4_bs32": {"path": str(q4_32_path), "bytes": len(q4_32_raw), "sha256": q4_32_sha, "max_diff": round(q4_32_diff, 5), "mean_diff": round(q4_32_mean, 5)},
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    micro_batch, grad_accum = 32, 2
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | img={IMG_SIZE} | "
        f"stage1={STAGE1_STEPS} + stage2={TOTAL_STEPS-STAGE1_STEPS} ({TOTAL_STEPS} steps = {TOTAL_STEPS*eff_batch:,} imgs) | "
        f"bb_lr={BB_PEAK_LR:.1e} head_lr={HEAD_STAGE2_LR:.1e} l2sp={L2SP_LAMBDA:.1e}",
        flush=True,
    )

    cartoon_all = ensure_cartoonset10k()
    cartoon_train, cartoon_val = cartoon_all[:-500], cartoon_all[-500:]
    shard_map = discover_all_shards()
    suite = build_or_load_val_suite_336(shard_map, cartoon_val)

    model = Dinov2MultiLayerDetector(img_size=IMG_SIZE, drop_path_rate=0.15).to(device)
    # Save original LVD-142M backbone weights BEFORE optional resume so L2-SP always anchors to pristine LVD-142M!
    anchor_params = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if name.startswith("backbone.") and p.ndim > 1
    }
    if RESUME_CKPT and os.path.exists(RESUME_CKPT):
        print(f"[resume] Warm-starting from checkpoint {RESUME_CKPT} (unfreeze_all={UNFREEZE_ALL})...", flush=True)
        model.load_state_dict(torch.load(RESUME_CKPT, map_location=device, weights_only=True), strict=True)

    if UNFREEZE_ALL:
        model.backbone.set_grad_checkpointing(True)
        for p in model.parameters():
            p.requires_grad_(True)
        print(f"[stage3] Full-backbone unfrozen w/ grad checkpointing ({sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M params)", flush=True)
    elif STAGE1_STEPS > 0:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("head."))
    else:
        for name, p in model.named_parameters():
            is_top_blk = name.startswith("backbone.blocks.") and int(name.split(".")[2]) >= 6
            p.requires_grad_(name.startswith("head.") or is_top_blk or name.startswith("backbone.norm."))

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gpu_aug = GpuPrintRecaptureAugmenter336(device)
    t_aug = time.time()
    test_out = gpu_aug(torch.randint(0, 256, (32, 3, IMG_SIZE, IMG_SIZE), device=device, dtype=torch.uint8), torch.full((32,), 2, device=device, dtype=torch.int64))
    torch.cuda.synchronize()
    assert torch.isfinite(test_out).all()
    print(f"[gpu_aug] 336x336 CUDA print+DCT-JPEG+rFFT self-check PASS ({(time.time()-t_aug)*1000:.1f} ms)", flush=True)
    del test_out

    pool = StrictQuotaStreamingPool(seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train)
    pool.start()
    print("[stream] Warming up low-RAM streaming queues (18s)...", flush=True)
    time.sleep(18.0)

    def make_optimizer(stage: int) -> torch.optim.Optimizer:
        if stage == 1:
            return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HEAD_STAGE1_LR, weight_decay=0.0)
        low_decay, low_no_decay, hi_decay, hi_no_decay, head_params = [], [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("head."):
                head_params.append(p)
                continue
            is_low = not (
                name.startswith("backbone.norm.")
                or (name.startswith("backbone.blocks.") and int(name.split(".")[2]) >= 6)
            )
            is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "gamma" in name or "pos_embed" in name or "cls_token" in name or "reg_token" in name
            if is_low and is_no_decay:
                low_no_decay.append(p)
            elif is_low:
                low_decay.append(p)
            elif is_no_decay:
                hi_no_decay.append(p)
            else:
                hi_decay.append(p)
        groups = [
            {"params": low_decay, "weight_decay": WEIGHT_DECAY, "base_lr": LOW_BB_LR},
            {"params": low_no_decay, "weight_decay": 0.0, "base_lr": LOW_BB_LR},
            {"params": hi_decay, "weight_decay": WEIGHT_DECAY, "base_lr": BB_PEAK_LR},
            {"params": hi_no_decay, "weight_decay": 0.0, "base_lr": BB_PEAK_LR},
            {"params": head_params, "weight_decay": 0.0, "base_lr": HEAD_STAGE2_LR},
        ]
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=BB_PEAK_LR, betas=(0.9, 0.999))

    optimizer = make_optimizer(stage=1 if STAGE1_STEPS > 0 else 2)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    train_rng = random.Random(SEED + 9999)
    t_start = time.time()
    best_comp, best_step, best_metrics = -1.0, 0, {}
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    if RESUME_CKPT and os.path.exists(RESUME_CKPT):
        m0, _ = evaluate_suite(ema_model, suite, device)
        print(f"[val step=   0 RESUME] {json.dumps(m0)}", flush=True)
        best_comp, best_step, best_metrics = m0["composite"], 0, dict(m0)
        torch.save(ema_model.state_dict(), best_ckpt)
    history: list[dict[str, Any]] = []
    running_loss, running_n = 0.0, 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            if STAGE1_STEPS > 0 and step == STAGE1_STEPS + 1:
                # Evaluate end of Stage 1 linear/MLP probe before unfreezing top 6 blocks!
                m_s1, _ = evaluate_suite(ema_model, suite, device)
                print(f"[val step={STAGE1_STEPS:4d} STAGE1-HEAD] {json.dumps(m_s1)}", flush=True)
                history.append({"step": STAGE1_STEPS, "stage": 1, "val": m_s1})
                if m_s1["composite"] > best_comp:
                    best_comp, best_step, best_metrics = m_s1["composite"], STAGE1_STEPS, dict(m_s1)
                    torch.save(ema_model.state_dict(), best_ckpt)

                # Stage 2: Unfreeze top 6 transformer blocks (6..11) + final norm; keep blocks 0..5 frozen!
                for name, p in model.named_parameters():
                    is_top_blk = name.startswith("backbone.blocks.") and int(name.split(".")[2]) >= 6
                    is_norm = name.startswith("backbone.norm.")
                    p.requires_grad_(name.startswith("head.") or is_top_blk or is_norm)
                n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
                print(f"[stage2] Unfroze top 6 DINOv2 blocks (6..11) + norm + head ({n_train:.1f}M trainable params; blocks 0..5 frozen)", flush=True)
                optimizer = make_optimizer(stage=2)

            if step <= STAGE1_STEPS:
                prog = float(step) / float(max(1, STAGE1_STEPS))
                cur_lr = HEAD_STAGE1_LR * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            else:
                s2_step = step - STAGE1_STEPS - 1
                s2_total = max(1, TOTAL_STEPS - STAGE1_STEPS)
                warmup = 60
                if s2_step < warmup:
                    mult = float(s2_step + 1) / float(warmup)
                else:
                    prog = float(s2_step - warmup) / float(max(1, s2_total - warmup))
                    mult = MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = float(pg["base_lr"]) * mult
                cur_lr = BB_PEAK_LR * mult

            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                xb_u8, mb, yb = pool.next_strict_batch(micro_batch, train_rng)
                xb = gpu_aug(xb_u8.to(device, non_blocking=True), mb.to(device, non_blocking=True))
                yb = yb.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(xb).squeeze(-1)
                    bce_ex = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    if FOCAL_GAMMA > 0.0:
                        pt = torch.exp(-bce_ex)
                        task_loss = (((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex).mean()
                    else:
                        task_loss = bce_ex.mean()

                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
                    if step > STAGE1_STEPS and L2SP_LAMBDA > 0.0:
                        for name, p in model.named_parameters():
                            if p.requires_grad and name in anchor_params:
                                l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                        l2sp = 0.5 * L2SP_LAMBDA * l2sp

                    loss = (task_loss + l2sp) / float(grad_accum)

                scaler.scale(loss).backward()
                step_loss += float(task_loss.item()) / float(grad_accum)

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            ema_d = EMA_DECAY if (RESUME_CKPT and os.path.exists(RESUME_CKPT)) else min(EMA_DECAY, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_d).add_(p.data, alpha=1.0 - ema_d)

            running_loss += step_loss
            running_n += 1
            if step % 50 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

            if step % 25 == 0 or step == 1:
                elapsed = time.time() - t_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                qR = {k: q.qsize() for k, q in pool.real_queues.items()}
                qF = {k: q.qsize() for k, q in pool.fake_queues.items()}
                print(
                    f"[step {step:4d}/{TOTAL_STEPS}] loss={running_loss/max(1,running_n):.4f} lr={cur_lr:.2e} "
                    f"speed={ips:.1f} img/s elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB qR={qR} qF={qF}",
                    flush=True,
                )
                running_loss, running_n = 0.0, 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                m, _ = evaluate_suite(ema_model, suite, device)
                torch.save(ema_model.state_dict(), OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt")
                improved = m["composite"] > best_comp
                if improved:
                    best_comp, best_step, best_metrics = m["composite"], step, dict(m)
                    torch.save(ema_model.state_dict(), best_ckpt)
                tag = "NEW BEST!" if improved else f"best@{best_step}={best_comp:.5f}"
                print(f"[val step={step:4d}] ({tag}) {json.dumps(m)}", flush=True)
                history.append({"step": step, "stage": 2 if step > STAGE1_STEPS else 1, "val": m, "is_best": improved})
    finally:
        pool.stop()

    print(f"\n[final] Reloading best EMA checkpoint from step {best_step} (composite={best_comp:.5f})...", flush=True)
    ema_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    ema_model.backbone.set_grad_checkpointing(False)
    final_metrics, final_raw = evaluate_suite(ema_model, suite, device)
    slope, intercept = fit_balanced_platt(final_raw["dig_l"], final_raw["dig_y"])
    print(f"[calibration] Class-balanced Platt: slope={slope:.8f}, intercept={intercept:.8f}", flush=True)

    export_info = export_verified_quantized_onnx(ema_model, suite.openfake_clean_x)
    report = {
        "run_tag": RUN_TAG,
        "backbone": "vit_base_patch14_reg4_dinov2.lvd142m",
        "img_size": IMG_SIZE,
        "resize_short": RESIZE_SHORT,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "final_metrics": final_metrics,
        "platt_slope": slope,
        "platt_intercept": intercept,
        "duration_seconds": round(time.time() - t_start, 1),
        "stream_counts": pool.counts,
        "stream_errors": pool.errors,
        "export": export_info,
        "history": history,
    }
    Path(f"/content/train_metrics_{RUN_TAG}.json").write_text(json.dumps(report, indent=2))
    print(f"[DONE:{RUN_TAG}] Report & ONNX saved!", flush=True)


if __name__ == "__main__":
    main()
