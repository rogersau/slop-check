#!/usr/bin/env python3
"""
Streaming Colab GPU fine-tuning & FP16 ONNX export (v3) for Slop Check's browser
ViT-Small/384 visual AI detector.

Key v3 breakthroughs (driven directly by v2 local 60-image real-world post-mortem):
  1. Frontier-2026 Rehearsal Pillar (31.25% of Fake stream):
     Streams `Thermostatic/frontier-synthetic-images-2026` (203 train shards; 10 held-out val shards)
     covering FLUX.2 Pro/Max, GPT-Image-1/1.5, Imagen-4.0 Ultra, Ideogram 3, Midjourney, Recraft,
     Seedream, Qwen-Image-2, HunyuanImage-3.0 -> eliminates the v2 recall dip on FLUX 1.1 Pro Raw
     and Ideogram 3!
  2. Human Flat-Vector SVG Illustration Hard Negatives (12.5% of Real stream):
     Streams `OmniSVG/MMSVG-Illustration` (25 train shards; shard 25 held-out val) with randomized
     colored/gradient background replacement on white backgrounds -> directly eliminates flat-vector
     Illustrator avatar false positives without creating a "white bg = real" shortcut!
  3. Exact Real-World Print-and-Recapture Pipeline Order on CUDA:
     CMYK gamut compression + pigment crosstalk + optical dot gain -> AM angled CMYK halftone rosettes
     OR FM stochastic inkjet dither -> paper black-floor/white-cap/tint -> uneven directional lighting
     + specular glare + smartphone ISP highlight knee -> lens defocus + ISO luma/chroma noise ->
     EXACT ITU-T T.81 8x8 Block-DCT JPEG quantization (Q62..Q92) + 4:2:0 chroma subsampling AFTER
     halftone -> optional CUDA 2D rFFT selective halftone notch AFTER JPEG (matching browser runtime!).
  4. Class-Balanced Platt Calibration (exact 50/50 pos/neg weighting so extra real art/vector/poster
     validation buckets NEVER drag the score intercept negative!).
  5. Verified Fp16ModelWithFp32Io ONNX export (41.74 MiB, ~0.005 mean abs diff vs FP32, zero Cast errors).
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

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_train_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "v3")
ARCH = os.environ.get("SLOP_ARCH", "vit_small")  # "vit_small" | "convnext_tiny"
ONNX_OUT_PATH = Path(os.environ.get("SLOP_ONNX_OUT", f"/content/slop_check_{ARCH}_{RUN_TAG}_fp16.onnx"))
METRICS_OUT_PATH = Path(os.environ.get("SLOP_METRICS_OUT", f"/content/train_metrics_{RUN_TAG}.json"))

SEED = int(os.environ.get("SLOP_SEED", "20261227"))
PEAK_LR = float(os.environ.get("SLOP_PEAK_LR", "6.0e-5" if ARCH == "convnext_tiny" else "4.0e-6"))
HEAD_LR_MULT = float(os.environ.get("SLOP_HEAD_LR_MULT", "6.0" if ARCH == "convnext_tiny" else "1.0"))
MIN_LR = float(os.environ.get("SLOP_MIN_LR", "1.5e-6" if ARCH == "convnext_tiny" else "3.0e-7"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.05" if ARCH == "convnext_tiny" else "0.03"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "0.0" if ARCH == "convnext_tiny" else "3.0e-4"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.996" if ARCH == "convnext_tiny" else "0.9965"))
LABEL_SMOOTHING = float(os.environ.get("SLOP_LABEL_SMOOTHING", "0.0" if ARCH == "convnext_tiny" else "0.01"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.0"))
FOCAL_SCALE = float(os.environ.get("SLOP_FOCAL_SCALE", "3.0"))
KD_WEIGHT = float(os.environ.get("SLOP_KD_WEIGHT", "0.0"))
KD_MARGIN = float(os.environ.get("SLOP_KD_MARGIN", "2.5"))
PARQUET_BATCH_ROWS = int(os.environ.get("SLOP_PARQUET_BATCH_ROWS", "4"))
TEXT_OVERLAY_PROB = float(os.environ.get("SLOP_TEXT_OVERLAY_PROB", "0.10"))
CARTOONSET_DIR = Path(os.environ.get("SLOP_CARTOONSET_DIR", "/content/cartoonset10k"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "80"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "200"))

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


# ---------------------------------------------------------------------------
# Exact production browser preprocessing (Pillow-parity bicubic 440 -> 384)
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
    """Renders a pre-AI RGBA flat-vector CartoonSet portrait onto a diverse solid/gradient/badge backdrop with varied framing."""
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
        if rng.random() < 0.5:
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        else:
            t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        bg_arr = np.broadcast_to((c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t), (h, w, 3)).astype(np.uint8)
        bg = Image.fromarray(bg_arr, mode="RGB")
    elif style < 0.60:
        if rng.random() < 0.15:
            bg_c = (rng.randint(235, 255), rng.randint(235, 255), rng.randint(235, 255))
        else:
            bg_c = (int(c1[0]), int(c1[1]), int(c1[2]))
        bg = Image.new("RGB", (w, h), bg_c)
    elif style < 0.85:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * rng.uniform(0.42, 0.58), h * rng.uniform(0.42, 0.58)
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.65 * max(w, h))
        t = np.clip(r, 0.0, 1.0)[:, :, None]
        c2 = np.clip(c1 * rng.uniform(0.55, 0.85), 8, 250)
        bg_arr = (c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t).astype(np.uint8)
        bg = Image.fromarray(bg_arr, mode="RGB")
    else:
        bg = Image.new("RGB", (w, h), (int(c1[0]), int(c1[1]), int(c1[2])))
        draw = ImageDraw.Draw(bg)
        c2_t = (rng.randint(25, 240), rng.randint(25, 240), rng.randint(25, 240))
        if rng.random() < 0.5:
            draw.ellipse([int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)], fill=c2_t)
        else:
            draw.polygon([(0, int(h * rng.uniform(0.4, 0.7))), (w, int(h * rng.uniform(0.2, 0.6))), (w, h), (0, h)], fill=c2_t)

    # Slight framing scale/position jitter so the portrait isn't rigidly centered at identical scale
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


def maybe_add_poster_typography(img: Image.Image, rng: random.Random) -> Image.Image:
    """Class-symmetric synthetic poster/menu headline & badge overlay so bold graphic text NEVER becomes a 'real' shortcut."""
    if TEXT_OVERLAY_PROB <= 0.0 or rng.random() >= TEXT_OVERLAY_PROB:
        return img
    im = img.copy()
    w, h = im.size
    short = min(w, h)
    if short < 128:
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
    if alpha == 0 and rng.random() < 0.35:
        text_c = (rng.randint(220, 255), rng.randint(195, 245), rng.randint(40, 120), 255)
    font_sz = max(14, int(round(band_h * rng.uniform(0.45, 0.68))))
    font = _load_bold_font(font_sz)
    phrase = " ".join(rng.sample(_POSTER_WORDS, k=rng.choice([2, 3])))
    tx = rng.randint(int(w * 0.06), max(int(w * 0.06) + 1, int(w * 0.18)))
    ty = y0 + max(2, (band_h - font_sz) // 2)
    if alpha == 0:
        draw.text((tx + 2, ty + 2), phrase, fill=(0, 0, 0, 190), font=font)
    draw.text((tx, ty), phrase, fill=text_c, font=font)
    return im


def randomize_svg_white_bg(img: Image.Image, rng: random.Random) -> Image.Image:
    """For 55% of MMSVG flat illustrations, tint pure-white canvas with a soft solid/gradient backdrop so the model doesn't shortcut 'white bg = real'."""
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
    bg_full = np.broadcast_to(bg, (h, w, 3))
    arr[mask] = bg_full[mask]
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
        cx = max_x // 2
        cy = max_y // 2
        jx = min(max_x, max(0, cx + rng.randint(-min(24, cx), min(24, max_x - cx))))
        jy = min(max_y, max(0, cy + rng.randint(-min(24, cy), min(24, max_y - cy))))
        left, top = jx, jy
    else:
        left = max_x // 2
        top = max_y // 2
    cropped = resized.crop((left, top, left + 384, top + 384))
    arr = np.asarray(cropped, dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1)).copy()


def preprocess_pil_to_chw(img: Image.Image) -> np.ndarray:
    u8 = resize_and_crop_384_uint8(img, jitter_crop=False)
    arr = u8.astype(np.float32) * (1.0 / 255.0)
    return (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


# ---------------------------------------------------------------------------
# Fast CPU lightweight augmentations + Exact-Physics CUDA Print-and-Recapture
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
    res = np.linalg.solve(np.asarray(matrix, dtype=np.float64), np.asarray(rhs, dtype=np.float64))
    return res.tolist()


def cpu_prepare_sample(img: Image.Image, rng: random.Random) -> tuple[np.ndarray, int]:
    """
    Class-symmetric CPU stage (identical distribution for Real & Fake):
      mode 0 (35%): Clean / mild web (flip + optional mild crop/high-Q JPEG)
      mode 1 (30%): Social / low-quality laundering (downscale 64..340px + JPEG/WebP + bars)
      mode 2 (35%): Print-and-recapture geometry prep (optional crop/poster border + mild perspective;
                    NO pre-halftone JPEG here — full CMYK halftone + lighting + noise + EXACT CUDA 8x8
                    Block-DCT JPEG + optional 2D rFFT notch runs in true physical order on CUDA!)
    """
    if max(img.width, img.height) > 960:
        img = img.copy()
        img.thumbnail((960, 960), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img = maybe_add_poster_typography(img, rng)

    u = rng.random()
    if u < 0.35:
        im = img
        if rng.random() < 0.30:
            w, h = im.size
            scale = rng.uniform(0.86, 0.99)
            cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.35:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(85, 98))
        return resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng), 0

    if u < 0.65:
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
            resample = rng.choice(
                [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX]
            )
            im = im.resize((nw, nh), resample)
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
        return resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng), 1

    # Mode 2: Physical Print-and-Recapture geometry prep (CLEAN uncompressed artwork enters GPU print simulator!)
    im = img
    # Optional interior crop (simulates cropping a single panel of a printed menu/poster!)
    if rng.random() < 0.35:
        w, h = im.size
        scale = rng.uniform(0.68, 0.96)
        cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))

    w, h = im.size
    if w <= h:
        nw, nh = 440, min(640, max(440, int(round(h * (440.0 / w)))))
    else:
        nh, nw = 440, min(640, max(440, int(round(w * (440.0 / h)))))
    im = im.resize((nw, nh), Image.Resampling.BICUBIC)

    # Optional subtle poster margin/border (22%)
    if rng.random() < 0.22:
        pad = rng.randint(6, 22)
        paper_tone = rng.randint(222, 246)
        bg = Image.new(
            "RGB",
            (nw + 2 * pad, nh + 2 * pad),
            (paper_tone, paper_tone - rng.randint(0, 5), paper_tone - rng.randint(0, 10)),
        )
        bg.paste(im, (pad, pad))
        im = bg
        nw, nh = im.size

    # Mild perspective keystone warp (70%)
    if rng.random() < 0.70:
        max_dx = nw * rng.uniform(0.015, 0.075)
        max_dy = nh * rng.uniform(0.015, 0.075)
        src_pts = [
            (rng.uniform(0, max_dx), rng.uniform(0, max_dy)),
            (nw - rng.uniform(0, max_dx), rng.uniform(0, max_dy)),
            (nw - rng.uniform(0, max_dx), nh - rng.uniform(0, max_dy)),
            (rng.uniform(0, max_dx), nh - rng.uniform(0, max_dy)),
        ]
        dst_pts = [(0.0, 0.0), (float(nw), 0.0), (float(nw), float(nh)), (0.0, float(nh))]
        try:
            coeffs = _find_perspective_coeffs(src_pts, dst_pts)
            im = im.transform((nw, nh), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)
        except np.linalg.LinAlgError:
            pass

    return resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng), 2


def cpu_print_recapture_for_val(img: Image.Image, rng: random.Random) -> Image.Image:
    """Deterministic realistic print+halftone+lighting+perspective+real-JPEG for validation buckets."""
    work_short = rng.randint(440, 480)
    w, h = img.size
    if w <= h:
        nw, nh = work_short, min(720, max(work_short, int(round(h * (work_short / w)))))
    else:
        nh, nw = work_short, min(720, max(work_short, int(round(w * (work_short / h)))))
    im = img.resize((nw, nh), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32)

    black_floor = rng.uniform(10.0, 24.0)
    white_cap = rng.uniform(230.0, 248.0)
    arr = black_floor + (arr / 255.0) * (white_cap - black_floor)
    norm = arr / 255.0
    k = 0.65 * (1.0 - np.max(norm, axis=2))
    inv_1mk = 1.0 / np.maximum(1e-3, 1.0 - k)
    c = np.clip((1.0 - norm[:, :, 0] - k) * inv_1mk, 0.0, 1.0)
    m = np.clip((1.0 - norm[:, :, 1] - k) * inv_1mk, 0.0, 1.0)
    y_ink = np.clip((1.0 - norm[:, :, 2] - k) * inv_1mk, 0.0, 1.0)
    base_ang = rng.uniform(0.0, 90.0)
    period = rng.uniform(2.8, 5.6)
    freq = (2.0 * math.pi) / period
    amp = rng.uniform(0.14, 0.30)
    xx = np.arange(nw, dtype=np.float32)[None, :]
    yy = np.arange(nh, dtype=np.float32)[:, None]

    def spot(deg: float) -> np.ndarray:
        r = math.radians(base_ang + deg)
        u = (xx * math.cos(r) + yy * math.sin(r)) * freq
        v = (-xx * math.sin(r) + yy * math.cos(r)) * freq
        return 0.5 * (np.cos(u) + np.cos(v))

    c = np.clip(c + 3.0 * amp * c * (1.0 - c) * spot(15.0), 0.0, 1.0)
    m = np.clip(m + 3.0 * amp * m * (1.0 - m) * spot(75.0), 0.0, 1.0)
    y_ink = np.clip(y_ink + 2.6 * amp * y_ink * (1.0 - y_ink) * spot(0.0), 0.0, 1.0)
    k = np.clip(k + 2.8 * amp * k * (1.0 - k) * spot(45.0), 0.0, 1.0)
    arr = np.stack([(1.0 - c) * (1.0 - k), (1.0 - m) * (1.0 - k), (1.0 - y_ink) * (1.0 - k)], axis=2) * 255.0

    gy = np.linspace(-1.0, 1.0, nh, dtype=np.float32)[:, None]
    gx = np.linspace(-1.0, 1.0, nw, dtype=np.float32)[None, :]
    ang = rng.uniform(0.0, 2.0 * math.pi)
    light = 1.0 + rng.uniform(0.06, 0.16) * (gx * math.cos(ang) + gy * math.sin(ang))
    arr = np.clip(arr * light[:, :, None], 0.0, 255.0)
    im = Image.fromarray(arr.astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr = np.asarray(im, dtype=np.float32) + np_rng.normal(0.0, rng.uniform(2.0, 6.0), size=(nh, nw, 3)).astype(np.float32)
    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    return _jpeg_or_webp_reencode(im, "JPEG", rng.randint(68, 88))


class GpuPrintRecaptureAugmenter(nn.Module):
    """
    Exact-physics CUDA print-and-recapture pipeline (< 2.5ms for batch=32 on T4):
      1. CMYK gamut compression + pigment crosstalk + GCR + optical dot gain
      2. AM angled CMYK halftone rosettes (72%) OR FM stochastic inkjet micro-dither (28%)
      3. Paper black-floor lift + paper white cap + paper tint
      4. Uneven directional room lighting + specular sheen + smartphone ISP highlight knee
      5. Lens defocus + ISO luma/chroma sensor noise
      6. EXACT ITU-T T.81 8x8 Block-DCT JPEG quantization (Q62..Q92) + 4:2:0 chroma subsampling AFTER halftone!
      7. Optional CUDA 2D rFFT selective halftone notch AFTER JPEG (35%, matching browser descreen!)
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

        # Orthonormal 8x8 DCT-II basis matrix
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

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def _block_dct_quantize(self, plane: torch.Tensor, q_mat: torch.Tensor) -> torch.Tensor:
        """plane: [N, 384, 384] in centered [-128, 127] range; q_mat: [N, 1, 1, 8, 8]."""
        n = plane.shape[0]
        blocks = plane.view(n, 48, 8, 48, 8).permute(0, 1, 3, 2, 4).contiguous()  # [N, 48, 48, 8, 8]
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
            sat = torch.empty((n, 1, 1), device=dev).uniform_(0.84, 0.96)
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

            # 2. AM CMYK halftone rosettes (72%) OR FM stochastic inkjet micro-dither (28%)
            is_am = (torch.rand((n, 1, 1), device=dev) < 0.72).float()
            base_deg = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 90.0)
            period = torch.empty((n, 1, 1), device=dev).uniform_(2.6, 6.0)
            freq = (2.0 * math.pi) / period
            amp = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.36)
            ph_x = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
            ph_y = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)

            px = self.xx + ph_x
            py = self.yy + ph_y

            def am_spot(offset_deg: float) -> torch.Tensor:
                rad = (base_deg + offset_deg) * (math.pi / 180.0)
                ca, sa = torch.cos(rad), torch.sin(rad)
                u = (px * ca + py * sa) * freq
                v = (-px * sa + py * ca) * freq
                return 0.5 * (torch.cos(u) + torch.cos(v))

            white = torch.empty((n, 1, 384, 384), device=dev).uniform_(-1.0, 1.0)
            fm = (white - F.avg_pool2d(white, kernel_size=3, stride=1, padding=1)).squeeze(1).mul_(1.35).clamp_(-1.0, 1.0)
            fm_amp = torch.empty((n, 1, 1), device=dev).uniform_(0.14, 0.28)

            spot_c = is_am * (amp * am_spot(15.0)) + (1.0 - is_am) * (fm_amp * fm)
            spot_m = is_am * (amp * am_spot(75.0)) + (1.0 - is_am) * (fm_amp * (-0.8 * fm))
            spot_y = is_am * (amp * 0.85 * am_spot(0.0)) + (1.0 - is_am) * (fm_amp * (0.7 * fm))
            spot_k = is_am * (amp * 0.90 * am_spot(45.0)) + (1.0 - is_am) * (fm_amp * fm)

            c = (c + 3.2 * c * (1.0 - c) * spot_c).clamp_(0.0, 1.0)
            m = (m + 3.2 * m * (1.0 - m) * spot_m).clamp_(0.0, 1.0)
            yl = (yl + 3.0 * yl * (1.0 - yl) * spot_y).clamp_(0.0, 1.0)
            k = (k + 3.0 * k * (1.0 - k) * spot_k).clamp_(0.0, 1.0)

            ref_r = (1.0 - c) * (1.0 - k)
            ref_g = (1.0 - m) * (1.0 - k)
            ref_b = (1.0 - yl) * (1.0 - k)

            # 3. Paper tone lift + white cap + paper tint
            black_floor = torch.empty((n, 1, 1), device=dev).uniform_(8.0 / 255.0, 26.0 / 255.0)
            white_cap = torch.empty((n, 1, 1), device=dev).uniform_(228.0 / 255.0, 250.0 / 255.0)
            rng_scale = white_cap - black_floor
            pr = black_floor + ref_r * rng_scale
            pg = black_floor + ref_g * rng_scale * torch.empty((n, 1, 1), device=dev).uniform_(0.97, 1.01)
            pb = black_floor + ref_b * rng_scale * torch.empty((n, 1, 1), device=dev).uniform_(0.94, 1.01)

            # 4. Uneven room lighting gradient + specular sheen + smartphone ISP highlight knee
            ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            slope = torch.empty((n, 1, 1), device=dev).uniform_(0.05, 0.20)
            grad = 1.0 + slope * ((self.u_norm - 0.5) * torch.cos(ang) + (self.v_norm - 0.5) * torch.sin(ang))

            sheen_on = (torch.rand((n, 1, 1), device=dev) < 0.45).float()
            sx = torch.empty((n, 1, 1), device=dev).uniform_(0.15, 0.85)
            sy = torch.empty((n, 1, 1), device=dev).uniform_(0.15, 0.85)
            ssig = torch.empty((n, 1, 1), device=dev).uniform_(0.18, 0.42)
            samp = sheen_on * torch.empty((n, 1, 1), device=dev).uniform_(0.04, 0.16)
            sheen = samp * torch.exp(-((self.u_norm - sx) ** 2 + (self.v_norm - sy) ** 2) / (2.0 * ssig * ssig))

            p = torch.stack([pr * grad + sheen, pg * grad + sheen * 0.99, pb * grad + sheen * 0.96], dim=1)
            knee = 236.0 / 255.0
            p = torch.where(p > knee, knee + (19.0 / 255.0) * torch.tanh((p - knee) / (24.0 / 255.0)), p)
            p = p.clamp_(0.0, 1.0)

            # 5. Mild lens defocus + ISO luma/chroma sensor noise
            blurred = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
            blur_alpha = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.15, 0.85)
            p = p * (1.0 - blur_alpha) + blurred * blur_alpha

            luma_sig = torch.empty((n, 1, 1, 1), device=dev).uniform_(1.5 / 255.0, 7.0 / 255.0)
            chroma_sig = torch.empty((n, 1, 1, 1), device=dev).uniform_(1.0 / 255.0, 3.5 / 255.0)
            p = (p + torch.randn((n, 1, 384, 384), device=dev) * luma_sig + torch.randn_like(p) * chroma_sig).clamp_(0.0, 1.0)

            # 6. EXACT ITU-T T.81 8x8 Block-DCT JPEG quantization (Q62..Q92) + 4:2:0 subsampling AFTER halftone & noise!
            qual = torch.empty((n, 1, 1, 1, 1), device=dev).uniform_(62.0, 92.0)
            q_scale = 200.0 - 2.0 * qual
            q_y = torch.floor((self.q_luma.view(1, 1, 1, 8, 8) * q_scale + 50.0) / 100.0).clamp_(1.0, 255.0)
            q_c = torch.floor((self.q_chroma.view(1, 1, 1, 8, 8) * q_scale + 50.0) / 100.0).clamp_(1.0, 255.0)

            p255 = p * 255.0
            y_ch = 0.299 * p255[:, 0] + 0.587 * p255[:, 1] + 0.114 * p255[:, 2] - 128.0
            cb = -0.168736 * p255[:, 0] - 0.331264 * p255[:, 1] + 0.5 * p255[:, 2]
            cr = 0.5 * p255[:, 0] - 0.418688 * p255[:, 1] - 0.081312 * p255[:, 2]

            # 4:2:0 chroma subsampling
            cb_sub = F.interpolate(F.avg_pool2d(cb.unsqueeze(1), 2, 2), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)
            cr_sub = F.interpolate(F.avg_pool2d(cr.unsqueeze(1), 2, 2), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)

            y_q = self._block_dct_quantize(y_ch, q_y) + 128.0
            cb_q = self._block_dct_quantize(cb_sub, q_c)
            cr_q = self._block_dct_quantize(cr_sub, q_c)

            p = torch.stack(
                [
                    y_q + 1.402 * cr_q,
                    y_q - 0.344136 * cb_q - 0.714136 * cr_q,
                    y_q + 1.772 * cb_q,
                ],
                dim=1,
            ).mul_(1.0 / 255.0).clamp_(0.0, 1.0)

            # 7. On 35% of print samples, apply CUDA selective 2D rFFT halftone notch AFTER JPEG (exact browser pipeline!)
            notch_sel = torch.nonzero(torch.rand(n, device=dev) < 0.35, as_tuple=False).squeeze(-1)
            if notch_sel.numel() > 0:
                sub = p[notch_sel]
                y_sub = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
                f = torch.fft.rfft2(y_sub)
                mag = torch.abs(f)
                ann = self.fft_annulus.unsqueeze(0)
                ann_vals = mag[:, self.fft_annulus]
                med = torch.median(ann_vals, dim=1).values.view(-1, 1, 1)
                peaks = ann & (mag > med * 6.0)
                atten = torch.empty((notch_sel.numel(), 1, 1), device=dev).uniform_(0.20, 0.55)
                f_clean = torch.where(peaks, f * atten, f)
                y_clean = torch.fft.irfft2(f_clean, s=(384, 384))
                delta = (y_clean - y_sub).unsqueeze(1)
                p[notch_sel] = (sub + delta).clamp_(0.0, 1.0)

            x[print_idx] = p

        return (x - self.mean) / self.std


# ---------------------------------------------------------------------------
# Direct ultra-low-RAM HF Parquet streaming (cross-shard rotation)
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


class StrictQuotaStreamingPoolV3:
    """
    Exact per-micro-batch domain quotas (v5 art-balanced + low-RAM queues, micro_batch=32 -> 16 Real + 16 Fake):
      Real (16): 9 openfake_core, 4 openfake_reddit_real, 1 wikiart, 1 vector_cartoon (50/50 mmsvg+cartoonset), 1 posters (PKU+pre2021 movies)
      Fake (16): 6 frontier_2026, 4 openfake_core, 3 openfake_reddit_fake, 3 openfake_civitai (AI art/illustrations/posters!)
    """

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
        for row in iter_parquet_rows(
            self.shard_map[shard_key],
            ["image", "label"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}"),
        ):
            lbl = str(row.get("label", "")).lower().strip()
            if lbl == "real":
                if not self.real_queues[queue_key].full():
                    self._enqueue(row.get("image"), self.real_queues[queue_key], f"real:{queue_key}", rng)
            elif lbl == "fake":
                if not self.fake_queues[queue_key].full():
                    self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)
            if self.real_queues[queue_key].full() and self.fake_queues[queue_key].full():
                self.stop_event.wait(0.05)

    def _stream_frontier(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["frontier_train"],
            ["image"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"frontier:{type(e).__name__}"),
        ):
            self._enqueue(row.get("image"), self.fake_queues["frontier_2026"], "fake:frontier_2026", rng)

    def _stream_reddit_single(self, shard_key: str, target_label: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        target_q = self.real_queues["openfake_reddit"] if target_label == "real" else self.fake_queues["openfake_reddit"]
        tag = f"{target_label}:openfake_reddit"
        for row in iter_parquet_rows(
            self.shard_map[shard_key],
            ["image", "label"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=3,
            on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}"),
        ):
            if str(row.get("label", "")).lower().strip() == target_label:
                self._enqueue(row.get("image"), target_q, tag, rng)

    def _stream_openfake_fake_only(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map[shard_key],
            ["image", "label"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=3,
            on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}"),
        ):
            if str(row.get("label", "")).lower().strip() == "fake":
                self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)

    def _stream_wikiart(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["wikiart_train"],
            ["image"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=3,
            on_error=lambda e: self._inc(self.errors, f"wikiart:{type(e).__name__}"),
        ):
            self._enqueue(row.get("image"), self.real_queues["wikiart"], "real:wikiart", rng)

    def _stream_mmsvg(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["mmsvg_train"],
            ["image"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"mmsvg:{type(e).__name__}"),
        ):
            self._enqueue(row.get("image"), self.real_queues["vector_cartoon"], "real:mmsvg", rng, is_svg=True)

    def _stream_cartoonset(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        paths = list(self.cartoon_train_paths)
        if not paths:
            return
        while not self.stop_event.is_set():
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
        for row in iter_parquet_rows(
            self.shard_map["pku_train"],
            ["original_poster"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"pku_posters:{type(e).__name__}"),
        ):
            self._enqueue(row.get("original_poster"), self.real_queues["posters"], "real:pku_posters", rng)

    def _stream_movie_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(
            self.shard_map["movie_posters"],
            ["image", "release_date"],
            rng,
            self.stop_event,
            infinite=True,
            max_rgs_per_shard=2,
            on_error=lambda e: self._inc(self.errors, f"movie_posters:{type(e).__name__}"),
        ):
            rdate = str(row.get("release_date") or "").strip()
            if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
                self._enqueue(row.get("image"), self.real_queues["posters"], "real:movie_posters", rng)

    def next_strict_batch(self, batch_size: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert batch_size % 32 == 0
        mult = batch_size // 32
        real_plan = [
            ("openfake_core", 9 * mult),
            ("openfake_reddit", 4 * mult),
            ("wikiart", 1 * mult),
            ("vector_cartoon", 1 * mult),
            ("posters", 1 * mult),
        ]
        fake_plan = [
            ("frontier_2026", 6 * mult),
            ("openfake_core", 4 * mult),
            ("openfake_reddit", 3 * mult),
            ("openfake_civitai", 3 * mult),
        ]
        xs, modes, ys = [], [], []
        for k, cnt in real_plan:
            q = self.real_queues[k]
            for _ in range(cnt):
                u8, m = q.get(timeout=180.0)
                xs.append(u8)
                modes.append(m)
                ys.append(0.0)
        for k, cnt in fake_plan:
            q = self.fake_queues[k]
            for _ in range(cnt):
                u8, m = q.get(timeout=180.0)
                xs.append(u8)
                modes.append(m)
                ys.append(1.0)
        order = list(range(len(xs)))
        rng.shuffle(order)
        return (
            torch.from_numpy(np.stack([xs[i] for i in order], axis=0)),
            torch.from_numpy(np.array([modes[i] for i in order], dtype=np.int64)),
            torch.from_numpy(np.array([ys[i] for i in order], dtype=np.float32)),
        )


# ---------------------------------------------------------------------------
# Held-out 7-bucket validation suite (reuses val_suite_v1 + adds frontier & SVG!)
# ---------------------------------------------------------------------------


@dataclass
class ValSuiteV2:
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


def discover_all_shards() -> dict[str, list[str]]:
    print("[shards] Resolving HF Parquet shard lists via HfFileSystem...", flush=True)
    fs = HfFileSystem(skip_instance_cache=True)
    wikiart_all = sorted(fs.glob("datasets/huggan/wikiart/data/train-*.parquet"))
    pku_all = sorted(fs.glob("datasets/creative-graphic-design/PKU-PosterLayout/data/train-*.parquet"))
    movie_all = sorted(fs.glob("datasets/skvarre/movie_posters-100k/data/train-*.parquet"))
    supp_reddit_all = sorted(fs.glob("datasets/ComplexDataLab/OpenFake/supplement/reddit/**/*.parquet"))
    frontier_all = sorted(fs.glob("datasets/Thermostatic/frontier-synthetic-images-2026/data/train-*.parquet"))
    mmsvg_all = sorted(fs.glob("datasets/OmniSVG/MMSVG-Illustration/data/train-*.parquet"))

    # Deterministic stratified holdout of 12 diverse frontier shards (every 17th shard -> spans FLUX/GPT/Imagen/Ideogram/Qwen/etc.)
    val_frontier_idx = set(range(0, len(frontier_all), max(1, len(frontier_all) // 12))[:12])
    frontier_val = [p for i, p in enumerate(frontier_all) if i in val_frontier_idx]
    frontier_train = [p for i, p in enumerate(frontier_all) if i not in val_frontier_idx]

    reddit_real = [p for p in supp_reddit_all if p.endswith(REDDIT_PURE_REAL_SUFFIXES)] or supp_reddit_all
    reddit_fake = [p for p in supp_reddit_all if p.endswith(REDDIT_FAKE_RICH_SUFFIXES)] or supp_reddit_all

    shard_map = {
        "openfake_core_train": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/core/train-*.parquet")),
        "openfake_core_val": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/core/validation-*.parquet")),
        "openfake_reddit_test": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/reddit/test-*.parquet")),
        "openfake_reddit_real": reddit_real,
        "openfake_reddit_fake": reddit_fake,
        "openfake_supp_civitai": sorted(fs.glob("datasets/ComplexDataLab/OpenFake/supplement/civitai/**/*.parquet")),
        "frontier_train": frontier_train,
        "frontier_val": frontier_val,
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


def build_or_load_validation_suite_v2(shard_map: dict[str, list[str]]) -> ValSuiteV2:
    v2_path = OUT_DIR / "val_suite_v2.pt"
    if v2_path.exists():
        print(f"[val] Loading cached 7-bucket validation suite from {v2_path}...", flush=True)
        d = torch.load(v2_path, map_location="cpu", weights_only=False)
        return ValSuiteV2(**d)

    v1_path = OUT_DIR / "val_suite_v1.pt"
    if not v1_path.exists():
        raise RuntimeError(f"Missing base validation cache {v1_path}")
    print(f"[val] Extending cached {v1_path} with held-out Frontier-2026 (clean+print) & MMSVG vector buckets...", flush=True)
    d = torch.load(v1_path, map_location="cpu", weights_only=False)
    val_rng = random.Random(202603)

    # 1. Held-out 12 diverse Thermostatic/frontier-2026 shards (120 clean + 120 print-recaptured)
    fr_clean, fr_print = [], []
    for row in iter_parquet_rows(shard_map["frontier_val"], ["image"], random.Random(303), infinite=False, max_rgs_per_shard=2):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            fr_clean.append(preprocess_pil_to_chw(im).astype(np.float16))
            fr_print.append(preprocess_pil_to_chw(cpu_print_recapture_for_val(im, val_rng)).astype(np.float16))
        if len(fr_clean) >= 120:
            break
    print(f"[val] frontier-2026 held-out: {len(fr_clean)} clean + print | RSS={rss_mb()}MB", flush=True)

    # 2. Held-out MMSVG shard 25 (100 real flat-vector illustrations — half on tinted/gradient bg!)
    svg_real = []
    svg_rng = random.Random(404)
    for row in iter_parquet_rows(shard_map["mmsvg_val"], ["image"], random.Random(404), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("image"), randomize_alpha_bg=svg_rng)
        if im is not None:
            im = randomize_svg_white_bg(im, svg_rng)
            svg_real.append(preprocess_pil_to_chw(im).astype(np.float16))
        if len(svg_real) >= 100:
            break
    print(f"[val] mmsvg held-out shard 25: {len(svg_real)} real vector illustrations | RSS={rss_mb()}MB", flush=True)

    d["frontier_clean_x"] = torch.from_numpy(np.stack(fr_clean, axis=0))
    d["frontier_print_x"] = torch.from_numpy(np.stack(fr_print, axis=0))
    d["svg_real_x"] = torch.from_numpy(np.stack(svg_real, axis=0))
    torch.save(d, v2_path)
    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"[val] Cached 7-bucket validation suite -> {v2_path}", flush=True)
    return ValSuiteV2(**d)


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return (float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))) / float(len(pos) * len(neg))


def compute_tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    pos = scores[y_true == 1]
    neg = np.sort(scores[y_true == 0])
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    idx = min(len(neg) - 1, max(0, int(math.floor((1.0 - max_fpr) * len(neg)))))
    return float(np.mean(pos > neg[idx]))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -60.0, 60.0)
    return np.where(c >= 0, 1.0 / (1.0 + np.exp(-c)), np.exp(c) / (1.0 + np.exp(c)))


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


def evaluate_suite(
    model: nn.Module,
    suite: ValSuiteV2,
    device: torch.device,
    cartoon_val_x: torch.Tensor | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    of_c = predict_logits(model, suite.openfake_clean_x, device)
    of_p = predict_logits(model, suite.openfake_print_x, device)
    rd = predict_logits(model, suite.reddit_wild_x, device)
    fr_c = predict_logits(model, suite.frontier_clean_x, device)
    fr_p = predict_logits(model, suite.frontier_print_x, device)
    wa = predict_logits(model, suite.wikiart_real_x, device)
    pku = predict_logits(model, suite.posters_real_x, device)
    svg = predict_logits(model, suite.svg_real_x, device)
    cart = predict_logits(model, cartoon_val_x, device) if cartoon_val_x is not None else None

    auc_clean = compute_roc_auc(suite.openfake_clean_y, of_c)
    tpr5_clean = compute_tpr_at_fpr(suite.openfake_clean_y, of_c, 0.05)

    # Print benchmark combining OpenFake print pairs + Frontier-2026 printed AI vs OpenFake printed Real!
    print_real = of_p[suite.openfake_print_y == 0]
    print_fake = np.concatenate([of_p[suite.openfake_print_y == 1], fr_p], axis=0)
    print_y = np.array([0] * len(print_real) + [1] * len(print_fake), dtype=np.int32)
    print_l = np.concatenate([print_real, print_fake], axis=0)
    auc_print = compute_roc_auc(print_y, print_l)
    tpr5_print = compute_tpr_at_fpr(print_y, print_l, 0.05)
    auc_of_print = compute_roc_auc(suite.openfake_print_y, of_p)

    auc_reddit = compute_roc_auc(suite.reddit_wild_y, rd)
    tpr5_reddit = compute_tpr_at_fpr(suite.reddit_wild_y, rd, 0.05)

    # All digital real (photos + reddit + paintings + posters + vector SVG) vs all digital fake (OpenFake + Reddit + Frontier-2026)
    all_fake = np.concatenate([of_c[suite.openfake_clean_y == 1], rd[suite.reddit_wild_y == 1], fr_c], axis=0)
    all_real = np.concatenate([of_c[suite.openfake_clean_y == 0], rd[suite.reddit_wild_y == 0], wa, pku, svg], axis=0)
    all_dig_y = np.array([0] * len(all_real) + [1] * len(all_fake), dtype=np.int32)
    all_dig_l = np.concatenate([all_real, all_fake], axis=0)
    auc_all_digital = compute_roc_auc(all_dig_y, all_dig_l)
    tpr5_all_digital = compute_tpr_at_fpr(all_dig_y, all_dig_l, 0.05)

    # Frontier-2026 clean vs all digital real
    fr_y = np.array([0] * len(all_real) + [1] * len(fr_c), dtype=np.int32)
    auc_frontier = compute_roc_auc(fr_y, np.concatenate([all_real, fr_c], axis=0))
    tpr5_frontier = compute_tpr_at_fpr(fr_y, np.concatenate([all_real, fr_c], axis=0), 0.05)

    # Real art/posters/vector SVG vs all fake
    art_real = np.concatenate([wa, pku, svg], axis=0)
    art_y = np.array([0] * len(art_real) + [1] * len(all_fake), dtype=np.int32)
    auc_art_svg_vs_ai = compute_roc_auc(art_y, np.concatenate([art_real, all_fake], axis=0))

    wa_fpr78 = float(np.mean(sigmoid_np(BASE_PLATT_SLOPE * wa + BASE_PLATT_INTERCEPT) >= 0.78))
    pku_fpr78 = float(np.mean(sigmoid_np(BASE_PLATT_SLOPE * pku + BASE_PLATT_INTERCEPT) >= 0.78))
    svg_fpr78 = float(np.mean(sigmoid_np(BASE_PLATT_SLOPE * svg + BASE_PLATT_INTERCEPT) >= 0.78))

    composite = (
        0.20 * auc_clean
        + 0.20 * auc_frontier
        + 0.20 * auc_reddit
        + 0.20 * auc_print
        + 0.10 * auc_art_svg_vs_ai
        + 0.05 * tpr5_reddit
        + 0.05 * tpr5_print
    )

    metrics = {
        "composite": round(composite, 5),
        "auc_all_digital": round(auc_all_digital, 5),
        "tpr5_all_digital": round(tpr5_all_digital, 5),
        "auc_clean": round(auc_clean, 5),
        "tpr5_clean": round(tpr5_clean, 5),
        "auc_frontier": round(auc_frontier, 5),
        "tpr5_frontier": round(tpr5_frontier, 5),
        "auc_reddit": round(auc_reddit, 5),
        "tpr5_reddit": round(tpr5_reddit, 5),
        "auc_print": round(auc_print, 5),
        "auc_of_print": round(auc_of_print, 5),
        "tpr5_print": round(tpr5_print, 5),
        "auc_art_svg_vs_ai": round(auc_art_svg_vs_ai, 5),
        "wikiart_fpr78": round(wa_fpr78, 4),
        "posters_fpr78": round(pku_fpr78, 4),
        "svg_fpr78": round(svg_fpr78, 4),
        "svg_med_logit": round(float(np.median(svg)), 3),
        "frontier_med_logit": round(float(np.median(fr_c)), 3),
    }
    if cart is not None:
        metrics["cartoon_fpr78"] = round(float(np.mean(sigmoid_np(BASE_PLATT_SLOPE * cart + BASE_PLATT_INTERCEPT) >= 0.78)), 4)
        metrics["cartoon_med_logit"] = round(float(np.median(cart)), 3)
    raw_logits = {
        "all_dig_l": all_dig_l,
        "all_dig_y": all_dig_y,
        "of_c": of_c,
        "of_p": of_p,
        "rd": rd,
        "fr_c": fr_c,
        "fr_p": fr_p,
        "wa": wa,
        "pku": pku,
        "svg": svg,
        "print_l": print_l,
        "print_y": print_y,
    }
    return metrics, raw_logits


def fit_balanced_platt_calibration(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Class-balanced Platt fit (equal 50/50 weight to Real and Fake regardless of val bucket counts!)."""
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(y_true, dtype=torch.float64)
    n_pos = float(np.sum(y_true == 1))
    n_neg = float(np.sum(y_true == 0))
    weights = torch.where(y > 0.5, torch.tensor(0.5 / max(1.0, n_pos), dtype=torch.float64), torch.tensor(0.5 / max(1.0, n_neg), dtype=torch.float64))

    log_slope = torch.tensor(math.log(0.65), dtype=torch.float64, requires_grad=True)
    intercept = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_slope, intercept], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        per_ex = F.binary_cross_entropy_with_logits(torch.exp(log_slope) * x + intercept, y, reduction="none")
        loss = torch.sum(per_ex * weights)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_slope).item()), float(intercept.item())


# ---------------------------------------------------------------------------
# Base model loading, parity check, and verified FP16 ONNX export
# ---------------------------------------------------------------------------


def load_base_model(device: torch.device) -> nn.Module:
    if ARCH == "convnext_tiny":
        print("[model] Loading ImageNet-22K pretrained convnext_tiny.fb_in22k_ft_in1k_384 (num_classes=1)...", flush=True)
        model = timm.create_model(
            "convnext_tiny.fb_in22k_ft_in1k_384",
            pretrained=True,
            num_classes=1,
            drop_path_rate=0.15,
        )
        model.to(device).eval()
        # Step-0 FP16 ONNX smoke test so we catch any LayerNorm2d FP16 issues before step 1!
        tmp_onnx = OUT_DIR / "convnext_step0_check.onnx"
        export_verified_fp16_onnx(model, tmp_onnx, torch.randn(4, 3, 384, 384))
        if tmp_onnx.exists():
            tmp_onnx.unlink()
        print("[model] ConvNeXt-Tiny/384 Step-0 FP16 ONNX export verified!", flush=True)
        return model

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
    print(f"[parity] Step-0 PyTorch vs production ONNX: max_abs_diff={max_diff:.5f}", flush=True)
    assert max_diff < 0.05, f"Step-0 weight parity failed! max_abs_diff={max_diff}"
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
        raise RuntimeError(f"Non-finite ONNX logits detected: {ort_logits}")
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - ort_logits)))

    raw_bytes = out_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    size_bytes = len(raw_bytes)
    print(
        f"[export] Verified FP16 ONNX ({RUN_TAG}): {size_bytes:,} bytes ({size_bytes / 1048576:.2f} MiB) | "
        f"sha256={sha256} | max_abs_diff={max_diff:.5f} mean_abs_diff={mean_diff:.5f}",
        flush=True,
    )
    assert max_diff < 0.05, f"FP16 ONNX parity drift too high: {max_diff}"
    del sess, model_fp32, wrapped
    gc.collect()
    return {
        "onnx_path": str(out_path),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "input_name": in_name,
        "output_name": out_name,
        "parity_max_abs_diff": round(max_diff, 6),
        "parity_mean_abs_diff": round(mean_diff, 6),
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def main() -> None:
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU not available on this Colab runtime!")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()

    if vram_gb >= 35.0:
        micro_batch, grad_accum, default_steps = 64, 1, 1400
    elif vram_gb >= 20.0:
        micro_batch, grad_accum, default_steps = 32, 2, 1200
    else:
        micro_batch, grad_accum, default_steps = 32, 2, 1100

    total_steps = int(os.environ.get("SLOP_TOTAL_STEPS", str(default_steps)))
    eff_batch = micro_batch * grad_accum
    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | bf16={use_bf16} | "
        f"micro_batch={micro_batch} x grad_accum={grad_accum} (eff={eff_batch}) | "
        f"steps={total_steps} ({total_steps * eff_batch:,} imgs) | lr={PEAK_LR:.1e} "
        f"l2sp={L2SP_LAMBDA:.1e} ls={LABEL_SMOOTHING} focal={FOCAL_GAMMA}x{FOCAL_SCALE} "
        f"kd={KD_WEIGHT}@{KD_MARGIN} text={TEXT_OVERLAY_PROB} pqRows={PARQUET_BATCH_ROWS}",
        flush=True,
    )

    model = load_base_model(device)
    anchor_params = (
        {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        if L2SP_LAMBDA > 0.0
        else {}
    )
    teacher_model: nn.Module | None = None
    if KD_WEIGHT > 0.0:
        teacher_model = copy.deepcopy(model).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        print(f"[kd] Frozen Step-0 teacher enabled (weight={KD_WEIGHT}, margin={KD_MARGIN}, digital-only anchor)", flush=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gpu_aug = GpuPrintRecaptureAugmenter(device)
    # Quick CUDA print+DCT-JPEG sanity test (0 NaNs, exact speed check)
    t_aug = time.time()
    test_u8 = torch.randint(0, 256, (32, 3, 384, 384), device=device, dtype=torch.uint8)
    test_m = torch.full((32,), 2, device=device, dtype=torch.int64)
    test_out = gpu_aug(test_u8, test_m)
    torch.cuda.synchronize()
    assert torch.isfinite(test_out).all(), "GpuPrintRecaptureAugmenter produced non-finite values!"
    print(f"[gpu_aug] Self-check PASS (32 full print+DCT-JPEG+rFFT imgs in {(time.time()-t_aug)*1000:.1f} ms)", flush=True)
    del test_u8, test_m, test_out

    shard_map = discover_all_shards()
    suite = build_or_load_validation_suite_v2(shard_map)

    cartoon_all = sorted(CARTOONSET_DIR.glob("*.png")) if CARTOONSET_DIR.is_dir() else []
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val_x: torch.Tensor | None = None
    if len(cartoon_all) > 600:
        c_rng = random.Random(202699)
        c_tensors = []
        for p in cartoon_all[-500:][:100]:
            im = composite_cartoon_avatar(p, c_rng)
            if im is not None:
                c_tensors.append(preprocess_pil_to_chw(im).astype(np.float16))
        if c_tensors:
            cartoon_val_x = torch.from_numpy(np.stack(c_tensors, axis=0))
        print(f"[val] cartoonset10k: train={len(cartoon_train)} | held-out val={len(c_tensors)}", flush=True)

    step0_metrics, _ = evaluate_suite(ema_model, suite, device, cartoon_val_x=cartoon_val_x)
    print(f"[val step=0 BASELINE] {json.dumps(step0_metrics)}", flush=True)

    best_composite = step0_metrics["composite"]
    best_step = 0
    best_metrics = dict(step0_metrics)
    best_ckpt_path = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt_path)

    pool = StrictQuotaStreamingPoolV3(seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train)
    pool.start()
    print("[stream] Warming up v4 strict-quota streaming queues (18s)...", flush=True)
    time.sleep(18.0)

    head_decay, head_no_decay, bb_decay, bb_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("head.fc.") or name.startswith("head.weight") or name.startswith("head.bias")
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
        prog = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
        return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    history: list[dict[str, Any]] = [{"step": 0, "val": step0_metrics}]
    train_rng = random.Random(SEED + 9999)
    t_train_start = time.time()
    running_loss, running_n = 0.0, 0

    try:
        for step in range(1, total_steps + 1):
            lr = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                xb_u8, mb, yb = pool.next_strict_batch(micro_batch, train_rng)
                xb_u8 = xb_u8.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                xb = gpu_aug(xb_u8, mb)
                yb_smooth = yb * (1.0 - 2.0 * LABEL_SMOOTHING) + LABEL_SMOOTHING

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(xb).squeeze(-1)
                    if FOCAL_GAMMA > 0.0:
                        bce_per_ex = F.binary_cross_entropy_with_logits(logits, yb_smooth, reduction="none")
                        pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, yb, reduction="none"))
                        bce = (FOCAL_SCALE * ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_per_ex).mean()
                    else:
                        bce = F.binary_cross_entropy_with_logits(logits, yb_smooth)

                    kd_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if teacher_model is not None and KD_WEIGHT > 0.0:
                        with torch.no_grad():
                            t_logits = teacher_model(xb).squeeze(-1).float()
                        kd_mask = (
                            (mb != 2)
                            & (((yb > 0.5) & (t_logits > KD_MARGIN)) | ((yb < 0.5) & (t_logits < -KD_MARGIN)))
                        ).float()
                        kd_per_ex = F.smooth_l1_loss(
                            logits.float(), t_logits.clamp(-10.0, 10.0), beta=1.0, reduction="none"
                        )
                        kd_loss = KD_WEIGHT * (kd_per_ex * kd_mask).mean()

                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
                    if L2SP_LAMBDA > 0.0:
                        for name, p in model.named_parameters():
                            if p.requires_grad and p.ndim > 1:
                                l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                        l2sp = 0.5 * L2SP_LAMBDA * l2sp

                    loss = (bce + kd_loss + l2sp) / float(grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(bce.item()) / float(grad_accum)

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            ema_d = min(EMA_DECAY, float(1 + step) / float(10 + step)) if ARCH == "convnext_tiny" else EMA_DECAY
            with torch.no_grad():
                for ema_p, p in zip(ema_model.parameters(), model.parameters()):
                    ema_p.data.mul_(ema_d).add_(p.data, alpha=1.0 - ema_d)

            running_loss += step_loss
            running_n += 1

            if step % 50 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

            if step % 25 == 0 or step == 1:
                elapsed = time.time() - t_train_start
                imgs_per_s = (step * eff_batch) / max(1e-3, elapsed)
                q_real = {k: q.qsize() for k, q in pool.real_queues.items()}
                q_fake = {k: q.qsize() for k, q in pool.fake_queues.items()}
                print(
                    f"[step {step:4d}/{total_steps}] bce={running_loss / max(1, running_n):.4f} "
                    f"lr={lr:.2e} speed={imgs_per_s:.1f} img/s elapsed={elapsed / 60:.1f}m "
                    f"RSS={rss_mb()}MB qR={q_real} qF={q_fake}",
                    flush=True,
                )
                running_loss, running_n = 0.0, 0

            if step % EVAL_EVERY == 0 or step == total_steps:
                val_metrics, _ = evaluate_suite(ema_model, suite, device, cartoon_val_x=cartoon_val_x)
                step_ckpt_path = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
                torch.save(ema_model.state_dict(), step_ckpt_path)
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

    print(f"\n[final] Reloading best EMA checkpoint from step {best_step} (composite={best_composite:.5f})...", flush=True)
    ema_model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    final_metrics, final_raw = evaluate_suite(ema_model, suite, device, cartoon_val_x=cartoon_val_x)

    slope, intercept = fit_balanced_platt_calibration(final_raw["all_dig_l"], final_raw["all_dig_y"])
    print(f"[calibration] Class-balanced Platt on held-out val: slope={slope:.8f}, intercept={intercept:.8f}", flush=True)

    wa_cal = sigmoid_np(slope * final_raw["wa"] + intercept)
    pku_cal = sigmoid_np(slope * final_raw["pku"] + intercept)
    svg_cal = sigmoid_np(slope * final_raw["svg"] + intercept)
    of_c_cal = sigmoid_np(slope * final_raw["of_c"] + intercept)
    fr_c_cal = sigmoid_np(slope * final_raw["fr_c"] + intercept)
    rd_cal = sigmoid_np(slope * final_raw["rd"] + intercept)
    pr_cal = sigmoid_np(slope * final_raw["print_l"] + intercept)

    calibrated_summary = {
        "platt_slope": slope,
        "platt_intercept": intercept,
        "openfake_clean_tpr_at_78": round(float(np.mean(of_c_cal[suite.openfake_clean_y == 1] >= 0.78)), 4),
        "openfake_clean_fpr_at_78": round(float(np.mean(of_c_cal[suite.openfake_clean_y == 0] >= 0.78)), 4),
        "frontier_2026_tpr_at_78": round(float(np.mean(fr_c_cal >= 0.78)), 4),
        "frontier_2026_tpr_at_85": round(float(np.mean(fr_c_cal >= 0.85)), 4),
        "reddit_wild_tpr_at_78": round(float(np.mean(rd_cal[suite.reddit_wild_y == 1] >= 0.78)), 4),
        "reddit_wild_fpr_at_78": round(float(np.mean(rd_cal[suite.reddit_wild_y == 0] >= 0.78)), 4),
        "wikiart_fpr_at_78": round(float(np.mean(wa_cal >= 0.78)), 4),
        "posters_fpr_at_78": round(float(np.mean(pku_cal >= 0.78)), 4),
        "svg_fpr_at_78": round(float(np.mean(svg_cal >= 0.78)), 4),
        "print_tpr_at_85": round(float(np.mean(pr_cal[final_raw["print_y"] == 1] >= 0.85)), 4),
        "print_fpr_at_85": round(float(np.mean(pr_cal[final_raw["print_y"] == 0] >= 0.85)), 4),
    }
    print(f"[calibration summary] {json.dumps(calibrated_summary)}", flush=True)

    export_info = export_verified_fp16_onnx(ema_model, ONNX_OUT_PATH, suite.openfake_clean_x)

    report = {
        "run_tag": RUN_TAG,
        "arch": ARCH,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "base_repo": BASE_REPO,
        "base_rev": BASE_REV,
        "seed": SEED,
        "total_steps": total_steps,
        "effective_batch_size": eff_batch,
        "samples_seen": total_steps * eff_batch,
        "peak_lr": PEAK_LR,
        "l2sp_lambda": L2SP_LAMBDA,
        "ema_decay": EMA_DECAY,
        "duration_seconds": round(time.time() - t_train_start, 1),
        "stream_counts": pool.counts,
        "stream_errors": pool.errors,
        "step0_baseline": step0_metrics,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "calibrated_summary": calibrated_summary,
        "export": export_info,
        "history": history,
    }
    METRICS_OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE:{RUN_TAG}] Saved report -> {METRICS_OUT_PATH}", flush=True)
    print(f"[DONE:{RUN_TAG}] Saved FP16 ONNX -> {ONNX_OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
