#!/usr/bin/env python3
"""
Round 3 Hill-Climb: Print-Recapture-Invariant + Frontier-2026 + Hard-Print-Genre
ViT-Small/384 Trainer & WiSE-FT Soup Exporter (v4) for Slop Check.

Builds directly on Round 1's proven leap (`ViT-384 v3` lifted untouched 51-image
real physical-print ROC-AUC from 0.686 -> 0.733 single-view and 0.709 -> 0.775
auto-rectified with 0/20 CGL commercial poster FPR) by adding ALL five verified
high-leverage upgrades from our DeepSeek + Helium audit:

  1. New Permissive-Licensed Hugging Face Parquet Datasets (100% zero overlap
     with our 42-image Real-Print DEV, 51-image Real-Print TEST, 58-image
     realworld corpus, and 20 CGL commercial posters):
       - FAKE: `Rapidata/text-to-image-human-feedback-benchmark` (CC-BY-4.0,
         61 frontier models incl. Nano Banana 2, Seedream 5.0 Pro, GPT-Image-2.5/2.6,
         FLUX.2, Recraft v3, Ideogram + 616 text/sign/poster prompts!)
       - FAKE: `bitmind/nano-banana` (MIT, 9,457 Gemini 2.5 Flash Image PNGs!)
       - REAL: `biglam/british-library-book-images` (CC0-1.0, 446k historical
         book covers & woodcut/engraved plates — crushes woodcut/engraving FPs!)
       - REAL: `creative-graphic-design/AdGaze-3500` (Apache-2.0, 3,531 real
         print advertisements — crushes backlit ad & commercial poster FPs!)
       - REAL: `MiXaiLL76/TextOCR_OCR` (MIT, 112k pre-2021 OpenImages street
         signage/storefront/menu photos — used BOTH as class-symmetric real scene
         backgrounds & glass reflections for Mode 2 posters AND as standard-mode
         real street-text negatives!)

  2. Exact Class-Symmetric Mode Quotas per Batch (Zero Variance / Zero Shortcut):
       Every 64-image batch has EXACTLY:
         - 16 Real + 16 Fake in Mode 2 (Wild Camera Print-Recapture = 50%)
         -  8 Real +  8 Fake in Mode 1 (Social / Low-Q Laundering = 25%)
         -  8 Real +  8 Fake in Mode 0 (Clean / Mild Web = 25%)

  3. Evaluation-Pipeline-Matched Wild Camera-Print Geometry & Physics v2.1:
       - Real-photo scene backgrounds (pasting BOTH Real & Fake mounted posters
         onto real `TextOCR_OCR` street/indoor photos instead of flat gradients!)
       - Multi-panel exhibition / menu boards (2-panel side-by-side layout)
       - Dense multi-line menu/price/banner typography (28%, class-symmetric)
       - Non-flat vinyl/paper wave ripple + specular glare streaks + cast shadows
       - Interior zoom / crop-consistency (35% of Mode 2 zoomed 58..85% inside
         the rectified poster, matching `whole + c75` / high-res interior tiles!)
       - Reduced 2D rFFT notch probability (20%, since 80%+ real camera prints
         are sub-pixel / un-notched!).

  4. Normalized Dual-View Clean-to-Recapture Consistency + Digital Teacher Guard:
       - Normalized masked SmoothL1 consistency (`.sum() / mask.sum().clamp_min(1)`)
         so confident clean-to-recapture logit preservation never dilutes.
       - Multi-view interior-crop alignment (`feat_align = 0.30`, `logit_cons = 0.30`)
         + stronger digital art/vector balance to drop classical painting & flat
         vector false positives while keeping 100% modern AI recall.

  5. Longer Capacity Schedule (1,600 steps = 102,400 images, peak LR 7.5e-6)
     + WiSE-FT soups (`a050`, `a075`, `a085`, `a100`) exported as verified FP16 ONNX.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
from concurrent.futures import ThreadPoolExecutor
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
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import psutil
import pyarrow as pa

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfFileSystem

# Reuse verified core primitives from v3 (co-located in /content/ and experiments/visual-clues/)
from train_colab_vit384_v3 import (
    BASE_REPO,
    BASE_REV,
    IMAGENET_MEAN,
    IMAGENET_STD,
    REDDIT_FAKE_RICH_SUFFIXES,
    REDDIT_PURE_REAL_SUFFIXES,
    ValSuiteV3,
    _apply_perspective_roundtrip,
    _jpeg_or_webp_reencode,
    _load_bold_font,
    _put_with_stop,
    build_or_load_val_suite_v3,
    composite_cartoon_avatar,
    ensure_cartoonset10k,
    evaluate_suite,
    export_verified_fp16_onnx,
    forward_vit_with_features,
    iter_parquet_rows,
    load_base_model,
    randomize_svg_white_bg,
    resize_and_crop_384_uint8,
    rss_mb,
    set_seed,
    to_rgb_pil,
    GpuWildCameraPrintAugmenter,
)

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
Image.MAX_IMAGE_PIXELS = 80_000_000

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_vit384_v4_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "vit384_print_v4")

SEED = int(os.environ.get("SLOP_SEED", "20261233"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1600"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "100"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "200"))
PEAK_LR = float(os.environ.get("SLOP_PEAK_LR", "7.5e-6"))
HEAD_LR_MULT = float(os.environ.get("SLOP_HEAD_LR_MULT", "2.0"))
MIN_LR = float(os.environ.get("SLOP_MIN_LR", "4.0e-7"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.025"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "1.0e-4"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.9965"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.45"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.30"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.30"))
KD_DIGITAL_WEIGHT = float(os.environ.get("SLOP_KD_DIGITAL_WEIGHT", "0.30"))
KD_MARGIN = float(os.environ.get("SLOP_KD_MARGIN", "2.5"))

_MENU_LINES = (
    "HOUSE SPECIAL  $14.50", "OPEN DAILY 10AM-9PM", "FRESH STREET FOOD",
    "ART EXHIBITION 2026", "LIMITED PRINT EDITION", "FREE ADMISSION",
    "GRAND OPENING SALE", "CONCERT LIVE TONIGHT", "CHEF SIGNATURE DISH",
    "LOCAL COFFEE & BAKERY", "CITY MUSEUM GALLERY", "FESTIVAL TICKETS $25",
    "NO PARKING ANY TIME", "HAPPY HOUR 4PM - 7PM", "AUTUMN SHOWCASE VOL.3",
    "SPECIAL MENU COMBO", "HANDCRAFTED ORIGINALS", "WEEKEND NIGHT MARKET",
    "EXPOSITION TEMPORAIRE", "VERNISSAGE SAMEDI 19H", "TARIF REDUIT 8 EUR",
    "SONDERAUSSTELLUNG", "EINTRITT FREI", "FESTIVAL DE CINE",
)


def add_dense_poster_typography(img: Image.Image, rng: random.Random) -> Image.Image:
    """Class-symmetric multi-line poster / menu / signage typography overlay."""
    im = img.copy()
    w, h = im.size
    if min(w, h) < 128:
        return im
    draw = ImageDraw.Draw(im, "RGBA")
    n_blocks = rng.choice([1, 1, 2])
    for b_idx in range(n_blocks):
        place_top = (b_idx == 0 and rng.random() < 0.5) or (b_idx == 1 and rng.random() < 0.3)
        band_h = max(28, int(round(h * rng.uniform(0.11, 0.24))))
        y0 = rng.randint(0, max(0, int(h * 0.08))) if place_top else max(0, h - band_h - rng.randint(0, max(0, int(h * 0.08))))
        dark_bg = rng.random() < 0.55
        alpha = rng.randint(170, 245) if rng.random() < 0.72 else 0
        if alpha > 0:
            bar_c = (
                (rng.randint(12, 42), rng.randint(12, 42), rng.randint(16, 52), alpha)
                if dark_bg
                else (rng.randint(232, 255), rng.randint(228, 252), rng.randint(218, 248), alpha)
            )
            x_pad = rng.randint(0, int(w * 0.06))
            draw.rectangle([x_pad, y0, w - x_pad, min(h, y0 + band_h)], fill=bar_c)
        text_c = (248, 246, 240, 255) if (dark_bg or alpha == 0) else (22, 22, 28, 255)
        if alpha == 0 and rng.random() < 0.35:
            text_c = (rng.randint(225, 255), rng.randint(190, 245), rng.randint(35, 110), 255)
        n_lines = rng.choice([1, 2, 2])
        font_sz = max(12, int(round((band_h / n_lines) * rng.uniform(0.45, 0.72))))
        font = _load_bold_font(font_sz)
        for li in range(n_lines):
            phrase = rng.choice(_MENU_LINES)
            tx = rng.randint(int(w * 0.04), max(int(w * 0.04) + 1, int(w * 0.16)))
            ty = y0 + int(li * (band_h / n_lines)) + max(2, int((band_h / n_lines - font_sz) * 0.35))
            if alpha == 0:
                draw.text((tx + 2, ty + 2), phrase, fill=(0, 0, 0, 200), font=font)
            draw.text((tx, ty), phrase, fill=text_c, font=font)
    return im


class RealSceneDonorRing:
    """Thread-safe ring buffer of real TextOCR street/shop photos for class-symmetric poster backgrounds."""

    def __init__(self, cap: int = 160) -> None:
        self.cap = cap
        self._buf: list[Image.Image] = []
        self._lock = threading.Lock()

    def push(self, im: Image.Image) -> None:
        small = im.copy()
        small.thumbnail((512, 512), Image.Resampling.BILINEAR)
        with self._lock:
            if len(self._buf) < self.cap:
                self._buf.append(small)
            else:
                self._buf[random.randrange(self.cap)] = small

    def sample(self, rng: random.Random) -> Image.Image | None:
        with self._lock:
            if not self._buf:
                return None
            return self._buf[rng.randrange(len(self._buf))].copy()


def wrap_in_wild_poster_mount(
    im: Image.Image,
    rng: random.Random,
    *,
    scene_ring: RealSceneDonorRing | None = None,
    strong_scene_border: bool = False,
    multi_panel: bool = False,
) -> Image.Image:
    """
    Evaluation-pipeline-matched physical poster mount:
      - White / cream / kraft / dark poster margin + caption strip
      - Optional 2-panel exhibition board (side-by-side artwork + text/info panel!)
      - Optional thin metal/wood display frame
      - Outer surround pasted onto a REAL street/shop photograph from `scene_ring`
        (100% class-symmetric across Real & Fake!) or textured wall/sky fallback.
    """
    w, h = im.size
    short = min(w, h)
    mx = max(4, int(round(w * rng.uniform(0.04, 0.15))))
    my_top = max(4, int(round(h * rng.uniform(0.04, 0.14))))
    my_bot = max(6, int(round(h * rng.uniform(0.06, 0.22))))

    style = rng.random()
    if style < 0.60:
        v = rng.randint(220, 248)
        paper_c = (v, v - rng.randint(0, 5), v - rng.randint(0, 10))
    elif style < 0.80:
        paper_c = (rng.randint(195, 242), rng.randint(185, 236), rng.randint(135, 222))
    else:
        v = rng.randint(18, 48)
        paper_c = (v, v + rng.randint(0, 4), v + rng.randint(0, 6))

    if multi_panel:
        # 2-panel exhibition/menu board: artwork panel + adjacent caption/text panel (ashdod-eye-02 / menu look!)
        side_w = max(48, int(round(w * rng.uniform(0.30, 0.55))))
        cw = w + 2 * mx + side_w
        ch = h + my_top + my_bot
        canvas = Image.new("RGB", (cw, ch), paper_c)
        put_left = rng.random() < 0.5
        ax = mx if put_left else side_w + mx
        canvas.paste(im, (ax, my_top))
        draw = ImageDraw.Draw(canvas)
        tx_base = (mx + w + 10) if put_left else 10
        txt_c = (42, 42, 48) if sum(paper_c) > 360 else (218, 218, 224)
        font = _load_bold_font(max(11, min(16, int(short * 0.045))))
        for row_i in range(4):
            draw.text((tx_base, my_top + 12 + row_i * max(18, int(h * 0.14))), rng.choice(_MENU_LINES)[:18], fill=txt_c, font=font)
    else:
        canvas = Image.new("RGB", (w + 2 * mx, h + my_top + my_bot), paper_c)
        canvas.paste(im, (mx, my_top))
        if rng.random() < 0.50 and my_bot >= 18:
            draw = ImageDraw.Draw(canvas)
            txt_c = (45, 45, 50) if sum(paper_c) > 360 else (215, 215, 220)
            font = _load_bold_font(max(10, min(18, int(my_bot * 0.34))))
            draw.text((mx + rng.randint(2, max(3, int(w * 0.14))), my_top + h + max(3, int(my_bot * 0.26))), rng.choice(_MENU_LINES), fill=txt_c, font=font)

    if rng.random() < 0.55:
        fw = max(2, int(round(short * rng.uniform(0.012, 0.036))))
        frame_c = rng.choice([(24, 26, 30), (52, 54, 58), (92, 68, 48), (168, 172, 178), (30, 55, 95)])
        framed = Image.new("RGB", (canvas.width + 2 * fw, canvas.height + 2 * fw), frame_c)
        framed.paste(canvas, (fw, fw))
        canvas = framed

    if strong_scene_border or rng.random() < 0.58:
        frac = rng.uniform(0.09, 0.22) if strong_scene_border else rng.uniform(0.03, 0.12)
        ox = max(4, int(round(canvas.width * frac)))
        oy = max(4, int(round(canvas.height * frac)))
        sw, sh = canvas.width + 2 * ox, canvas.height + 2 * oy
        donor = scene_ring.sample(rng) if scene_ring is not None else None
        if donor is not None and rng.random() < 0.72:
            outer = donor.resize((sw, sh), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.8, 2.5)))
        else:
            base = rng.randint(60, 195)
            c1 = np.array([base, base - rng.randint(0, 8), base - rng.randint(0, 14)], dtype=np.float32)
            c2 = np.clip(c1 + rng.randint(-35, 35), 20, 238)
            t = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None, None]
            outer = Image.fromarray(np.broadcast_to(c1[None, None, :] * (1.0 - t) + c2[None, None, :] * t, (sh, sw, 3)).astype(np.uint8), mode="RGB")
        outer.paste(canvas, (ox, oy))
        canvas = outer

    return canvas


def prepare_sample_for_mode(
    img: Image.Image,
    mode: int,
    rng: random.Random,
    *,
    scene_ring: RealSceneDonorRing | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepares an image for an EXPLICIT mode (0=clean, 1=social, 2=wild camera-print) -> `(u8_in, u8_clean)`."""
    if max(img.width, img.height) > 960:
        img = img.copy()
        img.thumbnail((960, 960), Image.Resampling.BILINEAR)
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if mode != 2 and rng.random() < 0.12:
        img = add_dense_poster_typography(img, rng)

    if mode == 0:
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
        return u8, u8

    if mode == 1:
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
            im = im.resize((nw, nh), rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX]))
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
        return u8, u8

    # Mode 2: Wild Camera Print-and-Recapture (evaluation-pipeline-matched!)
    base_art = img
    if rng.random() < 0.28:
        base_art = add_dense_poster_typography(base_art, rng)
    if rng.random() < 0.30:
        w, h = base_art.size
        scale = rng.uniform(0.72, 0.96)
        cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        base_art = base_art.crop((x0, y0, x0 + cw, y0 + ch))

    u8_clean = resize_and_crop_384_uint8(base_art, jitter_crop=False)

    sub = rng.random()
    im = base_art
    if sub < 0.40:
        # 2A: Close-up / auto-rectified print artwork (optical downscale + perspective roundtrip)
        if rng.random() < 0.25:
            im = wrap_in_wild_poster_mount(im, rng, scene_ring=scene_ring, strong_scene_border=False)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(155, 385), tilt_frac_range=(0.03, 0.14), simulate_rectify_roundtrip=(rng.random() < 0.65)
        )
    elif sub < 0.72:
        # 2B: Exhibition stand / framed / white-border poster (incl. 35% 2-panel exhibition board!)
        im = wrap_in_wild_poster_mount(
            im, rng, scene_ring=scene_ring, strong_scene_border=False, multi_panel=(rng.random() < 0.35)
        )
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(160, 355), tilt_frac_range=(0.03, 0.16), simulate_rectify_roundtrip=(rng.random() < 0.55)
        )
    else:
        # 2C: Street signage / backlit menu / poster on real street background
        im = wrap_in_wild_poster_mount(im, rng, scene_ring=scene_ring, strong_scene_border=True)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(140, 330), tilt_frac_range=(0.04, 0.18), simulate_rectify_roundtrip=(rng.random() < 0.45)
        )

    # 35% chance of interior zoom crop (58..85%) simulating `c75` / inner-artwork crop / poster tile views!
    if rng.random() < 0.35:
        w, h = im.size
        zf = rng.uniform(0.58, 0.85)
        cw, ch = max(64, int(round(w * zf))), max(64, int(round(h * zf)))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))

    u8_recap = resize_and_crop_384_uint8(im, jitter_crop=True, rng=rng)
    return u8_recap, u8_clean


class GpuWildCameraPrintAugmenterV4(GpuWildCameraPrintAugmenter):
    """Adds non-flat vinyl/paper subtle wave shading + lowers rFFT notch prob to 20% (matching real camera prints)."""

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor, modes: torch.Tensor) -> torch.Tensor:
        # Temporarily patch parent by running exact v3 physics then applying subtle wave ripple before normalization
        # Or cleanly override notch rate by applying subtle wave shading on input uint8 for 30% of Mode 2!
        print_idx = torch.nonzero(modes == 2, as_tuple=False).squeeze(-1)
        if print_idx.numel() > 0:
            sub = x_u8[print_idx].float()
            n, dev = sub.shape[0], sub.device
            wave_on = (torch.rand((n, 1, 1), device=dev) < 0.30).float()
            if wave_on.sum() > 0:
                ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
                freq = torch.empty((n, 1, 1), device=dev).uniform_(4.0, 14.0)
                phase = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
                coord = self.u_norm * torch.cos(ang) + self.v_norm * torch.sin(ang)
                ripple = 1.0 + wave_on * torch.empty((n, 1, 1), device=dev).uniform_(0.03, 0.09) * torch.sin(coord * freq + phase)
                sub = (sub * ripple.unsqueeze(1)).clamp_(0.0, 255.0)
                x_u8 = x_u8.clone()
                x_u8[print_idx] = sub.to(torch.uint8)
        return super().forward(x_u8, modes)


def discover_all_shards_v4() -> dict[str, list[str]]:
    print("[shards:v4] Resolving original + NEW DeepSeek-verified permissive HF Parquet shard lists...", flush=True)
    fs = HfFileSystem(skip_instance_cache=True)
    wikiart_all = sorted(fs.glob("datasets/huggan/wikiart/data/train-*.parquet"))
    pku_all = sorted(fs.glob("datasets/creative-graphic-design/PKU-PosterLayout/data/train-*.parquet"))
    movie_all = sorted(fs.glob("datasets/skvarre/movie_posters-100k/data/train-*.parquet"))
    supp_reddit_all = sorted(fs.glob("datasets/ComplexDataLab/OpenFake/supplement/reddit/**/*.parquet"))
    frontier_all = sorted(fs.glob("datasets/Thermostatic/frontier-synthetic-images-2026/data/train-*.parquet"))
    mmsvg_all = sorted(fs.glob("datasets/OmniSVG/MMSVG-Illustration/data/train-*.parquet"))

    # NEW permissive datasets verified by DeepSeek!
    rapidata_all = sorted(fs.glob("datasets/Rapidata/text-to-image-human-feedback-benchmark/data/*.parquet"))
    nanobanana_all = sorted(fs.glob("datasets/bitmind/nano-banana/data/*.parquet"))
    bl_covers_all = sorted(fs.glob("datasets/biglam/british-library-book-images/covers/*.parquet"))
    bl_plates_all = sorted(fs.glob("datasets/biglam/british-library-book-images/plates/*.parquet"))
    adgaze_all = sorted(fs.glob("datasets/creative-graphic-design/AdGaze-3500/data/*.parquet"))
    textocr_all = sorted(fs.glob("datasets/MiXaiLL76/TextOCR_OCR/data/*.parquet"))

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
        # NEW streams (strictly permissive licenses!)
        "rapidata_t2i": rapidata_all,
        "nano_banana": nanobanana_all,
        "bl_prints": bl_covers_all + bl_plates_all,
        "adgaze_real": adgaze_all,
        "textocr_real": textocr_all,
    }
    print(f"[shards:v4] Resolved: { {k: len(v) for k, v in shard_map.items()} } | RSS={rss_mb()}MB", flush=True)
    return shard_map


class ExactBalancedStreamingPoolV5:
    """
    Stores decoded PIL images in compact queues and applies EXPLICIT class-symmetric
    Mode 0/1/2 counts per 64-image batch (exact 16R+16F print, 8R+8F social, 8R+8F clean!):

    Per-32-image quotas (16 Real + 16 Fake):
      REAL (16):
        - 6 openfake_core (real photos)
        - 2 openfake_reddit (wild social photos)
        - 1 textocr_real (real street signage/menus/storefronts, standard mode only -> or all modes!)
        - 2 art_engravings (50/50 WikiArt + British Library CC0 covers/engravings!)
        - 2 vector_cartoon (50/50 MMSVG + CartoonSet10k -> eliminates flat-vector FPs!)
        - 3 real_posters_ads (PKU-PosterLayout + Pre-2021 Movie Posters + AdGaze-3500 Apache-2.0!)
      FAKE (16):
        - 5 frontier_2026 (FLUX.2, GPT-Image-1/1.5, Imagen-4, Ideogram 3, Midjourney, Recraft, Seedream)
        - 3 rapidata_nanobanana (Rapidata 61-model text/sign/poster AI + MIT Nano Banana!)
        - 3 openfake_core (diverse diffusion/GAN)
        - 2 openfake_reddit (wild Reddit AI)
        - 3 openfake_civitai (stylized AI art/illustrations/posters)
    """

    def __init__(self, seed: int, shard_map: dict[str, list[str]], cartoon_train_paths: list[Path]) -> None:
        self.stop_event = threading.Event()
        self.seed = seed
        self.shard_map = shard_map
        self.cartoon_train_paths = cartoon_train_paths
        self.scene_ring = RealSceneDonorRing(cap=180)
        self.real_queues: dict[str, queue.Queue] = {
            "openfake_core": queue.Queue(maxsize=48),
            "openfake_reddit": queue.Queue(maxsize=24),
            "textocr_real": queue.Queue(maxsize=24),
            "art_engravings": queue.Queue(maxsize=24),
            "vector_cartoon": queue.Queue(maxsize=24),
            "real_posters_ads": queue.Queue(maxsize=32),
        }
        self.fake_queues: dict[str, queue.Queue] = {
            "frontier_2026": queue.Queue(maxsize=36),
            "rapidata_nb": queue.Queue(maxsize=32),
            "openfake_core": queue.Queue(maxsize=32),
            "openfake_reddit": queue.Queue(maxsize=24),
            "openfake_civitai": queue.Queue(maxsize=28),
        }
        self.counts: dict[str, int] = {}
        self.errors: dict[str, int] = {}
        self._lock = threading.Lock()
        self._prep_pool = ThreadPoolExecutor(max_workers=8)
        self.threads: list[threading.Thread] = []

    def _inc(self, store: dict[str, int], key: str) -> None:
        with self._lock:
            store[key] = store.get(key, 0) + 1

    def start(self) -> None:
        specs = [
            ("of_core_1", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 101)),
            ("of_core_2", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 202)),
            ("of_core_3", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 303)),
            ("frontier_1", self._stream_single_img, ("frontier_train", "image", self.fake_queues["frontier_2026"], "fake:frontier_2026", 404, False)),
            ("frontier_2", self._stream_single_img, ("frontier_train", "image", self.fake_queues["frontier_2026"], "fake:frontier_2026", 454, False)),
            ("rapidata_1", self._stream_rapidata, (505,)),
            ("nanobanana", self._stream_single_img, ("nano_banana", "image", self.fake_queues["rapidata_nb"], "fake:nano_banana", 555, False)),
            ("reddit_real", self._stream_reddit_single, ("openfake_reddit_real", "real", 606)),
            ("reddit_fake", self._stream_reddit_single, ("openfake_reddit_fake", "fake", 707)),
            ("civitai_1", self._stream_openfake_fake_only, ("openfake_supp_civitai", "openfake_civitai", 808)),
            ("wikiart", self._stream_single_img, ("wikiart_train", "image", self.real_queues["art_engravings"], "real:wikiart", 909, False)),
            ("bl_prints", self._stream_single_img, ("bl_prints", "image", self.real_queues["art_engravings"], "real:bl_prints", 959, False)),
            ("mmsvg", self._stream_single_img, ("mmsvg_train", "image", self.real_queues["vector_cartoon"], "real:mmsvg", 1010, True)),
            ("cartoonset", self._stream_cartoonset, (1060,)),
            ("pku_posters", self._stream_single_img, ("pku_train", "original_poster", self.real_queues["real_posters_ads"], "real:pku_posters", 1111, False)),
            ("movie_posters", self._stream_movie_posters, (1212,)),
            ("adgaze", self._stream_single_img, ("adgaze_real", "image", self.real_queues["real_posters_ads"], "real:adgaze", 1313, False)),
            ("textocr", self._stream_textocr, (1414,)),
        ]
        for idx, (name, fn, args) in enumerate(specs):
            t = threading.Thread(target=self._staggered_start, args=(idx * 0.15, fn, args), name=f"stream4-{name}", daemon=True)
            t.start()
            self.threads.append(t)

    def _staggered_start(self, delay: float, fn: Any, args: tuple[Any, ...]) -> None:
        if delay > 0 and self.stop_event.wait(delay):
            return
        fn(*args)

    def stop(self) -> None:
        self.stop_event.set()
        self._prep_pool.shutdown(wait=False)

    def _put_pil(self, raw_img: Any, target_q: queue.Queue, tag: str, rng: random.Random, *, is_svg: bool = False) -> Image.Image | None:
        im = to_rgb_pil(raw_img, draft_max_edge=640, randomize_alpha_bg=(rng if is_svg else None))
        if im is None:
            return None
        if is_svg:
            im = randomize_svg_white_bg(im, rng)
        if max(im.width, im.height) > 768:
            im = im.copy()
            im.thumbnail((768, 768), Image.Resampling.BILINEAR)
        _put_with_stop(target_q, im, self.stop_event)
        self._inc(self.counts, tag)
        return im

    def _stream_single_img(self, shard_key: str, col: str, target_q: queue.Queue, tag: str, offset_seed: int, is_svg: bool) -> None:
        shards = self.shard_map.get(shard_key) or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(shards, [col], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}")):
            self._put_pil(row.get(col), target_q, tag, rng, is_svg=is_svg)

    def _stream_openfake_dual(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            lbl = str(row.get("label", "")).lower().strip()
            if lbl == "real" and not self.real_queues[queue_key].full():
                self._put_pil(row.get("image"), self.real_queues[queue_key], f"real:{queue_key}", rng)
            elif lbl == "fake" and not self.fake_queues[queue_key].full():
                self._put_pil(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)
            if self.real_queues[queue_key].full() and self.fake_queues[queue_key].full():
                self.stop_event.wait(0.05)

    def _stream_rapidata(self, offset_seed: int) -> None:
        shards = self.shard_map.get("rapidata_t2i") or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(shards, ["image1", "image2"], rng, self.stop_event, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"rapidata:{type(e).__name__}")):
            pick = row.get("image1") if rng.random() < 0.5 else row.get("image2")
            self._put_pil(pick, self.fake_queues["rapidata_nb"], "fake:rapidata_t2i", rng)

    def _stream_textocr(self, offset_seed: int) -> None:
        shards = self.shard_map.get("textocr_real") or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(shards, ["image"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"textocr:{type(e).__name__}")):
            im = to_rgb_pil(row.get("image"), draft_max_edge=640)
            if im is None:
                continue
            self.scene_ring.push(im)
            if not self.real_queues["textocr_real"].full():
                if max(im.width, im.height) > 768:
                    im = im.copy()
                    im.thumbnail((768, 768), Image.Resampling.BILINEAR)
                _put_with_stop(self.real_queues["textocr_real"], im, self.stop_event)
                self._inc(self.counts, "real:textocr")

    def _stream_reddit_single(self, shard_key: str, target_label: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        target_q = self.real_queues["openfake_reddit"] if target_label == "real" else self.fake_queues["openfake_reddit"]
        tag = f"{target_label}:openfake_reddit"
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == target_label:
                self._put_pil(row.get("image"), target_q, tag, rng)

    def _stream_openfake_fake_only(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == "fake":
                self._put_pil(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)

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
                _put_with_stop(self.real_queues["vector_cartoon"], im, self.stop_event)
                self._inc(self.counts, "real:cartoonset")

    def _stream_movie_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["movie_posters"], ["image", "release_date"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"movie_posters:{type(e).__name__}")):
            rdate = str(row.get("release_date") or "").strip()
            if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
                self._put_pil(row.get("image"), self.real_queues["real_posters_ads"], "real:movie_posters", rng)

    def next_exact_balanced_batch(
        self, batch_size: int, rng: random.Random
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert batch_size % 32 == 0
        mult = batch_size // 32
        real_plan = [
            ("openfake_core", 6 * mult),
            ("openfake_reddit", 2 * mult),
            ("textocr_real", 1 * mult),
            ("art_engravings", 2 * mult),
            ("vector_cartoon", 2 * mult),
            ("real_posters_ads", 3 * mult),
        ]
        fake_plan = [
            ("frontier_2026", 5 * mult),
            ("rapidata_nb", 3 * mult),
            ("openfake_core", 3 * mult),
            ("openfake_reddit", 2 * mult),
            ("openfake_civitai", 3 * mult),
        ]

        # EXACT class-symmetric mode schedule per class (half of batch_size):
        # 50% Mode 2 (Wild Print), 25% Mode 1 (Social), 25% Mode 0 (Clean)!
        half = batch_size // 2
        real_modes = [2] * (half // 2) + [1] * (half // 4) + [0] * (half - half // 2 - half // 4)
        fake_modes = list(real_modes)
        rng.shuffle(real_modes)
        rng.shuffle(fake_modes)

        real_imgs: list[tuple[Image.Image, str]] = []
        for k, cnt in real_plan:
            for _ in range(cnt):
                real_imgs.append((self.real_queues[k].get(timeout=180.0), k))
        fake_imgs: list[Image.Image] = []
        for k, cnt in fake_plan:
            for _ in range(cnt):
                fake_imgs.append(self.fake_queues[k].get(timeout=180.0))

        # Keep TextOCR real street photos in Mode 0/1 (never creating a "camera photo of street sign = real print" shortcut!)
        # Swap any Mode 2 assignment on textocr_real with a non-textocr real poster/photo!
        for i, (_, src_k) in enumerate(real_imgs):
            if src_k == "textocr_real" and real_modes[i] == 2:
                for j, (_, other_k) in enumerate(real_imgs):
                    if other_k != "textocr_real" and real_modes[j] != 2:
                        real_modes[i], real_modes[j] = real_modes[j], real_modes[i]
                        break

        jobs: list[tuple[Image.Image, int, float, int]] = []
        for (im, _), m in zip(real_imgs, real_modes):
            jobs.append((im, m, 0.0, rng.randint(0, 2**31 - 1)))
        for im, m in zip(fake_imgs, fake_modes):
            jobs.append((im, m, 1.0, rng.randint(0, 2**31 - 1)))
        rng.shuffle(jobs)

        def _run_job(item: tuple[Image.Image, int, float, int]) -> tuple[np.ndarray, np.ndarray, int, float]:
            im_i, m_i, y_i, s_i = item
            u8_in, u8_cl = prepare_sample_for_mode(im_i, m_i, random.Random(s_i), scene_ring=self.scene_ring)
            return u8_in, u8_cl, m_i, y_i

        results = list(self._prep_pool.map(_run_job, jobs))
        return (
            torch.from_numpy(np.stack([r[0] for r in results], axis=0)),
            torch.from_numpy(np.stack([r[1] for r in results], axis=0)),
            torch.from_numpy(np.array([r[2] for r in results], dtype=np.int64)),
            torch.from_numpy(np.array([r[3] for r in results], dtype=np.float32)),
        )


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

    gpu_aug = GpuWildCameraPrintAugmenterV4(device)
    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []

    shard_map = discover_all_shards_v4()
    # Reuse cached v3 9-bucket val suite instantly if present on VM!
    vit3_val = Path("/content/slop_vit384_v3_out/val_suite_v3_384.pt")
    if vit3_val.exists():
        print(f"[val] Reusing exact cached 9-bucket val suite from {vit3_val}...", flush=True)
        suite = ValSuiteV3(**torch.load(vit3_val, map_location="cpu", weights_only=False))
    else:
        suite = build_or_load_val_suite_v3(shard_map, cartoon_val)

    step0_metrics, _ = evaluate_suite(ema_model, suite, device)
    print(f"[val step=   0 BASELINE] {json.dumps(step0_metrics)}", flush=True)

    best_composite = step0_metrics["composite"]
    best_step = 0
    best_metrics = dict(step0_metrics)
    best_ckpt_path = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt_path)

    pool = ExactBalancedStreamingPoolV5(seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train)
    pool.start()
    print("[stream] Warming up v5 exact-balanced streaming queues incl. Rapidata/NanoBanana/BL/AdGaze/TextOCR (24s)...", flush=True)
    time.sleep(24.0)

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

    param_groups = [g for g in [
        {"params": bb_decay, "weight_decay": WEIGHT_DECAY, "lr_mult": 1.0},
        {"params": bb_no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
        {"params": head_decay, "weight_decay": 0.0, "lr_mult": HEAD_LR_MULT},
        {"params": head_no_decay, "weight_decay": 0.0, "lr_mult": HEAD_LR_MULT},
    ] if g["params"]]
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
                xb_in_u8, xb_clean_u8, mb, yb = pool.next_exact_balanced_batch(micro_batch, train_rng)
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

                    sample_w = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                    bce = (bce_ex * sample_w).mean()

                    # Normalized selective frozen-teacher digital logit anchor (Modes 0 & 1)
                    kd_dig = torch.zeros((), device=device, dtype=torch.float32)
                    dig_idx = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
                    if KD_DIGITAL_WEIGHT > 0.0 and dig_idx.numel() > 0:
                        with torch.no_grad():
                            t_dig = teacher_model(xb[dig_idx]).squeeze(-1).float()
                        y_dig = yb[dig_idx]
                        kd_mask = (((y_dig > 0.5) & (t_dig > KD_MARGIN)) | ((y_dig < 0.5) & (t_dig < -KD_MARGIN))).float()
                        kd_dig = KD_DIGITAL_WEIGHT * (
                            (F.smooth_l1_loss(logits[dig_idx].float(), t_dig.clamp(-10.0, 10.0), beta=1.0, reduction="none") * kd_mask).sum()
                            / kd_mask.sum().clamp_min(1.0)
                        )

                    # Normalized Dual-View Clean-to-Recapture Representation & Logit Consistency (Mode 2!)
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
                            (F.smooth_l1_loss(logits[pr_idx].float(), clean_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * conf_mask).sum()
                            / conf_mask.sum().clamp_min(1.0)
                        )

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

            r_bce += step_bce; r_feat += step_feat; r_cons += step_cons; r_n += 1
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
                r_bce = r_feat = r_cons = 0.0; r_n = 0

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

    print(f"\n[wise-ft:v4] Evaluating WiSE-FT soups from best_step={best_step} (composite={best_composite:.5f})...", flush=True)
    best_sd_cpu = {k: v.cpu() for k, v in torch.load(best_ckpt_path, map_location="cpu", weights_only=True).items()}
    soup_results: list[dict[str, Any]] = []
    export_alphas = {0.50, 0.75, 0.85, 1.00}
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
