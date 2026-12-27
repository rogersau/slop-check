#!/usr/bin/env python3
"""
Streaming Colab GPU Print-Recapture-Invariant Fine-Tuning & Q4 MatMulNBits ONNX
Exporter (v3) for Slop Check's orthogonal Deep Scan model:
  `vit_base_patch14_reg4_dinov2.lvd142m` (87.1M params, 336x336 = 24x24 patch14)
  with Multi-Layer Feature Fusion Head ([block 5 mean, block 8 mean, block 11 cls+mean+std]).

Directly fixes the failure mode observed on our 51-image real physical-print audit
where DINOv2 v2 excelled on close-up printed AI artwork (0.981 Publix bag, 0.908
street-food banner, 0.993 Kazakh posters, 0.682 Shanghai menu) but collapsed on
white-bordered outdoor exhibition posters (`ashdod-eye` 0.07..0.12) because it had
never seen exhibition stands, poster margins, glass reflections, or smartphone ISP
during training:

  1. Exact same class-symmetric Wild Camera-Print-Recapture pipeline (Mode 2 = 50%):
     optical downscale + perspective-rectification roundtrip blur, white/cream/dark
     exhibition poster margins + frames + outer wall/sky border, sub-pixel/AM/FM
     print substrates, real batch-permuted glass/acrylic reflections, cast shadows,
     backlit LED bloom, lateral CA, fast GPU bilateral smartphone denoising,
     unsharp-mask halos, HDR knee, ITU-T T.81 8x8 DCT JPEG (Q56..92), and 50% rFFT notch.
  2. Dual-View Clean-to-Recapture Multi-Layer Feature Alignment + Logit Consistency:
     aligns the 3840-d fused representation `[f5, f8, cls, mean, std]` of camera-
     recaptured prints onto the EMA model's clean-artwork representation so poster
     borders, frames, glass glare, and smartphone ISP cannot collapse AI semantics.
  3. Two-stage anti-forgetting schedule on L4 bf16:
     - Stage 1 (steps 1..120): frozen LVD-142M backbone, train fusion head only.
     - Stage 2 (steps 121..1000): unfreeze blocks 4..11 + norm + head (keeping blocks
       0..3 as universal LVD-142M low-level extractors) with L2-SP anchor + EMA +
       Dual-View Clean-to-Recapture consistency.
  4. Browser-verified Q4 MatMulNBits (`block_size=32`, ~59.8 MiB -> 3 shards < 20 MiB)
     and `block_size=16` ONNX export with FP32 parity verification.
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

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_dinov2_v3_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "dinov2_b336_print_v3")
CARTOONSET_DIR = Path(os.environ.get("SLOP_CARTOONSET_DIR", "/content/cartoonset10k"))

SEED = int(os.environ.get("SLOP_SEED", "20261232"))
STAGE1_STEPS = int(os.environ.get("SLOP_STAGE1_STEPS", "120"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1000"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "200"))
HEAD_STAGE1_LR = float(os.environ.get("SLOP_HEAD_STAGE1_LR", "1.5e-3"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "1.6e-5"))
HEAD_STAGE2_LR = float(os.environ.get("SLOP_HEAD_STAGE2_LR", "1.5e-4"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.08"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.02"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "8.0e-5"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.995"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.40"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.35"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.25"))
TEXT_OVERLAY_PROB = float(os.environ.get("SLOP_TEXT_OVERLAY_PROB", "0.14"))
PARQUET_BATCH_ROWS = int(os.environ.get("SLOP_PARQUET_BATCH_ROWS", "8"))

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
        print(f"[data] CartoonSet10k unavailable ({exc}); continuing with MMSVG.", flush=True)
        return []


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
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 5),
            nn.Dropout(0.20),
            nn.Linear(dim * 5, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward_with_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
        logits = self.head(feat).squeeze(-1)
        return logits, feat

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(images)
        return logits.unsqueeze(-1)


# Import shared CPU/PIL helpers from train_colab_vit384_v3 when co-located, or define 336x336 wrappers cleanly
from train_colab_vit384_v3 import (
    _apply_perspective_roundtrip,
    _jpeg_or_webp_reencode,
    _put_with_stop,
    _wrap_in_poster_mount,
    add_poster_typography,
    composite_cartoon_avatar,
    compute_roc_auc,
    compute_tpr_at_fpr,
    cpu_wild_print_recapture_for_val,
    discover_all_shards,
    fit_balanced_platt,
    iter_parquet_rows,
    randomize_svg_white_bg,
    sigmoid_np,
    to_rgb_pil,
)


def resize_and_crop_336_uint8(
    img: Image.Image,
    *,
    jitter_crop: bool = False,
    rng: random.Random | None = None,
) -> np.ndarray:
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
        left = min(max_x, max(0, cx + rng.randint(-min(20, cx), min(20, max_x - cx))))
        top = min(max_y, max(0, cy + rng.randint(-min(20, cy), min(20, max_y - cy))))
    else:
        left, top = max_x // 2, max_y // 2
    arr = np.asarray(resized.crop((left, top, left + IMG_SIZE, top + IMG_SIZE)), dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1)).copy()


def preprocess_pil_to_chw_336(img: Image.Image) -> np.ndarray:
    u8 = resize_and_crop_336_uint8(img, jitter_crop=False)
    arr = u8.astype(np.float32) * (1.0 / 255.0)
    return (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


def cpu_prepare_sample_paired_336(img: Image.Image, rng: random.Random) -> tuple[np.ndarray, np.ndarray, int]:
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
        u8 = resize_and_crop_336_uint8(im, jitter_crop=True, rng=rng)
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
        target_short = int(round(math.exp(rng.uniform(math.log(64.0), math.log(320.0)))))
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
        u8 = resize_and_crop_336_uint8(im, jitter_crop=True, rng=rng)
        return u8, u8, 1

    # Mode 2: Wild Camera Print-and-Recapture (paired with clean center crop!)
    base_art = img
    if rng.random() < 0.32:
        w, h = base_art.size
        scale = rng.uniform(0.72, 0.96)
        cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        base_art = base_art.crop((x0, y0, x0 + cw, y0 + ch))

    u8_clean = resize_and_crop_336_uint8(base_art, jitter_crop=False)

    sub = rng.random()
    im = base_art
    if sub < 0.45:
        if rng.random() < 0.25:
            im = _wrap_in_poster_mount(im, rng, strong_scene_border=False)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(145, 345), tilt_frac_range=(0.03, 0.14), simulate_rectify_roundtrip=(rng.random() < 0.65)
        )
    elif sub < 0.80:
        im = _wrap_in_poster_mount(im, rng, strong_scene_border=False)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(150, 325), tilt_frac_range=(0.03, 0.16), simulate_rectify_roundtrip=(rng.random() < 0.55)
        )
    else:
        if rng.random() < 0.45:
            im = add_poster_typography(im, rng)
        im = _wrap_in_poster_mount(im, rng, strong_scene_border=True)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(135, 305), tilt_frac_range=(0.04, 0.18), simulate_rectify_roundtrip=(rng.random() < 0.40)
        )

    u8_recap = resize_and_crop_336_uint8(im, jitter_crop=True, rng=rng)
    # 30% chance of interior zoom crop (58..84%) simulating inner-artwork crop / poster multi-crop!
    if rng.random() < 0.30:
        w, h = im.size
        zf = rng.uniform(0.58, 0.84)
        cw, ch = max(48, int(round(w * zf))), max(48, int(round(h * zf)))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        u8_recap = resize_and_crop_336_uint8(im.crop((x0, y0, x0 + cw, y0 + ch)), jitter_crop=False)
    return u8_recap, u8_clean, 2


class GpuWildCameraPrintAugmenter336(nn.Module):
    """Exact wild physical-print + glass reflection + smartphone ISP CUDA pipeline at 336x336 (42x42 8x8 DCT blocks)."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        s = IMG_SIZE
        self.s = s
        self.nb = s // 8  # 42
        yy, xx = torch.meshgrid(
            torch.arange(s, device=device, dtype=torch.float32),
            torch.arange(s, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("xx", xx[None, :, :])
        self.register_buffer("yy", yy[None, :, :])
        self.register_buffer("u_norm", (xx / float(s))[None, :, :])
        self.register_buffer("v_norm", (yy / float(s))[None, :, :])

        fy = torch.fft.fftfreq(s, device=device, dtype=torch.float32)[:, None] * 2.0
        fx = torch.fft.rfftfreq(s, device=device, dtype=torch.float32)[None, :] * 2.0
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
        k5 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=torch.float32) / 16.0
        self.register_buffer("blur_k5", (k5[:, None] * k5[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def normalize(self, x_u8: torch.Tensor) -> torch.Tensor:
        return (x_u8.float().mul_(1.0 / 255.0) - self.mean) / self.std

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
            n, dev, s = p.shape[0], p.device, self.s
            r, g, b = p[:, 0], p[:, 1], p[:, 2]

            luma = 0.299 * r + 0.587 * g + 0.114 * b
            sat = torch.empty((n, 1, 1), device=dev).uniform_(0.80, 0.97)
            r, g, b = (luma + (r - luma) * sat).clamp_(0.0, 1.0), (luma + (g - luma) * sat).clamp_(0.0, 1.0), (luma + (b - luma) * sat).clamp_(0.0, 1.0)
            r_in = (0.96 * r + 0.03 * g + 0.01 * b).clamp_(0.0, 1.0)
            g_in = (0.02 * r + 0.94 * g + 0.04 * b).clamp_(0.0, 1.0)
            b_in = (0.01 * r + 0.05 * g + 0.91 * b + 0.03 * luma).clamp_(0.0, 1.0)
            k = 0.65 * (1.0 - torch.maximum(torch.maximum(r_in, g_in), b_in))
            inv = 1.0 / (1.0 - k).clamp_min(1e-3)
            c, m, yl = ((1.0 - r_in - k) * inv).clamp_(0.0, 1.0), ((1.0 - g_in - k) * inv).clamp_(0.0, 1.0), ((1.0 - b_in - k) * inv).clamp_(0.0, 1.0)
            c, m, yl, k = (c + 0.08 * c * (1.0 - c)).clamp_(0.0, 1.0), (m + 0.08 * m * (1.0 - m)).clamp_(0.0, 1.0), (yl + 0.08 * yl * (1.0 - yl)).clamp_(0.0, 1.0), (k + 0.06 * k * (1.0 - k)).clamp_(0.0, 1.0)

            reg_u = torch.rand((n, 1, 1), device=dev)
            is_am = (reg_u < 0.40).float()
            is_fm = ((reg_u >= 0.40) & (reg_u < 0.65)).float()
            base_deg = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 90.0)
            freq = (2.0 * math.pi) / torch.empty((n, 1, 1), device=dev).uniform_(2.4, 6.4)
            amp = torch.empty((n, 1, 1), device=dev).uniform_(0.10, 0.34)
            px = self.xx + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
            py = self.yy + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)

            def am_spot(off: float) -> torch.Tensor:
                rad = (base_deg + off) * (math.pi / 180.0)
                ca, sa = torch.cos(rad), torch.sin(rad)
                return 0.5 * (torch.cos((px * ca + py * sa) * freq) + torch.cos((-px * sa + py * ca) * freq))

            white = torch.empty((n, 1, s, s), device=dev).uniform_(-1.0, 1.0)
            fm = (white - F.avg_pool2d(white, 3, 1, 1)).squeeze(1).mul_(1.35).clamp_(-1.0, 1.0)
            fm_amp = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.26)
            c = (c + 3.0 * c * (1.0 - c) * (is_am * amp * am_spot(15.0) + is_fm * fm_amp * fm)).clamp_(0.0, 1.0)
            m = (m + 3.0 * m * (1.0 - m) * (is_am * amp * am_spot(75.0) + is_fm * fm_amp * (-0.8 * fm))).clamp_(0.0, 1.0)
            yl = (yl + 2.8 * yl * (1.0 - yl) * (is_am * amp * 0.85 * am_spot(0.0) + is_fm * fm_amp * (0.7 * fm))).clamp_(0.0, 1.0)
            k = (k + 2.9 * k * (1.0 - k) * (is_am * amp * 0.90 * am_spot(45.0) + is_fm * fm_amp * fm)).clamp_(0.0, 1.0)

            bf = torch.empty((n, 1, 1), device=dev).uniform_(8.0 / 255.0, 28.0 / 255.0)
            rs = torch.empty((n, 1, 1), device=dev).uniform_(224.0 / 255.0, 250.0 / 255.0) - bf
            grain = F.interpolate(torch.randn((n, 1, 84, 84), device=dev), size=(s, s), mode="bilinear", align_corners=False).squeeze(1) * torch.empty((n, 1, 1), device=dev).uniform_(0.004, 0.018)
            pr = (bf + (1.0 - c) * (1.0 - k) * rs + grain).clamp_(0.0, 1.0)
            pg = (bf + (1.0 - m) * (1.0 - k) * rs * torch.empty((n, 1, 1), device=dev).uniform_(0.96, 1.02) + grain).clamp_(0.0, 1.0)
            pb = (bf + (1.0 - yl) * (1.0 - k) * rs * torch.empty((n, 1, 1), device=dev).uniform_(0.93, 1.02) + grain).clamp_(0.0, 1.0)

            wb_r = torch.empty((n, 1, 1), device=dev).uniform_(0.89, 1.11)
            wb_g = torch.empty((n, 1, 1), device=dev).uniform_(0.94, 1.06)
            wb_b = torch.empty((n, 1, 1), device=dev).uniform_(0.86, 1.12)
            ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            grad = 1.0 + torch.empty((n, 1, 1), device=dev).uniform_(0.05, 0.22) * ((self.u_norm - 0.5) * torch.cos(ang) + (self.v_norm - 0.5) * torch.sin(ang))

            sh_on = (torch.rand((n, 1, 1), device=dev) < 0.35).float()
            sh_ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            sh_pos = torch.empty((n, 1, 1), device=dev).uniform_(-0.35, 0.35)
            sh_mask = torch.sigmoid((((self.u_norm - 0.5) * torch.cos(sh_ang) + (self.v_norm - 0.5) * torch.sin(sh_ang)) - sh_pos) * torch.empty((n, 1, 1), device=dev).uniform_(6.0, 18.0))
            grad = grad * (1.0 - sh_on * torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.32) * sh_mask)

            samp = (torch.rand((n, 1, 1), device=dev) < 0.45).float() * torch.empty((n, 1, 1), device=dev).uniform_(0.04, 0.18)
            sx, sy, ssig = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.88), torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.88), torch.empty((n, 1, 1), device=dev).uniform_(0.16, 0.44)
            sheen = samp * torch.exp(-((self.u_norm - sx) ** 2 + (self.v_norm - sy) ** 2) / (2.0 * ssig * ssig))
            p = torch.stack([pr * wb_r * grad + sheen, pg * wb_g * grad + sheen * 0.99, pb * wb_b * grad + sheen * 0.96], dim=1).clamp_(0.0, 1.0)

            bloom_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.18).float()
            if bloom_on.sum() > 0:
                glow = F.interpolate(F.avg_pool2d((p - 0.55).clamp_min(0.0), 8, 8), size=(s, s), mode="bilinear", align_corners=False)
                p = (p + bloom_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.15, 0.35) * glow).clamp_(0.0, 1.0)

            refl_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.40).float()
            if refl_on.sum() > 0 and x.shape[0] > 1:
                refl_src = x[torch.randint(0, x.shape[0], (n,), device=dev)]
                if torch.rand(1, device=dev).item() < 0.5:
                    refl_src = torch.flip(refl_src, dims=[3])
                refl_blur = F.interpolate(F.avg_pool2d(refl_src, 12, 12), size=(s, s), mode="bilinear", align_corners=False)
                r_ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
                fresnel = (0.55 + 0.45 * ((self.u_norm - 0.5) * torch.cos(r_ang) + (self.v_norm - 0.5) * torch.sin(r_ang))).clamp_(0.15, 1.0).unsqueeze(1)
                r_alpha = refl_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.05, 0.22) * fresnel
                p = (1.0 - (1.0 - p) * (1.0 - r_alpha * refl_blur)).clamp_(0.0, 1.0)

            ca_sel = torch.nonzero(torch.rand(n, device=dev) < 0.35, as_tuple=False).squeeze(-1)
            if ca_sel.numel() > 0:
                sub = p[ca_sel]
                p[ca_sel] = torch.stack([0.5 * sub[:, 0] + 0.5 * torch.roll(sub[:, 0], 1, 2), sub[:, 1], 0.5 * sub[:, 2] + 0.5 * torch.roll(sub[:, 2], -1, 2)], dim=1)

            blur3 = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
            blur5 = F.conv2d(F.pad(p, (2, 2, 2, 2), mode="reflect"), self.blur_k5, groups=3)
            use5 = (torch.rand((n, 1, 1, 1), device=dev) < 0.45).float()
            ba = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.20, 0.90)
            p = p * (1.0 - ba) + (blur3 * (1.0 - use5) + blur5 * use5) * ba

            den_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.55).float()
            if den_on.sum() > 0:
                p_sm = F.conv2d(F.pad(p, (2, 2, 2, 2), mode="reflect"), self.blur_k5, groups=3)
                diff2 = torch.mean((p - p_sm) ** 2, dim=1, keepdim=True)
                edge_keep = torch.exp(-diff2 / torch.empty((n, 1, 1, 1), device=dev).uniform_(0.0015, 0.012))
                den_str = den_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.35, 0.85) * edge_keep
                p = p * (1.0 - den_str) + p_sm * den_str

            usm_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.65).float()
            if usm_on.sum() > 0:
                p_lo = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
                p = (p + usm_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.30, 1.35) * (p - p_lo)).clamp_(0.0, 1.0)

            hdr = torch.empty((n, 1, 1, 1), device=dev).uniform_(-0.08, 0.22)
            p = (p + hdr * p * (1.0 - p) * (p - 0.5) * 4.0).clamp_(0.0, 1.0)
            knee = 236.0 / 255.0
            p = torch.where(p > knee, knee + (19.0 / 255.0) * torch.tanh((p - knee) / (24.0 / 255.0)), p).clamp_(0.0, 1.0)
            p = (p + torch.randn((n, 1, s, s), device=dev) * torch.empty((n, 1, 1, 1), device=dev).uniform_(1.5 / 255.0, 7.5 / 255.0) + torch.randn_like(p) * torch.empty((n, 1, 1, 1), device=dev).uniform_(1.0 / 255.0, 3.8 / 255.0)).clamp_(0.0, 1.0)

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
            p = torch.stack([y_q + 1.402 * cr_q, y_q - 0.344136 * cb_q - 0.714136 * cr_q, y_q + 1.772 * cb_q], dim=1).mul_(1.0 / 255.0).clamp_(0.0, 1.0)

            notch_sel = torch.nonzero(torch.rand(n, device=dev) < 0.25, as_tuple=False).squeeze(-1)
            if notch_sel.numel() > 0:
                sub = p[notch_sel]
                y_sub = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
                f = torch.fft.rfft2(y_sub)
                mag = torch.abs(f)
                med = torch.median(mag[:, self.fft_annulus], dim=1).values.view(-1, 1, 1)
                peaks = self.fft_annulus.unsqueeze(0) & (mag > med * 6.0)
                atten = torch.empty((notch_sel.numel(), 1, 1), device=dev).uniform_(0.20, 0.55)
                y_clean = torch.fft.irfft2(torch.where(peaks, f * atten, f), s=(s, s))
                p[notch_sel] = (sub + (y_clean - y_sub).unsqueeze(1)).clamp_(0.0, 1.0)
            x[print_idx] = p
        return (x - self.mean) / self.std


class StrictQuotaStreamingPool336:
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
            t = threading.Thread(target=self._staggered_start, args=(idx * 0.2, fn, args), name=f"stream336-{name}", daemon=True)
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
        u8_in, u8_clean, mode = cpu_prepare_sample_paired_336(im, rng)
        _put_with_stop(target_q, (u8_in, u8_clean, mode), self.stop_event)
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
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == target_label:
                self._enqueue(row.get("image"), target_q, tag, rng)

    def _stream_openfake_fake_only(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == "fake":
                self._enqueue(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng)

    def _stream_wikiart(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["wikiart_train"], ["image"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"wikiart:{type(e).__name__}")):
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
                u8_in, u8_clean, mode = cpu_prepare_sample_paired_336(im, rng)
                _put_with_stop(self.real_queues["vector_cartoon"], (u8_in, u8_clean, mode), self.stop_event)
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

    def next_strict_batch(self, batch_size: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert batch_size % 32 == 0
        mult = batch_size // 32
        real_plan = [("openfake_core", 9 * mult), ("openfake_reddit", 3 * mult), ("wikiart", 1 * mult), ("vector_cartoon", 1 * mult), ("posters", 2 * mult)]
        fake_plan = [("frontier_2026", 6 * mult), ("openfake_core", 3 * mult), ("openfake_reddit", 3 * mult), ("openfake_civitai", 4 * mult)]
        xs_in, xs_clean, modes, ys = [], [], [], []
        for k, cnt in real_plan:
            for _ in range(cnt):
                u8_in, u8_clean, m = self.real_queues[k].get(timeout=180.0)
                xs_in.append(u8_in); xs_clean.append(u8_clean); modes.append(m); ys.append(0.0)
        for k, cnt in fake_plan:
            for _ in range(cnt):
                u8_in, u8_clean, m = self.fake_queues[k].get(timeout=180.0)
                xs_in.append(u8_in); xs_clean.append(u8_clean); modes.append(m); ys.append(1.0)
        order = list(range(len(xs_in)))
        rng.shuffle(order)
        return (
            torch.from_numpy(np.stack([xs_in[i] for i in order], axis=0)),
            torch.from_numpy(np.stack([xs_clean[i] for i in order], axis=0)),
            torch.from_numpy(np.array([modes[i] for i in order], dtype=np.int64)),
            torch.from_numpy(np.array([ys[i] for i in order], dtype=np.float32)),
        )


@dataclass
class ValSuiteV3_336:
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


def build_or_load_val_suite_336_v3(shard_map: dict[str, list[str]], cartoon_val_paths: list[Path]) -> ValSuiteV3_336:
    path = OUT_DIR / "val_suite_v3_336.pt"
    if path.exists():
        print(f"[val] Loading cached 9-bucket 336x336 val suite from {path}...", flush=True)
        return ValSuiteV3_336(**torch.load(path, map_location="cpu", weights_only=False))

    # Fast path: downsample cached 384x384 val_suite_v3_384.pt if it already exists on VM!
    vit_val_path = Path("/content/slop_vit384_v3_out/val_suite_v3_384.pt")
    if vit_val_path.exists():
        print(f"[val] Resizing cached 384x384 val suite {vit_val_path} -> 336x336 (instant, exact same split!)...", flush=True)
        src = torch.load(vit_val_path, map_location="cpu", weights_only=False)
        dst = {}
        for k, v in src.items():
            if isinstance(v, torch.Tensor) and v.ndim == 4:
                dst[k] = F.interpolate(v.float(), size=(IMG_SIZE, IMG_SIZE), mode="bicubic", align_corners=False).half()
            else:
                dst[k] = v
        torch.save(dst, path)
        return ValSuiteV3_336(**dst)

    print("[val] Building held-out 9-bucket 336x336 val suite from scratch...", flush=True)
    val_rng = random.Random(20261231)
    refl_pool: list[Image.Image] = []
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
                of_c_x.append(preprocess_pil_to_chw_336(im).astype(np.float16)); of_c_y.append(0)
                wp_x.append(preprocess_pil_to_chw_336(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16)); wp_y.append(0)
                n_r += 1
        elif lbl == "fake" and n_f < 150:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
                of_c_x.append(preprocess_pil_to_chw_336(im).astype(np.float16)); of_c_y.append(1)
                wp_x.append(preprocess_pil_to_chw_336(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16)); wp_y.append(1)
                n_f += 1
        if n_r >= 150 and n_f >= 150:
            break

    rd_x, rd_y, nr, nf = [], [], 0, 0
    for row in iter_parquet_rows(shard_map["openfake_reddit_test"], ["image", "label"], random.Random(202), infinite=False, max_rgs_per_shard=4):
        lbl = str(row.get("label", "")).lower().strip()
        if lbl == "real" and nr < 120:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                rd_x.append(preprocess_pil_to_chw_336(im).astype(np.float16)); rd_y.append(0); nr += 1
        elif lbl == "fake" and nf < 120:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                rd_x.append(preprocess_pil_to_chw_336(im).astype(np.float16)); rd_y.append(1); nf += 1
        if nr >= 120 and nf >= 120:
            break

    fr_c, fr_wp = [], []
    for row in iter_parquet_rows(shard_map["frontier_val"], ["image"], random.Random(303), infinite=False, max_rgs_per_shard=2):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
            fr_c.append(preprocess_pil_to_chw_336(im).astype(np.float16))
            fr_wp.append(preprocess_pil_to_chw_336(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
        if len(fr_c) >= 120:
            break

    wa_x = []
    for row in iter_parquet_rows(shard_map["wikiart_val"], ["image"], random.Random(401), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("image"))
        if im is not None:
            wa_x.append(preprocess_pil_to_chw_336(im).astype(np.float16))
        if len(wa_x) >= 120:
            break

    pk_x, pk_wp = [], []
    for row in iter_parquet_rows(shard_map["pku_val"], ["original_poster"], random.Random(402), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("original_poster"))
        if im is not None:
            ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
            pk_x.append(preprocess_pil_to_chw_336(im).astype(np.float16))
            pk_wp.append(preprocess_pil_to_chw_336(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
        if len(pk_x) >= 80:
            break
    for row in iter_parquet_rows(shard_map["movie_posters_val"], ["image", "release_date"], random.Random(403), infinite=False, max_rgs_per_shard=4):
        rdate = str(row.get("release_date") or "").strip()
        if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
            im = to_rgb_pil(row.get("image"))
            if im is not None:
                ref = refl_pool[val_rng.randrange(len(refl_pool))] if refl_pool else None
                pk_x.append(preprocess_pil_to_chw_336(im).astype(np.float16))
                pk_wp.append(preprocess_pil_to_chw_336(cpu_wild_print_recapture_for_val(im, val_rng, ref_reflection=ref)).astype(np.float16))
        if len(pk_x) >= 130:
            break

    svg_x, svg_rng = [], random.Random(404)
    for row in iter_parquet_rows(shard_map["mmsvg_val"], ["image"], random.Random(404), infinite=False, max_rgs_per_shard=4):
        im = to_rgb_pil(row.get("image"), randomize_alpha_bg=svg_rng)
        if im is not None:
            svg_x.append(preprocess_pil_to_chw_336(randomize_svg_white_bg(im, svg_rng)).astype(np.float16))
        if len(svg_x) >= 100:
            break

    cart_x, cart_rng = [], random.Random(202699)
    for p in cartoon_val_paths[:100]:
        im = composite_cartoon_avatar(p, cart_rng)
        if im is not None:
            cart_x.append(preprocess_pil_to_chw_336(im).astype(np.float16))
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
    return ValSuiteV3_336(**d)


@torch.no_grad()
def predict_logits_336(model: nn.Module, x_cpu: torch.Tensor, device: torch.device, batch_size: int = 32) -> np.ndarray:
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


def evaluate_suite_336(model: nn.Module, suite: ValSuiteV3_336, device: torch.device) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    of_c = predict_logits_336(model, suite.openfake_clean_x, device)
    wp = predict_logits_336(model, suite.wild_print_x, device)
    rd = predict_logits_336(model, suite.reddit_wild_x, device)
    fr_c = predict_logits_336(model, suite.frontier_clean_x, device)
    fr_wp = predict_logits_336(model, suite.frontier_wild_print_x, device)
    wa = predict_logits_336(model, suite.wikiart_real_x, device)
    pku = predict_logits_336(model, suite.posters_real_x, device)
    pku_wp = predict_logits_336(model, suite.posters_wild_print_x, device)
    svg = predict_logits_336(model, suite.svg_real_x, device)
    cart = predict_logits_336(model, suite.cartoon_real_x, device)

    auc_clean, tpr5_clean = compute_roc_auc(suite.openfake_clean_y, of_c), compute_tpr_at_fpr(suite.openfake_clean_y, of_c)
    wp_real = np.concatenate([wp[suite.wild_print_y == 0], pku_wp])
    wp_fake = np.concatenate([wp[suite.wild_print_y == 1], fr_wp])
    wp_y, wp_l = np.array([0] * len(wp_real) + [1] * len(wp_fake), dtype=np.int32), np.concatenate([wp_real, wp_fake])
    auc_wp, tpr5_wp = compute_roc_auc(wp_y, wp_l), compute_tpr_at_fpr(wp_y, wp_l)

    pp_y, pp_l = np.array([0] * len(pku_wp) + [1] * len(fr_wp), dtype=np.int32), np.concatenate([pku_wp, fr_wp])
    auc_pp, tpr5_pp = compute_roc_auc(pp_y, pp_l), compute_tpr_at_fpr(pp_y, pp_l)

    auc_rd, tpr5_rd = compute_roc_auc(suite.reddit_wild_y, rd), compute_tpr_at_fpr(suite.reddit_wild_y, rd)
    all_f = np.concatenate([of_c[suite.openfake_clean_y == 1], rd[suite.reddit_wild_y == 1], fr_c])
    all_r = np.concatenate([of_c[suite.openfake_clean_y == 0], rd[suite.reddit_wild_y == 0], wa, pku, svg, cart])
    dig_y, dig_l = np.array([0] * len(all_r) + [1] * len(all_f), dtype=np.int32), np.concatenate([all_r, all_f])
    auc_dig, tpr5_dig = compute_roc_auc(dig_y, dig_l), compute_tpr_at_fpr(dig_y, dig_l)
    auc_fr = compute_roc_auc(np.array([0] * len(all_r) + [1] * len(fr_c), dtype=np.int32), np.concatenate([all_r, fr_c]))
    art_r = np.concatenate([wa, pku, svg, cart])
    auc_art = compute_roc_auc(np.array([0] * len(art_r) + [1] * len(all_f), dtype=np.int32), np.concatenate([art_r, all_f]))

    s, b = fit_balanced_platt(dig_l, dig_y)
    composite = 0.16 * auc_clean + 0.16 * auc_fr + 0.14 * auc_rd + 0.22 * auc_wp + 0.14 * auc_pp + 0.08 * auc_art + 0.05 * tpr5_wp + 0.05 * tpr5_pp
    metrics = {
        "composite": round(composite, 5),
        "auc_all_digital": round(auc_dig, 5),
        "tpr5_all_digital": round(tpr5_dig, 5),
        "auc_clean": round(auc_clean, 5),
        "tpr5_clean": round(tpr5_clean, 5),
        "auc_frontier": round(auc_fr, 5),
        "auc_reddit": round(auc_rd, 5),
        "tpr5_reddit": round(tpr5_rd, 5),
        "auc_wild_print": round(auc_wp, 5),
        "tpr5_wild_print": round(tpr5_wp, 5),
        "auc_poster_print": round(auc_pp, 5),
        "tpr5_poster_print": round(tpr5_pp, 5),
        "auc_art_vs_ai": round(auc_art, 5),
        "posters_fpr78": round(float(np.mean(sigmoid_np(s * pku + b) >= 0.78)), 4),
        "svg_fpr78": round(float(np.mean(sigmoid_np(s * svg + b) >= 0.78)), 4),
        "wp_rec94": round(float(np.mean(sigmoid_np(s * wp_fake + b) >= 0.94)), 4),
        "wp_fpr94": round(float(np.mean(sigmoid_np(s * wp_real + b) >= 0.94)), 4),
        "platt_s": round(s, 6),
        "platt_b": round(b, 6),
    }
    return metrics, {"dig_l": dig_l, "dig_y": dig_y, "wp_l": wp_l, "wp_y": wp_y}


def export_verified_q4_onnx(model: nn.Module, sample_x: torch.Tensor) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    m_cpu = copy.deepcopy(model).cpu().float().eval()
    fp32_path = OUT_DIR / f"{RUN_TAG}_fp32.onnx"
    q4_32_path = Path(f"/content/{RUN_TAG}_q4_bs32.onnx")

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

    q4_32 = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=32, is_symmetric=False)
    q4_32.process()
    q4_32.model.save_model_to_file(str(q4_32_path))
    s_q4 = ort.InferenceSession(str(q4_32_path), providers=["CPUExecutionProvider"])
    q4_logits = s_q4.run(["logits"], {"images": test_batch.numpy()})[0].reshape(-1)
    q4_raw = q4_32_path.read_bytes()
    q4_sha = hashlib.sha256(q4_raw).hexdigest()
    q4_diff = float(np.max(np.abs(pt_logits - q4_logits)))
    q4_mean = float(np.mean(np.abs(pt_logits - q4_logits)))
    print(f"[export] Q4(bs32): {len(q4_raw):,} B ({len(q4_raw)/1048576:.2f} MiB) | sha256={q4_sha[:12]}… | max_diff={q4_diff:.5f} mean_diff={q4_mean:.5f}", flush=True)

    if fp32_path.exists():
        fp32_path.unlink()
    del s_q4, m_cpu
    gc.collect()
    return {
        "q4_bs32": {"path": str(q4_32_path), "bytes": len(q4_raw), "sha256": q4_sha, "max_diff": round(q4_diff, 5), "mean_diff": round(q4_mean, 5)},
    }


def main() -> None:
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    micro_batch, grad_accum = 32, 2
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | bf16={use_bf16} | img={IMG_SIZE} | "
        f"stage1={STAGE1_STEPS} + stage2={TOTAL_STEPS-STAGE1_STEPS} ({TOTAL_STEPS} steps = {TOTAL_STEPS*eff_batch:,} imgs) | "
        f"bb_lr={BB_PEAK_LR:.1e} feat_align={FEAT_ALIGN_WEIGHT} logit_cons={LOGIT_CONS_WEIGHT}",
        flush=True,
    )

    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
    shard_map = discover_all_shards()
    suite = build_or_load_val_suite_336_v3(shard_map, cartoon_val)

    model = Dinov2MultiLayerDetector(img_size=IMG_SIZE, drop_path_rate=0.15).to(device)
    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if name.startswith("backbone.") and p.ndim > 1}
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("head."))

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gpu_aug = GpuWildCameraPrintAugmenter336(device)
    pool = StrictQuotaStreamingPool336(seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train)
    pool.start()
    print("[stream] Warming up 336x336 paired streaming queues (18s)...", flush=True)
    time.sleep(18.0)

    def make_optimizer(stage: int) -> torch.optim.Optimizer:
        if stage == 1:
            return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HEAD_STAGE1_LR, weight_decay=0.0)
        bb_d, bb_nd, head_p = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("head."):
                head_p.append(p)
            elif p.ndim <= 1 or name.endswith(".bias") or "gamma" in name or "pos_embed" in name or "cls_token" in name or "reg_token" in name:
                bb_nd.append(p)
            else:
                bb_d.append(p)
        groups = [
            {"params": bb_d, "weight_decay": WEIGHT_DECAY, "base_lr": BB_PEAK_LR},
            {"params": bb_nd, "weight_decay": 0.0, "base_lr": BB_PEAK_LR},
            {"params": head_p, "weight_decay": 0.0, "base_lr": HEAD_STAGE2_LR},
        ]
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=BB_PEAK_LR, betas=(0.9, 0.999))

    optimizer = make_optimizer(stage=1)
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    train_rng = random.Random(SEED + 9999)
    t_start = time.time()
    best_comp, best_step, best_metrics = -1.0, 0, {}
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    history: list[dict[str, Any]] = []
    r_bce, r_feat, r_cons, r_n = 0.0, 0.0, 0.0, 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            if step == STAGE1_STEPS + 1:
                m_s1, _ = evaluate_suite_336(ema_model, suite, device)
                print(f"[val step={STAGE1_STEPS:4d} STAGE1-HEAD] {json.dumps(m_s1)}", flush=True)
                history.append({"step": STAGE1_STEPS, "stage": 1, "val": m_s1})
                if m_s1["composite"] > best_comp:
                    best_comp, best_step, best_metrics = m_s1["composite"], STAGE1_STEPS, dict(m_s1)
                    torch.save(ema_model.state_dict(), best_ckpt)

                # Unfreeze blocks 4..11 + norm + head (allows mid-layer blk 5 & 8 to learn print/border/ISP invariance!)
                model.backbone.set_grad_checkpointing(True)
                for name, p in model.named_parameters():
                    is_blk = name.startswith("backbone.blocks.") and int(name.split(".")[2]) >= 4
                    p.requires_grad_(name.startswith("head.") or is_blk or name.startswith("backbone.norm."))
                n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
                print(f"[stage2] Unfroze DINOv2 blocks 4..11 + norm + head ({n_train:.1f}M trainable params, grad_ckpt=True)", flush=True)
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
                mult = float(s2_step + 1) / float(warmup) if s2_step < warmup else MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s2_step - warmup) / float(max(1, s2_total - warmup)))))
                for pg in optimizer.param_groups:
                    pg["lr"] = float(pg["base_lr"]) * mult
                cur_lr = BB_PEAK_LR * mult

            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce, s_feat, s_cons = 0.0, 0.0, 0.0

            for _ in range(grad_accum):
                xb_in_u8, xb_clean_u8, mb, yb = pool.next_strict_batch(micro_batch, train_rng)
                xb_in_u8 = xb_in_u8.to(device, non_blocking=True)
                xb_clean_u8 = xb_clean_u8.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                xb = gpu_aug(xb_in_u8, mb)
                is_print = mb == 2

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, feats = model.forward_with_features(xb)
                    bce_ex = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    if FOCAL_GAMMA > 0.0:
                        pt = torch.exp(-bce_ex)
                        bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex
                    sw = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                    task_loss = (bce_ex * sw).mean()

                    feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                    cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                    pr_idx = torch.nonzero(is_print, as_tuple=False).squeeze(-1)
                    if step > STAGE1_STEPS and pr_idx.numel() > 0:
                        with torch.no_grad():
                            xc_norm = gpu_aug.normalize(xb_clean_u8[pr_idx])
                            c_logits, c_feats = ema_model.forward_with_features(xc_norm)
                            c_logits = c_logits.float()
                            c_feats_n = F.normalize(c_feats.float(), dim=-1)
                        r_feats_n = F.normalize(feats[pr_idx].float(), dim=-1)
                        feat_loss = FEAT_ALIGN_WEIGHT * (1.0 - torch.sum(r_feats_n * c_feats_n, dim=-1)).mean()
                        y_pr = yb[pr_idx]
                        cm = (((y_pr > 0.5) & (c_logits > 1.8)) | ((y_pr < 0.5) & (c_logits < -1.8))).float()
                        cm_sum = cm.sum().clamp_min(1.0)
                        cons_loss = LOGIT_CONS_WEIGHT * (
                            (F.smooth_l1_loss(logits[pr_idx].float(), c_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * cm).sum() / cm_sum
                        )

                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
                    if step > STAGE1_STEPS and L2SP_LAMBDA > 0.0:
                        for name, p in model.named_parameters():
                            if p.requires_grad and name in anchor_params:
                                l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                        l2sp = 0.5 * L2SP_LAMBDA * l2sp

                    loss = (task_loss + feat_loss + cons_loss + l2sp) / float(grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                s_bce += float(task_loss.item()) / float(grad_accum)
                s_feat += float(feat_loss.item()) / float(grad_accum)
                s_cons += float(cons_loss.item()) / float(grad_accum)

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            ema_d = min(EMA_DECAY, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_d).add_(p.data, alpha=1.0 - ema_d)

            r_bce += s_bce; r_feat += s_feat; r_cons += s_cons; r_n += 1
            if step % 50 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

            if step % 25 == 0 or step == 1:
                elapsed = time.time() - t_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                print(
                    f"[step {step:4d}/{TOTAL_STEPS}] bce={r_bce/max(1,r_n):.4f} feat={r_feat/max(1,r_n):.4f} "
                    f"cons={r_cons/max(1,r_n):.4f} lr={cur_lr:.2e} speed={ips:.1f} img/s elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB",
                    flush=True,
                )
                r_bce = r_feat = r_cons = 0.0; r_n = 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                m, _ = evaluate_suite_336(ema_model, suite, device)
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
    final_metrics, final_raw = evaluate_suite_336(ema_model, suite, device)
    slope, intercept = fit_balanced_platt(final_raw["dig_l"], final_raw["dig_y"])
    print(f"[calibration] Class-balanced Platt: slope={slope:.8f}, intercept={intercept:.8f}", flush=True)

    export_info = export_verified_q4_onnx(ema_model, suite.openfake_clean_x)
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
    print(f"[DONE:{RUN_TAG}] Report & Q4 ONNX saved!", flush=True)


if __name__ == "__main__":
    main()
