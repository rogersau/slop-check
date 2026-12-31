#!/usr/bin/env python3
"""
Phase 1 Dataset Augmentation & Dual-View Forensic Preprocessing Pipeline (Slop Check v13).

Implements four core building blocks used by both the GCS shard builder
(`build_v13_gcs_shards.py`) and Colab TPU/GPU training:

1. **Pre-Downsample Wild Camera-Print Physics v4 (`WildCameraPrintAugmenterV4`)**:
   - Restores all proven `v12` physics: CMYK AM/FM halftone screen, dual-grating moire
     interference, non-flat paper/vinyl wave shading, glass glare bloom, outdoor contrast
     haze, separable defocus blur + smartphone ISP unsharp mask, WB/exposure/gamma jitter,
     and luminance-dependent shot + sensor read noise.
   - Adds v4 camera-print upgrades: true **JPEG 4:2:0 chroma subsampling (`2x2` Cb/Cr)**
     inside ITU-T T.81 8x8 DCT quantization, **perspective homography warp** (pure static-
     shape `grid_sample` / NumPy bilinear), **ambient directional shadow gradient**, and
     **smartphone multi-frame denoising + HDR local tone-mapping**.
   - Runs at high resolution (`>=384px` / native) **before** downsampling to student input
     resolution (`target_size`, e.g. `252` or `256`).
   - Strictly honors a per-sample `is_already_print` boolean mask so already-photographed
     street prints NEVER get double-printed!
   - Works as a 100% static-shape TPU (XLA) + CUDA `nn.Module` when PyTorch is installed,
     AND provides a pure-NumPy/PIL implementation for CPU dataloaders & local self-testing.

2. **Codec-Parity & Social Re-Compression Pipeline**:
   - Deterministic/randomized byte-level JPEG 4:2:0 & 4:4:4 (`Q45..96`), WebP (`Q50..96`),
     and 2-hop social resize+recompress chains.
   - **DDA-style pixel + radial frequency + identical-codec alignment**
     (`align_recon_pair_codec_and_freq`) for paired real `X` <-> multi-VAE reconstruction
     `X_rec` samples so container/quantization/high-frequency energy carries zero leakage.

3. **Irregular Soft-Feathered Inpainting/Splice Masks (`apply_soft_splice_masks`)**:
   - Organic rotated multi-blob + perturbed-contour soft-feathered masks returning exact
     `[B, 1, H, W]` masks plus `[B, G, G]` dense heatmap targets (zero sharp CutMix seams),
     strictly skipping `is_print=True` samples.

4. **Dual-View Sampler (`extract_global_and_native_views`)**:
   - From a native-res image (up to 1024px+), produces:
     (a) aspect-preserving letterboxed global view (`target_size`, e.g. `252` or `256`) +
         exact `valid_rect` `(x0, y0, x1, y1)` and `[H, W]` `valid_mask`;
     (b) exact un-resampled `1:1` `256x256` native pixel crop (high-detail / random / center),
         returning `is_native_valid=False` whenever `min(w, h) < 256` or `is_print=True`.

Run `python3 experiments/visual-clues/v13_dataset_aug.py --self-test` locally on CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import math
import random
import time
from typing import Any

import numpy as np

try:
    from PIL import Image, ImageOps

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    HAS_PIL = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Standard ITU-T T.81 JPEG luminance & chrominance 8x8 quantization tables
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


def _build_dct8_matrix() -> np.ndarray:
    k_idx = np.arange(8, dtype=np.float32)[:, None]
    n_idx = np.arange(8, dtype=np.float32)[None, :]
    dct = np.cos(math.pi * (2.0 * n_idx + 1.0) * k_idx / 16.0).astype(np.float32)
    dct[0, :] *= math.sqrt(1.0 / 8.0)
    dct[1:, :] *= math.sqrt(2.0 / 8.0)
    return dct


DCT8_MATRIX = _build_dct8_matrix()


# ===========================================================================
# Shared Pure-NumPy Spatial & DCT Helpers
# ===========================================================================
def _sep_conv2d_np(x: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """Separable 1D replicate-padded convolution on `[B, C, H, W]` float32."""
    k = np.asarray(kernel_1d, dtype=np.float32)
    pad = len(k) // 2
    # Horizontal pass
    xh = np.pad(x, ((0, 0), (0, 0), (0, 0), (pad, pad)), mode="edge")
    out_h = np.zeros_like(x, dtype=np.float32)
    w = x.shape[-1]
    for i, wv in enumerate(k):
        out_h += wv * xh[:, :, :, i : i + w]
    # Vertical pass
    xv = np.pad(out_h, ((0, 0), (0, 0), (pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(x, dtype=np.float32)
    h = x.shape[-2]
    for i, wv in enumerate(k):
        out += wv * xv[:, :, i : i + h, :]
    return out


def _sep_gaussian_np(x: np.ndarray) -> np.ndarray:
    return _sep_conv2d_np(x, np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float32))


def _sep_box_np(x: np.ndarray) -> np.ndarray:
    return _sep_conv2d_np(x, np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32))


def _bilinear_sample_np(x: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """
    Vectorized bilinear sampler with border-clamp (edge-replicate) padding.
    `x`: `[B, C, H, W]`, `grid_x`, `grid_y`: `[B, H, W]` in `[-1, 1]`.
    """
    bsz, ch, h, w = x.shape
    px = (grid_x + 1.0) * 0.5 * float(w - 1)
    py = (grid_y + 1.0) * 0.5 * float(h - 1)
    px = np.clip(px, 0.0, float(w - 1))
    py = np.clip(py, 0.0, float(h - 1))

    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (px - x0).astype(np.float32)[:, None, :, :]
    wy = (py - y0).astype(np.float32)[:, None, :, :]

    out = np.empty((bsz, ch, h, w), dtype=np.float32)
    for b in range(bsz):
        xb = x[b]
        v00 = xb[:, y0[b], x0[b]]
        v01 = xb[:, y0[b], x1[b]]
        v10 = xb[:, y1[b], x0[b]]
        v11 = xb[:, y1[b], x1[b]]
        top = v00 * (1.0 - wx[b]) + v01 * wx[b]
        bot = v10 * (1.0 - wx[b]) + v11 * wx[b]
        out[b] = top * (1.0 - wy[b]) + bot * wy[b]
    return out


def _solve_homography_3x3_np(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Solves the 3x3 projective homography `H` mapping `dst_pts -> src_pts` (for inverse warp)
    from 4 normalized `[-1, 1]` corner correspondences via direct 8x8 linear solve.
    """
    a = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros((8,), dtype=np.float64)
    for i in range(4):
        xd, yd = float(dst_pts[i, 0]), float(dst_pts[i, 1])
        xs, ys = float(src_pts[i, 0]), float(src_pts[i, 1])
        a[2 * i] = [xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd]
        b[2 * i] = xs
        a[2 * i + 1] = [0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd]
        b[2 * i + 1] = ys
    h = np.linalg.solve(a, b)
    mat = np.array(
        [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
        dtype=np.float32,
    )
    return mat


def _resize_nchw_np(x01: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """High-quality resize for `[B, 3, H, W]` float32 in `[0, 1]` (PIL bicubic if available, else bilinear)."""
    bsz, ch, h, w = x01.shape
    if h == target_h and w == target_w:
        return x01.astype(np.float32, copy=False)
    if HAS_PIL and ch == 3:
        out = np.empty((bsz, 3, target_h, target_w), dtype=np.float32)
        resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        for b in range(bsz):
            u8 = np.clip(np.round(x01[b].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
            im = Image.fromarray(u8, mode="RGB").resize((target_w, target_h), resample=resample)
            out[b] = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) * (1.0 / 255.0)
        return out
    gy = np.linspace(-1.0, 1.0, target_h, dtype=np.float32)
    gx = np.linspace(-1.0, 1.0, target_w, dtype=np.float32)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    return _bilinear_sample_np(
        x01,
        np.broadcast_to(xx[None, :, :], (bsz, target_h, target_w)),
        np.broadcast_to(yy[None, :, :], (bsz, target_h, target_w)),
    )


def jpeg_dct8_420_np(
    x01: np.ndarray,
    quality: np.ndarray | float,
    use_420: np.ndarray | bool = True,
) -> np.ndarray:
    """
    Exact ITU-T T.81 8x8 DCT JPEG quantization with true 4:2:0 chroma subsampling (`2x2` Cb/Cr)
    in pure NumPy. Supports arbitrary `(H, W)` by edge-padding to multiples of 8 and cropping back.
    """
    x = np.asarray(x01, dtype=np.float32)
    single = x.ndim == 3
    if single:
        x = x[None, ...]
    bsz, _, h, w = x.shape
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    if pad_h or pad_w:
        x = np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    hp, wp = x.shape[2], x.shape[3]
    nb_h, nb_w = hp // 8, wp // 8

    q_arr = np.broadcast_to(np.asarray(quality, dtype=np.float32), (bsz,)).copy()
    m420 = np.broadcast_to(np.asarray(use_420, dtype=np.float32), (bsz,)).reshape(bsz, 1, 1, 1)

    x255 = x * 255.0
    r, g, b = x255[:, 0:1], x255[:, 1:2], x255[:, 2:3]
    y_ch = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
    cb_ch = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr_ch = 0.5 * r - 0.418688 * g - 0.081312 * b

    # 2x2 box downsample + bilinear-like smooth upsample for 4:2:0 chroma subsampling
    cb_half = cb_ch.reshape(bsz, 1, hp // 2, 2, wp // 2, 2).mean(axis=(3, 5))
    cr_half = cr_ch.reshape(bsz, 1, hp // 2, 2, wp // 2, 2).mean(axis=(3, 5))
    # Linear interpolation upsample back to (hp, wp)
    cb_up = np.repeat(np.repeat(cb_half, 2, axis=2), 2, axis=3)
    cr_up = np.repeat(np.repeat(cr_half, 2, axis=2), 2, axis=3)
    # Mild 3-tap box smoothing approximates bilinear chroma reconstruction
    cb_420 = _sep_conv2d_np(cb_up, np.array([0.25, 0.5, 0.25], dtype=np.float32))
    cr_420 = _sep_conv2d_np(cr_up, np.array([0.25, 0.5, 0.25], dtype=np.float32))

    cb_eff = cb_ch * (1.0 - m420) + cb_420 * m420
    cr_eff = cr_ch * (1.0 - m420) + cr_420 * m420
    ycc = np.concatenate([y_ch, cb_eff, cr_eff], axis=1)

    blk = ycc.reshape(bsz, 3, nb_h, 8, nb_w, 8).transpose(0, 1, 2, 4, 3, 5)
    d = DCT8_MATRIX
    coeff = np.matmul(np.matmul(d, blk), d.T)

    qc = np.clip(q_arr, 5.0, 98.0)
    q_scale = np.where(qc < 50.0, 5000.0 / qc, 200.0 - 2.0 * qc)
    ql = np.clip(
        np.floor((JPEG_LUMA_Q[None, None, None, None, :, :] * q_scale[:, None, None, None, None, None] + 50.0) / 100.0),
        1.0,
        255.0,
    )
    qch = np.clip(
        np.floor(
            (JPEG_CHROMA_Q[None, None, None, None, :, :] * q_scale[:, None, None, None, None, None] + 50.0) / 100.0
        ),
        1.0,
        255.0,
    )
    q_tab = np.concatenate([ql, qch, qch], axis=1)

    q_coeff = np.round(coeff / q_tab) * q_tab
    rec_blk = np.matmul(np.matmul(d.T, q_coeff), d)
    rec = rec_blk.transpose(0, 1, 2, 4, 3, 5).reshape(bsz, 3, hp, wp)

    ry = rec[:, 0:1] + 128.0
    rcb = rec[:, 1:2]
    rcr = rec[:, 2:3]
    rr = ry + 1.402 * rcr
    rg = ry - 0.344136 * rcb - 0.714136 * rcr
    rb = ry + 1.772 * rcb
    out = np.clip(np.concatenate([rr, rg, rb], axis=1) * (1.0 / 255.0), 0.0, 1.0)
    out = out[:, :, :h, :w]
    return out[0] if single else out


def _apply_perspective_warp_np(
    x01: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.55,
    max_jitter: float = 0.085,
) -> np.ndarray:
    """Applies slight random projective homography (camera keystone / tilt) to `[B, 3, H, W]`."""
    bsz, _, h, w = x01.shape
    gy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    gx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    base_corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)

    grid_x = np.empty((bsz, h, w), dtype=np.float32)
    grid_y = np.empty((bsz, h, w), dtype=np.float32)
    active_any = False
    for b in range(bsz):
        if rng.random() < prob:
            active_any = True
            # Slight inward crop + corner perturbation guarantees zero out-of-frame borders
            inward = 0.015 + 0.035 * rng.random()
            jitter = rng.uniform(-max_jitter, max_jitter, size=(4, 2))
            src = base_corners * (1.0 - inward) + jitter
            src = np.clip(src, -0.995, 0.995)
            hmat = _solve_homography_3x3_np(src, base_corners)
            denom = hmat[2, 0] * xx + hmat[2, 1] * yy + hmat[2, 2]
            denom = np.where(np.abs(denom) < 1e-5, 1e-5, denom)
            grid_x[b] = (hmat[0, 0] * xx + hmat[0, 1] * yy + hmat[0, 2]) / denom
            grid_y[b] = (hmat[1, 0] * xx + hmat[1, 1] * yy + hmat[1, 2]) / denom
        else:
            grid_x[b] = xx
            grid_y[b] = yy
    if not active_any:
        return x01
    return _bilinear_sample_np(x01, grid_x, grid_y)


def _apply_smartphone_hdr_denoise_np(x01: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Simulates smartphone computational photography:
      - Edge-preserving multi-frame denoising (variance-guided blend toward Gaussian blur
        in flat regions while keeping high-gradient edges intact)
      - Local HDR shadow lift + highlight roll-off + subtle micro-contrast halo
    """
    bsz = x01.shape[0]
    hdr_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.55).astype(np.float32)
    if not np.any(hdr_on > 0.0):
        return x01

    blur = _sep_gaussian_np(x01)
    detail = x01 - blur
    local_grad = np.sqrt(np.mean(detail * detail, axis=1, keepdims=True) + 1e-6)
    # Smooth flat regions (small local_grad), preserve strong edges
    edge_preserve = np.clip(local_grad / 0.055, 0.0, 1.0)
    denoise_strength = (0.25 + 0.50 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * hdr_on
    x_dn = x01 * (1.0 - denoise_strength * (1.0 - edge_preserve)) + blur * (denoise_strength * (1.0 - edge_preserve))

    # Local HDR tone-mapping: lift shadows, roll off bright highlights, add mild local clarity
    luma_base = _sep_gaussian_np(_sep_gaussian_np(0.299 * x_dn[:, 0:1] + 0.587 * x_dn[:, 1:2] + 0.114 * x_dn[:, 2:3]))
    shadow_lift = (0.04 + 0.12 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * hdr_on
    hi_comp = (0.03 + 0.10 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * hdr_on
    gain = 1.0 + shadow_lift * (1.0 - luma_base) ** 2 - hi_comp * (luma_base ** 2)
    clarity = (0.08 + 0.22 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * hdr_on
    x_hdr = np.clip(x_dn * gain + clarity * (x_dn - _sep_gaussian_np(x_dn)), 0.0, 1.0)
    return x01 * (1.0 - hdr_on) + x_hdr * hdr_on


# ===========================================================================
# 1. Pre-Downsample Wild Camera-Print Physics v4 (PyTorch + Pure-NumPy)
# ===========================================================================
def _safe_rand_torch(
    shape: tuple[int, ...],
    device: Any,
    dtype: Any,
    generator: Any = None,
) -> Any:
    if generator is not None and device.type != "xla" and generator.device.type == device.type:
        return torch.rand(shape, device=device, dtype=dtype, generator=generator)
    return torch.rand(shape, device=device, dtype=dtype)


def _safe_randn_torch(
    shape: tuple[int, ...],
    device: Any,
    dtype: Any,
    generator: Any = None,
) -> Any:
    if generator is not None and device.type != "xla" and generator.device.type == device.type:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return torch.randn(shape, device=device, dtype=dtype)


_ModuleBase = nn.Module if HAS_TORCH else object


class WildCameraPrintAugmenterV4(_ModuleBase):
    """
    Pre-Downsample Wild Camera-Print Physics v4 (`>=384px` / native -> student `target_size`).

    Restores ALL `v12` physics:
      - CMYK AM + FM halftone screen modulation + dual-grating moire interference
      - Non-flat paper / vinyl wave shading
      - Glass specular glare / reflection bloom
      - Outdoor weathered / sun-faded contrast haze
      - Separable camera defocus blur (Gaussian 5-tap / box 3-tap) + smartphone ISP unsharp mask
      - White-balance / exposure / gamma jitter
      - Luminance-dependent shot noise + Gaussian sensor read noise

    Adds `v4` upgrades:
      - Perspective homography warp (camera keystone / oblique viewing angle)
      - Ambient directional shadow / overhang gradient
      - Smartphone multi-frame edge-preserving denoising + local HDR tone-mapping
      - True **JPEG 4:2:0 chroma subsampling (`2x2` Cb/Cr)** inside ITU-T T.81 8x8 DCT
      - Multi-hop social re-compression (`mode == 1`)
      - Pre-downsample execution (`work_size >= 384` or arbitrary native HxW -> bicubic/area
        downsample to `target_size`, e.g. `256` or `252`)
      - Strict `is_already_print` boolean mask guard so already-photographed street prints
        NEVER get double-printed!

    Mode codes:
      - `0`: clean (optional downsample + normalize only)
      - `1`: social / web multi-hop re-compression (4:2:0 / 4:4:4 JPEG + optional 2nd hop)
      - `2`: full Wild Camera-Print v4 physics (automatically downgraded for `is_already_print=True`)
    """

    def __init__(
        self,
        work_size: int = 384,
        target_size: int | None = 256,
        *,
        img_size: int | None = None,
        normalize_output: bool = True,
        already_print_fallback_mode: int = 0,
        perspective_prob: float = 0.55,
        perspective_max_jitter: float = 0.085,
        print_prob: float = 0.38,
        social_prob: float = 0.32,
    ) -> None:
        if HAS_TORCH:
            super().__init__()
        if img_size is not None:
            target_size = int(img_size)
            work_size = max(int(work_size), int(img_size))
        self.work_size = int(work_size)
        self.target_size = None if target_size is None else int(target_size)
        self.normalize_output = bool(normalize_output)
        self.print_prob = float(print_prob)
        self.social_prob = float(social_prob)
        if already_print_fallback_mode not in (0, 1):
            raise ValueError(
                f"already_print_fallback_mode must be 0 (clean) or 1 (social), got {already_print_fallback_mode}"
            )
        self.already_print_fallback_mode = int(already_print_fallback_mode)
        self.perspective_prob = float(perspective_prob)
        self.perspective_max_jitter = float(perspective_max_jitter)

        if HAS_TORCH:
            self.register_buffer("dct8", torch.from_numpy(DCT8_MATRIX.copy()))
            dct2d = (DCT8_MATRIX[:, None, :, None] * DCT8_MATRIX[None, :, None, :]).reshape(64, 1, 8, 8).astype(np.float32)
            self.register_buffer("dct2d_w", torch.from_numpy(dct2d))
            self.register_buffer("q_luma", torch.from_numpy(JPEG_LUMA_Q.copy()))
            self.register_buffer("q_chroma", torch.from_numpy(JPEG_CHROMA_Q.copy()))

            g1d = torch.tensor([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=torch.float32)
            self.register_buffer("gauss_h", g1d.view(1, 1, 1, 5).repeat(3, 1, 1, 1))
            self.register_buffer("gauss_v", g1d.view(1, 1, 5, 1).repeat(3, 1, 1, 1))
            self.register_buffer("gauss1_h", g1d.view(1, 1, 1, 5))
            self.register_buffer("gauss1_v", g1d.view(1, 1, 5, 1))

            b1d = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
            self.register_buffer("box_h", b1d.view(1, 1, 1, 3).repeat(3, 1, 1, 1))
            self.register_buffer("box_v", b1d.view(1, 1, 3, 1).repeat(3, 1, 1, 1))

            cmyk_ang = torch.tensor([0.0, math.pi / 12.0, math.pi / 4.0], dtype=torch.float32)
            self.register_buffer("cmyk_ang", cmyk_ang.view(1, 3, 1, 1))
            self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

            yy, xx = torch.meshgrid(
                torch.arange(self.work_size, dtype=torch.float32),
                torch.arange(self.work_size, dtype=torch.float32),
                indexing="ij",
            )
            self.register_buffer("xx_work", xx.view(1, 1, self.work_size, self.work_size))
            self.register_buffer("yy_work", yy.view(1, 1, self.work_size, self.work_size))
            self.register_buffer("u_work", (xx / float(self.work_size)).view(1, 1, self.work_size, self.work_size))
            self.register_buffer("v_work", (yy / float(self.work_size)).view(1, 1, self.work_size, self.work_size))

    # ------------------------------------------------------------------
    # Pure-NumPy Implementation (CPU dataloaders & local --self-test)
    # ------------------------------------------------------------------
    def apply_np(
        self,
        x_in: np.ndarray,
        mode: np.ndarray | int,
        is_already_print: np.ndarray | bool | None = None,
        *,
        target_size: int | None = None,
        normalize: bool | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Pure-NumPy pre-downsample Wild Camera-Print Physics v4.
        Accepts `[B, 3, H, W]` or `[3, H, W]` (uint8 `0..255` or float32 `[0, 1]`).
        Returns float32 `[B, 3, out_h, out_w]` (or `[3, out_h, out_w]` for single input),
        either ImageNet-normalized or in `[0, 1]` according to `normalize`.
        """
        if rng is None:
            rng = np.random.default_rng()
        arr = np.asarray(x_in)
        single = arr.ndim == 3
        if single:
            arr = arr[None, ...]
        if arr.dtype == np.uint8:
            x01 = arr.astype(np.float32) * (1.0 / 255.0)
        else:
            x01 = np.clip(arr.astype(np.float32), 0.0, 1.0)

        bsz, _, h, w = x01.shape
        mode_arr = np.broadcast_to(np.asarray(mode, dtype=np.int32), (bsz,)).copy()
        if is_already_print is None:
            ap_arr = np.zeros((bsz,), dtype=bool)
        else:
            ap_arr = np.broadcast_to(np.asarray(is_already_print, dtype=bool), (bsz,)).copy()

        # STRICT DOUBLE-PRINT GUARD: never apply camera-print physics to already-printed photos
        eff_mode = np.where(ap_arr & (mode_arr == 2), np.int32(self.already_print_fallback_mode), mode_arr)

        # Build coordinate grids at native / high-res working resolution BEFORE downsampling
        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        xx = xx[None, None, :, :]
        yy = yy[None, None, :, :]
        u_norm = xx / float(max(w, 1))
        v_norm = yy / float(max(h, 1))
        cmyk_ang = np.array([0.0, math.pi / 12.0, math.pi / 4.0], dtype=np.float32).reshape(1, 3, 1, 1)

        # --- Branch A: Wild Camera-Print v4 Physics (eff_mode == 2) ---
        if np.any(eff_mode == 2):
            x_pr = x01.copy()
            # Scale halftone period proportionally when operating at high-res (>256px)
            res_scale = max(1.0, min(h, w) / 256.0)

            # 1. CMYK AM + FM halftone screen + dual-grating moire interference
            period = (2.4 + 4.2 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * res_scale
            freq = (2.0 * math.pi) / period
            theta0 = math.pi * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            theta = theta0 + cmyk_ang
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            c1 = xx * cos_t + yy * sin_t
            c2 = -xx * sin_t + yy * cos_t
            phase1 = (2.0 * math.pi) * rng.random((bsz, 3, 1, 1)).astype(np.float32)
            phase2 = (2.0 * math.pi) * rng.random((bsz, 3, 1, 1)).astype(np.float32)
            am_dot = np.cos(freq * c1 + phase1) * np.cos(freq * c2 + phase2)

            # FM stochastic halftone micro-dither (dispersed dot grain)
            fm_raw = rng.standard_normal((bsz, 3, h, w)).astype(np.float32)
            fm_dot = np.clip(fm_raw - _sep_box_np(fm_raw), -2.5, 2.5) * 0.45
            fm_mix = (0.15 + 0.45 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * (
                rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.45
            ).astype(np.float32)
            ht_pattern = am_dot * (1.0 - fm_mix) + fm_dot * fm_mix

            moire_freq = freq * (1.06 + 0.16 * rng.random((bsz, 1, 1, 1)).astype(np.float32))
            moire = np.cos(moire_freq * c1 + 0.45 * np.sin(freq * 0.28 * c2 + phase2))

            ht_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.78).astype(np.float32)
            mo_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.38).astype(np.float32)
            ht_amp = (0.015 + 0.065 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * ht_on
            mo_amp = (0.010 + 0.040 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * mo_on
            midtone = 0.25 + 3.0 * x_pr * (1.0 - x_pr)
            x_pr = np.clip(x_pr + (ht_amp * ht_pattern + mo_amp * moire) * midtone, 0.0, 1.0)

            # 2. Non-flat paper / vinyl wave shading
            wave_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.40).astype(np.float32)
            wave_ang = math.pi * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            wave_cyc = (2.0 * math.pi) * (0.7 + 1.8 * rng.random((bsz, 1, 1, 1)).astype(np.float32))
            wave_ph = (2.0 * math.pi) * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            wave_amp = (0.04 + 0.11 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * wave_on
            wave_coord = u_norm * np.cos(wave_ang) + v_norm * np.sin(wave_ang)
            x_pr = np.clip(x_pr * (1.0 + wave_amp * np.sin(wave_cyc * wave_coord + wave_ph)), 0.0, 1.0)

            # 3. Ambient directional shadow gradient (v4 upgrade: overhang/room lighting falloff)
            shad_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.48).astype(np.float32)
            shad_ang = (2.0 * math.pi) * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            shad_proj = (u_norm - 0.5) * np.cos(shad_ang) + (v_norm - 0.5) * np.sin(shad_ang)
            shad_edge = -0.35 + 0.70 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            shad_soft = 2.5 + 8.0 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            shad_depth = (0.08 + 0.24 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * shad_on
            shad_mask = 1.0 / (1.0 + np.exp(-np.clip(shad_soft * (shad_proj - shad_edge), -20.0, 20.0)))
            # Slightly cooler shadow tint (ambient skylight)
            shad_tint = np.array([0.96, 0.98, 1.03], dtype=np.float32).reshape(1, 3, 1, 1)
            shad_mult = 1.0 - shad_depth * shad_mask * (2.0 - shad_tint)
            x_pr = np.clip(x_pr * shad_mult, 0.0, 1.0)

            # 4. Glass specular reflection bloom / framed glare
            bloom_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.34).astype(np.float32)
            cx = 0.10 + 0.80 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            cy = 0.10 + 0.80 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            rx = 0.12 + 0.30 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            ry = 0.12 + 0.30 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            bloom_peak = (0.08 + 0.24 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * bloom_on
            bloom_tint = 0.90 + 0.15 * rng.random((bsz, 3, 1, 1)).astype(np.float32)
            dist2 = ((u_norm - cx) / rx) ** 2 + ((v_norm - cy) / ry) ** 2
            x_pr = np.clip(x_pr + np.exp(-0.5 * dist2) * bloom_peak * bloom_tint, 0.0, 1.0)

            # 5. Weathered / sun-faded / atmospheric contrast haze
            haze_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.26).astype(np.float32)
            haze_a = (0.06 + 0.18 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * haze_on
            haze_c = 0.76 + 0.18 * rng.random((bsz, 3, 1, 1)).astype(np.float32)
            x_pr = np.clip(x_pr * (1.0 - haze_a) + haze_a * haze_c, 0.0, 1.0)

            # 6. Perspective homography warp (v4 upgrade: camera viewing angle keystone)
            x_pr = _apply_perspective_warp_np(
                x_pr,
                rng,
                prob=self.perspective_prob,
                max_jitter=self.perspective_max_jitter,
            )

            # 7. Camera defocus blur + smartphone ISP unsharp mask
            g_blur = _sep_gaussian_np(x_pr)
            b_blur = _sep_box_np(x_pr)
            blur_mix = 0.15 + 0.60 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            use_box = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.35).astype(np.float32)
            soft = g_blur * (1.0 - use_box) + b_blur * use_box
            x_pr = x_pr * (1.0 - blur_mix) + soft * blur_mix

            # 8. Smartphone multi-frame edge-preserving denoise + local HDR (v4 upgrade)
            x_pr = _apply_smartphone_hdr_denoise_np(x_pr, rng)

            sharp_on = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.60).astype(np.float32)
            sharp_amt = (0.12 + 0.55 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * sharp_on
            x_pr = np.clip(x_pr + sharp_amt * (x_pr - _sep_box_np(x_pr)), 0.0, 1.0)

            # 9. White-balance / exposure / gamma jitter
            wb = 0.86 + 0.28 * rng.random((bsz, 3, 1, 1)).astype(np.float32)
            bias_b = -0.05 + 0.10 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            gamma_p = 0.86 + 0.30 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            x_pr = np.clip(np.clip(x_pr * wb + bias_b, 1e-4, 1.0) ** gamma_p, 0.0, 1.0)

            # 10. Luminance-dependent shot noise + Gaussian sensor read noise
            sig_shot = 0.006 + 0.024 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            sig_read = 0.003 + 0.015 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            noise_pr = (
                np.sqrt(np.maximum(x_pr, 1e-4)) * sig_shot * rng.standard_normal(x_pr.shape).astype(np.float32)
                + sig_read * rng.standard_normal(x_pr.shape).astype(np.float32)
            )
            x_pr = np.clip(x_pr + noise_pr, 0.0, 1.0)

            # 11. ITU-T T.81 8x8 DCT JPEG with 4:2:0 chroma subsampling
            q_pr = 45.0 + 48.0 * rng.random((bsz,)).astype(np.float32)
            m420_pr = rng.random((bsz,)) < 0.88
            x_pr = jpeg_dct8_420_np(x_pr, q_pr, m420_pr)
        else:
            x_pr = x01

        # --- Branch B: Social / Web Multi-Hop Re-Compression (eff_mode == 1) ---
        if np.any(eff_mode == 1):
            x_soc = x01.copy()
            soc_blur_mix = 0.25 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
            x_soc = x_soc * (1.0 - soc_blur_mix) + _sep_box_np(x_soc) * soc_blur_mix
            soc_sharp = (0.10 + 0.32 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * (
                rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.45
            ).astype(np.float32)
            x_soc = np.clip(x_soc + soc_sharp * (x_soc - _sep_box_np(x_soc)), 0.0, 1.0)
            soc_wb = 0.95 + 0.10 * rng.random((bsz, 3, 1, 1)).astype(np.float32)
            soc_noise = (0.001 + 0.007 * rng.random((bsz, 1, 1, 1)).astype(np.float32)) * rng.standard_normal(
                x_soc.shape
            ).astype(np.float32)
            x_soc = np.clip(x_soc * soc_wb + soc_noise, 0.0, 1.0)
            q1 = 45.0 + 51.0 * rng.random((bsz,)).astype(np.float32)
            m420 = rng.random((bsz,)) < 0.80
            x_soc = jpeg_dct8_420_np(x_soc, q1, m420)
            # Optional 2nd hop (social platform re-encode)
            hop2 = (rng.random((bsz, 1, 1, 1)).astype(np.float32) < 0.45).astype(np.float32)
            if np.any(hop2 > 0.0):
                q2 = 52.0 + 40.0 * rng.random((bsz,)).astype(np.float32)
                x_hop2 = jpeg_dct8_420_np(0.70 * x_soc + 0.30 * _sep_box_np(x_soc), q2, m420)
                x_soc = x_soc * (1.0 - hop2) + x_hop2 * hop2
        else:
            x_soc = x01

        is_pr = (eff_mode == 2).reshape(bsz, 1, 1, 1)
        is_soc = (eff_mode == 1).reshape(bsz, 1, 1, 1)
        x_out = np.where(is_pr, x_pr, np.where(is_soc, x_soc, x01))

        # Downsample AFTER high-res camera-print / social physics (pre-downsample invariant!)
        out_sz = self.target_size if target_size is None else target_size
        if out_sz is not None and (x_out.shape[2] != out_sz or x_out.shape[3] != out_sz):
            x_out = _resize_nchw_np(x_out, out_sz, out_sz)

        do_norm = self.normalize_output if normalize is None else bool(normalize)
        if do_norm:
            mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
            std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)
            x_out = (x_out - mean) / std
        return x_out[0] if single else x_out

    # ------------------------------------------------------------------
    # PyTorch Static-Shape TPU (XLA) + CUDA Implementation
    # ------------------------------------------------------------------
    def _sep_gaussian_torch(self, x: Any) -> Any:
        y = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), self.gauss_h, groups=3)
        return F.conv2d(F.pad(y, (0, 0, 2, 2), mode="replicate"), self.gauss_v, groups=3)

    def _sep_gaussian_1ch_torch(self, x: Any) -> Any:
        y = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), self.gauss1_h)
        return F.conv2d(F.pad(y, (0, 0, 2, 2), mode="replicate"), self.gauss1_v)

    def _sep_box_torch(self, x: Any) -> Any:
        y = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), self.box_h, groups=3)
        return F.conv2d(F.pad(y, (0, 0, 1, 1), mode="replicate"), self.box_v, groups=3)

    def _jpeg_dct8_420_torch(self, x01: Any, quality: Any, use_420_mask: Any) -> Any:
        bsz, _, h, w = x01.shape
        pad_h = (8 - (h % 8)) % 8
        pad_w = (8 - (w % 8)) % 8
        if pad_h or pad_w:
            x01 = F.pad(x01, (0, pad_w, 0, pad_h), mode="replicate")
        hp, wp = x01.shape[2], x01.shape[3]
        nb_h, nb_w = hp // 8, wp // 8

        x255 = x01 * 255.0
        r, g, b = x255[:, 0:1], x255[:, 1:2], x255[:, 2:3]
        y_ch = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
        cb_ch = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr_ch = 0.5 * r - 0.418688 * g - 0.081312 * b

        cb_420 = F.interpolate(F.avg_pool2d(cb_ch, 2, 2), size=(hp, wp), mode="bilinear", align_corners=False)
        cr_420 = F.interpolate(F.avg_pool2d(cr_ch, 2, 2), size=(hp, wp), mode="bilinear", align_corners=False)
        m420 = use_420_mask.view(bsz, 1, 1, 1).float()
        cb_eff = cb_ch * (1.0 - m420) + cb_420 * m420
        cr_eff = cr_ch * (1.0 - m420) + cr_420 * m420

        ycc = torch.cat([y_ch, cb_eff, cr_eff], dim=1)
        # Fused single-call 2D 8x8 DCT via orthogonal [64, 1, 8, 8] conv2d (bit-exact with D @ blk @ D.T, ~50x faster on GPU!)
        coeff = F.conv2d(ycc.reshape(bsz * 3, 1, hp, wp), self.dct2d_w, stride=8).view(bsz, 3, 64, nb_h, nb_w)

        qc = quality.clamp(5.0, 98.0)
        q_scale = torch.where(qc < 50.0, 5000.0 / qc, 200.0 - 2.0 * qc)
        ql = torch.floor(
            (self.q_luma.reshape(1, 1, 64, 1, 1) * q_scale.view(bsz, 1, 1, 1, 1) + 50.0) / 100.0
        ).clamp(1.0, 255.0)
        qch = torch.floor(
            (self.q_chroma.reshape(1, 1, 64, 1, 1) * q_scale.view(bsz, 1, 1, 1, 1) + 50.0) / 100.0
        ).clamp(1.0, 255.0)
        q_tab = torch.cat([ql, qch, qch], dim=1)

        q_coeff = torch.round(coeff / q_tab) * q_tab
        rec = F.conv_transpose2d(q_coeff.reshape(bsz * 3, 64, nb_h, nb_w), self.dct2d_w, stride=8).view(bsz, 3, hp, wp)
        ry, rcb, rcr = rec[:, 0:1] + 128.0, rec[:, 1:2], rec[:, 2:3]
        rr = ry + 1.402 * rcr
        rg = ry - 0.344136 * rcb - 0.714136 * rcr
        rb = ry + 1.772 * rcb
        out = (torch.cat([rr, rg, rb], dim=1) * (1.0 / 255.0)).clamp(0.0, 1.0)
        if pad_h or pad_w:
            out = out[:, :, :h, :w]
        return out

    def _perspective_warp_torch(self, x01: Any, generator: Any = None) -> Any:
        """
        100% static-shape projective keystone/tilt warp via pure batched `grid_sample`
        (ZERO dynamic shapes, ZERO `torch.linalg.solve` XLA fallback — uses parameterized
        exact projective homography matrix `H(s, rot, shear, kx, ky, tx, ty)`!).
        """
        bsz, _, h, w = x01.shape
        dev = x01.device
        active = (_safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator) < self.perspective_prob).float()
        amp = self.perspective_max_jitter

        # Mild zoom-in so projective keystone never exposes borders
        zoom = 1.0 - (0.02 + 0.05 * _safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator)) * active
        angle = ((_safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator) * 2.0 - 1.0) * 0.07) * active
        kx = ((_safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator) * 2.0 - 1.0) * amp) * active
        ky = ((_safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator) * 2.0 - 1.0) * amp) * active
        tx = ((_safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator) * 2.0 - 1.0) * 0.03) * active
        ty = ((_safe_rand_torch((bsz, 1, 1), dev, torch.float32, generator) * 2.0 - 1.0) * 0.03) * active

        gy = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32)
        gx = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        xx = xx.unsqueeze(0)  # [1, H, W]
        yy = yy.unsqueeze(0)

        ca, sa = torch.cos(angle), torch.sin(angle)
        denom = (1.0 + kx * xx + ky * yy).clamp_min(0.65)
        sx = (zoom * (ca * xx - sa * yy) + tx) / denom
        sy = (zoom * (sa * xx + ca * yy) + ty) / denom
        grid = torch.stack([sx.clamp(-1.0, 1.0), sy.clamp(-1.0, 1.0)], dim=-1)  # [B, H, W, 2]
        return F.grid_sample(x01, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if HAS_TORCH:
            return super().__call__(*args, **kwargs)
        return self.forward(*args, **kwargs)

    def augment_pil(
        self,
        pil_img: Any,
        *,
        mode: int | None = None,
        is_already_print: bool = False,
        rng: np.random.Generator | None = None,
    ) -> Any:
        """
        Pre-downsample single PIL Image augmentation (preserves native resolution so downstream
        dual-view sampling extracts crisp 1:1 crops & letterboxed global views AFTER physics!).
        Never double-prints when `is_already_print=True`.
        """
        r = rng if rng is not None else np.random.default_rng()
        rgb = _to_pil_rgb(pil_img)
        if mode is None:
            u = float(r.random())
            if u < self.print_prob and not is_already_print:
                chosen_mode = 2
            elif u < self.print_prob + self.social_prob:
                chosen_mode = 1
            else:
                chosen_mode = 0
        else:
            chosen_mode = int(mode)
        if chosen_mode == 0 or (chosen_mode == 2 and is_already_print and self.already_print_fallback_mode == 0):
            return rgb
        arr_chw = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
        out_f = self.apply_np(
            arr_chw,
            chosen_mode,
            is_already_print=is_already_print,
            target_size=None,
            normalize=False,
            rng=r,
        )
        out_u8 = np.clip(np.round(out_f.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB")

    def forward(
        self,
        x_in: Any,
        mode: Any = None,
        is_already_print: Any = None,
        *,
        is_print: Any = None,
        target_size: int | None = None,
        normalize: bool | None = None,
        generator: Any = None,
    ) -> Any:
        if is_already_print is None and is_print is not None:
            is_already_print = is_print
        if HAS_PIL and isinstance(x_in, Image.Image):
            return self.augment_pil(
                x_in,
                mode=None if mode is None else int(mode),
                is_already_print=bool(is_already_print) if is_already_print is not None else False,
            )
        if mode is None:
            mode = 0
        if not HAS_TORCH or isinstance(x_in, np.ndarray):
            return self.apply_np(
                x_in,
                mode,
                is_already_print=is_already_print,
                target_size=target_size,
                normalize=normalize,
            )

        bsz, _, h, w = x_in.shape
        dev = x_in.device
        if x_in.dtype == torch.uint8:
            x01 = x_in.to(torch.float32) * (1.0 / 255.0)
        else:
            x01 = x_in.to(torch.float32).clamp(0.0, 1.0)

        mode_t = mode.to(device=dev, dtype=torch.int64).view(bsz)
        if is_already_print is None:
            ap_t = torch.zeros((bsz,), device=dev, dtype=torch.bool)
        else:
            ap_t = is_already_print.to(device=dev, dtype=torch.bool).view(bsz)

        # STRICT DOUBLE-PRINT GUARD
        fallback = torch.full_like(mode_t, self.already_print_fallback_mode)
        eff_mode = torch.where(ap_t & (mode_t == 2), fallback, mode_t)

        if h == self.work_size and w == self.work_size:
            xx, yy = self.xx_work, self.yy_work
            u_norm, v_norm = self.u_work, self.v_work
        else:
            yy_g, xx_g = torch.meshgrid(
                torch.arange(h, device=dev, dtype=torch.float32),
                torch.arange(w, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            xx = xx_g.view(1, 1, h, w)
            yy = yy_g.view(1, 1, h, w)
            u_norm = xx / float(max(w, 1))
            v_norm = yy / float(max(h, 1))

        # --- Branch A: Wild Camera-Print v4 Physics (eff_mode == 2) ---
        def _run_print_branch(x_in_pr: Any) -> Any:
            b_pr = int(x_in_pr.shape[0])
            x_pr = x_in_pr
            res_scale = max(1.0, float(min(h, w)) / 256.0)

            # 1. CMYK AM/FM halftone screen + dual-grating moire
            period = (2.4 + 4.2 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * res_scale
            freq = (2.0 * math.pi) / period
            theta0 = math.pi * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            theta = theta0 + self.cmyk_ang
            cos_t, sin_t = torch.cos(theta), torch.sin(theta)
            c1 = xx * cos_t + yy * sin_t
            c2 = -xx * sin_t + yy * cos_t
            phase1 = (2.0 * math.pi) * _safe_rand_torch((b_pr, 3, 1, 1), dev, torch.float32, generator)
            phase2 = (2.0 * math.pi) * _safe_rand_torch((b_pr, 3, 1, 1), dev, torch.float32, generator)
            am_dot = torch.cos(freq * c1 + phase1) * torch.cos(freq * c2 + phase2)

            fm_raw = _safe_randn_torch(x_pr.shape, dev, torch.float32, generator)
            fm_dot = (fm_raw - self._sep_box_torch(fm_raw)).clamp(-2.5, 2.5) * 0.45
            fm_mix = (0.15 + 0.45 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * (
                _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.45
            ).float()
            ht_pattern = am_dot * (1.0 - fm_mix) + fm_dot * fm_mix

            moire_freq = freq * (1.06 + 0.16 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator))
            moire = torch.cos(moire_freq * c1 + 0.45 * torch.sin(freq * 0.28 * c2 + phase2))

            ht_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.78).float()
            mo_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.38).float()
            ht_amp = (0.015 + 0.065 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * ht_on
            mo_amp = (0.010 + 0.040 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * mo_on
            midtone = 0.25 + 3.0 * x_pr * (1.0 - x_pr)
            x_pr = (x_pr + (ht_amp * ht_pattern + mo_amp * moire) * midtone).clamp(0.0, 1.0)

            # 2. Non-flat paper / vinyl wave shading
            wave_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.40).float()
            wave_ang = math.pi * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            wave_cyc = (2.0 * math.pi) * (0.7 + 1.8 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator))
            wave_ph = (2.0 * math.pi) * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            wave_amp = (0.04 + 0.11 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * wave_on
            wave_coord = u_norm * torch.cos(wave_ang) + v_norm * torch.sin(wave_ang)
            x_pr = (x_pr * (1.0 + wave_amp * torch.sin(wave_cyc * wave_coord + wave_ph))).clamp(0.0, 1.0)

            # 3. Ambient directional shadow gradient
            shad_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.48).float()
            shad_ang = (2.0 * math.pi) * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            shad_proj = (u_norm - 0.5) * torch.cos(shad_ang) + (v_norm - 0.5) * torch.sin(shad_ang)
            shad_edge = -0.35 + 0.70 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            shad_soft = 2.5 + 8.0 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            shad_depth = (0.08 + 0.24 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * shad_on
            shad_mask = torch.sigmoid(shad_soft * (shad_proj - shad_edge))
            shad_tint = torch.tensor([0.96, 0.98, 1.03], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
            x_pr = (x_pr * (1.0 - shad_depth * shad_mask * (2.0 - shad_tint))).clamp(0.0, 1.0)

            # 4. Glass specular glare bloom
            bloom_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.34).float()
            cx = 0.10 + 0.80 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            cy = 0.10 + 0.80 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            rx = 0.12 + 0.30 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            ry = 0.12 + 0.30 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            bloom_peak = (0.08 + 0.24 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * bloom_on
            bloom_tint = 0.90 + 0.15 * _safe_rand_torch((b_pr, 3, 1, 1), dev, torch.float32, generator)
            dist2 = ((u_norm - cx) / rx) ** 2 + ((v_norm - cy) / ry) ** 2
            x_pr = (x_pr + torch.exp(-0.5 * dist2) * bloom_peak * bloom_tint).clamp(0.0, 1.0)

            # 5. Weathered / atmospheric contrast haze
            haze_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.26).float()
            haze_a = (0.06 + 0.18 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * haze_on
            haze_c = 0.76 + 0.18 * _safe_rand_torch((b_pr, 3, 1, 1), dev, torch.float32, generator)
            x_pr = (x_pr * (1.0 - haze_a) + haze_a * haze_c).clamp(0.0, 1.0)

            # 6. Perspective homography warp
            x_pr = self._perspective_warp_torch(x_pr, generator=generator)

            # 7. Camera defocus blur
            g_blur = self._sep_gaussian_torch(x_pr)
            b_blur = self._sep_box_torch(x_pr)
            blur_mix = 0.15 + 0.60 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            use_box = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.35).float()
            soft = g_blur * (1.0 - use_box) + b_blur * use_box
            x_pr = x_pr * (1.0 - blur_mix) + soft * blur_mix

            # 8. Smartphone multi-frame denoising + local HDR
            hdr_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.55).float()
            blur_hdr = self._sep_gaussian_torch(x_pr)
            local_grad = torch.sqrt(((x_pr - blur_hdr) ** 2).mean(dim=1, keepdim=True) + 1e-6)
            edge_preserve = (local_grad / 0.055).clamp(0.0, 1.0)
            dn_str = (0.25 + 0.50 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * hdr_on
            x_dn = x_pr * (1.0 - dn_str * (1.0 - edge_preserve)) + blur_hdr * (dn_str * (1.0 - edge_preserve))
            luma = 0.299 * x_dn[:, 0:1] + 0.587 * x_dn[:, 1:2] + 0.114 * x_dn[:, 2:3]
            luma_base = self._sep_gaussian_1ch_torch(self._sep_gaussian_1ch_torch(luma))
            sh_lift = (0.04 + 0.12 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * hdr_on
            hi_comp = (0.03 + 0.10 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * hdr_on
            gain = 1.0 + sh_lift * ((1.0 - luma_base) ** 2) - hi_comp * (luma_base ** 2)
            clarity = (0.08 + 0.22 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * hdr_on
            x_hdr = (x_dn * gain + clarity * (x_dn - self._sep_gaussian_torch(x_dn))).clamp(0.0, 1.0)
            x_pr = x_pr * (1.0 - hdr_on) + x_hdr * hdr_on

            # 9. ISP unsharp mask
            sharp_on = (_safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator) < 0.60).float()
            sharp_amt = (0.12 + 0.55 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)) * sharp_on
            x_pr = (x_pr + sharp_amt * (x_pr - self._sep_box_torch(x_pr))).clamp(0.0, 1.0)

            # 10. WB / exposure / gamma jitter
            wb = 0.86 + 0.28 * _safe_rand_torch((b_pr, 3, 1, 1), dev, torch.float32, generator)
            bias_b = -0.05 + 0.10 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            gamma_p = 0.86 + 0.30 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            x_pr = ((x_pr * wb + bias_b).clamp(1e-4, 1.0) ** gamma_p).clamp(0.0, 1.0)

            # 11. Sensor shot + read noise
            sig_shot = 0.006 + 0.024 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            sig_read = 0.003 + 0.015 * _safe_rand_torch((b_pr, 1, 1, 1), dev, torch.float32, generator)
            noise_pr = (
                torch.sqrt(x_pr.clamp_min(1e-4)) * sig_shot * _safe_randn_torch(x_pr.shape, dev, torch.float32, generator)
                + sig_read * _safe_randn_torch(x_pr.shape, dev, torch.float32, generator)
            )
            x_pr = (x_pr + noise_pr).clamp(0.0, 1.0)

            # 12. JPEG 4:2:0 DCT compression
            q_pr = 45.0 + 48.0 * _safe_rand_torch((b_pr,), dev, torch.float32, generator)
            m420_pr = _safe_rand_torch((b_pr,), dev, torch.float32, generator) < 0.88
            return self._jpeg_dct8_420_torch(x_pr, q_pr, m420_pr)

        # --- Branch B: Social / Web Multi-Hop Re-Compression (eff_mode == 1) ---
        def _run_social_branch(x_in_soc: Any) -> Any:
            b_soc = int(x_in_soc.shape[0])
            x_soc = x_in_soc
            soc_blur_mix = 0.25 * _safe_rand_torch((b_soc, 1, 1, 1), dev, torch.float32, generator)
            x_soc = x_soc * (1.0 - soc_blur_mix) + self._sep_box_torch(x_soc) * soc_blur_mix
            soc_sharp = (0.10 + 0.32 * _safe_rand_torch((b_soc, 1, 1, 1), dev, torch.float32, generator)) * (
                _safe_rand_torch((b_soc, 1, 1, 1), dev, torch.float32, generator) < 0.45
            ).float()
            x_soc = (x_soc + soc_sharp * (x_soc - self._sep_box_torch(x_soc))).clamp(0.0, 1.0)
            soc_wb = 0.95 + 0.10 * _safe_rand_torch((b_soc, 3, 1, 1), dev, torch.float32, generator)
            soc_noise = (0.001 + 0.007 * _safe_rand_torch((b_soc, 1, 1, 1), dev, torch.float32, generator)) * _safe_randn_torch(
                x_soc.shape, dev, torch.float32, generator
            )
            x_soc = (x_soc * soc_wb + soc_noise).clamp(0.0, 1.0)
            q1 = 45.0 + 51.0 * _safe_rand_torch((b_soc,), dev, torch.float32, generator)
            m420 = _safe_rand_torch((b_soc,), dev, torch.float32, generator) < 0.80
            x_soc = self._jpeg_dct8_420_torch(x_soc, q1, m420)
            hop2 = (_safe_rand_torch((b_soc, 1, 1, 1), dev, torch.float32, generator) < 0.45).float()
            q2 = 52.0 + 40.0 * _safe_rand_torch((b_soc,), dev, torch.float32, generator)
            x_hop2 = self._jpeg_dct8_420_torch(0.70 * x_soc + 0.30 * self._sep_box_torch(x_soc), q2, m420)
            return x_soc * (1.0 - hop2) + x_hop2 * hop2

        if dev.type == "cuda":
            # Sparse per-branch execution on CUDA (~3x faster; zero wasted ops on clean samples!)
            x_out = x01.clone()
            idx_pr = torch.nonzero(eff_mode == 2, as_tuple=False).squeeze(-1)
            if idx_pr.numel() > 0:
                x_out[idx_pr] = _run_print_branch(x01[idx_pr])
            idx_soc = torch.nonzero(eff_mode == 1, as_tuple=False).squeeze(-1)
            if idx_soc.numel() > 0:
                x_out[idx_soc] = _run_social_branch(x01[idx_soc])
        else:
            # 100% static-shape full-batch selection for TPU/XLA & CPU
            x_pr = _run_print_branch(x01)
            x_soc = _run_social_branch(x01)
            is_pr = (eff_mode == 2).view(bsz, 1, 1, 1)
            is_soc = (eff_mode == 1).view(bsz, 1, 1, 1)
            x_out = torch.where(is_pr, x_pr, torch.where(is_soc, x_soc, x01))

        # Pre-downsample invariant: downsample AFTER physics
        out_sz = self.target_size if target_size is None else target_size
        if out_sz is not None and (x_out.shape[2] != out_sz or x_out.shape[3] != out_sz):
            x_out = F.interpolate(x_out, size=(out_sz, out_sz), mode="bicubic", align_corners=False).clamp(0.0, 1.0)

        do_norm = self.normalize_output if normalize is None else bool(normalize)
        if do_norm:
            return (x_out - self.im_mean) / self.im_std
        return x_out


# ===========================================================================
# 2. Codec-Parity, Social 2-Hop Re-Compression & DDA Recon-Pair Alignment
# ===========================================================================
def _to_pil_rgb(img: Any) -> Any:
    if not HAS_PIL:
        raise RuntimeError("Pillow (`PIL`) is required for byte-level codec operations.")
    if isinstance(img, Image.Image):
        return ImageOps.exif_transpose(img).convert("RGB")
    if isinstance(img, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(img)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = arr.transpose(1, 2, 0)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0) if arr.max() <= 1.0 else np.round(arr), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def encode_image_bytes(
    img: Any,
    *,
    codec: str = "jpeg_420",
    quality: int = 85,
) -> tuple[bytes, str]:
    """
    Encodes an image deterministically into raw compressed bytes using the requested codec:
      - `jpeg_420`: libjpeg with 4:2:0 chroma subsampling (`subsampling=2`, `Q45..96`)
      - `jpeg_444`: libjpeg with 4:4:4 chroma subsampling (`subsampling=0`, `Q45..96`)
      - `webp`: lossy WebP (`Q45..96`)
      - `png`: lossless PNG
    Returns `(raw_bytes, file_ext)` where `file_ext` is `"jpg"`, `"webp"`, or `"png"`.
    """
    pil_im = _to_pil_rgb(img)
    q = int(max(45, min(96, quality)))
    buf = io.BytesIO()
    c = codec.lower().strip()
    if c == "jpeg_420":
        pil_im.save(buf, format="JPEG", quality=q, subsampling=2, optimize=False)
        return buf.getvalue(), "jpg"
    if c == "jpeg_444":
        pil_im.save(buf, format="JPEG", quality=q, subsampling=0, optimize=False)
        return buf.getvalue(), "jpg"
    if c == "webp":
        pil_im.save(buf, format="WEBP", quality=q, method=4)
        return buf.getvalue(), "webp"
    if c == "png":
        pil_im.save(buf, format="PNG", compress_level=6)
        return buf.getvalue(), "png"
    raise ValueError(f"Unsupported codec: {codec!r}")


def apply_social_recompression_chain(
    img: Any,
    *,
    rng: random.Random | None = None,
    codec: str | None = None,
    quality: int | None = None,
    two_hop: bool | None = None,
    min_side: int = 256,
) -> tuple[Any, bytes, dict[str, Any]]:
    """
    Codec-parity & 2-hop social resize+recompress pipeline (WhatsApp/Instagram/X/Telegram):
      - Hop 1: optional downscale (0.65x..0.95x, respecting `min_side`) + JPEG 4:2:0 / 4:4:4 / WebP
      - Hop 2 (when `two_hop=True`): mild rescale back or secondary downscale + second re-encode
    Returns `(decoded_pil_rgb, final_bytes, info_dict)`.
    """
    r = rng if rng is not None else random.Random()
    pil_im = _to_pil_rgb(img)
    w, h = pil_im.size
    resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC

    if codec is None:
        u = r.random()
        if u < 0.65:
            codec_1 = "jpeg_420"
        elif u < 0.85:
            codec_1 = "jpeg_444"
        else:
            codec_1 = "webp"
    else:
        codec_1 = codec

    q1 = int(quality) if quality is not None else r.randint(45, 96)
    do_two_hop = bool(two_hop) if two_hop is not None else (r.random() < 0.45)

    hops: list[dict[str, Any]] = []
    cur = pil_im
    if do_two_hop:
        scale1 = r.uniform(0.68, 0.96)
        nw1 = max(min_side, int(round(w * scale1)))
        nh1 = max(min_side, int(round(h * scale1)))
        nw1 = min(w, nw1)
        nh1 = min(h, nh1)
        if (nw1, nh1) != (w, h):
            cur = cur.resize((nw1, nh1), resample=resample)
        raw1, ext1 = encode_image_bytes(cur, codec=codec_1, quality=q1)
        hops.append({"codec": codec_1, "quality": q1, "size": [cur.width, cur.height], "bytes": len(raw1)})
        cur = _to_pil_rgb(raw1)

        # Hop 2: secondary platform re-encode (typically JPEG 4:2:0 or WebP)
        codec_2 = "jpeg_420" if r.random() < 0.80 else "webp"
        q2 = r.randint(50, 92)
        if r.random() < 0.50:
            # Slight rescale on hop 2
            scale2 = r.uniform(0.82, 1.05)
            nw2 = max(min_side, int(round(cur.width * scale2)))
            nh2 = max(min_side, int(round(cur.height * scale2)))
            cur = cur.resize((nw2, nh2), resample=resample)
        raw_final, ext_final = encode_image_bytes(cur, codec=codec_2, quality=q2)
        hops.append({"codec": codec_2, "quality": q2, "size": [cur.width, cur.height], "bytes": len(raw_final)})
    else:
        raw_final, ext_final = encode_image_bytes(cur, codec=codec_1, quality=q1)
        hops.append({"codec": codec_1, "quality": q1, "size": [cur.width, cur.height], "bytes": len(raw_final)})

    decoded = _to_pil_rgb(raw_final)
    return (
        decoded,
        raw_final,
        {
            "final_codec": hops[-1]["codec"],
            "final_ext": ext_final,
            "final_quality": hops[-1]["quality"],
            "num_hops": len(hops),
            "hops": hops,
        },
    )


def _radial_freq_align_np(
    real_rgb01: np.ndarray,
    recon_rgb01: np.ndarray,
    *,
    strength: float = 0.35,
    cutoff_frac: float = 0.28,
) -> np.ndarray:
    """
    DDA-style radial high-frequency magnitude alignment: nudges the radially averaged
    high-frequency FFT amplitude of `recon_rgb01` toward `real_rgb01` (preserving the
    reconstruction's phase and spatial artifact structure!) so the detector cannot cheat
    on global VAE blur / high-frequency rolloff alone.
    """
    if strength <= 0.0:
        return recon_rgb01
    h, w, _ = real_rgb01.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    rad = np.sqrt(fx * fx + fy * fy)
    max_rad = float(np.max(rad)) + 1e-8
    # Smooth high-pass weight ramping from 0 below cutoff_frac to 1 at Nyquist
    hp_w = np.clip((rad / max_rad - cutoff_frac) / max(1.0 - cutoff_frac, 1e-4), 0.0, 1.0)
    n_bins = 24
    bin_idx = np.clip((rad / max_rad * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)

    out = np.empty_like(recon_rgb01, dtype=np.float32)
    for c in range(3):
        f_real = np.fft.rfft2(real_rgb01[:, :, c].astype(np.float64))
        f_rec = np.fft.rfft2(recon_rgb01[:, :, c].astype(np.float64))
        mag_real = np.abs(f_real)
        mag_rec = np.abs(f_rec)

        gain_bins = np.ones((n_bins,), dtype=np.float64)
        for b in range(n_bins):
            m = bin_idx == b
            if np.any(m):
                er = float(np.mean(mag_real[m]))
                ec = float(np.mean(mag_rec[m]))
                if ec > 1e-6:
                    # Clamp ratio to prevent noise explosion in dead Nyquist bands
                    gain_bins[b] = float(np.clip(er / ec, 0.5, 2.2))

        target_gain = 1.0 + float(strength) * hp_w * (gain_bins[bin_idx] - 1.0)
        rec_aligned = np.fft.irfft2(f_rec * target_gain, s=(h, w))
        out[:, :, c] = np.clip(rec_aligned, 0.0, 1.0).astype(np.float32)
    return out


def align_recon_pair_codec_and_freq(
    real_img: Any,
    recon_img: Any,
    *,
    codec: str = "jpeg_420",
    quality: int = 86,
    color_align_strength: float = 0.5,
    freq_align_strength: float = 0.35,
    pixel_mix_alpha: float = 0.0,
) -> dict[str, Any]:
    """
    DDA-style pixel + radial frequency + identical-codec alignment for paired `(X, X_rec)`
    real <-> VAE-reconstruction training pairs:
      1. Resizes `recon_img` to exact `(W, H)` of `real_img` if VAE rounding changed parity.
      2. Aligns per-channel mean/std (`color_align_strength`) so global VAE color drift is zero.
      3. Optionally aligns radial high-frequency magnitude (`freq_align_strength`) so VAE
         smoothing energy cannot leak class identity.
      4. Optional subtle pixel blend (`pixel_mix_alpha`, default `0.0`, e.g. `0.05..0.15` for
         harder DDA-Mix pairs).
      5. Encodes BOTH `X` and `X_rec` with the EXACT SAME `codec` and `quality` (identical
         quantization tables and chroma subsampling!) so container/codec leakage is strictly zero.
    """
    pil_real = _to_pil_rgb(real_img)
    pil_rec = _to_pil_rgb(recon_img)
    if pil_rec.size != pil_real.size:
        resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        pil_rec = pil_rec.resize(pil_real.size, resample=resample)

    arr_real = np.asarray(pil_real, dtype=np.float32) * (1.0 / 255.0)
    arr_rec = np.asarray(pil_rec, dtype=np.float32) * (1.0 / 255.0)

    # 1. Per-channel luminance/color moment alignment
    if color_align_strength > 0.0:
        r_mean = arr_real.mean(axis=(0, 1), keepdims=True)
        r_std = arr_real.std(axis=(0, 1), keepdims=True) + 1e-5
        c_mean = arr_rec.mean(axis=(0, 1), keepdims=True)
        c_std = arr_rec.std(axis=(0, 1), keepdims=True) + 1e-5
        matched = np.clip((arr_rec - c_mean) * (r_std / c_std) + r_mean, 0.0, 1.0)
        arr_rec = arr_rec * (1.0 - color_align_strength) + matched * color_align_strength

    # 2. Radial high-frequency energy alignment
    if freq_align_strength > 0.0:
        arr_rec = _radial_freq_align_np(arr_real, arr_rec, strength=freq_align_strength)

    # 3. Optional DDA pixel blend (keeps label=1 while forcing finer forensic discrimination)
    if pixel_mix_alpha > 0.0:
        a = float(np.clip(pixel_mix_alpha, 0.0, 0.45))
        arr_rec = np.clip((1.0 - a) * arr_rec + a * arr_real, 0.0, 1.0)

    real_u8 = np.clip(np.round(arr_real * 255.0), 0, 255).astype(np.uint8)
    rec_u8 = np.clip(np.round(arr_rec * 255.0), 0, 255).astype(np.uint8)

    # 4. Identical codec + quantization table encoding for both X and X_rec
    real_bytes, ext = encode_image_bytes(real_u8, codec=codec, quality=quality)
    rec_bytes, _ = encode_image_bytes(rec_u8, codec=codec, quality=quality)

    return {
        "real_bytes": real_bytes,
        "recon_bytes": rec_bytes,
        "real_rgb": np.asarray(_to_pil_rgb(real_bytes), dtype=np.uint8),
        "recon_rgb": np.asarray(_to_pil_rgb(rec_bytes), dtype=np.uint8),
        "codec": codec,
        "ext": ext,
        "quality": int(quality),
        "width": pil_real.width,
        "height": pil_real.height,
    }


# ===========================================================================
# 3. Irregular Soft-Feathered Inpainting / Splice Masks
# ===========================================================================
def apply_soft_splice_masks(
    x: Any,
    y: Any,
    is_print: Any,
    *,
    grid_size: int = 32,
    prob: float = 0.35,
    num_blobs: int = 2,
    generator: Any = None,
    rng: np.random.Generator | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """
    Generates irregular, organic, soft-feathered inpainting/splice masks (combining rotated
    ellipses with low-frequency boundary waviness — ZERO sharp axis-aligned CutMix seams!)
    and blends opposite-label non-print donor images.

    Supports both PyTorch tensors (`[B, 3, H, W]`, 100% static-shape TPU/XLA + CUDA safe)
    and pure-NumPy arrays (`[B, 3, H, W]`).

    Returns `(x_mix, mask_hw, dense_y, global_y, active_mask)`:
      - `x_mix`: `[B, 3, H, W]` blended batch
      - `mask_hw`: `[B, 1, H, W]` exact float32 soft-feathered mask in `[0, 1]`
      - `dense_y`: `[B, G, G]` float32 area-averaged dense heatmap target in `[0, 1]`
      - `global_y`: `[B]` float32 area-weighted global target in `[0, 1]`
      - `active_mask`: `[B]` bool mask of spliced samples (always False when `is_print=True`)
    """
    if HAS_TORCH and isinstance(x, torch.Tensor):
        bsz, _, h, w = x.shape
        dev = x.device
        g = int(grid_size)
        is_pr = is_print.to(device=dev, dtype=torch.bool).view(bsz)
        yf = y.to(device=dev, dtype=torch.float32).view(bsz)

        shift = max(1, bsz // 2)
        x_d1, y_d1, p_d1 = torch.roll(x, shift, 0), torch.roll(yf, shift, 0), torch.roll(is_pr, shift, 0)
        x_d2, y_d2, p_d2 = torch.roll(x, 1, 0), torch.roll(yf, 1, 0), torch.roll(is_pr, 1, 0)
        x_d3, y_d3, p_d3 = torch.roll(x, -1, 0), torch.roll(yf, -1, 0), torch.roll(is_pr, -1, 0)
        ok1 = (~p_d1) & ((yf - y_d1).abs() > 0.5)
        ok2 = (~p_d2) & ((yf - y_d2).abs() > 0.5)
        ok3 = (~p_d3) & ((yf - y_d3).abs() > 0.5)
        x_don = torch.where(
            ok1.view(bsz, 1, 1, 1),
            x_d1,
            torch.where(ok2.view(bsz, 1, 1, 1), x_d2, x_d3),
        )
        y_don = torch.where(ok1, y_d1, torch.where(ok2, y_d2, y_d3))
        can_splice = (~is_pr) & (ok1 | ok2 | ok3)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=dev, dtype=torch.float32),
            torch.linspace(0.0, 1.0, w, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        xx = xx.view(1, 1, h, w)
        yy = yy.view(1, 1, h, w)

        mask_acc = torch.zeros((bsz, 1, h, w), device=dev, dtype=torch.float32)
        for _ in range(max(1, int(num_blobs))):
            cx = 0.14 + 0.72 * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            cy = 0.14 + 0.72 * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            rx = 0.06 + 0.21 * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            ry = 0.06 + 0.21 * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            ang = math.pi * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            dx = xx - cx
            dy = yy - cy
            ca, sa = torch.cos(ang), torch.sin(ang)
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            # Organic harmonic contour perturbation (2nd + 3rd angular harmonics)
            phi = torch.atan2(v, u + 1e-6)
            wobble_p2 = (2.0 * math.pi) * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            wobble_p3 = (2.0 * math.pi) * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            wobble_a = 0.08 + 0.14 * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            rad_mod = 1.0 + wobble_a * (0.6 * torch.sin(2.0 * phi + wobble_p2) + 0.4 * torch.cos(3.0 * phi + wobble_p3))
            dist = torch.sqrt((u / rx) ** 2 + (v / ry) ** 2 + 1e-6) / rad_mod.clamp_min(0.65)
            sharpness = 7.5 + 11.5 * _safe_rand_torch((bsz, 1, 1, 1), dev, torch.float32, generator)
            blob = torch.sigmoid(sharpness * (1.0 - dist))
            mask_acc = torch.maximum(mask_acc, blob)

        active = (_safe_rand_torch((bsz,), dev, torch.float32, generator) < float(prob)) & can_splice
        mask_hw = mask_acc * active.view(bsz, 1, 1, 1).float()
        x_mix = x * (1.0 - mask_hw.to(x.dtype)) + x_don * mask_hw.to(x.dtype)

        mask_grid = F.adaptive_avg_pool2d(mask_hw, (g, g)).squeeze(1)
        dense_y = yf.view(bsz, 1, 1) * (1.0 - mask_grid) + y_don.view(bsz, 1, 1) * mask_grid
        frac = mask_hw.mean(dim=(1, 2, 3))
        global_y = yf * (1.0 - frac) + y_don * frac
        return x_mix, mask_hw, dense_y, global_y, active

    # Pure-NumPy path
    if rng is None:
        rng = np.random.default_rng()
    x_np = np.asarray(x, dtype=np.float32)
    yf_np = np.asarray(y, dtype=np.float32).reshape(-1)
    is_pr_np = np.asarray(is_print, dtype=bool).reshape(-1)
    bsz, _, h, w = x_np.shape
    g = int(grid_size)

    shift = max(1, bsz // 2)
    x_d1, y_d1, p_d1 = np.roll(x_np, shift, axis=0), np.roll(yf_np, shift, axis=0), np.roll(is_pr_np, shift, axis=0)
    x_d2, y_d2, p_d2 = np.roll(x_np, 1, axis=0), np.roll(yf_np, 1, axis=0), np.roll(is_pr_np, 1, axis=0)
    x_d3, y_d3, p_d3 = np.roll(x_np, -1, axis=0), np.roll(yf_np, -1, axis=0), np.roll(is_pr_np, -1, axis=0)
    ok1 = (~p_d1) & (np.abs(yf_np - y_d1) > 0.5)
    ok2 = (~p_d2) & (np.abs(yf_np - y_d2) > 0.5)
    ok3 = (~p_d3) & (np.abs(yf_np - y_d3) > 0.5)
    x_don = np.where(
        ok1.reshape(bsz, 1, 1, 1),
        x_d1,
        np.where(ok2.reshape(bsz, 1, 1, 1), x_d2, x_d3),
    )
    y_don = np.where(ok1, y_d1, np.where(ok2, y_d2, y_d3))
    can_splice = (~is_pr_np) & (ok1 | ok2 | ok3)

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, h, dtype=np.float32),
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )
    xx = xx[None, None, :, :]
    yy = yy[None, None, :, :]

    mask_acc = np.zeros((bsz, 1, h, w), dtype=np.float32)
    for _ in range(max(1, int(num_blobs))):
        cx = 0.14 + 0.72 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        cy = 0.14 + 0.72 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        rx = 0.06 + 0.21 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        ry = 0.06 + 0.21 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        ang = math.pi * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        dx = xx - cx
        dy = yy - cy
        ca, sa = np.cos(ang), np.sin(ang)
        u = dx * ca + dy * sa
        v = -dx * sa + dy * ca
        phi = np.arctan2(v, u + 1e-6)
        wobble_p2 = (2.0 * math.pi) * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        wobble_p3 = (2.0 * math.pi) * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        wobble_a = 0.08 + 0.14 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        rad_mod = np.maximum(
            1.0 + wobble_a * (0.6 * np.sin(2.0 * phi + wobble_p2) + 0.4 * np.cos(3.0 * phi + wobble_p3)),
            0.65,
        )
        dist = np.sqrt((u / rx) ** 2 + (v / ry) ** 2 + 1e-6) / rad_mod
        sharpness = 7.5 + 11.5 * rng.random((bsz, 1, 1, 1)).astype(np.float32)
        blob = 1.0 / (1.0 + np.exp(-np.clip(sharpness * (1.0 - dist), -25.0, 25.0)))
        mask_acc = np.maximum(mask_acc, blob.astype(np.float32))

    active = (rng.random((bsz,)) < float(prob)) & can_splice
    mask_hw = mask_acc * active.reshape(bsz, 1, 1, 1).astype(np.float32)
    x_mix = x_np * (1.0 - mask_hw) + x_don * mask_hw

    # Area-average pool `[B, 1, H, W]` -> `[B, G, G]`
    mask_grid = np.empty((bsz, g, g), dtype=np.float32)
    ys = np.linspace(0, h, g + 1, dtype=np.int32)
    xs = np.linspace(0, w, g + 1, dtype=np.int32)
    for gy_i in range(g):
        y0, y1 = int(ys[gy_i]), max(int(ys[gy_i]) + 1, int(ys[gy_i + 1]))
        for gx_i in range(g):
            x0, x1 = int(xs[gx_i]), max(int(xs[gx_i]) + 1, int(xs[gx_i + 1]))
            mask_grid[:, gy_i, gx_i] = mask_hw[:, 0, y0:y1, x0:x1].mean(axis=(1, 2))

    dense_y = yf_np.reshape(bsz, 1, 1) * (1.0 - mask_grid) + y_don.reshape(bsz, 1, 1) * mask_grid
    frac = mask_hw.mean(axis=(1, 2, 3))
    global_y = yf_np * (1.0 - frac) + y_don * frac
    return x_mix, mask_hw, dense_y, global_y, active


# ===========================================================================
# 4. Dual-View Sampler (Aspect-Preserving Letterbox Global + Exact 1:1 Native Crop)
# ===========================================================================
@dataclass
class DualViewSample:
    global_view: np.ndarray  # [target_size, target_size, 3] uint8
    valid_rect: tuple[int, int, int, int]  # (x0, y0, x1, y1) inside global_view
    valid_mask: np.ndarray  # [target_size, target_size] float32 (1.0 valid, 0.0 letterbox pad)
    native_crop: np.ndarray  # [native_crop_size, native_crop_size, 3] uint8 (1:1 un-resampled when valid)
    native_crop_box: tuple[int, int, int, int]  # (x0, y0, x1, y1) in native image coordinates
    is_native_valid: bool  # False whenever min(w, h) < native_crop_size or is_print=True
    orig_size: tuple[int, int]  # (w, h)

    def __iter__(self) -> Any:
        """
        Tuple-unpacking compatibility for dataloader callers expecting
        `(global_chw_u8, native_chw_u8, (ox, oy, nw, nh), orig_min_side)`.
        """
        x0, y0, x1, y1 = self.valid_rect
        yield self.global_view.transpose(2, 0, 1)
        yield self.native_crop.transpose(2, 0, 1)
        yield (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        yield int(min(self.orig_size))


def _detail_energy_map_np(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast BT.601 luminance gradient-energy map (for high-detail native crop selection)."""
    arr = rgb_u8.astype(np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(luma[:, 1:] - luma[:, :-1])
    gy = np.abs(luma[1:, :] - luma[:-1, :])
    energy = np.zeros_like(luma, dtype=np.float32)
    energy[:, :-1] += gx
    energy[:-1, :] += gy
    return energy


def extract_global_and_native_views(
    img: Any,
    target_size: int = 256,
    *,
    native_crop_size: int | None = None,
    is_print: bool = False,
    crop_strategy: str = "high_detail",
    num_candidates: int = 8,
    pad_mode: str = "edge",
    pad_value: int = 114,
    rng: random.Random | None = None,
) -> DualViewSample:
    """
    From a native-resolution image (PIL Image, raw bytes, or `[H, W, 3]` uint8 array), produces:
      (a) Aspect-preserving letterboxed global view of size `(target_size, target_size)`
          (e.g. `252` or `256`) + exact `valid_rect` `(x0, y0, x1, y1)` + `[H, W]` `valid_mask`.
      (b) Exact un-resampled `1:1` `(native_crop_size, native_crop_size)` pixel crop taken
          directly from the native pixel grid (`crop_strategy`: `"high_detail"`, `"random"`,
          or `"center"`). Returns `is_native_valid=False` whenever `min(w, h) < native_crop_size`
          OR `is_print=True` (still returns a static-shape placeholder crop so batch collation
          never breaks).
    """
    r = rng if rng is not None else random.Random()
    if isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8:
        native_u8 = img
        h, w = int(native_u8.shape[0]), int(native_u8.shape[1])
        pil_im = Image.fromarray(native_u8, mode="RGB") if HAS_PIL else None
    else:
        pil_im = _to_pil_rgb(img)
        native_u8 = np.asarray(pil_im, dtype=np.uint8)
        h, w = int(native_u8.shape[0]), int(native_u8.shape[1])

    ts = int(target_size)
    cs = int(ts if native_crop_size is None else native_crop_size)
    if ts <= 0 or cs <= 0:
        raise ValueError(f"target_size ({ts}) and native_crop_size ({cs}) must be positive.")

    # (a) Aspect-preserving letterboxed global view matching `preprocess.blood::compute_letterbox_valid_rect`
    if w >= h:
        new_w = ts
        new_h = max(1, min(ts, (h * ts) // max(w, 1)))
    else:
        new_w = max(1, min(ts, (w * ts) // max(h, 1)))
        new_h = ts
    x0 = (ts - new_w) // 2
    y0 = (ts - new_h) // 2
    x1 = x0 + new_w
    y1 = y0 + new_h

    if pil_im is not None:
        resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        resized_u8 = np.asarray(pil_im.resize((new_w, new_h), resample=resample), dtype=np.uint8)
    else:
        x_f = native_u8.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        resized_f = _resize_nchw_np(x_f[None, ...], new_h, new_w)[0].transpose(1, 2, 0)
        resized_u8 = np.clip(np.round(resized_f * 255.0), 0, 255).astype(np.uint8)

    if str(pad_mode).lower().strip() == "edge":
        global_view = np.pad(
            resized_u8,
            ((y0, ts - y1), (x0, ts - x1), (0, 0)),
            mode="edge",
        )
    else:
        global_view = np.full((ts, ts, 3), int(pad_value), dtype=np.uint8)
        global_view[y0:y1, x0:x1, :] = resized_u8
    valid_mask = np.zeros((ts, ts), dtype=np.float32)
    valid_mask[y0:y1, x0:x1] = 1.0
    valid_rect = (int(x0), int(y0), int(x1), int(y1))

    # (b) Exact 1:1 un-resampled native crop
    is_native_valid = (min(w, h) >= cs) and (not bool(is_print))
    if min(w, h) >= cs:
        max_x = w - cs
        max_y = h - cs
        strat = crop_strategy.lower().strip()
        if strat == "center":
            cx0, cy0 = max_x // 2, max_y // 2
        elif strat == "random" or (max_x == 0 and max_y == 0):
            cx0 = r.randint(0, max_x) if max_x > 0 else 0
            cy0 = r.randint(0, max_y) if max_y > 0 else 0
        elif strat == "high_detail":
            # Integral image of luminance gradient energy for O(1) candidate scoring
            energy = _detail_energy_map_np(native_u8)
            integ = np.pad(energy, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
            k = max(2, int(num_candidates))
            best_score = -1.0
            cx0, cy0 = max_x // 2, max_y // 2
            # Always include center + (k-1) random candidates so selection is diverse yet detail-biased
            cand_coords: list[tuple[int, int]] = [(max_x // 2, max_y // 2)]
            for _ in range(k - 1):
                cand_coords.append(
                    (
                        r.randint(0, max_x) if max_x > 0 else 0,
                        r.randint(0, max_y) if max_y > 0 else 0,
                    )
                )
            for tx, ty in cand_coords:
                score = float(integ[ty + cs, tx + cs] - integ[ty, tx + cs] - integ[ty + cs, tx] + integ[ty, tx])
                if score > best_score:
                    best_score = score
                    cx0, cy0 = tx, ty
        else:
            raise ValueError(f"Unsupported crop_strategy: {crop_strategy!r}")

        native_crop = native_u8[cy0 : cy0 + cs, cx0 : cx0 + cs, :].copy()
        native_crop_box = (int(cx0), int(cy0), int(cx0 + cs), int(cy0 + cs))
    else:
        # Image smaller than native_crop_size -> is_native_valid is guaranteed False.
        # Return deterministic centered zero/pad placeholder (never resampled as a fake native crop).
        native_crop = np.full((cs, cs, 3), int(pad_value), dtype=np.uint8)
        copy_h = min(h, cs)
        copy_w = min(w, cs)
        dy = (cs - copy_h) // 2
        dx = (cs - copy_w) // 2
        native_crop[dy : dy + copy_h, dx : dx + copy_w, :] = native_u8[:copy_h, :copy_w, :]
        native_crop_box = (0, 0, int(copy_w), int(copy_h))

    return DualViewSample(
        global_view=global_view,
        valid_rect=valid_rect,
        valid_mask=valid_mask,
        native_crop=native_crop,
        native_crop_box=native_crop_box,
        is_native_valid=is_native_valid,
        orig_size=(w, h),
    )


# ===========================================================================
# Built-in Fast CPU Self-Test
# ===========================================================================
def _make_synthetic_pattern_rgb(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Deterministic multi-frequency synthetic RGB image (uint8 `[H, W, 3]`) for CPU self-tests."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    r = 0.5 + 0.35 * np.sin(2.0 * math.pi * (3.0 * xx + 1.5 * yy)) + 0.12 * np.cos(2.0 * math.pi * 17.0 * xx)
    g = 0.5 + 0.35 * np.cos(2.0 * math.pi * (2.0 * yy - 2.5 * xx)) + 0.10 * np.sin(2.0 * math.pi * 23.0 * yy)
    b = 0.45 + 0.30 * np.sin(2.0 * math.pi * (4.0 * xx * yy)) + 0.08 * rng.standard_normal((h, w))
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def run_self_test() -> int:
    t0 = time.perf_counter()
    print(f"[v13_dataset_aug] Running CPU self-test (HAS_PIL={HAS_PIL}, HAS_TORCH={HAS_TORCH})...")

    # 1. Pre-Downsample Wild Camera-Print Physics v4 (Pure NumPy)
    aug = WildCameraPrintAugmenterV4(work_size=384, target_size=256, normalize_output=False)
    batch_u8 = np.stack(
        [_make_synthetic_pattern_rgb(384, 384, seed=10 + i).transpose(2, 0, 1) for i in range(4)],
        axis=0,
    )
    modes = np.array([0, 1, 2, 2], dtype=np.int32)
    is_already_print = np.array([False, False, False, True], dtype=bool)
    rng = np.random.default_rng(2026)

    out_np = aug.apply_np(batch_u8, modes, is_already_print=is_already_print, rng=rng)
    assert out_np.shape == (4, 3, 256, 256), f"Unexpected output shape: {out_np.shape}"
    assert np.isfinite(out_np).all(), "Non-finite values in WildCameraPrintAugmenterV4 output"
    assert float(out_np.min()) >= 0.0 and float(out_np.max()) <= 1.0, "Output out of [0, 1]"

    # Verify sample 3 (mode=2, is_already_print=True) matches pure clean downsample (NEVER double-printed!)
    clean_ref = aug.apply_np(
        batch_u8[3:4],
        np.array([0], dtype=np.int32),
        is_already_print=np.array([True]),
        rng=np.random.default_rng(999),
    )
    max_diff_ap = float(np.max(np.abs(out_np[3:4] - clean_ref)))
    assert max_diff_ap < 1e-6, f"is_already_print=True was mutated (max_diff={max_diff_ap})!"

    # Verify sample 2 (mode=2, is_already_print=False) WAS meaningfully transformed by camera-print physics
    clean_ref_2 = aug.apply_np(batch_u8[2:3], np.array([0], dtype=np.int32), rng=np.random.default_rng(999))
    diff_print = float(np.mean(np.abs(out_np[2:3] - clean_ref_2)))
    assert diff_print > 0.015, f"Camera-print physics had unexpectedly tiny effect ({diff_print:.5f})"

    # Verify JPEG 4:2:0 chroma subsampling alters high-frequency chroma more than 4:4:4
    ch_checker = np.zeros((1, 3, 64, 64), dtype=np.float32)
    yy_c, xx_c = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    cb_pat = ((xx_c + yy_c) % 2).astype(np.float32)
    ch_checker[0, 0] = 0.5 + 0.35 * (cb_pat - 0.5)
    ch_checker[0, 1] = 0.5 - 0.25 * (cb_pat - 0.5)
    ch_checker[0, 2] = 0.5 + 0.35 * (cb_pat - 0.5)
    j444 = jpeg_dct8_420_np(ch_checker, quality=92.0, use_420=False)
    j420 = jpeg_dct8_420_np(ch_checker, quality=92.0, use_420=True)
    err444 = float(np.mean(np.abs(j444 - ch_checker)))
    err420 = float(np.mean(np.abs(j420 - ch_checker)))
    assert err420 > err444 * 1.5, f"4:2:0 should attenuate 1px chroma checkerboard more than 4:4:4 ({err420} vs {err444})"
    print(
        f"  [PASS] WildCameraPrintAugmenterV4 (384->256): print_mae={diff_print:.4f}, "
        f"already_print_guard_diff={max_diff_ap:.2e}, jpeg_420_vs_444={err420:.4f}/{err444:.4f}"
    )

    # 2. Optional PyTorch CPU verification if torch is installed
    if HAS_TORCH:
        aug_t = WildCameraPrintAugmenterV4(work_size=384, target_size=256, normalize_output=False)
        x_t = torch.from_numpy(batch_u8)
        m_t = torch.tensor([0, 1, 2, 2], dtype=torch.int64)
        ap_t = torch.tensor([False, False, False, True], dtype=torch.bool)
        out_t = aug_t(x_t, m_t, is_already_print=ap_t)
        assert tuple(out_t.shape) == (4, 3, 256, 256)
        assert torch.isfinite(out_t).all()
        clean_t = aug_t(x_t[3:4], torch.tensor([0]), is_already_print=torch.tensor([True]))
        assert float((out_t[3:4] - clean_t).abs().max().item()) < 1e-6
        print("  [PASS] WildCameraPrintAugmenterV4 PyTorch static-shape forward + double-print guard")

    # 3. Codec-Parity, 2-hop Social Re-Compression & DDA Recon-Pair Alignment
    if HAS_PIL:
        src_rgb = _make_synthetic_pattern_rgb(400, 520, seed=42)
        for cname in ("jpeg_420", "jpeg_444", "webp", "png"):
            raw, ext = encode_image_bytes(src_rgb, codec=cname, quality=82)
            assert len(raw) > 100 and ext in ("jpg", "webp", "png")
        soc_im, soc_bytes, soc_info = apply_social_recompression_chain(
            src_rgb, rng=random.Random(7), two_hop=True
        )
        assert soc_info["num_hops"] == 2 and len(soc_bytes) > 100
        assert soc_im.mode == "RGB"

        # Simulate blurred/color-shifted VAE reconstruction X_rec and run DDA alignment
        rec_f = _sep_gaussian_np((src_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)[None, ...])[0]
        rec_f = np.clip(rec_f * 0.94 + 0.03, 0.0, 1.0)
        rec_u8 = np.clip(np.round(rec_f.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        aligned = align_recon_pair_codec_and_freq(
            src_rgb, rec_u8, codec="jpeg_420", quality=86, color_align_strength=0.8, freq_align_strength=0.4
        )
        assert aligned["real_rgb"].shape == src_rgb.shape
        assert aligned["recon_rgb"].shape == src_rgb.shape
        assert aligned["real_bytes"][:2] == b"\xff\xd8" and aligned["recon_bytes"][:2] == b"\xff\xd8"
        mean_gap_before = abs(float(src_rgb.mean()) - float(rec_u8.mean()))
        mean_gap_after = abs(float(aligned["real_rgb"].mean()) - float(aligned["recon_rgb"].mean()))
        assert mean_gap_after < mean_gap_before, "DDA color alignment should narrow mean brightness gap"
        print(
            f"  [PASS] Codec-parity + 2-hop social ({soc_info['final_codec']}, {len(soc_bytes)}B) "
            f"+ DDA pair align (mean_gap {mean_gap_before:.2f} -> {mean_gap_after:.2f})"
        )

    # 4. Irregular Soft-Feathered Inpainting/Splice Masks
    x_f = batch_u8[:, :, :256, :256].astype(np.float32) * (1.0 / 255.0)
    y_bin = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    pr_mask = np.array([False, False, False, True], dtype=bool)
    x_mix, mask_hw, dense_y, global_y, active = apply_soft_splice_masks(
        x_f, y_bin, pr_mask, grid_size=32, prob=1.0, rng=np.random.default_rng(123)
    )
    assert x_mix.shape == (4, 3, 256, 256)
    assert mask_hw.shape == (4, 1, 256, 256)
    assert dense_y.shape == (4, 32, 32)
    assert global_y.shape == (4,)
    assert not bool(active[3]), "is_print=True sample must NEVER be spliced!"
    assert float(mask_hw[3].max()) == 0.0, "is_print=True sample must have all-zero splice mask!"
    assert bool(active[0]) and bool(active[2]), "Non-print samples with opposite donors must splice at prob=1.0"
    # Verify genuine soft feathering (not binary hard CutMix rectangle)
    soft_pixels = int(np.sum((mask_hw[0] > 0.05) & (mask_hw[0] < 0.95)))
    assert soft_pixels > 50, f"Expected soft-feathered boundary pixels, got {soft_pixels}"
    print(f"  [PASS] apply_soft_splice_masks: mask_hw={mask_hw.shape}, dense_y={dense_y.shape}, soft_boundary_px={soft_pixels}")

    # 5. Dual-View Sampler (aspect-preserving letterbox + exact 1:1 native crop)
    land = _make_synthetic_pattern_rgb(512, 1024, seed=101)
    dv_land = extract_global_and_native_views(
        land, target_size=252, native_crop_size=256, is_print=False, crop_strategy="high_detail", rng=random.Random(5)
    )
    assert dv_land.global_view.shape == (252, 252, 3)
    assert dv_land.valid_mask.shape == (252, 252)
    x0, y0, x1, y1 = dv_land.valid_rect
    assert (x1 - x0) == 252 and (y1 - y0) == 126, f"Expected 252x126 letterbox for 2:1 image, got {dv_land.valid_rect}"
    assert np.array_equal(dv_land.global_view[0, :, :], dv_land.global_view[y0, :, :]), "Default letterbox must edge-replicate top border (Blood parity)"
    assert np.array_equal(dv_land.global_view[-1, :, :], dv_land.global_view[y1 - 1, :, :]), "Default letterbox must edge-replicate bottom border (Blood parity)"
    assert dv_land.is_native_valid is True
    cx0, cy0, cx1, cy1 = dv_land.native_crop_box
    assert np.array_equal(dv_land.native_crop, land[cy0:cy1, cx0:cx1, :]), "Native crop must be exact 1:1 un-resampled!"

    # Small image (<256) -> is_native_valid=False
    small = _make_synthetic_pattern_rgb(200, 320, seed=102)
    dv_small = extract_global_and_native_views(small, target_size=256, native_crop_size=256, is_print=False)
    assert dv_small.is_native_valid is False and dv_small.native_crop.shape == (256, 256, 3)

    # Photographed print (`is_print=True`) -> is_native_valid=False even when large!
    dv_print = extract_global_and_native_views(land, target_size=256, native_crop_size=256, is_print=True)
    assert dv_print.is_native_valid is False and dv_print.native_crop.shape == (256, 256, 3)

    # Verify sibling dataloader PIL + 4-tuple unpacking compatibility (`train_colab_slop_v13_unified.py`)
    if HAS_PIL:
        pil_land = Image.fromarray(land, mode="RGB")
        g_chw, n_chw, vrect_xywh, orig_min = extract_global_and_native_views(pil_land, 256)
        assert g_chw.shape == (3, 256, 256) and n_chw.shape == (3, 256, 256)
        assert vrect_xywh == (0, 64, 256, 128) and orig_min == 512

    print(
        f"  [PASS] extract_global_and_native_views: landscape_rect={dv_land.valid_rect}, "
        f"exact_1to1_crop=True, small_valid={dv_small.is_native_valid}, print_valid={dv_print.is_native_valid}"
    )

    dt = time.perf_counter() - t0
    print(f"[v13_dataset_aug] ALL SELF-TESTS PASSED in {dt:.2f}s!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Slop Check v13 Dataset Augmentation & Dual-View Module")
    parser.add_argument("--self-test", action="store_true", help="Run fast CPU-only self-test suite")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
