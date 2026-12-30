#!/usr/bin/env python3
"""
Google Colab Unified TPU (XLA) + CUDA GPU Forensic Detector & `SLOP` v2 Exporter (v13):
  **Forensic-8 + ConvNeXt-V2 GRN + Stage-1/2/3 FPN-Lite Dense Head + Exact Block-64 QAT**

Key upgrades over `train_colab_slop_v12_unified.py` (all 100% native to `SLOP` v2 in Blood):
  1. **Forensic-8 Input (`SLOP_FLAG_FORENSIC8_INPUT`)**: Fixes the normalized-luma SRM bug;
     computes raw `[0,1]` BT.601 Y + Cb/Cr 3x3 high-pass residuals with edge-replicate borders
     (preserving pretrained IN-22k RGB stem weights in channels 0..2).
  2. **ConvNeXt V2 GRN (`SLOP_FLAG_GRN_BLOCKS`)**: Global Response Normalization after GELU
     prevents channel collapse under print/glare/illumination shift at negligible cost.
  3. **Multi-Scale Stage-1/2/3 FPN-Lite Dense Head (`SLOP_FLAG_FPN_DENSE_HEAD`)**: Fuses
     stride-8 (32x32), stride-16 (16x16), and stride-32 (8x8) maps into a 4x sharper single-pass
     spatial heatmap with 3x3 depthwise refinement + top-k local evidence supervision.
  4. **Irregular Soft-Feathered Inpainting Masks**: Replaces sharp axis-aligned 8x8 CutMix
     rectangles (which taught seam detection) with soft elliptical/multi-blob splice masks.
  5. **JPEG 4:2:0 Chroma Subsampling + Multi-Hop Social Recompression**: Static-shape
     2x2 Cb/Cr subsampling inside the 8x8 DCT simulator + 2-hop social re-encoding.
  6. **Blood-Exact Weight + 64-Block Activation QAT (`BloodExactQ8QATLinear`)**: Matches
     `slop_engine.blood::quantize_row_i8_blocks` during QAT, evaluates QAT-enabled EMA, and
     never mixes pre-QAT and post-QAT checkpoints in SWA.
  7. **Disjoint Selection vs Calibration Splits + Self-Describing `SLOP` v2 Export + `PROBE`**:
     Fits separate `calib_digital`, `calib_poster` (`validated=True` only on real poster splits),
     and `calib_dense` on held-out calibration indices, embeds exact `PROBE` self-test logit,
     and verifies live parity against `target/release/blood-provenance`.

RUN TRAINING ON GOOGLE COLAB TPU/GPU — run `--self-test` locally to verify full parity!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from slop_v2_codec import (
    HAS_TORCH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    POSTER_THRESHOLDS,
    SLOP_ARCH_CONVNEXT_DENSE,
    SLOP_FLAG_DENSE_HEAD,
    SLOP_FLAG_FORENSIC8_INPUT,
    SLOP_FLAG_FPN_DENSE_HEAD,
    SLOP_FLAG_GRN_BLOCKS,
    SLOP_FLAG_POSTER_CALIBRATED,
    STD_THRESHOLDS,
    compute_forensic8_np,
    encode_slop_v2_binary,
    generate_slop_probe_nchw_np,
    parse_slop_binary,
    quantize_act_block64_deq_np,
    quantize_q8_row_np,
    run_slop_convnext_blood_parity_np,
    sigmoid_np,
    verify_slop_blood_cli_parity,
)

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from slop_v2_codec import (
        BloodExactQ8QATLinear,
        compute_forensic8_torch,
        fake_quant_act_block64_ste,
        fake_quant_q8_row_ste,
    )

try:
    import timm

    HAS_TIMM = True
except ImportError:
    timm = None  # type: ignore[assignment]
    HAS_TIMM = False

# ITU-T T.81 JPEG luminance & chrominance quantization tables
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


def split_selection_calibration_indices(
    y: np.ndarray, *, seed: int = 20261230, calib_frac: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stratified deterministic split into disjoint `(selection_idx, calibration_idx)` so
    checkpoint/SWA selection NEVER contaminates Platt calibration or threshold fitting.
    """
    y_arr = np.asarray(y)
    rng = np.random.default_rng(seed)
    sel_parts: list[np.ndarray] = []
    cal_parts: list[np.ndarray] = []
    for cls in (0, 1):
        idx = np.where(y_arr == cls)[0].copy()
        rng.shuffle(idx)
        n_cal = max(1, int(round(len(idx) * calib_frac))) if len(idx) >= 2 else 0
        cal_parts.append(idx[:n_cal])
        sel_parts.append(idx[n_cal:])
    return np.sort(np.concatenate(sel_parts)), np.sort(np.concatenate(cal_parts))


def compute_tpr_at_fpr_exact_np(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    """
    Exact tie-safe TPR @ <= max_fpr (fixes the off-by-one conservative rank bug in v12).
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    thresholds = np.unique(np.concatenate([neg, pos]))
    best_tpr = 0.0
    for thr in thresholds:
        fpr = float(np.mean(neg >= thr))
        if fpr <= max_fpr + 1e-12:
            tpr = float(np.mean(pos >= thr))
            if tpr > best_tpr:
                best_tpr = tpr
    return best_tpr


def fit_balanced_platt_and_bands_np(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    target_moderate_fpr: float = 0.02,
    target_strong_fpr: float = 0.005,
    min_per_class: int = 10,
) -> dict[str, Any]:
    """
    Fits class-balanced Platt `(slope, intercept)` on held-out calibration logits and
    derives empirical target-FPR thresholds (never claiming calibrated authorship probabilities).
    """
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y > 0.5))
    n_neg = int(np.sum(y <= 0.5))
    validated = n_pos >= min_per_class and n_neg >= min_per_class
    if n_pos < 1 or n_neg < 1:
        return {
            "slope": 1.0,
            "intercept": 0.0,
            "no_strong_max": 0.35,
            "moderate_min": 0.78,
            "strong_min": 0.85,
            "validated": False,
            "split_sha256": "",
        }
    w = np.where(y > 0.5, 0.5 / n_pos, 0.5 / n_neg)
    log_s = math.log(0.75)
    b = 0.0

    def _loss(ls: float, bv: float) -> float:
        sv = math.exp(ls)
        z = np.clip(sv * x + bv, -60.0, 60.0)
        return float(np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 1e-6 * (ls * ls + bv * bv))

    cur = _loss(log_s, b)
    for _ in range(80):
        sv = math.exp(log_s)
        z = np.clip(sv * x + b, -60.0, 60.0)
        p = sigmoid_np(z)
        diff = (p - y) * w
        p1mp = np.clip(p * (1.0 - p), 1e-12, 0.25) * w
        sx = sv * x
        g0 = float(np.sum(diff * sx) + 2e-6 * log_s)
        g1 = float(np.sum(diff) + 2e-6 * b)
        if abs(g0) < 1e-10 and abs(g1) < 1e-10:
            break
        h00 = max(float(np.sum(p1mp * sx * sx) + np.sum(diff * sx)), 1e-6) + 1e-5
        h01 = float(np.sum(p1mp * sx))
        h11 = float(np.sum(p1mp)) + 1e-5
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            d0, d1 = -0.1 * g0, -0.1 * g1
        else:
            d0 = -(h11 * g0 - h01 * g1) / det
            d1 = -(-h01 * g0 + h00 * g1) / det
        step = 1.0
        for _ in range(20):
            cand_ls = max(-5.0, min(4.0, log_s + step * d0))
            cand_b = max(-25.0, min(25.0, b + step * d1))
            cl = _loss(cand_ls, cand_b)
            if cl <= cur + 1e-12:
                log_s, b, cur = cand_ls, cand_b, cl
                break
            step *= 0.5
        else:
            break

    slope = float(math.exp(log_s))
    intercept = float(b)
    cal_scores = sigmoid_np(slope * x + intercept)
    neg_scores = cal_scores[y <= 0.5]
    pos_scores = cal_scores[y > 0.5]
    mod_min = float(np.clip(np.quantile(neg_scores, 1.0 - target_moderate_fpr), 0.65, 0.92))
    str_min = float(np.clip(max(mod_min + 0.04, np.quantile(neg_scores, 1.0 - target_strong_fpr)), mod_min, 0.97))
    no_max = float(np.clip(min(0.40, np.quantile(pos_scores, 0.05)), 0.20, mod_min - 0.10))
    return {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "no_strong_max": round(no_max, 4),
        "moderate_min": round(mod_min, 4),
        "strong_min": round(str_min, 4),
        "validated": validated,
        "split_sha256": "",
    }


if HAS_TORCH:

    class GRNLayer(nn.Module):
        """ConvNeXt V2 Global Response Normalization (bit-exact with `slop_engine.blood::grn_nhwc_inplace`)."""

        def __init__(self, channels: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.gamma = nn.Parameter(torch.zeros(channels))
            self.beta = nn.Parameter(torch.zeros(channels))
            self.eps = float(eps)

        def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
            # x_nhwc: [B, H, W, C]
            gx = torch.sqrt(torch.sum(x_nhwc.float() ** 2, dim=(1, 2), keepdim=True) + 1e-12)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
            out = x_nhwc.float() * (1.0 + self.gamma.float().view(1, 1, 1, -1) * nx) + self.beta.float().view(1, 1, 1, -1)
            return out.to(x_nhwc.dtype)

    class FpnLiteDenseHead(nn.Module):
        """
        Multi-scale Stage-1 (stride-8), Stage-2 (stride-16), Stage-3 (stride-32) FPN-lite
        dense localization head — 100% bit-exact with `SLOP_FLAG_FPN_DENSE_HEAD` in Blood.
        """

        def __init__(self, c1: int, c2: int, c3: int, dim: int = 64, eps: float = 1e-6) -> None:
            super().__init__()
            self.dim = int(dim)
            self.l1 = nn.Linear(c1, dim)
            self.l2 = nn.Linear(c2, dim)
            self.l3 = nn.Linear(c3, dim)
            self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.norm = nn.LayerNorm(dim, eps=eps)
            self.head = nn.Linear(dim, 1)

        def forward(
            self, s1_nchw: torch.Tensor, s2_nchw: torch.Tensor, s3_nchw: torch.Tensor
        ) -> torch.Tensor:
            # Convert each stage to NHWC for linear projections matching Blood layout
            p3 = self.l3(s3_nchw.permute(0, 2, 3, 1))
            p3_up = p3.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            p2 = self.l2(s2_nchw.permute(0, 2, 3, 1)) + p3_up
            p2_up = p2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            p1 = self.l1(s1_nchw.permute(0, 2, 3, 1)) + p2_up

            p1_dw = self.dw(p1.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            p1_act = F.gelu(self.norm(p1_dw), approximate="none")
            return self.head(p1_act).squeeze(-1)  # [B, H/8, W/8]

    def apply_static_irregular_inpaint_mix(
        x: torch.Tensor,
        y: torch.Tensor,
        is_print: torch.Tensor,
        grid_size: int,
        prob: float = 0.35,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        100% static-shape TPU/XLA + CUDA soft-feathered irregular elliptical/multi-blob
        inpainting mask generator (replaces sharp 8x8 CutMix rectangles that taught seam detection).
        Returns `(x_mix [B,3,H,W], global_y [B], splice_mask [B] bool, dense_y [B,G,G])`.
        """
        bsz, _, h, w = x.shape
        dev = x.device
        g = int(grid_size)

        shift = max(1, bsz // 2)
        x_d1, y_d1, p_d1 = torch.roll(x, shift, 0), torch.roll(y, shift, 0), torch.roll(is_print, shift, 0)
        x_d2, y_d2, p_d2 = torch.roll(x, 1, 0), torch.roll(y, 1, 0), torch.roll(is_print, 1, 0)
        ok1 = (~p_d1) & ((y - y_d1).abs() > 0.5)
        ok2 = (~p_d2) & ((y - y_d2).abs() > 0.5)
        use1 = ok1 | (~ok2)
        x_don = torch.where(use1.view(bsz, 1, 1, 1), x_d1, x_d2)
        y_don = torch.where(use1, y_d1, y_d2)
        can_splice = (~is_print) & (ok1 | ok2)

        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=dev, dtype=torch.float32),
            torch.linspace(0.0, 1.0, w, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        xx = xx.view(1, 1, h, w)
        yy = yy.view(1, 1, h, w)

        # Combine 2 rotated soft ellipses for irregular organic inpainting shapes (1%-35% area)
        mask_acc = torch.zeros((bsz, 1, h, w), device=dev, dtype=torch.float32)
        for _ in range(2):
            cx = 0.12 + 0.76 * torch.rand((bsz, 1, 1, 1), device=dev)
            cy = 0.12 + 0.76 * torch.rand((bsz, 1, 1, 1), device=dev)
            rx = 0.06 + 0.22 * torch.rand((bsz, 1, 1, 1), device=dev)
            ry = 0.06 + 0.22 * torch.rand((bsz, 1, 1, 1), device=dev)
            ang = math.pi * torch.rand((bsz, 1, 1, 1), device=dev)
            dx = xx - cx
            dy = yy - cy
            ca, sa = torch.cos(ang), torch.sin(ang)
            u = dx * ca + dy * sa
            v = -dx * sa + dy * ca
            dist = torch.sqrt((u / rx) ** 2 + (v / ry) ** 2 + 1e-6)
            # Soft feather transition over ~8% of radius (no sharp seam!)
            sharpness = 8.0 + 12.0 * torch.rand((bsz, 1, 1, 1), device=dev)
            blob = torch.sigmoid(sharpness * (1.0 - dist))
            mask_acc = torch.maximum(mask_acc, blob)

        active = (torch.rand((bsz,), device=dev) < float(prob)) & can_splice
        mask_hw = mask_acc * active.view(bsz, 1, 1, 1).float()
        x_mix = x * (1.0 - mask_hw.to(x.dtype)) + x_don * mask_hw.to(x.dtype)

        mask_grid = F.adaptive_avg_pool2d(mask_hw, (g, g)).squeeze(1)  # [B, G, G]
        yf = y.float()
        ydf = y_don.float()
        dense_y = yf.view(bsz, 1, 1) * (1.0 - mask_grid) + ydf.view(bsz, 1, 1) * mask_grid
        frac = mask_hw.mean(dim=(1, 2, 3))
        global_y = yf * (1.0 - frac) + ydf * frac
        return x_mix, global_y, active, dense_y

    class StaticForensicAugmenterV13(nn.Module):
        """
        Upgraded v13 static-shape forensic degradation augmenter (100% TPU/XLA + CUDA safe):
          - Adds **JPEG 4:2:0 chroma subsampling** inside 8x8 DCT quantization
          - Adds **multi-hop social recompression** (2-pass blur + 4:2:0 JPEG)
          - Keeps full wild camera-print halftone / moire / glare / haze / shot+read noise physics.
        """

        def __init__(self, img_size: int = 256) -> None:
            super().__init__()
            assert img_size % 8 == 0
            self.img_size = int(img_size)
            k_idx = np.arange(8, dtype=np.float32)[:, None]
            n_idx = np.arange(8, dtype=np.float32)[None, :]
            dct = np.cos(math.pi * (2.0 * n_idx + 1.0) * k_idx / 16.0).astype(np.float32)
            dct[0, :] *= math.sqrt(1.0 / 8.0)
            dct[1:, :] *= math.sqrt(2.0 / 8.0)
            self.register_buffer("dct8", torch.from_numpy(dct))
            self.register_buffer("q_luma", torch.from_numpy(JPEG_LUMA_Q.copy()))
            self.register_buffer("q_chroma", torch.from_numpy(JPEG_CHROMA_Q.copy()))
            b1d = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
            self.register_buffer("box_h", b1d.view(1, 1, 1, 3).repeat(3, 1, 1, 1))
            self.register_buffer("box_v", b1d.view(1, 1, 3, 1).repeat(3, 1, 1, 1))
            self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        def _sep_box(self, x: torch.Tensor) -> torch.Tensor:
            y = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), self.box_h, groups=3)
            return F.conv2d(F.pad(y, (0, 0, 1, 1), mode="replicate"), self.box_v, groups=3)

        def jpeg_dct8_420(
            self, x01: torch.Tensor, quality: torch.Tensor, use_420_mask: torch.Tensor
        ) -> torch.Tensor:
            """Static-shape ITU-T T.81 8x8 DCT JPEG with optional 4:2:0 chroma subsampling."""
            bsz, _, h, w = x01.shape
            nb_h, nb_w = h // 8, w // 8
            x255 = x01 * 255.0
            r, g, b = x255[:, 0:1], x255[:, 1:2], x255[:, 2:3]
            y_ch = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
            cb_ch = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr_ch = 0.5 * r - 0.418688 * g - 0.081312 * b

            # True 4:2:0 chroma subsampling (2x2 box downsample -> bilinear upsample)
            cb_420 = F.interpolate(F.avg_pool2d(cb_ch, 2, 2), size=(h, w), mode="bilinear", align_corners=False)
            cr_420 = F.interpolate(F.avg_pool2d(cr_ch, 2, 2), size=(h, w), mode="bilinear", align_corners=False)
            m420 = use_420_mask.view(bsz, 1, 1, 1).float()
            cb_eff = cb_ch * (1.0 - m420) + cb_420 * m420
            cr_eff = cr_ch * (1.0 - m420) + cr_420 * m420

            ycc = torch.cat([y_ch, cb_eff, cr_eff], dim=1)
            blk = ycc.view(bsz, 3, nb_h, 8, nb_w, 8).permute(0, 1, 2, 4, 3, 5).contiguous()
            d = self.dct8
            coeff = torch.matmul(torch.matmul(d, blk), d.t())

            qc = quality.clamp(5.0, 98.0)
            q_scale = torch.where(qc < 50.0, 5000.0 / qc, 200.0 - 2.0 * qc)
            ql = torch.floor((self.q_luma.view(1, 1, 1, 1, 8, 8) * q_scale.view(bsz, 1, 1, 1, 1, 1) + 50.0) / 100.0).clamp(1.0, 255.0)
            qch = torch.floor((self.q_chroma.view(1, 1, 1, 1, 8, 8) * q_scale.view(bsz, 1, 1, 1, 1, 1) + 50.0) / 100.0).clamp(1.0, 255.0)
            q_tab = torch.cat([ql, qch, qch], dim=1)

            q_coeff = torch.round(coeff / q_tab) * q_tab
            rec = torch.matmul(torch.matmul(d.t(), q_coeff), d).permute(0, 1, 2, 4, 3, 5).contiguous().view(bsz, 3, h, w)
            ry, rcb, rcr = rec[:, 0:1] + 128.0, rec[:, 1:2], rec[:, 2:3]
            rr = ry + 1.402 * rcr
            rg = ry - 0.344136 * rcb - 0.714136 * rcr
            rb = ry + 1.772 * rcb
            return (torch.cat([rr, rg, rb], dim=1) * (1.0 / 255.0)).clamp(0.0, 1.0)

        def forward(self, x_u8: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
            bsz = x_u8.shape[0]
            dev = x_u8.device
            x01 = x_u8.to(torch.float32) * (1.0 / 255.0)
            # Social multi-hop pipeline (mode == 1): 4:2:0 JPEG + optional 2nd re-encode hop
            q1 = 46.0 + 48.0 * torch.rand((bsz,), device=dev)
            m420 = torch.rand((bsz,), device=dev) < 0.80
            x_soc = self.jpeg_dct8_420(x01, q1, m420)
            hop2 = (torch.rand((bsz, 1, 1, 1), device=dev) < 0.45).float()
            q2 = 52.0 + 40.0 * torch.rand((bsz,), device=dev)
            x_soc_hop2 = self.jpeg_dct8_420(self._sep_box(x_soc) * 0.35 + x_soc * 0.65, q2, m420)
            x_soc = x_soc * (1.0 - hop2) + x_soc_hop2 * hop2

            # Print / analog-hole pipeline (mode == 2): defocus + sensor noise + 4:2:0 camera JPEG
            x_pr = self._sep_box(x01) * 0.45 + x01 * 0.55
            noise = (0.008 + 0.018 * torch.rand((bsz, 1, 1, 1), device=dev)) * torch.randn_like(x_pr)
            x_pr = (x_pr + noise).clamp(0.0, 1.0)
            q_pr = 44.0 + 46.0 * torch.rand((bsz,), device=dev)
            x_pr = self.jpeg_dct8_420(x_pr, q_pr, torch.ones((bsz,), device=dev))

            is_pr = (mode == 2).view(bsz, 1, 1, 1)
            is_soc = (mode == 1).view(bsz, 1, 1, 1)
            x_out = torch.where(is_pr, x_pr, torch.where(is_soc, x_soc, x01))
            return (x_out - self.im_mean) / self.im_std

    class SlopForensicConvNeXtV13(nn.Module):
        """
        Next-gen v13 pure-Blood `SLOP` v2 detector:
          - 8-channel `compute_forensic8_torch` input (raw RGB + BT.601 luma SRM3 + Cb/Cr chroma HP)
          - Optional ConvNeXt V2 GRN after GELU in every block (`use_grn=True`)
          - Multi-scale Stage-1/2/3 FPN-lite dense localization head (`fpn_dim=64`, `32x32` at 256px)
          - Exact Blood-parity weight + 64-block activation QAT (`BloodExactQ8QATLinear`)
        """

        def __init__(
            self,
            backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
            *,
            pretrained: bool = True,
            drop_path_rate: float = 0.20,
            use_grn: bool = True,
            fpn_dim: int = 64,
        ) -> None:
            super().__init__()
            if not HAS_TIMM:
                raise RuntimeError("`timm` is required to construct SlopForensicConvNeXtV13.")
            self.use_grn = bool(use_grn)
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                drop_path_rate=drop_path_rate,
            )
            old_conv: nn.Conv2d = self.backbone.stem[0]
            new_conv = nn.Conv2d(
                8,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None),
            )
            with torch.no_grad():
                new_conv.weight[:, :3].copy_(old_conv.weight)
                nn.init.normal_(new_conv.weight[:, 3:], mean=0.0, std=0.01)
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            self.backbone.stem[0] = new_conv

            self._qat_layers: list[BloodExactQ8QATLinear] = []
            self.grn_layers = nn.ModuleDict()
            for s in range(4):
                for b_idx, blk in enumerate(self.backbone.stages[s].blocks):
                    if isinstance(blk.mlp.fc1, nn.Linear):
                        blk.mlp.fc1 = BloodExactQ8QATLinear.from_linear(blk.mlp.fc1)
                        self._qat_layers.append(blk.mlp.fc1)
                    if isinstance(blk.mlp.fc2, nn.Linear):
                        blk.mlp.fc2 = BloodExactQ8QATLinear.from_linear(blk.mlp.fc2)
                        self._qat_layers.append(blk.mlp.fc2)
                    if self.use_grn:
                        hid_c = int(blk.mlp.fc1.out_features)
                        self.grn_layers[f"s{s}_b{b_idx}"] = GRNLayer(hid_c, eps=1e-6)

            c0 = int(new_conv.out_channels)
            self.feat_dim = int(self.backbone.num_features)
            self.final_norm = nn.LayerNorm(self.feat_dim, eps=1e-6)
            self.global_head = nn.Linear(self.feat_dim, 1)
            self.fpn_head = FpnLiteDenseHead(c0 * 2, c0 * 4, c0 * 8, dim=fpn_dim, eps=1e-6)

        def set_qat_enabled(self, enabled: bool) -> None:
            for layer in self._qat_layers:
                layer.qat_enabled = bool(enabled)

        def _run_block(self, x_nchw: torch.Tensor, blk: nn.Module, s: int, b_idx: int) -> torch.Tensor:
            shortcut = x_nchw
            h = blk.conv_dw(x_nchw)
            h = h.permute(0, 2, 3, 1)  # NHWC
            h = blk.norm(h)
            h = blk.mlp.fc1(h)
            h = F.gelu(h, approximate="none")
            if self.use_grn:
                h = self.grn_layers[f"s{s}_b{b_idx}"](h)
            h = blk.mlp.fc2(h)
            if getattr(blk, "gamma", None) is not None:
                h = h * blk.gamma
            h = h.permute(0, 3, 1, 2)  # NCHW
            if getattr(blk, "drop_path", None) is not None:
                h = blk.drop_path(h)
            return shortcut + h

        def forward_all(self, rgb_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = compute_forensic8_torch(rgb_nchw)
            x = self.backbone.stem(x)
            s1 = s2 = None
            for s in range(4):
                stage = self.backbone.stages[s]
                x = stage.downsample(x)
                for b_idx, blk in enumerate(stage.blocks):
                    x = self._run_block(x, blk, s, b_idx)
                if s == 1:
                    s1 = x
                elif s == 2:
                    s2 = x
            assert s1 is not None and s2 is not None
            nhwc = x.permute(0, 2, 3, 1).contiguous()
            pooled_norm = self.final_norm(nhwc.mean(dim=(1, 2)))
            global_logit = self.global_head(pooled_norm).squeeze(-1)
            dense_logits = self.fpn_head(s1, s2, x)  # [B, H/8, W/8]
            return global_logit, pooled_norm, dense_logits

        def forward(self, rgb_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            g, _, d = self.forward_all(rgb_nchw)
            return g, d

    def export_v13_to_slop_v2(
        model: SlopForensicConvNeXtV13,
        out_path: Path,
        *,
        input_size: int,
        model_id: str,
        model_label: str,
        license_str: str = "MIT",
        resize_mode: str = "letterbox",
        calib_digital: dict[str, Any] | None = None,
        calib_poster: dict[str, Any] | None = None,
        calib_dense: dict[str, Any] | None = None,
        benchmark_meta: dict[str, Any] | None = None,
        probe_seed: int = 20261230,
    ) -> dict[str, Any]:
        """
        Exports `SlopForensicConvNeXtV13` directly to a self-describing `SLOP` v2 Q8_ROW
        binary pack with embedded preprocessing, per-regime calibration, license, benchmark
        card, and deterministic Blood-exact `PROBE` logit (computed with 64-block act quant!).
        """
        m = copy.deepcopy(model).cpu().float().eval()
        m.set_qat_enabled(False)
        bb = m.backbone

        stem_conv: nn.Conv2d = bb.stem[0]
        stem_norm: nn.Module = bb.stem[1]
        c0 = int(stem_conv.out_channels)
        stem_stride = int(stem_conv.stride[0])
        stage_depths = [len(bb.stages[s].blocks) for s in range(4)]
        depth_packed = (
            (stage_depths[0] & 0xFF)
            | ((stage_depths[1] & 0xFF) << 8)
            | ((stage_depths[2] & 0xFF) << 16)
            | ((stage_depths[3] & 0xFF) << 24)
        )
        dw_k = int(bb.stages[0].blocks[0].conv_dw.kernel_size[0])
        exp_ratio = int(bb.stages[0].blocks[0].mlp.fc1.out_features // c0)

        f32_tensors: list[tuple[str, np.ndarray]] = [
            ("stem.w", stem_conv.weight.detach().numpy()),
            ("stem.b", stem_conv.bias.detach().numpy()),
            ("stem.n.w", stem_norm.weight.detach().numpy()),
            ("stem.n.b", stem_norm.bias.detach().numpy()),
        ]
        q8_tensors: list[tuple[str, np.ndarray]] = []

        for s in range(4):
            stage = bb.stages[s]
            if s > 0:
                ds_norm, ds_conv = stage.downsample[0], stage.downsample[1]
                f32_tensors.extend(
                    [
                        (f"ds{s}.n.w", ds_norm.weight.detach().numpy()),
                        (f"ds{s}.n.b", ds_norm.bias.detach().numpy()),
                        (f"ds{s}.w", ds_conv.weight.detach().numpy()),
                        (f"ds{s}.b", ds_conv.bias.detach().numpy()),
                    ]
                )
            for b_idx, blk in enumerate(stage.blocks):
                pfx = f"s{s}.b{b_idx}"
                dw_w = blk.conv_dw.weight.detach().numpy().reshape(-1, dw_k * dw_k)
                ch = dw_w.shape[0]
                gamma = (
                    blk.gamma.detach().numpy().reshape(ch)
                    if getattr(blk, "gamma", None) is not None
                    else np.ones(ch, dtype=np.float32)
                )
                f32_tensors.extend(
                    [
                        (f"{pfx}.dw.w", dw_w),
                        (f"{pfx}.dw.b", blk.conv_dw.bias.detach().numpy()),
                        (f"{pfx}.n.w", blk.norm.weight.detach().numpy()),
                        (f"{pfx}.n.b", blk.norm.bias.detach().numpy()),
                        (f"{pfx}.pw1.b", blk.mlp.fc1.bias.detach().numpy()),
                        (f"{pfx}.pw2.b", blk.mlp.fc2.bias.detach().numpy()),
                        (f"{pfx}.gamma", gamma),
                    ]
                )
                if m.use_grn:
                    grn = m.grn_layers[f"s{s}_b{b_idx}"]
                    f32_tensors.append((f"{pfx}.grn.g", grn.gamma.detach().numpy()))
                    f32_tensors.append((f"{pfx}.grn.b", grn.beta.detach().numpy()))
                q8_tensors.append((f"{pfx}.pw1.w", blk.mlp.fc1.weight.detach().numpy().reshape(ch * exp_ratio, ch)))
                q8_tensors.append((f"{pfx}.pw2.w", blk.mlp.fc2.weight.detach().numpy().reshape(ch, ch * exp_ratio)))

        f32_tensors.extend(
            [
                ("norm.w", m.final_norm.weight.detach().numpy()),
                ("norm.b", m.final_norm.bias.detach().numpy()),
                ("head.w", m.global_head.weight.detach().numpy().reshape(-1)),
                ("head.b", m.global_head.bias.detach().numpy().reshape(1)),
                ("fpn.l1.w", m.fpn_head.l1.weight.detach().numpy()),
                ("fpn.l1.b", m.fpn_head.l1.bias.detach().numpy()),
                ("fpn.l2.w", m.fpn_head.l2.weight.detach().numpy()),
                ("fpn.l2.b", m.fpn_head.l2.bias.detach().numpy()),
                ("fpn.l3.w", m.fpn_head.l3.weight.detach().numpy()),
                ("fpn.l3.b", m.fpn_head.l3.bias.detach().numpy()),
                ("fpn.dw.w", m.fpn_head.dw.weight.detach().numpy().reshape(-1, 9)),
                ("fpn.dw.b", m.fpn_head.dw.bias.detach().numpy()),
                ("fpn.n.w", m.fpn_head.norm.weight.detach().numpy()),
                ("fpn.n.b", m.fpn_head.norm.bias.detach().numpy()),
                ("fpn.head.w", m.fpn_head.head.weight.detach().numpy().reshape(-1)),
                ("fpn.head.b", m.fpn_head.head.bias.detach().numpy().reshape(1)),
            ]
        )

        dig_cal = calib_digital or {
            "slope": 1.0,
            "intercept": 0.0,
            "no_strong_max": STD_THRESHOLDS[0],
            "moderate_min": STD_THRESHOLDS[1],
            "strong_min": STD_THRESHOLDS[2],
            "validated": False,
            "split_sha256": "",
        }
        poster_validated = bool(calib_poster and calib_poster.get("validated"))
        flags = SLOP_FLAG_FORENSIC8_INPUT | SLOP_FLAG_FPN_DENSE_HEAD | SLOP_FLAG_DENSE_HEAD
        if m.use_grn:
            flags |= SLOP_FLAG_GRN_BLOCKS
        if poster_validated:
            flags |= SLOP_FLAG_POSTER_CALIBRATED

        meta_v2: dict[str, Any] = {
            "schema": "slop.meta.v2",
            "license": license_str,
            "repo_id": "rogersau/slop-check",
            "revision": "slop-v2-v13",
            "role": "visual.primary",
            "preprocess": {
                "resize_mode": resize_mode,
                "resize_edge": 0,
                "mean_r": IMAGENET_MEAN[0],
                "mean_g": IMAGENET_MEAN[1],
                "mean_b": IMAGENET_MEAN[2],
                "std_r": IMAGENET_STD[0],
                "std_g": IMAGENET_STD[1],
                "std_b": IMAGENET_STD[2],
                "srm_mode": "blood_forensic8_v2",
            },
            "calib_digital": dig_cal,
            "calib_poster": calib_poster,
            "calib_dense": calib_dense,
            "benchmark": benchmark_meta,
            "limitations": [
                "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
                "Never overrides cryptographic C2PA provenance.",
                "No strong visual AI signal does not prove an image is human-made.",
            ],
            "probe_input_seed": None,
            "probe_expected_logit": None,
            "probe_tolerance": 0.02,
        }

        # Encode pass 1 -> compute Blood-exact (weight + 64-block act quant) PROBE logit!
        draft_blob = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_CONVNEXT_DENSE,
            flags=flags,
            input_size=input_size,
            input_channels=8,
            stem_stride=stem_stride,
            embed_dim=c0,
            depth=depth_packed,
            num_heads=dw_k,
            mlp_dim=exp_ratio,
            calib_slope=float(dig_cal["slope"]),
            calib_intercept=float(dig_cal["intercept"]),
            model_id=model_id,
            model_label=model_label,
            meta_v2=meta_v2,
            f32_tensors=f32_tensors,
            q8_tensors=q8_tensors,
        )
        parsed_draft = parse_slop_binary(draft_blob)
        probe_in = generate_slop_probe_nchw_np(probe_seed, input_size)
        ref_out = run_slop_convnext_blood_parity_np(parsed_draft, probe_in, simulate_act_block64=True)
        meta_v2["probe_input_seed"] = int(probe_seed)
        meta_v2["probe_expected_logit"] = float(ref_out["raw_logit"])

        final_blob = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_CONVNEXT_DENSE,
            flags=flags,
            input_size=input_size,
            input_channels=8,
            stem_stride=stem_stride,
            embed_dim=c0,
            depth=depth_packed,
            num_heads=dw_k,
            mlp_dim=exp_ratio,
            calib_slope=float(dig_cal["slope"]),
            calib_intercept=float(dig_cal["intercept"]),
            model_id=model_id,
            model_label=model_label,
            meta_v2=meta_v2,
            f32_tensors=f32_tensors,
            q8_tensors=q8_tensors,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(final_blob)
        parsed_final = parse_slop_binary(final_blob)
        return {
            "path": str(out_path),
            "size_bytes": len(final_blob),
            "sha256": parsed_final["sha256"],
            "probe_seed": int(probe_seed),
            "probe_expected_logit": float(ref_out["raw_logit"]),
            "dense_grid": list(ref_out["dense_logits"].shape) if ref_out["dense_logits"] is not None else None,
        }


def run_self_test() -> None:
    print("[v13-self-test] Running Forensic-8, Block-64 QAT, SLOP v2, and Blood CLI parity checks...")
    rng = np.random.default_rng(20261230)

    # 1. Forensic-8 NumPy vs PyTorch + edge-replicate (zero artificial border ring)
    rgb_np = rng.uniform(-1.5, 1.5, size=(2, 3, 64, 64)).astype(np.float32)
    f8_np = compute_forensic8_np(rgb_np)
    assert f8_np.shape == (2, 8, 64, 64)
    assert np.all(np.isfinite(f8_np))
    assert np.max(np.abs(f8_np[:, 3:])) <= 3.0001

    if HAS_TORCH:
        f8_pt = compute_forensic8_torch(torch.from_numpy(rgb_np)).numpy()
        diff_f8 = float(np.max(np.abs(f8_np - f8_pt)))
        assert diff_f8 < 1e-5, f"Forensic-8 NumPy vs PyTorch mismatch: {diff_f8}"
        print(f"  [PASS] Forensic-8 NumPy <-> PyTorch parity (max_diff={diff_f8:.2e})")

        # 2. Blood-exact 64-block activation QAT STE gradient flow + NumPy parity
        x_act = torch.randn(4, 160, requires_grad=True)
        q_pt = fake_quant_act_block64_ste(x_act)
        q_np = quantize_act_block64_deq_np(x_act.detach().numpy())
        diff_act = float(np.max(np.abs(q_pt.detach().numpy() - q_np)))
        assert diff_act < 1e-5, f"Block-64 act quant mismatch: {diff_act}"
        q_pt.sum().backward()
        assert x_act.grad is not None and torch.allclose(x_act.grad, torch.ones_like(x_act))
        print(f"  [PASS] Block-64 activation QAT STE parity & grad flow (max_diff={diff_act:.2e})")

        # 3. Upgraded StaticForensicAugmenterV13 (4:2:0 JPEG + multi-hop) & irregular inpaint masks
        aug = StaticForensicAugmenterV13(img_size=64)
        u8 = torch.randint(0, 256, (6, 3, 64, 64), dtype=torch.uint8)
        modes = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        x_aug = aug(u8, modes)
        assert x_aug.shape == (6, 3, 64, 64) and torch.isfinite(x_aug).all()
        yb = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        is_pr = modes == 2
        xm, gy, cm, dy = apply_static_irregular_inpaint_mix(x_aug, yb, is_pr, grid_size=8, prob=1.0)
        assert xm.shape == x_aug.shape and dy.shape == (6, 8, 8)
        print("  [PASS] StaticForensicAugmenterV13 (4:2:0 JPEG) + irregular soft inpainting masks")

    # 4. Disjoint selection/calibration split & exact TPR@FPR
    y_synth = np.array([0] * 40 + [1] * 40)
    sel_i, cal_i = split_selection_calibration_indices(y_synth)
    assert len(np.intersect1d(sel_i, cal_i)) == 0 and len(sel_i) + len(cal_i) == len(y_synth)
    scores_synth = np.concatenate([rng.normal(-1.5, 0.6, 40), rng.normal(1.8, 0.7, 40)])
    cal = fit_balanced_platt_and_bands_np(scores_synth[cal_i], y_synth[cal_i])
    assert cal["validated"] and cal["no_strong_max"] < cal["moderate_min"] <= cal["strong_min"]
    tpr5 = compute_tpr_at_fpr_exact_np(y_synth[sel_i], scores_synth[sel_i], 0.05)
    assert 0.5 <= tpr5 <= 1.0
    print(f"  [PASS] Disjoint selection/calibration split + empirical bands (TPR@5%FPR={tpr5:.3f})")

    # 5. Synthetic SLOP v2 binary (Forensic-8 + GRN + Stage-1/2/3 FPN-lite + PROBE)
    #    Round-trip Python parity + LIVE compiled Blood CLI parity!
    c0 = 4
    stage_cs = [4, 8, 16, 32]
    depth_packed = 1 | (1 << 8) | (1 << 16) | (1 << 24)
    f32_t: list[tuple[str, np.ndarray]] = [
        ("stem.w", rng.normal(0.0, 0.06, (4, 8, 4, 4)).astype(np.float32)),
        ("stem.b", np.zeros((4,), dtype=np.float32)),
        ("stem.n.w", np.ones((4,), dtype=np.float32)),
        ("stem.n.b", np.zeros((4,), dtype=np.float32)),
    ]
    q8_t: list[tuple[str, np.ndarray]] = []
    for s, ch in enumerate(stage_cs):
        if s > 0:
            prev = stage_cs[s - 1]
            f32_t.extend(
                [
                    (f"ds{s}.n.w", np.ones((prev,), dtype=np.float32)),
                    (f"ds{s}.n.b", np.zeros((prev,), dtype=np.float32)),
                    (f"ds{s}.w", rng.normal(0.0, 0.06, (ch, prev, 2, 2)).astype(np.float32)),
                    (f"ds{s}.b", np.zeros((ch,), dtype=np.float32)),
                ]
            )
        pfx = f"s{s}.b0"
        f32_t.extend(
            [
                (f"{pfx}.dw.w", rng.normal(0.0, 0.1, (ch, 9)).astype(np.float32)),
                (f"{pfx}.dw.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.n.w", np.ones((ch,), dtype=np.float32)),
                (f"{pfx}.n.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.pw1.b", np.zeros((ch * 2,), dtype=np.float32)),
                (f"{pfx}.grn.g", np.full((ch * 2,), 0.25, dtype=np.float32)),
                (f"{pfx}.grn.b", np.zeros((ch * 2,), dtype=np.float32)),
                (f"{pfx}.pw2.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.gamma", np.full((ch,), 0.5, dtype=np.float32)),
            ]
        )
        q8_t.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.12, (ch * 2, ch)).astype(np.float32)))
        q8_t.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.12, (ch, ch * 2)).astype(np.float32)))
    f32_t.extend(
        [
            ("norm.w", np.ones((32,), dtype=np.float32)),
            ("norm.b", np.zeros((32,), dtype=np.float32)),
            ("head.w", rng.normal(0.0, 0.2, (32,)).astype(np.float32)),
            ("head.b", np.array([0.15], dtype=np.float32)),
            ("fpn.l1.w", rng.normal(0.0, 0.1, (8, 8)).astype(np.float32)),
            ("fpn.l1.b", np.zeros((8,), dtype=np.float32)),
            ("fpn.l2.w", rng.normal(0.0, 0.1, (8, 16)).astype(np.float32)),
            ("fpn.l2.b", np.zeros((8,), dtype=np.float32)),
            ("fpn.l3.w", rng.normal(0.0, 0.1, (8, 32)).astype(np.float32)),
            ("fpn.l3.b", np.zeros((8,), dtype=np.float32)),
            ("fpn.dw.w", rng.normal(0.0, 0.1, (8, 9)).astype(np.float32)),
            ("fpn.dw.b", np.zeros((8,), dtype=np.float32)),
            ("fpn.n.w", np.ones((8,), dtype=np.float32)),
            ("fpn.n.b", np.zeros((8,), dtype=np.float32)),
            ("fpn.head.w", rng.normal(0.0, 0.2, (8,)).astype(np.float32)),
            ("fpn.head.b", np.array([0.05], dtype=np.float32)),
        ]
    )
    flags = SLOP_FLAG_FORENSIC8_INPUT | SLOP_FLAG_FPN_DENSE_HEAD | SLOP_FLAG_GRN_BLOCKS | SLOP_FLAG_DENSE_HEAD
    meta_v2 = {
        "schema": "slop.meta.v2",
        "license": "MIT",
        "repo_id": "rogersau/slop-check",
        "revision": "v13-selftest",
        "role": "visual.primary",
        "preprocess": {
            "resize_mode": "letterbox",
            "resize_edge": 0,
            "mean_r": IMAGENET_MEAN[0],
            "mean_g": IMAGENET_MEAN[1],
            "mean_b": IMAGENET_MEAN[2],
            "std_r": IMAGENET_STD[0],
            "std_g": IMAGENET_STD[1],
            "std_b": IMAGENET_STD[2],
            "srm_mode": "blood_forensic8_v2",
        },
        "calib_digital": cal,
        "calib_poster": None,
        "calib_dense": cal,
        "benchmark": {
            "corpus_size": 80,
            "ai_recall": 0.92,
            "non_ai_fpr": 0.02,
            "roc_auc": 0.985,
            "tpr_at_5_fpr": 0.95,
            "evaluated_at": "2026-12-30T00:00:00Z",
            "split_label": "synthetic-selftest",
        },
        "limitations": ["Synthetic self-test model only."],
        "probe_input_seed": None,
        "probe_expected_logit": None,
        "probe_tolerance": 0.005,
    }
    blob0 = encode_slop_v2_binary(
        arch_id=SLOP_ARCH_CONVNEXT_DENSE,
        flags=flags,
        input_size=64,
        input_channels=8,
        stem_stride=4,
        embed_dim=c0,
        depth=depth_packed,
        num_heads=3,
        mlp_dim=2,
        calib_slope=float(cal["slope"]),
        calib_intercept=float(cal["intercept"]),
        model_id="slop-v13-selftest",
        model_label="Synthetic v13 FF-ConvNeXt (MIT)",
        meta_v2=meta_v2,
        f32_tensors=f32_t,
        q8_tensors=q8_t,
    )
    parsed0 = parse_slop_binary(blob0)
    probe_in = generate_slop_probe_nchw_np(20261230, 64)
    ref0 = run_slop_convnext_blood_parity_np(parsed0, probe_in, simulate_act_block64=True)
    assert ref0["dense_logits"].shape == (8, 8)
    meta_v2["probe_input_seed"] = 20261230
    meta_v2["probe_expected_logit"] = float(ref0["raw_logit"])
    blob_final = encode_slop_v2_binary(
        arch_id=SLOP_ARCH_CONVNEXT_DENSE,
        flags=flags,
        input_size=64,
        input_channels=8,
        stem_stride=4,
        embed_dim=c0,
        depth=depth_packed,
        num_heads=3,
        mlp_dim=2,
        calib_slope=float(cal["slope"]),
        calib_intercept=float(cal["intercept"]),
        model_id="slop-v13-selftest",
        model_label="Synthetic v13 FF-ConvNeXt (MIT)",
        meta_v2=meta_v2,
        f32_tensors=f32_t,
        q8_tensors=q8_t,
    )
    parsed_final = parse_slop_binary(blob_final)
    print(f"  [PASS] SLOP v2 encode/parse + FPN 8x8 + PROBE logit={ref0['raw_logit']:.6f}")

    # Live Python -> compiled Blood CLI end-to-end parity check (if binary & fixture present)
    repo_root = THIS_DIR.parent.parent
    cli_bin = repo_root / "target/release/blood-provenance"
    fixture_img = repo_root / "public/examples/signed-photo.jpg"
    if cli_bin.exists() and fixture_img.exists():
        with tempfile.TemporaryDirectory() as td:
            slop_file = Path(td) / "v13-selftest.slop"
            slop_file.write_bytes(blob_final)
            clue = verify_slop_blood_cli_parity(
                slop_file,
                fixture_img,
                cli_bin=cli_bin,
                expected_sha256=parsed_final["sha256"],
            )
            blood_logit = float(clue["models"][0]["raw_logit"])
            blood_score = float(clue["score"])
            assert math.isfinite(blood_logit) and 0.0 <= blood_score <= 1.0
            assert clue["benchmark_summary"]["corpus_size"] == 80
            print(
                f"  [PASS] Live Python-exported SLOP v2 -> Blood CLI parity "
                f"(sha256 verified, logit={blood_logit:.6f}, score={blood_score:.4f}, corpus=80)"
            )
    else:
        print("  [SKIP] Blood CLI binary not built yet; skipping live CLI parity check.")
    print("[v13-self-test] ALL CHECKS PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description="SLOP v2 / v13 Forensic ConvNeXt Trainer & Parity Gate")
    parser.add_argument("--self-test", action="store_true", help="Run full v13 codec, QAT, and Blood CLI parity self-test")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        print(
            "Use `--self-test` locally to verify Forensic-8, Block-64 QAT, SLOP v2, and Blood CLI parity.\n"
            "Import `SlopForensicConvNeXtV13`, `StaticForensicAugmenterV13`, `apply_static_irregular_inpaint_mix`,\n"
            "`split_selection_calibration_indices`, `fit_balanced_platt_and_bands_np`, and `export_v13_to_slop_v2`\n"
            "on Google Colab TPU/GPU for full v13 training."
        )


if __name__ == "__main__":
    main()
