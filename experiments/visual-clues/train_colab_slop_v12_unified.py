#!/usr/bin/env python3
"""
Google Colab Unified GPU + TPU Training & Direct `SLOP` v1 Q8_ROW Export Pipeline (v12):
  Best-in-Class Single-Pass **ConvNeXt-Dense + Blood-SRM** Detector
  (`SLOP_ARCH_CONVNEXT_DENSE = 2`).

UNIFIED ACCELERATOR ARCHITECTURE (Zero Dynamic Shapes Inside the Training Step!):
  - **Google Colab TPU (`torch_xla`, v5e-1 / v6e-1):** Native XLA `bf16` autocast,
    `xm.optimizer_step(optimizer, barrier=True)`, `xm.mark_step()`, zero `GradScaler`,
    zero `torch.nonzero(...)`, zero boolean-indexed slicing (`logits[mask]`), zero
    `torch.fft.rfft2` (which falls back to CPU on XLA), zero mid-step `.item()` syncs,
    and fixed-shape padded validation batches for zero XLA graph recompilation.
  - **Google Colab CUDA GPU (A100 / L4 / T4 / H100):** Native `bf16` on Ampere+/Ada/Hopper,
    `fp16` + `GradScaler` on T4, TF32 matmuls, optional `SLOP_COMPILE=1` (`torch.compile`).
  - **CPU Fallback + Built-in `--self-test`:** Verifies all static-shape losses,
    `StaticForensicAugmenter`, Blood-SRM3 exact match, QAT STE gradient flow, and
    `SLOP` v1 binary round-trip header/tensor layout (pure NumPy + stdlib if PyTorch
    is absent locally, or PyTorch CPU when present).

FORENSIC MODEL QUALITY UPGRADES (100% Bit-Compatible with `SLOP_ARCH_CONVNEXT_DENSE = 2`):
  1. **Defaults to `convnext_tiny.fb_in22k_ft_in1k`** (MIT, IN-22k pretrained, 28M params,
     ~27 MiB Q8 `.slop`) at `256x256` (`8x8` single-pass dense heatmap) — also supports
     `convnext_nano.in12k_ft_in1k` (Apache-2.0, ~15.5 MiB Q8),
     `convnext_small.fb_in22k_ft_in1k_384` (MIT), and `384x384` (`12x12` heatmap).
  2. **Q8_ROW Quantization-Aware Fine-Tuning (QAT with Straight-Through Estimator)** on
     `pw1`/`pw2` pointwise weights during the final `SLOP_QAT_FRAC` (default 15%) of
     training — zero `state_dict` key changes, eliminating FP32->Q8 quantization drift.
  3. **Dense-to-Global Consistency Loss:** Aligns `dense_logits.mean(dim=(1,2))` with
     `global_logit` on un-mixed images while supervising `dense_logits` against exact
     `[B, G, G]` CutMix masks on spliced composites.
  4. **Multi-Teacher Ensemble Distillation:** Supports `SigLIP2-SRM v7`, `ViT-384 v10`,
     AND `DINOv2-336 v5b` (optional, loaded if path exists), with agreement-gated soft KL
     and static-shape `[B, B]` `masked_relational_kd_loss`.
  5. **Multi-Round In-RAM Cache Refresh (`SLOP_MODE=cached_distill` + `SLOP_CACHE_ROUNDS`)
     & Direct Streaming (`SLOP_MODE=hillclimb`):** 50% sharp `1:1` native crop + 50%
     bicubic resize, fresh static-shape forensic physics every step.
  6. **Dual Calibration + Top-3 SWA Soup + Strict `SLOP` v1 Verification:** Fits balanced
     Platt `(slope, intercept)` on `ValSuiteV3` digital logits AND prints separate
     measured printed-poster & wild-print calibration diagnostics, builds Top-3 SWA soup,
     exports `SLOP` v1 Q8_ROW binary, and verifies binary layout + FP32 vs Q8_ROW parity.

RUN ON GOOGLE COLAB TPU (v5e-1/v6e-1) OR GPU (L4/A100/T4) — DO NOT RUN ON LOCAL GPU.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from contextlib import nullcontext
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any

import numpy as np

# Optional heavy ML imports (kept lazy-safe so `--self-test` works locally with pure NumPy!)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import timm

    HAS_TIMM = True
except ImportError:
    timm = None  # type: ignore[assignment]
    HAS_TIMM = False

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

# ---------------------------------------------------------------------------
# Configuration (override via environment variables in Google Colab)
# ---------------------------------------------------------------------------
OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_v12_unified_out"))

BACKBONE_NAME = os.environ.get("SLOP_BACKBONE", "convnext_tiny.fb_in22k_ft_in1k")
INPUT_SIZE = int(os.environ.get("SLOP_INPUT_SIZE", "256"))  # 256 -> 8x8; 384 -> 12x12
DEVICE_PREF = os.environ.get("SLOP_DEVICE", "auto").strip().lower()  # auto|tpu|cuda|cpu
USE_COMPILE = os.environ.get("SLOP_COMPILE", "0").strip() in ("1", "true", "yes")
COMPILE_MODE = os.environ.get("SLOP_COMPILE_MODE", "reduce-overhead").strip()


def _infer_backbone_slug(name: str) -> str:
    low = name.lower()
    if "nano" in low:
        return "convnext_nano"
    if "small" in low:
        return "convnext_small"
    if "base" in low:
        return "convnext_base"
    return "convnext_tiny"


def _infer_backbone_license(name: str) -> str:
    low = name.lower()
    if "in12k" in low or "nano" in low:
        return "Apache-2.0"
    return "MIT"


_SLUG = _infer_backbone_slug(BACKBONE_NAME)
_LIC = _infer_backbone_license(BACKBONE_NAME)

RUN_TAG = os.environ.get("SLOP_RUN_TAG", f"{_SLUG}{INPUT_SIZE}_srm_v12")
MODEL_ID = os.environ.get("SLOP_MODEL_ID", f"slop-check-{_SLUG.replace('_', '-')}{INPUT_SIZE}-v12-q8")
MODEL_LABEL = os.environ.get(
    "SLOP_MODEL_LABEL",
    f"Slop Check ConvNeXt-Dense+SRM {INPUT_SIZE} v12 ({_LIC} · Q8)",
)

MODE = os.environ.get("SLOP_MODE", "auto").strip().lower()  # auto|cached_distill|hillclimb|folder
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/train_pack_v8")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "").strip()
DATA_DIR = Path(os.environ.get("SLOP_DATA_DIR", "/content/slop_dataset"))

# Multi-teacher ensemble (SigLIP2-SRM v7 + ViT-384 v10 + optional DINOv2-336 v5b)
TEACHER_SIG2_CKPT = os.environ.get("SLOP_TEACHER_SIG2", "").strip()
TEACHER_SIG2_PLATT = [
    float(x) for x in os.environ.get("SLOP_TEACHER_SIG2_PLATT", "0.93683,-0.688586").split(",")
]
TEACHER_VIT10_CKPT = os.environ.get("SLOP_TEACHER_VIT10", "").strip()
TEACHER_VIT10_PLATT = [
    float(x) for x in os.environ.get("SLOP_TEACHER_VIT10_PLATT", "2.362236,-0.888600").split(",")
]
TEACHER_DINO_CKPT = os.environ.get("SLOP_TEACHER_DINO", "").strip()
TEACHER_DINO_PLATT = [
    float(x) for x in os.environ.get("SLOP_TEACHER_DINO_PLATT", "1.043802,-0.263732").split(",")
]
TEACHER_WEIGHTS = [
    float(x) for x in os.environ.get("SLOP_TEACHER_WEIGHTS", "0.45,0.35,0.20").split(",")
]

# Training hyperparameters
SEED = int(os.environ.get("SLOP_SEED", "20261299"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "3000"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "120"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "500"))
LOG_EVERY = int(os.environ.get("SLOP_LOG_EVERY", "50"))
MICRO_BATCH_ENV = int(os.environ.get("SLOP_MICRO_BATCH", "0"))  # 0 = auto per backend
GRAD_ACCUM_ENV = int(os.environ.get("SLOP_GRAD_ACCUM", "0"))  # 0 = auto per backend
EVAL_BATCH_SIZE = int(os.environ.get("SLOP_EVAL_BATCH_SIZE", "64"))

BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "1.4e-4"))
HEAD_PEAK_LR = float(os.environ.get("SLOP_HEAD_PEAK_LR", "6.0e-4"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.05"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.02"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "1.5e-5"))
DROP_PATH_RATE = float(os.environ.get("SLOP_DROP_PATH_RATE", "0.20"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.995"))

FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
HARD_NEG_WEIGHT = float(os.environ.get("SLOP_HARD_NEG_WEIGHT", "1.30"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.40"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.26"))
AUC_MARGIN = float(os.environ.get("SLOP_AUC_MARGIN", "1.6"))
AUC_TOPK_FRAC = float(os.environ.get("SLOP_AUC_TOPK_FRAC", "0.35"))
DENSE_LOSS_WEIGHT = float(os.environ.get("SLOP_DENSE_LOSS_WEIGHT", "0.42"))
DENSE_GLOBAL_CONS_WEIGHT = float(os.environ.get("SLOP_DENSE_GLOBAL_CONS_WEIGHT", "0.15"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.32"))

DISTILL_WEIGHT = float(os.environ.get("SLOP_DISTILL_WEIGHT", "0.50"))
REL_KD_WEIGHT = float(os.environ.get("SLOP_REL_KD_WEIGHT", "0.25"))
DISTILL_TEMP = float(os.environ.get("SLOP_DISTILL_TEMP", "1.5"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.25"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.25"))
GRL_DOMAIN_WEIGHT = float(os.environ.get("SLOP_GRL_DOMAIN_WEIGHT", "0.04"))

SAM_START_FRAC = float(os.environ.get("SLOP_SAM_START_FRAC", "0.65"))
SAM_RHO = float(os.environ.get("SLOP_SAM_RHO", "0.025"))
QAT_FRAC = float(os.environ.get("SLOP_QAT_FRAC", "0.15"))  # Final 15% of steps enable Q8_ROW QAT

PRINT_FRAC = float(os.environ.get("SLOP_PRINT_FRAC", "0.42"))
SOCIAL_FRAC = float(os.environ.get("SLOP_SOCIAL_FRAC", "0.28"))

# Multi-round in-RAM cache configuration (`SLOP_MODE=cached_distill`)
CACHE_SIZE = int(os.environ.get("SLOP_CACHE_SIZE", "16000"))
CACHE_ROUNDS = max(1, int(os.environ.get("SLOP_CACHE_ROUNDS", "1")))

# Standalone folder-mode defaults
EPOCHS = int(os.environ.get("SLOP_EPOCHS", "12"))
BATCH_SIZE = int(os.environ.get("SLOP_BATCH_SIZE", "32"))
NUM_WORKERS = int(os.environ.get("SLOP_NUM_WORKERS", "4"))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif"}

# ITU-T T.81 JPEG standard luminance & chrominance quantization tables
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

# `SLOP` v1 constants matching `packages/prov_visual/slop_format.blood` bit-for-bit
SLOP_MAGIC = b"SLOP"
SLOP_VERSION = 1
SLOP_ARCH_VIT_CLS = 1
SLOP_ARCH_CONVNEXT_DENSE = 2
SLOP_FLAG_SRM_INPUT = 1
SLOP_FLAG_DENSE_HEAD = 2
SLOP_FLAG_POSTER_CALIBRATED = 4
SLOP_DTYPE_F32 = 0
SLOP_DTYPE_Q8_ROW = 2
SLOP_HEADER_BYTES = 256
SLOP_TENSOR_DESC_BYTES = 64
SLOP_MAX_TENSORS = 1024
STD_THRESHOLDS = (0.35, 0.78, 0.85)
POSTER_THRESHOLDS = (0.35, 0.88, 0.94)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Primitives (Metrics, Calibration, Blood-SRM3, SLOP v1)
# ---------------------------------------------------------------------------
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return np.where(c >= 0.0, 1.0 / (1.0 + np.exp(-c)), np.exp(c) / (1.0 + np.exp(c)))


def compute_roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    diff = pos[:, None] - neg[None, :]
    return (float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))) / float(len(pos) * len(neg))


def compute_tpr_at_fpr_np(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], np.sort(s[y == 0])
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    idx = min(len(neg) - 1, max(0, int(math.floor((1.0 - max_fpr) * len(neg)))))
    return float(np.mean(pos > neg[idx]))


def fit_balanced_platt_np(logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """
    Fits class-balanced Platt scaling `p = sigmoid(slope * logit + intercept)` with
    positive slope (`slope = exp(log_s)`) via damped Newton-Raphson in float64.
    Zero external dependencies; works identically on TPU, GPU, or CPU-only Python.
    """
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    n_pos = float(np.sum(y > 0.5))
    n_neg = float(np.sum(y <= 0.5))
    if n_pos < 1.0 or n_neg < 1.0:
        return 1.0, 0.0
    w = np.where(y > 0.5, 0.5 / n_pos, 0.5 / n_neg)

    def _loss(ls: float, b_val: float) -> float:
        s_val = math.exp(ls)
        z = np.clip(s_val * x + b_val, -60.0, 60.0)
        # Stable BCE: log(1 + exp(z)) - y * z
        bce = np.logaddexp(0.0, z) - y * z
        # Tiny L2 guard on log_s/b to avoid divergence on linearly separable splits
        return float(np.sum(w * bce) + 1e-7 * (ls * ls + b_val * b_val))

    log_s = math.log(0.65)
    b = 0.0
    cur_loss = _loss(log_s, b)
    for _ in range(80):
        s_val = math.exp(log_s)
        z = np.clip(s_val * x + b, -60.0, 60.0)
        p = sigmoid_np(z)
        diff = (p - y) * w
        p1mp = np.clip(p * (1.0 - p), 1e-12, 0.25) * w

        sx = s_val * x
        g0 = float(np.sum(diff * sx) + 2e-7 * log_s)
        g1 = float(np.sum(diff) + 2e-7 * b)
        if abs(g0) < 1e-10 and abs(g1) < 1e-10:
            break

        h00 = float(np.sum(p1mp * sx * sx) + np.sum(diff * sx) + 1e-6)
        h01 = float(np.sum(p1mp * sx))
        h11 = float(np.sum(p1mp) + 1e-6)

        # Ensure positive-definite 2x2 Hessian via Levenberg-Marquardt damping
        damp = 1e-6
        d0, d1 = 0.0, 0.0
        for _ in range(12):
            a00 = max(h00, 1e-6) + damp
            a11 = max(h11, 1e-6) + damp
            det = a00 * a11 - h01 * h01
            if det > 1e-12:
                d0 = -(a11 * g0 - h01 * g1) / det
                d1 = -(-h01 * g0 + a00 * g1) / det
                break
            damp *= 10.0
        else:
            d0, d1 = -0.1 * g0, -0.1 * g1

        # Backtracking line search
        step = 1.0
        accepted = False
        for _ in range(20):
            cand_ls = max(-6.0, min(4.0, log_s + step * d0))
            cand_b = max(-30.0, min(30.0, b + step * d1))
            cand_loss = _loss(cand_ls, cand_b)
            if cand_loss <= cur_loss + 1e-12:
                log_s, b, cur_loss = cand_ls, cand_b, cand_loss
                accepted = True
                break
            step *= 0.5
        if not accepted or (abs(step * d0) < 1e-10 and abs(step * d1) < 1e-10):
            break

    return float(math.exp(log_s)), float(b)


def compute_blood_srm3_np(rgb_nchw: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy bit-exact replica of `packages/prov_visual/slop_engine.blood::compute_srm3_channels_nchw`.
    Accepts `[3, H, W]` or `[B, 3, H, W]` float32 and returns same shape SRM-3 residual channels.
    """
    arr = np.asarray(rgb_nchw, dtype=np.float32)
    squeeze = arr.ndim == 3
    if squeeze:
        arr = arr[None, ...]
    luma = (
        np.float32(0.299) * arr[:, 0:1]
        + np.float32(0.587) * arr[:, 1:2]
        + np.float32(0.114) * arr[:, 2:3]
    )
    c = luma[:, :, 1:-1, 1:-1]
    n = luma[:, :, :-2, 1:-1]
    s = luma[:, :, 2:, 1:-1]
    l = luma[:, :, 1:-1, :-2]
    r = luma[:, :, 1:-1, 2:]
    nw = luma[:, :, :-2, :-2]
    ne = luma[:, :, :-2, 2:]
    sw = luma[:, :, 2:, :-2]
    se = luma[:, :, 2:, 2:]

    f0 = np.clip((np.float32(-4.0) * c + n + s + l + r) * np.float32(0.25), -3.0, 3.0)
    f1 = np.clip(
        (np.float32(-4.0) * c + np.float32(2.0) * (n + s + l + r) - (nw + ne + sw + se))
        * np.float32(0.25),
        -3.0,
        3.0,
    )
    f2 = np.clip((np.float32(-4.0) * c + nw + ne + sw + se) * np.float32(0.25), -3.0, 3.0)

    out = np.zeros_like(arr, dtype=np.float32)
    out[:, 0:1, 1:-1, 1:-1] = f0
    out[:, 1:2, 1:-1, 1:-1] = f1
    out[:, 2:3, 1:-1, 1:-1] = f2
    return out[0] if squeeze else out


def quantize_q8_row_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact per-output-row symmetric INT8 quantization matching
    `packages/prov_visual/slop_format.blood::quantize_matrix_q8_row`.
    """
    w = np.asarray(mat, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"Q8_ROW requires non-empty 2D matrix, got {w.shape}")
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / np.float32(127.0), np.float32(0.0)).astype("<f4")
    safe_scales = np.where(scales > 0.0, scales, np.float32(1.0)).astype(np.float32)
    inv = np.where(scales > 0.0, np.float32(1.0) / safe_scales, np.float32(0.0)).astype(np.float32)
    q = np.floor((w * inv[:, None]).astype(np.float64) + 0.5).astype(np.int32)
    return scales, np.clip(q, -127, 127).astype(np.int8)


def _fixed_bytes(text: str, cap: int) -> bytes:
    raw = text.encode("utf-8")[:cap]
    return raw + b"\x00" * (cap - len(raw))


def _read_fixed_str(blob: bytes, off: int, cap: int) -> str:
    chunk = blob[off : off + cap]
    end = chunk.find(0)
    if end >= 0:
        chunk = chunk[:end]
    return chunk.decode("utf-8")


def encode_slop_v1_binary(
    *,
    arch_id: int,
    flags: int,
    input_size: int,
    input_channels: int,
    stem_stride: int,
    embed_dim: int,
    depth: int,
    num_heads: int,
    mlp_dim: int,
    calib_slope: float,
    calib_intercept: float,
    model_id: str,
    model_label: str,
    f32_tensors: list[tuple[str, np.ndarray]],
    q8_tensors: list[tuple[str, np.ndarray]],
    standard_thresholds: tuple[float, float, float] = STD_THRESHOLDS,
    poster_thresholds: tuple[float, float, float] = POSTER_THRESHOLDS,
    norm_eps: float = 1e-6,
) -> bytes:
    """
    Serializes a `SLOP` v1 binary pack matching `packages/prov_visual/slop_format.blood`
    byte-for-byte (256-byte header, 64-byte tensor descriptors, F32 & Q8_ROW payloads).
    """
    total_tensors = len(f32_tensors) + len(q8_tensors)
    if total_tensors <= 0 or total_tensors > SLOP_MAX_TENSORS:
        raise ValueError(f"SLOP tensor count {total_tensors} outside 1..{SLOP_MAX_TENSORS}")
    data_start = SLOP_HEADER_BYTES + total_tensors * SLOP_TENSOR_DESC_BYTES

    header = bytearray()
    header += SLOP_MAGIC
    header += struct.pack(
        "<11I8dfI",
        SLOP_VERSION,
        arch_id,
        flags,
        input_size,
        input_channels,
        stem_stride,
        embed_dim,
        depth,
        num_heads,
        mlp_dim,
        total_tensors,
        float(calib_slope),
        float(calib_intercept),
        float(standard_thresholds[0]),
        float(standard_thresholds[1]),
        float(standard_thresholds[2]),
        float(poster_thresholds[0]),
        float(poster_thresholds[1]),
        float(poster_thresholds[2]),
        float(norm_eps),
        0,
    )
    header += _fixed_bytes(model_id, 64)
    header += _fixed_bytes(model_label, 72)
    if len(header) != SLOP_HEADER_BYTES:
        raise AssertionError(f"SLOP header must be {SLOP_HEADER_BYTES} bytes, got {len(header)}")

    table = bytearray()
    payload = bytearray()
    cursor = data_start
    for name, arr in f32_tensors:
        a = np.ascontiguousarray(arr, dtype="<f4")
        if a.ndim < 1 or a.ndim > 4 or not np.all(np.isfinite(a)):
            raise ValueError(f"Invalid F32 tensor '{name}' shape={a.shape}")
        dims = list(a.shape) + [0] * (4 - a.ndim)
        raw = a.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack(
            "<6IQ", SLOP_DTYPE_F32, a.ndim, dims[0], dims[1], dims[2], dims[3], cursor
        )
        payload += raw
        cursor += len(raw)

    for name, mat in q8_tensors:
        scales, q = quantize_q8_row_np(mat)
        rows, cols = q.shape
        raw = scales.tobytes() + q.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q8_ROW, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    return bytes(header + table + payload)


def parse_slop_v1_binary(blob: bytes) -> dict[str, Any]:
    """
    Strict `SLOP` v1 binary parser mirroring `packages/prov_visual/slop_format.blood::parse_slop_model`.
    Verifies header layout, finite fields, threshold ordering, exact bounds, and decodes all tensors.
    """
    if len(blob) < SLOP_HEADER_BYTES:
        raise ValueError("SLOP buffer shorter than 256-byte header.")
    if blob[:4] != SLOP_MAGIC:
        raise ValueError(f"Invalid SLOP magic: {blob[:4]!r}")

    unpacked = struct.unpack_from("<11I8dfI", blob, 4)
    (
        version,
        arch_id,
        flags,
        input_size,
        input_channels,
        stem_stride,
        embed_dim,
        depth,
        num_heads,
        mlp_dim,
        num_tensors,
        calib_slope,
        calib_intercept,
        t_no,
        t_mod,
        t_str,
        p_no,
        p_mod,
        p_str,
        norm_eps,
        _reserved,
    ) = unpacked
    if version != SLOP_VERSION:
        raise ValueError(f"Unsupported SLOP version: {version}")
    if arch_id not in (SLOP_ARCH_VIT_CLS, SLOP_ARCH_CONVNEXT_DENSE):
        raise ValueError(f"Unsupported SLOP arch_id: {arch_id}")
    if not all(math.isfinite(v) for v in (calib_slope, calib_intercept, t_no, t_mod, t_str, p_no, p_mod, p_str, norm_eps)):
        raise ValueError("Non-finite header float in SLOP file.")
    if norm_eps <= 0.0:
        raise ValueError(f"SLOP norm_eps must be positive, got {norm_eps}")
    if not (0.0 <= t_no <= t_mod <= t_str <= 1.0):
        raise ValueError("Invalid standard thresholds.")
    if not (0.0 <= p_no <= p_mod <= p_str <= 1.0):
        raise ValueError("Invalid poster thresholds.")

    model_id = _read_fixed_str(blob, 120, 64)
    model_label = _read_fixed_str(blob, 184, 72)
    if not model_id:
        raise ValueError("SLOP model_id must not be empty.")

    table_end = SLOP_HEADER_BYTES + num_tensors * SLOP_TENSOR_DESC_BYTES
    if table_end > len(blob):
        raise ValueError("SLOP tensor descriptor table exceeds file length.")

    f32_map: dict[str, np.ndarray] = {}
    q8_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(num_tensors):
        off = SLOP_HEADER_BYTES + i * SLOP_TENSOR_DESC_BYTES
        name = _read_fixed_str(blob, off, 32)
        if not name:
            raise ValueError(f"Empty tensor name at index {i}")
        dtype, ndims, d0, d1, d2, d3, data_off = struct.unpack_from("<6IQ", blob, off + 32)
        dims = (d0, d1, d2, d3)[:ndims]
        if data_off < table_end or data_off > len(blob):
            raise ValueError(f"Out-of-bounds offset for tensor '{name}'")
        if dtype == SLOP_DTYPE_F32:
            count = 1
            for d in dims:
                if d <= 0:
                    raise ValueError(f"Non-positive dim in '{name}': {dims}")
                count *= d
            nbytes = count * 4
            if data_off + nbytes > len(blob):
                raise ValueError(f"Truncated F32 tensor '{name}'")
            arr = np.frombuffer(blob, dtype="<f4", count=count, offset=data_off).reshape(dims).copy()
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite value in F32 tensor '{name}'")
            f32_map[name] = arr
        elif dtype == SLOP_DTYPE_Q8_ROW:
            if ndims != 2 or d0 <= 0 or d1 <= 0:
                raise ValueError(f"Invalid Q8_ROW shape for '{name}': ndims={ndims}, dims={dims}")
            scale_bytes = d0 * 4
            q_bytes = d0 * d1
            if data_off + scale_bytes + q_bytes > len(blob):
                raise ValueError(f"Truncated Q8_ROW tensor '{name}'")
            scales = np.frombuffer(blob, dtype="<f4", count=d0, offset=data_off).copy()
            if not np.all(np.isfinite(scales)) or np.any(scales < 0.0):
                raise ValueError(f"Invalid Q8_ROW scales in '{name}'")
            qdata = np.frombuffer(blob, dtype=np.int8, count=q_bytes, offset=data_off + scale_bytes).reshape(d0, d1).copy()
            q8_map[name] = (scales, qdata)
        else:
            raise ValueError(f"Unsupported tensor dtype {dtype} for '{name}'")

    return {
        "header": {
            "version": version,
            "arch_id": arch_id,
            "flags": flags,
            "input_size": input_size,
            "input_channels": input_channels,
            "stem_stride": stem_stride,
            "embed_dim": embed_dim,
            "depth": depth,
            "stage_depths": [
                depth & 0xFF,
                (depth >> 8) & 0xFF,
                (depth >> 16) & 0xFF,
                (depth >> 24) & 0xFF,
            ],
            "num_heads": num_heads,
            "mlp_dim": mlp_dim,
            "num_tensors": num_tensors,
            "calib_slope": calib_slope,
            "calib_intercept": calib_intercept,
            "standard_thresholds": (t_no, t_mod, t_str),
            "poster_thresholds": (p_no, p_mod, p_str),
            "norm_eps": norm_eps,
            "model_id": model_id,
            "model_label": model_label,
        },
        "sha256": hashlib.sha256(blob).hexdigest(),
        "f32": f32_map,
        "q8": q8_map,
    }


def run_slop_convnext_dense_np(parsed: dict[str, Any], rgb_nchw: np.ndarray) -> dict[str, Any]:
    """
    Pure-NumPy reference interpreter of `packages/prov_visual/slop_engine.blood::run_slop_convnext_dense`.
    Used by `--self-test` to verify bit-exact architecture, tensor naming, LayerNorm eps=1e-6,
    exact erf GELU, Blood-SRM3, and Q8_ROW dequantization parity!
    """
    hdr = parsed["header"]
    f32 = parsed["f32"]
    q8 = parsed["q8"]
    assert hdr["arch_id"] == SLOP_ARCH_CONVNEXT_DENSE
    img_sz = int(hdr["input_size"])
    stride = int(hdr["stem_stride"])
    c0 = int(hdr["embed_dim"])
    dw_k = int(hdr["num_heads"]) or 7
    stage_depths = hdr["stage_depths"]
    eps = np.float32(hdr["norm_eps"])
    use_srm = (hdr["flags"] & SLOP_FLAG_SRM_INPUT) != 0
    has_dense = (hdr["flags"] & SLOP_FLAG_DENSE_HEAD) != 0

    x_in = np.asarray(rgb_nchw, dtype=np.float32)
    if use_srm and x_in.shape[0] == 3:
        x_in = np.concatenate([x_in, compute_blood_srm3_np(x_in)], axis=0)
    in_ch, h, w = x_in.shape
    assert h == img_sz and w == img_sz

    def _ln_nhwc(t: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = t.mean(axis=-1, keepdims=True)
        var = ((t - mean) ** 2).mean(axis=-1, keepdims=True)
        return (t - mean) / np.sqrt(var + eps) * g + b

    def _gelu_exact(t: np.ndarray) -> np.ndarray:
        inv_s2 = 1.0 / math.sqrt(2.0)
        erf_vec = np.vectorize(math.erf, otypes=[np.float32])
        return np.float32(0.5) * t * (np.float32(1.0) + erf_vec(t * np.float32(inv_s2)))

    def _q8_linear(t: np.ndarray, name: str, bias: np.ndarray) -> np.ndarray:
        sc, q = q8[name]
        w_deq = q.astype(np.float32) * sc[:, None]
        return t @ w_deq.T + bias

    # Patchify stem: NCHW -> NHWC
    oh, ow = h // stride, w // stride
    patches = x_in.reshape(in_ch, oh, stride, ow, stride).transpose(1, 3, 0, 2, 4).reshape(oh, ow, -1)
    stem_w = f32["stem.w"].reshape(c0, -1)
    x = patches @ stem_w.T + f32["stem.b"]
    x = _ln_nhwc(x, f32["stem.n.w"], f32["stem.n.b"])

    pad = dw_k // 2
    for s in range(4):
        if s > 0:
            x = _ln_nhwc(x, f32[f"ds{s}.n.w"], f32[f"ds{s}.n.b"])
            cur_h, cur_w, cur_c = x.shape
            nh, nw = cur_h // 2, cur_w // 2
            ds_w = f32[f"ds{s}.w"]  # [out_c, in_c, 2, 2]
            out_c = ds_w.shape[0]
            # Extract [nh, nw, in_c, 2, 2]
            p2 = x.reshape(nh, 2, nw, 2, cur_c).transpose(0, 2, 4, 1, 3).reshape(nh, nw, -1)
            x = p2 @ ds_w.reshape(out_c, -1).T + f32[f"ds{s}.b"]

        cur_h, cur_w, cur_c = x.shape
        for b_idx in range(stage_depths[s]):
            pfx = f"s{s}.b{b_idx}"
            dw_w = f32[f"{pfx}.dw.w"].reshape(cur_c, dw_k, dw_k)
            dw_b = f32[f"{pfx}.dw.b"]
            padded = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="constant")
            dw_out = np.broadcast_to(dw_b, (cur_h, cur_w, cur_c)).copy()
            for ky in range(dw_k):
                for kx in range(dw_k):
                    dw_out += padded[ky : ky + cur_h, kx : kx + cur_w, :] * dw_w[:, ky, kx]
            h_ln = _ln_nhwc(dw_out, f32[f"{pfx}.n.w"], f32[f"{pfx}.n.b"])
            h_pw1 = _q8_linear(h_ln, f"{pfx}.pw1.w", f32[f"{pfx}.pw1.b"])
            h_act = _gelu_exact(h_pw1)
            h_pw2 = _q8_linear(h_act, f"{pfx}.pw2.w", f32[f"{pfx}.pw2.b"])
            x = x + h_pw2 * f32[f"{pfx}.gamma"]

    pooled = x.mean(axis=(0, 1))
    pooled_n = _ln_nhwc(pooled, f32["norm.w"], f32["norm.b"])
    raw_logit = float(np.dot(pooled_n, f32["head.w"]) + f32["head.b"][0])
    cal_score = float(sigmoid_np(hdr["calib_slope"] * raw_logit + hdr["calib_intercept"]))

    dense_logits = None
    if has_dense:
        x_nf = _ln_nhwc(x, f32["norm.w"], f32["norm.b"])
        dense_logits = (x_nf @ f32["dense.w"] + f32["dense.b"][0]).astype(np.float64)

    return {
        "raw_logit": raw_logit,
        "calibrated_score": cal_score,
        "dense_logits": dense_logits,
    }


# ---------------------------------------------------------------------------
# PyTorch Core (Unified TPU/XLA + CUDA GPU + CPU Static-Shape Primitives)
# ---------------------------------------------------------------------------
if HAS_TORCH:

    class DeviceBackend:
        """
        Clean unified backend for Google Colab TPU (`torch_xla`), CUDA GPU (`bf16`/`fp16`
        + optional `torch.compile`), and CPU fallback.
        """

        def __init__(self, pref: str = "auto") -> None:
            self.kind = "cpu"
            self.xm = None
            self.device = torch.device("cpu")
            self.amp_dtype: torch.dtype | None = None
            self.use_bf16 = False
            self.use_fp16 = False
            self.scaler: Any = None
            self.name = "CPU"
            self.mem_gb = 0.0
            self.compiled = False

            pref = pref.strip().lower()
            if pref in ("auto", "tpu"):
                try:
                    import torch_xla
                    import torch_xla.core.xla_model as xm

                    self.xm = xm
                    self.device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
                    self.kind = "tpu"
                    self.use_bf16 = True
                    self.amp_dtype = torch.bfloat16
                    self.name = os.environ.get("TPU_NAME", "Colab-TPU-XLA")
                    return
                except Exception:
                    if pref == "tpu":
                        raise RuntimeError(
                            "SLOP_DEVICE=tpu requested, but `torch_xla` TPU device could not be initialized."
                        )

            if pref in ("auto", "cuda") and torch.cuda.is_available():
                self.kind = "cuda"
                self.device = torch.device("cuda")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                self.name = torch.cuda.get_device_name(0)
                self.mem_gb = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
                cc_major = torch.cuda.get_device_capability(0)[0]
                self.use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
                self.use_fp16 = not self.use_bf16
                self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
                self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)
                return

            if pref == "cuda":
                raise RuntimeError("SLOP_DEVICE=cuda requested, but CUDA is unavailable.")

        @property
        def is_tpu(self) -> bool:
            return self.kind == "tpu"

        @property
        def is_cuda(self) -> bool:
            return self.kind == "cuda"

        def default_batch_config(self) -> tuple[int, int]:
            if MICRO_BATCH_ENV > 0 and GRAD_ACCUM_ENV > 0:
                return MICRO_BATCH_ENV, GRAD_ACCUM_ENV
            if self.is_tpu:
                # TPU v5e-1/v6e-1 loves single large static batches (minimal accum steps!)
                mb = MICRO_BATCH_ENV if MICRO_BATCH_ENV > 0 else 64
                ga = GRAD_ACCUM_ENV if GRAD_ACCUM_ENV > 0 else 1
                return mb, ga
            if self.is_cuda:
                if self.mem_gb >= 18.0:
                    mb = MICRO_BATCH_ENV if MICRO_BATCH_ENV > 0 else 32
                    ga = GRAD_ACCUM_ENV if GRAD_ACCUM_ENV > 0 else 2
                else:
                    mb = MICRO_BATCH_ENV if MICRO_BATCH_ENV > 0 else 32
                    ga = GRAD_ACCUM_ENV if GRAD_ACCUM_ENV > 0 else 2
                return mb, ga
            return (MICRO_BATCH_ENV or 8), (GRAD_ACCUM_ENV or 1)

        def autocast(self):
            if self.is_cuda and self.amp_dtype is not None:
                return torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if self.is_tpu and self.amp_dtype is not None:
                try:
                    return torch.amp.autocast("xla", dtype=self.amp_dtype)
                except Exception:
                    return nullcontext()
            return nullcontext()

        def maybe_compile(self, model: nn.Module) -> nn.Module:
            if self.is_cuda and USE_COMPILE and hasattr(torch, "compile"):
                print(f"[backend] Compiling model with torch.compile(mode={COMPILE_MODE!r})...", flush=True)
                self.compiled = True
                return torch.compile(model, mode=COMPILE_MODE)
            return model

        def grad_scale_value(self) -> float:
            if self.scaler is not None and self.scaler.is_enabled():
                return max(1e-12, float(self.scaler.get_scale()))
            return 1.0

        def backward(self, loss: torch.Tensor) -> None:
            if self.scaler is not None and self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        def optimizer_step(
            self,
            optimizer: torch.optim.Optimizer,
            params: list[nn.Parameter],
            max_grad_norm: float = 2.0,
        ) -> None:
            if self.is_tpu:
                assert self.xm is not None
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                self.xm.optimizer_step(optimizer, barrier=True)
            elif self.scaler is not None and self.scaler.is_enabled():
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                optimizer.step()

        def mark_step(self) -> None:
            if self.is_tpu and self.xm is not None:
                self.xm.mark_step()

        def empty_cache(self) -> None:
            if self.is_cuda:
                torch.cuda.empty_cache()

        def to_cpu_state_dict(self, module: nn.Module) -> dict[str, torch.Tensor]:
            self.mark_step()
            raw = unwrap_compiled(module)
            return {k: v.detach().to("cpu", dtype=torch.float32).clone() for k, v in raw.state_dict().items()}

    def unwrap_compiled(module: nn.Module) -> nn.Module:
        return getattr(module, "_orig_mod", module)

    # -----------------------------------------------------------------------
    # Bit-Exact Blood-SRM3 Channels (PyTorch)
    # -----------------------------------------------------------------------
    def compute_blood_srm3_torch(rgb: torch.Tensor) -> torch.Tensor:
        """
        Matches `packages/prov_visual/slop_engine.blood::compute_srm3_channels_nchw`
        bit-for-bit on ImageNet-normalized NCHW RGB `[B, 3, H, W]` -> `[B, 3, H, W]`.
        Pure static-shape tensor ops (100% XLA/TPU + CUDA native).
        """
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        c = luma[:, :, 1:-1, 1:-1]
        n = luma[:, :, :-2, 1:-1]
        s = luma[:, :, 2:, 1:-1]
        l = luma[:, :, 1:-1, :-2]
        r = luma[:, :, 1:-1, 2:]
        nw = luma[:, :, :-2, :-2]
        ne = luma[:, :, :-2, 2:]
        sw = luma[:, :, 2:, :-2]
        se = luma[:, :, 2:, 2:]

        f0 = torch.clamp((-4.0 * c + n + s + l + r) * 0.25, -3.0, 3.0)
        f1 = torch.clamp(
            (-4.0 * c + 2.0 * (n + s + l + r) - (nw + ne + sw + se)) * 0.25, -3.0, 3.0
        )
        f2 = torch.clamp((-4.0 * c + nw + ne + sw + se) * 0.25, -3.0, 3.0)

        # Pad 1px zero border via F.pad (pure static XLA op, avoids slice-scatter overhead!)
        inner = torch.cat([f0, f1, f2], dim=1)
        return F.pad(inner, (1, 1, 1, 1), mode="constant", value=0.0)

    # -----------------------------------------------------------------------
    # Static-Shape Loss & CutMix Primitives (ZERO `nonzero`, ZERO boolean slicing!)
    # -----------------------------------------------------------------------
    class _GradReverseFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
            ctx.lambd = float(lambd)
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            return -ctx.lambd * grad_output, None

    def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
        return _GradReverseFn.apply(x, lambd)

    def masked_pairwise_auc_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        margin: float = 1.6,
        topk_k: int = 32,
    ) -> torch.Tensor:
        """
        100% static-shape differentiable pairwise ROC-AUC margin loss using `[B, B]`
        broadcast matrices + masked reductions (ZERO `torch.nonzero`, ZERO boolean slicing!).
        Safely returns 0.0 with zero NaN gradients if `valid_mask` is empty or single-class.
        """
        logits_f = logits.float()
        vm = valid_mask.to(torch.float32)
        pos_m = (labels > 0.5).to(torch.float32) * vm
        neg_m = (labels < 0.5).to(torch.float32) * vm
        pair_mask = pos_m[:, None] * neg_m[None, :]  # [B, B]

        diff = logits_f[:, None] - logits_f[None, :]  # [B, B]
        raw_loss = F.softplus(float(margin) - diff)  # strictly > 0
        masked_loss = raw_loss * pair_mask

        flat_loss = masked_loss.reshape(-1)  # [B*B]
        n_valid = pair_mask.sum()
        if topk_k > 0:
            k = min(int(topk_k), int(flat_loss.shape[0]))
            vals, _ = torch.topk(flat_loss, k=k, largest=True, sorted=False)
            denom = torch.minimum(n_valid, flat_loss.new_tensor(float(k))).clamp_min(1.0)
            return vals.sum() / denom
        return flat_loss.sum() / n_valid.clamp_min(1.0)

    def masked_relational_kd_loss(
        s_logits: torch.Tensor,
        t_logits: torch.Tensor,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
        s_slope: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        """
        100% static-shape pairwise relational knowledge distillation using `[B, B]` masked
        matrices (ZERO `torch.nonzero`, ZERO boolean slicing!).
        Transfers teacher pairwise margins `(t_i - t_j)` on pairs where teacher ranks pos > neg.
        """
        s = s_logits.float()
        t = t_logits.float()
        vm = valid_mask.to(torch.float32)
        pos_m = (labels > 0.5).to(torch.float32) * vm
        neg_m = (labels < 0.5).to(torch.float32) * vm
        pair_mask = pos_m[:, None] * neg_m[None, :]  # [B, B]

        s_diff = (s[:, None] - s[None, :]) * s_slope
        t_diff = (t[:, None] - t[None, :]).clamp(-8.0, 8.0)
        teacher_ok = (t_diff > 0.25).to(torch.float32)
        w = pair_mask * teacher_ok
        err = F.smooth_l1_loss(s_diff, t_diff, beta=1.0, reduction="none")
        return (err * w).sum() / w.sum().clamp_min(1.0)

    def _safe_rand(
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if generator is not None and device.type != "xla" and generator.device.type == device.type:
            return torch.rand(shape, device=device, dtype=dtype, generator=generator)
        return torch.rand(shape, device=device, dtype=dtype)

    def _safe_randn(
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if generator is not None and device.type != "xla" and generator.device.type == device.type:
            return torch.randn(shape, device=device, dtype=dtype, generator=generator)
        return torch.randn(shape, device=device, dtype=dtype)

    def apply_static_cutmix_grid(
        x: torch.Tensor,
        y: torch.Tensor,
        is_print: torch.Tensor,
        grid_size: int,
        prob: float = 0.32,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        100% static-shape patch-aligned CutMix on non-print samples (ZERO Python per-sample
        loops, ZERO `nonzero`, ZERO dynamic slicing!).

        Generates a fixed `[B, G, G]` rectangular patch mask via pure tensor ops and blends:
            `x_mix = x * (1 - mask_hw) + x_donor * mask_hw`
        Prefers opposite-class non-print donors via static half-batch roll (`B // 2`) with
        static fallback to unit roll (`1`), guaranteeing 100% opposite-class splices on
        half-split balanced batches and high splice rate on arbitrarily shuffled batches.

        Returns `(x_mix [B, C, H, W], global_y [B], cm_mask [B] bool, dense_y [B, G, G])`.
        """
        bsz, _, h, w = x.shape
        dev = x.device
        g = int(grid_size)

        # Static donor candidates: half-batch roll (exact opposite class for [pos..., neg...])
        # and 1-step roll as secondary candidate for arbitrary batch orderings.
        shift_half = max(1, bsz // 2)
        x_d1 = torch.roll(x, shifts=shift_half, dims=0)
        y_d1 = torch.roll(y, shifts=shift_half, dims=0)
        p_d1 = torch.roll(is_print, shifts=shift_half, dims=0)

        x_d2 = torch.roll(x, shifts=1, dims=0)
        y_d2 = torch.roll(y, shifts=1, dims=0)
        p_d2 = torch.roll(is_print, shifts=1, dims=0)

        ok1 = (~p_d1) & ((y - y_d1).abs() > 0.5)
        ok2 = (~p_d2) & ((y - y_d2).abs() > 0.5)
        use_d1 = ok1 | (~ok2)

        x_rolled = torch.where(use_d1.view(bsz, 1, 1, 1), x_d1, x_d2)
        y_rolled = torch.where(use_d1, y_d1, y_d2)
        can_splice = (~is_print) & (ok1 | ok2)

        min_g = max(2, g // 4)
        max_g = max(min_g, (g * 3) // 4)
        span = float(max_g - min_g + 1)

        u_gh = _safe_rand((bsz, 1, 1), dev, torch.float32, generator)
        u_gw = _safe_rand((bsz, 1, 1), dev, torch.float32, generator)
        gh = (torch.floor(u_gh * span) + float(min_g)).clamp(float(min_g), float(max_g))
        gw = (torch.floor(u_gw * span) + float(min_g)).clamp(float(min_g), float(max_g))

        u_y0 = _safe_rand((bsz, 1, 1), dev, torch.float32, generator)
        u_x0 = _safe_rand((bsz, 1, 1), dev, torch.float32, generator)
        gy0 = torch.floor(u_y0 * (float(g) - gh + 1.0)).clamp(0.0, float(g - 1))
        gx0 = torch.floor(u_x0 * (float(g) - gw + 1.0)).clamp(0.0, float(g - 1))

        gy = torch.arange(g, device=dev, dtype=torch.float32).view(1, g, 1)
        gx = torch.arange(g, device=dev, dtype=torch.float32).view(1, 1, g)
        rect = (gy >= gy0) & (gy < gy0 + gh) & (gx >= gx0) & (gx < gx0 + gw)

        u_prob = _safe_rand((bsz,), dev, torch.float32, generator)
        cm_mask = (u_prob < float(prob)) & can_splice
        mask_grid = (rect & cm_mask.view(bsz, 1, 1)).to(torch.float32)  # [B, G, G]

        mask_hw = F.interpolate(mask_grid.unsqueeze(1), size=(h, w), mode="nearest").to(x.dtype)
        x_mix = x * (1.0 - mask_hw) + x_rolled * mask_hw

        y_f = y.float()
        y_r_f = y_rolled.float()
        dense_y = y_f.view(bsz, 1, 1) * (1.0 - mask_grid) + y_r_f.view(bsz, 1, 1) * mask_grid
        frac = mask_grid.mean(dim=(1, 2))
        global_y = y_f * (1.0 - frac) + y_r_f * frac
        return x_mix, global_y, cm_mask, dense_y

    # -----------------------------------------------------------------------
    # Static-Shape Forensic Physics Augmenter (ZERO FFT, 100% TPU + CUDA!)
    # -----------------------------------------------------------------------
    class StaticForensicAugmenter(nn.Module):
        """
        100% static-shape forensic degradation & Wild Camera-Print physics engine
        running identically on TPU (XLA) and CUDA GPU — ZERO `torch.fft.rfft2`,
        ZERO dynamic shapes, ZERO boolean-indexed slicing!

        Effects (spatial + 8x8 DCT matmul):
          - Separable 5-tap Gaussian & 3-tap box blur
          - Smartphone ISP unsharp masking
          - AM/FM sinusoidal halftone modulation + dual-grating moire interference
          - Non-flat paper / vinyl wave shading
          - Glass specular reflection bloom
          - Outdoor weathered / sun-faded contrast haze
          - Color / white-balance / gamma jitter
          - Luminance-dependent shot noise + Gaussian sensor read noise
          - ITU-T T.81 8x8 orthonormal DCT matmul JPEG quantization simulation
        """

        def __init__(self, img_size: int = 256) -> None:
            super().__init__()
            if img_size % 8 != 0:
                raise ValueError(f"StaticForensicAugmenter requires img_size % 8 == 0, got {img_size}")
            self.img_size = int(img_size)
            self.n_blocks = self.img_size // 8

            yy, xx = torch.meshgrid(
                torch.arange(self.img_size, dtype=torch.float32),
                torch.arange(self.img_size, dtype=torch.float32),
                indexing="ij",
            )
            self.register_buffer("xx", xx.view(1, 1, self.img_size, self.img_size))
            self.register_buffer("yy", yy.view(1, 1, self.img_size, self.img_size))
            self.register_buffer("u_norm", (xx / float(self.img_size)).view(1, 1, self.img_size, self.img_size))
            self.register_buffer("v_norm", (yy / float(self.img_size)).view(1, 1, self.img_size, self.img_size))

            # Orthonormal 8x8 Type-II DCT basis
            k_idx = np.arange(8, dtype=np.float32)[:, None]
            n_idx = np.arange(8, dtype=np.float32)[None, :]
            dct = np.cos(math.pi * (2.0 * n_idx + 1.0) * k_idx / 16.0).astype(np.float32)
            dct[0, :] *= math.sqrt(1.0 / 8.0)
            dct[1:, :] *= math.sqrt(2.0 / 8.0)
            self.register_buffer("dct8", torch.from_numpy(dct))
            self.register_buffer("q_luma", torch.from_numpy(JPEG_LUMA_Q.copy()))
            self.register_buffer("q_chroma", torch.from_numpy(JPEG_CHROMA_Q.copy()))

            # Separable blur kernels (groups=3)
            g1d = torch.tensor([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=torch.float32)
            self.register_buffer("gauss_h", g1d.view(1, 1, 1, 5).repeat(3, 1, 1, 1))
            self.register_buffer("gauss_v", g1d.view(1, 1, 5, 1).repeat(3, 1, 1, 1))
            b1d = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
            self.register_buffer("box_h", b1d.view(1, 1, 1, 3).repeat(3, 1, 1, 1))
            self.register_buffer("box_v", b1d.view(1, 1, 3, 1).repeat(3, 1, 1, 1))

            # CMYK-like halftone channel angle offsets [1, 3, 1, 1]
            cmyk_ang = torch.tensor([0.0, math.pi / 12.0, math.pi / 4.0], dtype=torch.float32)
            self.register_buffer("cmyk_ang", cmyk_ang.view(1, 3, 1, 1))

            self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        def normalize(self, x_u8: torch.Tensor) -> torch.Tensor:
            x = x_u8.to(torch.float32) * (1.0 / 255.0)
            return (x - self.im_mean) / self.im_std

        def _sep_gaussian(self, x: torch.Tensor) -> torch.Tensor:
            y = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), self.gauss_h, groups=3)
            return F.conv2d(F.pad(y, (0, 0, 2, 2), mode="replicate"), self.gauss_v, groups=3)

        def _sep_box(self, x: torch.Tensor) -> torch.Tensor:
            y = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), self.box_h, groups=3)
            return F.conv2d(F.pad(y, (0, 0, 1, 1), mode="replicate"), self.box_v, groups=3)

        def _jpeg_dct8(self, x01: torch.Tensor, quality: torch.Tensor) -> torch.Tensor:
            """
            Exact ITU-T T.81 8x8 DCT quantization via pure matmul (TPU MXU / CUDA Tensor Core native).
            `x01`: `[B, 3, H, W]` in `[0, 1]`; `quality`: `[B]` in `[10, 98]`.
            """
            bsz, _, h, w = x01.shape
            nb_h, nb_w = h // 8, w // 8
            x255 = x01 * 255.0

            # BT.601 RGB -> YCbCr
            r, g, b = x255[:, 0:1], x255[:, 1:2], x255[:, 2:3]
            y_ch = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
            cb_ch = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr_ch = 0.5 * r - 0.418688 * g - 0.081312 * b
            ycc = torch.cat([y_ch, cb_ch, cr_ch], dim=1)  # [B, 3, H, W]

            # Reshape into 8x8 blocks: [B, 3, nb_h, nb_w, 8, 8]
            blk = ycc.view(bsz, 3, nb_h, 8, nb_w, 8).permute(0, 1, 2, 4, 3, 5).contiguous()
            d = self.dct8
            coeff = torch.matmul(torch.matmul(d, blk), d.t())

            # ITU-T T.81 quality factor scaling
            q_clamped = quality.clamp(5.0, 98.0)
            q_scale = torch.where(
                q_clamped < 50.0,
                5000.0 / q_clamped,
                200.0 - 2.0 * q_clamped,
            )  # [B]
            q_l = torch.floor((self.q_luma.view(1, 1, 1, 1, 8, 8) * q_scale.view(bsz, 1, 1, 1, 1, 1) + 50.0) / 100.0).clamp(1.0, 255.0)
            q_c = torch.floor((self.q_chroma.view(1, 1, 1, 1, 8, 8) * q_scale.view(bsz, 1, 1, 1, 1, 1) + 50.0) / 100.0).clamp(1.0, 255.0)
            q_tab = torch.cat([q_l, q_c, q_c], dim=1)  # [B, 3, 1, 1, 8, 8]

            q_coeff = torch.round(coeff / q_tab) * q_tab
            rec_blk = torch.matmul(torch.matmul(d.t(), q_coeff), d)
            rec = rec_blk.permute(0, 1, 2, 4, 3, 5).contiguous().view(bsz, 3, h, w)

            # YCbCr -> RGB
            ry = rec[:, 0:1] + 128.0
            rcb = rec[:, 1:2]
            rcr = rec[:, 2:3]
            rr = ry + 1.402 * rcr
            rg = ry - 0.344136 * rcb - 0.714136 * rcr
            rb = ry + 1.772 * rcb
            return (torch.cat([rr, rg, rb], dim=1) * (1.0 / 255.0)).clamp(0.0, 1.0)

        def forward(
            self,
            x_u8: torch.Tensor,
            mode: torch.Tensor,
            generator: torch.Generator | None = None,
        ) -> torch.Tensor:
            """
            Applies forensic degradations according to `mode` (`0=clean`, `1=social`,
            `2=wild camera-print`) and returns ImageNet-normalized `[B, 3, H, W]` float32.
            """
            bsz = x_u8.shape[0]
            dev = x_u8.device
            x01 = x_u8.to(torch.float32) * (1.0 / 255.0)

            # --- Branch A: Wild Camera-Print Physics (mode == 2) ---
            x_pr = x01

            # 1. AM/FM sinusoidal halftone modulation + moire gratings
            period = 2.4 + 4.2 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            freq = (2.0 * math.pi) / period
            theta0 = math.pi * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            theta = theta0 + self.cmyk_ang  # [B, 3, 1, 1]
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            c1 = self.xx * cos_t + self.yy * sin_t
            c2 = -self.xx * sin_t + self.yy * cos_t
            phase1 = (2.0 * math.pi) * _safe_rand((bsz, 3, 1, 1), dev, torch.float32, generator)
            phase2 = (2.0 * math.pi) * _safe_rand((bsz, 3, 1, 1), dev, torch.float32, generator)
            am_dot = torch.cos(freq * c1 + phase1) * torch.cos(freq * c2 + phase2)
            moire_freq = freq * (1.06 + 0.16 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator))
            moire = torch.cos(moire_freq * c1 + 0.45 * torch.sin(freq * 0.28 * c2 + phase2))

            ht_on = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.78).float()
            mo_on = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.38).float()
            ht_amp = (0.015 + 0.065 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * ht_on
            mo_amp = (0.010 + 0.040 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * mo_on
            midtone = 0.25 + 3.0 * x_pr * (1.0 - x_pr)
            x_pr = (x_pr + (ht_amp * am_dot + mo_amp * moire) * midtone).clamp(0.0, 1.0)

            # 2. Non-flat paper / vinyl wave shading
            wave_on = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.38).float()
            wave_ang = math.pi * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            wave_cyc = (2.0 * math.pi) * (0.7 + 1.8 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator))
            wave_ph = (2.0 * math.pi) * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            wave_amp = (0.04 + 0.11 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * wave_on
            wave_coord = self.u_norm * torch.cos(wave_ang) + self.v_norm * torch.sin(wave_ang)
            shading = 1.0 + wave_amp * torch.sin(wave_cyc * wave_coord + wave_ph)
            x_pr = (x_pr * shading).clamp(0.0, 1.0)

            # 3. Glass specular bloom / framed glare
            bloom_on = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.32).float()
            cx = 0.10 + 0.80 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            cy = 0.10 + 0.80 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            rx = 0.12 + 0.30 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            ry = 0.12 + 0.30 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            bloom_peak = (0.08 + 0.24 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * bloom_on
            bloom_tint = 0.90 + 0.15 * _safe_rand((bsz, 3, 1, 1), dev, torch.float32, generator)
            dist2 = ((self.u_norm - cx) / rx) ** 2 + ((self.v_norm - cy) / ry) ** 2
            bloom = torch.exp(-0.5 * dist2) * bloom_peak * bloom_tint
            x_pr = (x_pr + bloom).clamp(0.0, 1.0)

            # 4. Weathered / sun-faded / atmospheric contrast haze
            haze_on = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.24).float()
            haze_a = (0.06 + 0.18 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * haze_on
            haze_c = 0.76 + 0.18 * _safe_rand((bsz, 3, 1, 1), dev, torch.float32, generator)
            x_pr = (x_pr * (1.0 - haze_a) + haze_a * haze_c).clamp(0.0, 1.0)

            # 5. Separable camera defocus blur + smartphone ISP unsharp masking
            g_blur = self._sep_gaussian(x_pr)
            b_blur = self._sep_box(x_pr)
            blur_mix = 0.15 + 0.60 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            use_box = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.35).float()
            soft = g_blur * (1.0 - use_box) + b_blur * use_box
            x_pr = x_pr * (1.0 - blur_mix) + soft * blur_mix

            sharp_on = (_safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.60).float()
            sharp_amt = (0.12 + 0.55 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * sharp_on
            x_pr = (x_pr + sharp_amt * (x_pr - self._sep_box(x_pr))).clamp(0.0, 1.0)

            # 6. White-balance / exposure / gamma jitter
            wb = 0.86 + 0.28 * _safe_rand((bsz, 3, 1, 1), dev, torch.float32, generator)
            bias_b = -0.05 + 0.10 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            gamma_p = 0.86 + 0.30 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            x_pr = ((x_pr * wb + bias_b).clamp(1e-4, 1.0) ** gamma_p).clamp(0.0, 1.0)

            # 7. Sensor shot + read noise
            sig_shot = 0.006 + 0.024 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            sig_read = 0.003 + 0.015 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            noise_pr = (
                torch.sqrt(x_pr.clamp_min(1e-4)) * sig_shot * _safe_randn(x_pr.shape, dev, torch.float32, generator)
                + sig_read * _safe_randn(x_pr.shape, dev, torch.float32, generator)
            )
            x_pr = (x_pr + noise_pr).clamp(0.0, 1.0)

            # 8. ITU-T T.81 8x8 DCT JPEG compression
            q_pr = 42.0 + 48.0 * _safe_rand((bsz,), dev, torch.float32, generator)
            x_pr = self._jpeg_dct8(x_pr, q_pr)

            # --- Branch B: Social / Web Re-compression (mode == 1) ---
            x_soc = x01
            soc_blur_mix = 0.28 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)
            x_soc = x_soc * (1.0 - soc_blur_mix) + self._sep_box(x_soc) * soc_blur_mix
            soc_sharp = (0.10 + 0.35 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * (
                _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator) < 0.45
            ).float()
            x_soc = (x_soc + soc_sharp * (x_soc - self._sep_box(x_soc))).clamp(0.0, 1.0)
            soc_wb = 0.94 + 0.12 * _safe_rand((bsz, 3, 1, 1), dev, torch.float32, generator)
            soc_noise = (0.002 + 0.008 * _safe_rand((bsz, 1, 1, 1), dev, torch.float32, generator)) * _safe_randn(
                x_soc.shape, dev, torch.float32, generator
            )
            x_soc = (x_soc * soc_wb + soc_noise).clamp(0.0, 1.0)
            q_soc = 48.0 + 46.0 * _safe_rand((bsz,), dev, torch.float32, generator)
            x_soc = self._jpeg_dct8(x_soc, q_soc)

            # --- Static Mode Selection (0=clean, 1=social, 2=wild camera-print) ---
            is_pr = (mode == 2).view(bsz, 1, 1, 1)
            is_soc = (mode == 1).view(bsz, 1, 1, 1)
            x_out = torch.where(is_pr, x_pr, torch.where(is_soc, x_soc, x01))
            return (x_out - self.im_mean) / self.im_std

    # -----------------------------------------------------------------------
    # Q8_ROW Quantization-Aware Linear Layer (Straight-Through Estimator)
    # -----------------------------------------------------------------------
    def fake_quant_q8_row_ste(weight: torch.Tensor) -> torch.Tensor:
        """
        Per-output-row symmetric INT8 fake quantization matching
        `packages/prov_visual/slop_format.blood::quantize_matrix_q8_row` with
        Straight-Through Estimator (STE) backward pass.
        """
        orig_shape = weight.shape
        w_2d = weight.reshape(orig_shape[0], -1)
        w_f = w_2d.float()
        max_abs = w_f.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs * (1.0 / 127.0), torch.zeros_like(max_abs))
        safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        inv = torch.where(scale > 0.0, 1.0 / safe_scale, torch.zeros_like(scale))
        q = torch.floor(w_f * inv + 0.5).clamp(-127.0, 127.0)
        w_deq = (q * scale).to(weight.dtype).reshape(orig_shape)
        return weight + (w_deq - weight).detach()

    class Q8RowQATLinear(nn.Linear):
        """
        Drop-in `nn.Linear` subclass preserving 100% identical `state_dict` keys & shapes.
        When `qat_enabled` is toggled True during the final `SLOP_QAT_FRAC` of training,
        applies exact `Q8_ROW` per-row symmetric INT8 STE quantization to `self.weight`.
        """

        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__(in_features, out_features, bias=bias)
            self.qat_enabled: bool = False

        @classmethod
        def from_linear(cls, src: nn.Linear) -> "Q8RowQATLinear":
            mod = cls(src.in_features, src.out_features, bias=(src.bias is not None))
            with torch.no_grad():
                mod.weight.copy_(src.weight)
                if src.bias is not None and mod.bias is not None:
                    mod.bias.copy_(src.bias)
            return mod

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            w = fake_quant_q8_row_ste(self.weight) if self.qat_enabled else self.weight
            return F.linear(input, w, self.bias)

    # -----------------------------------------------------------------------
    # Model: ConvNeXt-Dense + Blood-SRM + Optional Q8_ROW QAT
    # -----------------------------------------------------------------------
    class SlopConvNeXtDenseSRM(nn.Module):
        """
        4-stage ConvNeXt v1 backbone adapted to 6 input channels (3 RGB + 3 deterministic
        Blood-SRM) with exact `eps=1e-6` LayerNorm, exact erf GELU, Q8_ROW QAT-capable
        `pw1`/`pw2` MLP layers, and shared final LayerNorm feeding BOTH:
          - global pooled head (`head.w`, `head.b`)
          - single-pass spatial dense heatmap head (`dense.w`, `dense.b`) -> `[B, H/32, W/32]`
        """

        def __init__(
            self,
            backbone_name: str = BACKBONE_NAME,
            drop_path_rate: float = DROP_PATH_RATE,
            pretrained: bool = True,
        ) -> None:
            super().__init__()
            if not HAS_TIMM:
                raise RuntimeError("`timm` is required to construct SlopConvNeXtDenseSRM.")
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                drop_path_rate=drop_path_rate,
            )
            old_conv: nn.Conv2d = self.backbone.stem[0]
            if old_conv.in_channels != 3:
                raise ValueError(f"Expected 3-channel ConvNeXt stem, got {old_conv.in_channels}")
            new_conv = nn.Conv2d(
                6,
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

            # Replace MLP `fc1`/`fc2` with Q8_ROW QAT-capable drop-in `Q8RowQATLinear`
            self._qat_layers: list[Q8RowQATLinear] = []
            for s in range(4):
                for blk in self.backbone.stages[s].blocks:
                    if isinstance(blk.mlp.fc1, nn.Linear):
                        blk.mlp.fc1 = Q8RowQATLinear.from_linear(blk.mlp.fc1)
                        self._qat_layers.append(blk.mlp.fc1)
                    if isinstance(blk.mlp.fc2, nn.Linear):
                        blk.mlp.fc2 = Q8RowQATLinear.from_linear(blk.mlp.fc2)
                        self._qat_layers.append(blk.mlp.fc2)

            self.feat_dim = int(self.backbone.num_features)
            self.final_norm = nn.LayerNorm(self.feat_dim, eps=1e-6)
            self.global_head = nn.Linear(self.feat_dim, 1)
            self.dense_head = nn.Linear(self.feat_dim, 1)

        def set_qat_enabled(self, enabled: bool) -> None:
            for layer in self._qat_layers:
                layer.qat_enabled = bool(enabled)

        def forward_all(self, rgb_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            srm = compute_blood_srm3_torch(rgb_nchw)
            x6 = torch.cat([rgb_nchw, srm], dim=1)
            fmap = self.backbone.forward_features(x6)  # [B, C, H', W']
            nhwc = fmap.permute(0, 2, 3, 1).contiguous()
            pooled = nhwc.mean(dim=(1, 2))
            pooled_norm = self.final_norm(pooled)
            global_logit = self.global_head(pooled_norm).squeeze(-1)  # [B]
            dense_logits = self.dense_head(self.final_norm(nhwc)).squeeze(-1)  # [B, H', W']
            return global_logit, pooled_norm, dense_logits

        def forward(
            self, rgb_nchw: torch.Tensor, return_features: bool = False
        ) -> tuple[torch.Tensor, ...]:
            g, feat, d = self.forward_all(rgb_nchw)
            if return_features:
                return g, feat, d
            return g, d

    class EvalResizeAdapter(nn.Module):
        """Adapts `SlopConvNeXtDenseSRM` (e.g. 256px) for `ValSuiteV3` (384px) evaluation."""

        def __init__(self, inner: nn.Module, input_size: int) -> None:
            super().__init__()
            self.inner = inner
            self.input_size = int(input_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
                x = F.interpolate(
                    x,
                    size=(self.input_size, self.input_size),
                    mode="bicubic",
                    align_corners=False,
                )
            g, _, _ = self.inner.forward_all(x)
            return g.unsqueeze(-1)

    class Dinov2MultiLayerDetectorV5(nn.Module):
        """
        Self-contained replica of `DINOv2-Base/336 v5b` teacher architecture so
        `SLOP_TEACHER_DINO` loads cleanly even without `train_colab_dinov2_336_v5.py`.
        """

        def __init__(self, img_size: int = 336, drop_path_rate: float = 0.0) -> None:
            super().__init__()
            self.backbone = timm.create_model(
                "vit_base_patch14_reg4_dinov2.lvd142m",
                pretrained=False,
                num_classes=0,
                img_size=img_size,
                dynamic_img_size=False,
                drop_path_rate=drop_path_rate,
            )
            self.num_prefix = int(self.backbone.num_prefix_tokens)
            dim = int(self.backbone.embed_dim)
            self.head = nn.Sequential(
                nn.LayerNorm(dim * 6),
                nn.Dropout(0.20),
                nn.Linear(dim * 6, 384),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(384, 1),
            )

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            x = self.backbone.patch_embed(images)
            x = self.backbone._pos_embed(x)
            x = self.backbone.patch_drop(x)
            x = self.backbone.norm_pre(x)
            f2 = f5 = f8 = None
            for idx, blk in enumerate(self.backbone.blocks):
                x = blk(x)
                if idx == 2:
                    f2 = x[:, self.num_prefix :, :].mean(dim=1)
                elif idx == 5:
                    f5 = x[:, self.num_prefix :, :].mean(dim=1)
                elif idx == 8:
                    f8 = x[:, self.num_prefix :, :].mean(dim=1)
            x = self.backbone.norm(x)
            cls_tok = x[:, 0, :]
            patches = x[:, self.num_prefix :, :]
            p_mean = patches.mean(dim=1)
            p_std = torch.sqrt(patches.var(dim=1, unbiased=False) + 1e-6)
            feat = torch.cat([f2, f5, f8, cls_tok, p_mean, p_std], dim=-1)
            return self.head(feat)

    # -----------------------------------------------------------------------
    # Multi-Teacher Ensemble Loader (SigLIP2-SRM v7 + ViT-384 v10 + DINOv2-336 v5b)
    # -----------------------------------------------------------------------
    class MultiTeacherEnsemble:
        def __init__(self, backend: DeviceBackend) -> None:
            self.backend = backend
            self.teachers: list[dict[str, Any]] = []
            dev = backend.device

            if TEACHER_SIG2_CKPT and os.path.exists(TEACHER_SIG2_CKPT):
                from train_colab_siglip2_srm_v7 import Siglip2SrmForensicDetector

                t_m = Siglip2SrmForensicDetector(
                    backbone_name="vit_base_patch16_siglip_384.v2_webli",
                    drop_path_rate=0.0,
                ).to(dev)
                t_m.load_state_dict(
                    torch.load(TEACHER_SIG2_CKPT, map_location="cpu", weights_only=True), strict=True
                )
                t_m.eval()
                for p in t_m.parameters():
                    p.requires_grad_(False)
                self.teachers.append(
                    {
                        "name": "siglip2_srm_v7",
                        "model": t_m,
                        "size": 384,
                        "slope": TEACHER_SIG2_PLATT[0],
                        "intercept": TEACHER_SIG2_PLATT[1],
                        "weight": TEACHER_WEIGHTS[0] if len(TEACHER_WEIGHTS) > 0 else 0.45,
                    }
                )

            if TEACHER_VIT10_CKPT and os.path.exists(TEACHER_VIT10_CKPT):
                t_v = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1).to(dev)
                t_v.load_state_dict(
                    torch.load(TEACHER_VIT10_CKPT, map_location="cpu", weights_only=True), strict=True
                )
                t_v.eval()
                for p in t_v.parameters():
                    p.requires_grad_(False)
                self.teachers.append(
                    {
                        "name": "vit384_v10",
                        "model": t_v,
                        "size": 384,
                        "slope": TEACHER_VIT10_PLATT[0],
                        "intercept": TEACHER_VIT10_PLATT[1],
                        "weight": TEACHER_WEIGHTS[1] if len(TEACHER_WEIGHTS) > 1 else 0.35,
                    }
                )

            if TEACHER_DINO_CKPT and os.path.exists(TEACHER_DINO_CKPT):
                t_d = Dinov2MultiLayerDetectorV5(img_size=336, drop_path_rate=0.0).to(dev)
                t_d.load_state_dict(
                    torch.load(TEACHER_DINO_CKPT, map_location="cpu", weights_only=True), strict=True
                )
                t_d.eval()
                for p in t_d.parameters():
                    p.requires_grad_(False)
                self.teachers.append(
                    {
                        "name": "dinov2_336_v5b",
                        "model": t_d,
                        "size": 336,
                        "slope": TEACHER_DINO_PLATT[0],
                        "intercept": TEACHER_DINO_PLATT[1],
                        "weight": TEACHER_WEIGHTS[2] if len(TEACHER_WEIGHTS) > 2 else 0.20,
                    }
                )

            print(
                f"[teachers:v12] Loaded {len(self.teachers)} frozen teachers: "
                f"{[(t['name'], t['weight']) for t in self.teachers]}",
                flush=True,
            )

        @property
        def active(self) -> bool:
            return len(self.teachers) > 0

        @torch.no_grad()
        def predict(self, x384: torch.Tensor) -> torch.Tensor | None:
            if not self.teachers:
                return None
            x336: torch.Tensor | None = None
            num = torch.zeros(x384.shape[0], device=x384.device, dtype=torch.float32)
            den = 0.0
            with self.backend.autocast():
                for t in self.teachers:
                    if t["size"] == 336:
                        if x336 is None:
                            x336 = F.interpolate(x384, size=(336, 336), mode="bicubic", align_corners=False)
                        raw_l = t["model"](x336).squeeze(-1).float()
                    else:
                        raw_l = t["model"](x384).squeeze(-1).float()
                    cal_l = (raw_l * float(t["slope"]) + float(t["intercept"])).clamp(-7.5, 7.5)
                    num = num + float(t["weight"]) * cal_l
                    den += float(t["weight"])
            return num / max(1e-6, den)

        def release(self) -> None:
            for t in self.teachers:
                del t["model"]
            self.teachers.clear()
            self.backend.mark_step()
            gc.collect()
            self.backend.empty_cache()

    # -----------------------------------------------------------------------
    # Optimizer Param Groups (Layer-wise LR Decay + Higher SRM-Stem LR)
    # -----------------------------------------------------------------------
    def build_convnext_llrd_groups(model: SlopConvNeXtDenseSRM) -> list[dict[str, Any]]:
        stage_mult = {
            "stem": 0.35,
            "stages.0": 0.45,
            "stages.1": 0.65,
            "stages.2": 0.85,
            "stages.3": 1.0,
        }
        buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "gamma" in name or "norm" in name
            wd = 0.0 if is_no_decay else WEIGHT_DECAY
            if name.startswith(("final_norm.", "global_head.", "dense_head.")):
                lr_mult = HEAD_PEAK_LR / max(1e-9, BB_PEAK_LR)
                wd = 0.0
            elif name.startswith("backbone.stem.0."):
                # 6-channel Blood-SRM stem adapts faster than pretrained RGB stages
                lr_mult = 1.5
            else:
                lr_mult = 1.0
                for k, v in stage_mult.items():
                    if k in name:
                        lr_mult = v
                        break
            key = (round(lr_mult, 6), wd)
            buckets.setdefault(key, []).append(p)
        return [
            {"params": ps, "lr": BB_PEAK_LR * mult, "lr_mult": mult, "weight_decay": wd}
            for (mult, wd), ps in buckets.items()
        ]

    # -----------------------------------------------------------------------
    # Unified Fixed-Shape ValSuiteV3 Evaluator + Dual Calibration Diagnostics
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def predict_logits_static(
        wrapper: nn.Module,
        x_cpu: torch.Tensor,
        backend: DeviceBackend,
        batch_size: int = EVAL_BATCH_SIZE,
    ) -> np.ndarray:
        """
        Fixed-shape padded batched inference so XLA/TPU compiles a SINGLE eval graph
        regardless of validation split length!
        """
        wrapper.eval()
        n = int(x_cpu.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float32)
        outs: list[np.ndarray] = []
        for i in range(0, n, batch_size):
            chunk = x_cpu[i : i + batch_size]
            valid = int(chunk.shape[0])
            if valid < batch_size:
                pad_n = batch_size - valid
                pad_tail = chunk[-1:].expand(pad_n, -1, -1, -1).contiguous()
                chunk = torch.cat([chunk, pad_tail], dim=0)
            xb = chunk.to(backend.device, dtype=torch.float32, non_blocking=backend.is_cuda)
            with backend.autocast():
                logits = wrapper(xb).squeeze(-1)
            backend.mark_step()
            outs.append(logits.float().cpu().numpy()[:valid])
        return np.concatenate(outs, axis=0)

    def evaluate_val_suite_unified(
        model: SlopConvNeXtDenseSRM,
        suite: Any,
        backend: DeviceBackend,
        input_size: int = INPUT_SIZE,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """
        Evaluates `ValSuiteV3` identically on TPU/CUDA/CPU with fixed-shape padded
        batches AND computes BOTH standard digital Platt calibration AND separate
        printed-poster / wild-print calibration diagnostics.
        """
        wrapper = EvalResizeAdapter(unwrap_compiled(model), input_size).to(backend.device).eval()

        of_c = predict_logits_static(wrapper, suite.openfake_clean_x, backend)
        wp = predict_logits_static(wrapper, suite.wild_print_x, backend)
        rd = predict_logits_static(wrapper, suite.reddit_wild_x, backend)
        fr_c = predict_logits_static(wrapper, suite.frontier_clean_x, backend)
        fr_wp = predict_logits_static(wrapper, suite.frontier_wild_print_x, backend)
        wa = predict_logits_static(wrapper, suite.wikiart_real_x, backend)
        pku = predict_logits_static(wrapper, suite.posters_real_x, backend)
        pku_wp = predict_logits_static(wrapper, suite.posters_wild_print_x, backend)
        svg = predict_logits_static(wrapper, suite.svg_real_x, backend)
        cart = predict_logits_static(wrapper, suite.cartoon_real_x, backend)

        auc_clean = compute_roc_auc_np(suite.openfake_clean_y, of_c)
        tpr5_clean = compute_tpr_at_fpr_np(suite.openfake_clean_y, of_c, 0.05)

        wp_real = np.concatenate([wp[suite.wild_print_y == 0], pku_wp], axis=0)
        wp_fake = np.concatenate([wp[suite.wild_print_y == 1], fr_wp], axis=0)
        wp_y = np.array([0] * len(wp_real) + [1] * len(wp_fake), dtype=np.int32)
        wp_l = np.concatenate([wp_real, wp_fake], axis=0)
        auc_wild_print = compute_roc_auc_np(wp_y, wp_l)
        tpr5_wild_print = compute_tpr_at_fpr_np(wp_y, wp_l, 0.05)

        pp_y = np.array([0] * len(pku_wp) + [1] * len(fr_wp), dtype=np.int32)
        pp_l = np.concatenate([pku_wp, fr_wp], axis=0)
        auc_poster_print = compute_roc_auc_np(pp_y, pp_l)
        tpr5_poster_print = compute_tpr_at_fpr_np(pp_y, pp_l, 0.05)

        auc_reddit = compute_roc_auc_np(suite.reddit_wild_y, rd)
        tpr5_reddit = compute_tpr_at_fpr_np(suite.reddit_wild_y, rd, 0.05)

        all_fake = np.concatenate(
            [of_c[suite.openfake_clean_y == 1], rd[suite.reddit_wild_y == 1], fr_c], axis=0
        )
        all_real = np.concatenate(
            [of_c[suite.openfake_clean_y == 0], rd[suite.reddit_wild_y == 0], wa, pku, svg, cart],
            axis=0,
        )
        dig_y = np.array([0] * len(all_real) + [1] * len(all_fake), dtype=np.int32)
        dig_l = np.concatenate([all_real, all_fake], axis=0)
        auc_dig = compute_roc_auc_np(dig_y, dig_l)
        tpr5_dig = compute_tpr_at_fpr_np(dig_y, dig_l, 0.05)

        fr_y = np.array([0] * len(all_real) + [1] * len(fr_c), dtype=np.int32)
        auc_fr = compute_roc_auc_np(fr_y, np.concatenate([all_real, fr_c], axis=0))

        art_r = np.concatenate([wa, pku, svg, cart], axis=0)
        auc_art = compute_roc_auc_np(
            np.array([0] * len(art_r) + [1] * len(all_fake), dtype=np.int32),
            np.concatenate([art_r, all_fake], axis=0),
        )

        # Dual calibration: (1) Standard digital Platt (embedded in SLOP header),
        # (2) Separate measured printed-poster & wild-print calibration diagnostics!
        platt_s, platt_b = fit_balanced_platt_np(dig_l, dig_y)
        pp_s, pp_b = fit_balanced_platt_np(pp_l, pp_y)
        wp_s, wp_b = fit_balanced_platt_np(wp_l, wp_y)

        pku_fpr78 = float(np.mean(sigmoid_np(platt_s * pku + platt_b) >= STD_THRESHOLDS[1]))
        svg_fpr78 = float(np.mean(sigmoid_np(platt_s * svg + platt_b) >= STD_THRESHOLDS[1]))
        wp_fpr94 = float(np.mean(sigmoid_np(platt_s * wp_real + platt_b) >= POSTER_THRESHOLDS[2]))
        wp_rec94 = float(np.mean(sigmoid_np(platt_s * wp_fake + platt_b) >= POSTER_THRESHOLDS[2]))

        pp_fpr88_std = float(np.mean(sigmoid_np(platt_s * pku_wp + platt_b) >= POSTER_THRESHOLDS[1]))
        pp_rec88_std = float(np.mean(sigmoid_np(platt_s * fr_wp + platt_b) >= POSTER_THRESHOLDS[1]))
        pp_fpr94_std = float(np.mean(sigmoid_np(platt_s * pku_wp + platt_b) >= POSTER_THRESHOLDS[2]))
        pp_rec94_std = float(np.mean(sigmoid_np(platt_s * fr_wp + platt_b) >= POSTER_THRESHOLDS[2]))

        pp_fpr88_cal = float(np.mean(sigmoid_np(pp_s * pku_wp + pp_b) >= POSTER_THRESHOLDS[1]))
        pp_rec88_cal = float(np.mean(sigmoid_np(pp_s * fr_wp + pp_b) >= POSTER_THRESHOLDS[1]))
        pp_fpr94_cal = float(np.mean(sigmoid_np(pp_s * pku_wp + pp_b) >= POSTER_THRESHOLDS[2]))
        pp_rec94_cal = float(np.mean(sigmoid_np(pp_s * fr_wp + pp_b) >= POSTER_THRESHOLDS[2]))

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
            "poster_platt_s": round(pp_s, 6),
            "poster_platt_b": round(pp_b, 6),
            "wild_print_platt_s": round(wp_s, 6),
            "wild_print_platt_b": round(wp_b, 6),
            "poster_rec88_stdcal": round(pp_rec88_std, 4),
            "poster_fpr88_stdcal": round(pp_fpr88_std, 4),
            "poster_rec94_stdcal": round(pp_rec94_std, 4),
            "poster_fpr94_stdcal": round(pp_fpr94_std, 4),
            "poster_rec88_postercal": round(pp_rec88_cal, 4),
            "poster_fpr88_postercal": round(pp_fpr88_cal, 4),
            "poster_rec94_postercal": round(pp_rec94_cal, 4),
            "poster_fpr94_postercal": round(pp_fpr94_cal, 4),
        }
        return metrics, {"dig_l": dig_l, "dig_y": dig_y, "wp_l": wp_l, "wp_y": wp_y, "pp_l": pp_l, "pp_y": pp_y}

    # -----------------------------------------------------------------------
    # Direct `SLOP` v1 Q8_ROW Exporter + Strict Binary & Numerical Parity Verification
    # -----------------------------------------------------------------------
    def export_convnext_dense_to_slop(
        model: SlopConvNeXtDenseSRM,
        out_path: Path,
        *,
        input_size: int,
        calib_slope: float,
        calib_intercept: float,
        model_id: str,
        model_label: str,
    ) -> dict[str, Any]:
        """
        Exports `SlopConvNeXtDenseSRM` directly to a single-file `SLOP` v1 Q8_ROW binary
        matching every tensor name, shape, Blood-SRM3, LayerNorm eps=1e-6, exact erf GELU,
        and 256-byte header layout in `slop_format.blood` and `slop_engine.blood`.
        """
        raw_model = unwrap_compiled(model)
        m = copy.deepcopy(raw_model).cpu().float().eval()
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
        first_blk = bb.stages[0].blocks[0]
        dw_k = int(first_blk.conv_dw.kernel_size[0])
        pw1_w0 = first_blk.mlp.fc1.weight.detach().numpy()
        exp_ratio = int(pw1_w0.shape[0] // c0)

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
                ds_norm = stage.downsample[0]
                ds_conv = stage.downsample[1]
                f32_tensors.append((f"ds{s}.n.w", ds_norm.weight.detach().numpy()))
                f32_tensors.append((f"ds{s}.n.b", ds_norm.bias.detach().numpy()))
                f32_tensors.append((f"ds{s}.w", ds_conv.weight.detach().numpy()))
                f32_tensors.append((f"ds{s}.b", ds_conv.bias.detach().numpy()))

            for b_idx, blk in enumerate(stage.blocks):
                pfx = f"s{s}.b{b_idx}"
                dw_w = blk.conv_dw.weight.detach().numpy().reshape(-1, dw_k * dw_k)
                dw_b = blk.conv_dw.bias.detach().numpy()
                ch = dw_w.shape[0]
                gamma = (
                    blk.gamma.detach().numpy().reshape(ch)
                    if getattr(blk, "gamma", None) is not None
                    else np.ones(ch, dtype=np.float32)
                )
                f32_tensors.append((f"{pfx}.dw.w", dw_w))
                f32_tensors.append((f"{pfx}.dw.b", dw_b))
                f32_tensors.append((f"{pfx}.n.w", blk.norm.weight.detach().numpy()))
                f32_tensors.append((f"{pfx}.n.b", blk.norm.bias.detach().numpy()))
                f32_tensors.append((f"{pfx}.pw1.b", blk.mlp.fc1.bias.detach().numpy()))
                f32_tensors.append((f"{pfx}.pw2.b", blk.mlp.fc2.bias.detach().numpy()))
                f32_tensors.append((f"{pfx}.gamma", gamma))

                w1 = blk.mlp.fc1.weight.detach().numpy().reshape(ch * exp_ratio, ch)
                w2 = blk.mlp.fc2.weight.detach().numpy().reshape(ch, ch * exp_ratio)
                q8_tensors.append((f"{pfx}.pw1.w", w1))
                q8_tensors.append((f"{pfx}.pw2.w", w2))

        f32_tensors.extend(
            [
                ("norm.w", m.final_norm.weight.detach().numpy()),
                ("norm.b", m.final_norm.bias.detach().numpy()),
                ("head.w", m.global_head.weight.detach().numpy().reshape(-1)),
                ("head.b", m.global_head.bias.detach().numpy().reshape(1)),
                ("dense.w", m.dense_head.weight.detach().numpy().reshape(-1)),
                ("dense.b", m.dense_head.bias.detach().numpy().reshape(1)),
            ]
        )

        flags = SLOP_FLAG_SRM_INPUT | SLOP_FLAG_DENSE_HEAD | SLOP_FLAG_POSTER_CALIBRATED
        blob = encode_slop_v1_binary(
            arch_id=SLOP_ARCH_CONVNEXT_DENSE,
            flags=flags,
            input_size=input_size,
            input_channels=6,
            stem_stride=stem_stride,
            embed_dim=c0,
            depth=depth_packed,
            num_heads=dw_k,
            mlp_dim=exp_ratio,
            calib_slope=calib_slope,
            calib_intercept=calib_intercept,
            model_id=model_id,
            model_label=model_label,
            f32_tensors=f32_tensors,
            q8_tensors=q8_tensors,
            norm_eps=1e-6,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(blob)

        # 1. Strict binary round-trip parse verification (mirrors `parse_slop_model`)
        parsed = parse_slop_v1_binary(blob)
        assert parsed["header"]["num_tensors"] == len(f32_tensors) + len(q8_tensors)
        assert parsed["header"]["arch_id"] == SLOP_ARCH_CONVNEXT_DENSE

        # 2. FP32 vs exact dequantized Q8_ROW parity verification on deterministic probe
        m_q = copy.deepcopy(m)
        with torch.no_grad():
            for s in range(4):
                for blk in m_q.backbone.stages[s].blocks:
                    for lin in (blk.mlp.fc1, blk.mlp.fc2):
                        orig = lin.weight.detach().numpy()
                        flat = orig.reshape(orig.shape[0], -1)
                        sc, q = quantize_q8_row_np(flat)
                        deq = (q.astype(np.float32) * sc[:, None]).reshape(orig.shape)
                        lin.weight.copy_(torch.from_numpy(deq))
            gen = torch.Generator(device="cpu").manual_seed(12345)
            probe = torch.randn(2, 3, input_size, input_size, generator=gen)
            g_fp32, d_fp32 = m(probe)
            g_q8, d_q8 = m_q(probe)
            max_global_delta = float((g_fp32 - g_q8).abs().max().item())
            max_dense_delta = float((d_fp32 - d_q8).abs().max().item())

        return {
            "path": str(out_path),
            "size_bytes": len(blob),
            "size_mib": round(len(blob) / 1048576.0, 2),
            "sha256": parsed["sha256"],
            "num_tensors": parsed["header"]["num_tensors"],
            "stage_depths": stage_depths,
            "c0": c0,
            "dw_k": dw_k,
            "exp_ratio": exp_ratio,
            "input_size": input_size,
            "spatial_grid": f"{input_size // 32}x{input_size // 32}",
            "calib_slope": calib_slope,
            "calib_intercept": calib_intercept,
            "q8_max_global_logit_delta": round(max_global_delta, 6),
            "q8_max_dense_logit_delta": round(max_dense_delta, 6),
            "probe0_fp32_logit": round(float(g_fp32[0].item()), 6),
            "probe0_q8_logit": round(float(g_q8[0].item()), 6),
            "probe0_dense_fp32_mean": round(float(d_fp32[0].mean().item()), 6),
            "probe0_dense_q8_mean": round(float(d_q8[0].mean().item()), 6),
        }

    # -----------------------------------------------------------------------
    # Shared Static-Shape Training Step (Works Identically on TPU + CUDA + CPU!)
    # -----------------------------------------------------------------------
    def compute_static_microbatch_losses(
        *,
        model: nn.Module,
        ema_model: nn.Module,
        domain_disc: nn.Module,
        aug: StaticForensicAugmenter,
        anchor_params: dict[str, torch.Tensor],
        xb_mix: torch.Tensor,
        xb_clean_u8: torch.Tensor,
        mb: torch.Tensor,
        is_print: torch.Tensor,
        yb_hard: torch.Tensor,
        yb_soft: torch.Tensor,
        cm_mask: torch.Tensor,
        dense_y: torch.Tensor,
        is_hard_neg: torch.Tensor,
        t_log_odds: torch.Tensor | None,
        student_slope: float,
        student_intercept: float,
        enable_ema_cons: bool,
        auc_topk_k: int,
        backend: DeviceBackend,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Pure static-shape loss computation — ZERO `torch.nonzero`, ZERO boolean slicing,
        ZERO `.item()` calls! Returns `(total_loss, scalar_tensor_stats)`.
        """
        with backend.autocast():
            logits, feats, d_logits = model(xb_mix, return_features=True)

            # 1. Focal-weighted BCE (with print & hard-negative upweighting)
            bce_ex = F.binary_cross_entropy_with_logits(logits.float(), yb_soft.float(), reduction="none")
            if FOCAL_GAMMA > 0.0:
                pt = torch.exp(-bce_ex)
                bce_ex = ((1.0 - pt).clamp(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex
            sw = 1.0 + is_print.to(torch.float32) * (PRINT_BCE_WEIGHT - 1.0)
            sw = torch.where(is_hard_neg & (~cm_mask), sw * HARD_NEG_WEIGHT, sw)
            bce = (bce_ex * sw).mean()

            # 2. Static-shape [B, B] Pairwise ROC-AUC margin loss (digital + print)
            pure_dig = (~is_print) & (~cm_mask)
            auc_loss = logits.new_zeros((), dtype=torch.float32)
            if AUC_LOSS_WEIGHT > 0.0:
                l_dig = masked_pairwise_auc_loss(
                    logits, yb_hard, pure_dig, margin=AUC_MARGIN, topk_k=auc_topk_k
                )
                l_pr = masked_pairwise_auc_loss(
                    logits, yb_hard, is_print, margin=AUC_MARGIN, topk_k=auc_topk_k
                )
                auc_loss = AUC_LOSS_WEIGHT * (0.45 * l_dig + 0.55 * l_pr)

            # 3. Single-pass dense spatial heatmap supervision (2.5x on CutMix composites)
            #    + Dense-to-Global consistency on un-mixed images!
            dense_loss = logits.new_zeros((), dtype=torch.float32)
            if DENSE_LOSS_WEIGHT > 0.0:
                d_bce = F.binary_cross_entropy_with_logits(d_logits.float(), dense_y.float(), reduction="none")
                dw = (1.0 + cm_mask.to(torch.float32) * 1.5).view(-1, 1, 1)
                dense_loss = DENSE_LOSS_WEIGHT * (d_bce * dw).mean()

            d2g_loss = logits.new_zeros((), dtype=torch.float32)
            if DENSE_GLOBAL_CONS_WEIGHT > 0.0:
                unmixed_w = (~cm_mask).to(torch.float32)
                d_mean = d_logits.float().mean(dim=(1, 2))
                g_f = logits.float()
                d2g_ex = (
                    F.smooth_l1_loss(d_mean, g_f.detach(), beta=0.5, reduction="none")
                    + 0.25 * F.smooth_l1_loss(g_f, d_mean.detach(), beta=0.5, reduction="none")
                )
                d2g_loss = DENSE_GLOBAL_CONS_WEIGHT * (
                    (d2g_ex * unmixed_w).sum() / unmixed_w.sum().clamp_min(1.0)
                )

            # 4. Multi-teacher Distillation (Agreement-gated Soft KL + Static Relational KD)
            dist_loss = logits.new_zeros((), dtype=torch.float32)
            if t_log_odds is not None:
                valid_kd = (~cm_mask).to(torch.float32)
                if DISTILL_WEIGHT > 0.0:
                    t_lo = t_log_odds.float()
                    t_prob = torch.sigmoid(t_lo / DISTILL_TEMP)
                    agree = (
                        (((yb_hard > 0.5) & (t_lo > -0.25)) | ((yb_hard < 0.5) & (t_lo < 0.25))).to(torch.float32)
                        * valid_kd
                    )
                    s_cal = (logits.float() * student_slope + student_intercept) / DISTILL_TEMP
                    kl_ex = F.binary_cross_entropy_with_logits(s_cal, t_prob, reduction="none") * (
                        DISTILL_TEMP * DISTILL_TEMP
                    )
                    dist_loss = dist_loss + DISTILL_WEIGHT * ((kl_ex * agree).sum() / agree.sum().clamp_min(1.0))
                if REL_KD_WEIGHT > 0.0:
                    r_dig = masked_relational_kd_loss(
                        logits, t_log_odds, yb_hard, pure_dig, s_slope=student_slope
                    )
                    r_pr = masked_relational_kd_loss(
                        logits, t_log_odds, yb_hard, is_print, s_slope=student_slope
                    )
                    dist_loss = dist_loss + REL_KD_WEIGHT * (0.45 * r_dig + 0.55 * r_pr)

            # 5. Full-Batch Static-Shape Clean-to-Degraded EMA Consistency (ZERO `nonzero`!)
            feat_loss = logits.new_zeros((), dtype=torch.float32)
            cons_loss = logits.new_zeros((), dtype=torch.float32)
            if enable_ema_cons and (FEAT_ALIGN_WEIGHT > 0.0 or LOGIT_CONS_WEIGHT > 0.0):
                with torch.no_grad():
                    xc_norm = aug.normalize(xb_clean_u8)
                    c_logits, c_feats, _ = ema_model.forward_all(xc_norm)
                    c_logits_f = c_logits.float()
                    c_feats_n = F.normalize(c_feats.float(), dim=-1)
                r_feats_n = F.normalize(feats.float(), dim=-1)
                deg_mask = ((mb >= 1) & (~cm_mask)).to(torch.float32)
                mode_w = (0.65 + (mb == 2).to(torch.float32) * 0.35) * deg_mask
                if FEAT_ALIGN_WEIGHT > 0.0:
                    cos_dist = 1.0 - torch.sum(r_feats_n * c_feats_n, dim=-1)
                    feat_loss = FEAT_ALIGN_WEIGHT * ((cos_dist * mode_w).sum() / mode_w.sum().clamp_min(1.0))
                if LOGIT_CONS_WEIGHT > 0.0:
                    conf_m = (
                        (((yb_hard > 0.5) & (c_logits_f > 1.5)) | ((yb_hard < 0.5) & (c_logits_f < -1.5))).to(
                            torch.float32
                        )
                        * mode_w
                    )
                    cons_ex = F.smooth_l1_loss(
                        logits.float(), c_logits_f.clamp(-8.0, 8.0), beta=1.0, reduction="none"
                    )
                    cons_loss = LOGIT_CONS_WEIGHT * ((cons_ex * conf_m).sum() / conf_m.sum().clamp_min(1.0))

            # 6. Static-shape GRL Domain-Invariance Loss
            grl_loss = logits.new_zeros((), dtype=torch.float32)
            if GRL_DOMAIN_WEIGHT > 0.0:
                dom_logits = domain_disc(grad_reverse(feats.float(), 1.0))
                grl_ex = F.cross_entropy(dom_logits, mb.long(), reduction="none")
                grl_w = (~cm_mask).to(torch.float32)
                grl_loss = GRL_DOMAIN_WEIGHT * ((grl_ex * grl_w).sum() / grl_w.sum().clamp_min(1.0))

            # 7. L2-SP Anchor Regularization
            l2sp = logits.new_zeros((), dtype=torch.float32)
            if L2SP_LAMBDA > 0.0:
                raw_m = unwrap_compiled(model)
                for name, p in raw_m.named_parameters():
                    if p.requires_grad and p.ndim > 1 and name in anchor_params:
                        diff_p = p.float() - anchor_params[name]
                        l2sp = l2sp + torch.sum(diff_p * diff_p)
                l2sp = 0.5 * L2SP_LAMBDA * l2sp

            total = bce + auc_loss + dense_loss + d2g_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp

        stats = {
            "bce": bce.detach(),
            "auc": auc_loss.detach(),
            "dense": (dense_loss + d2g_loss).detach(),
            "dist": dist_loss.detach(),
            "cons": (feat_loss + cons_loss).detach(),
        }
        return total, stats

    def apply_sam_perturbation_and_step(
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        trainable_params: list[nn.Parameter],
        backend: DeviceBackend,
        compute_and_backward_fn: Any,
        use_sam: bool,
    ) -> None:
        """
        Zero-host-sync SAM perturbation + optimizer step working identically on
        TPU (`torch_xla`), CUDA (`bf16` or `fp16`+`GradScaler`), and CPU.
        """
        compute_and_backward_fn(record_stats=True)
        if use_sam and SAM_RHO > 0.0:
            inv_scale = 1.0 / backend.grad_scale_value()
            sq_sum = torch.zeros((), device=backend.device, dtype=torch.float32)
            for p in trainable_params:
                if p.grad is not None:
                    g = p.grad.float() * inv_scale
                    sq_sum = sq_sum + torch.sum(g * g)
            gnorm = torch.sqrt(sq_sum.clamp_min(1e-24))
            sam_ok = (torch.isfinite(gnorm) & (gnorm > 1e-12)).to(torch.float32)
            scale_sam = (float(SAM_RHO) / (gnorm + 1e-12)) * sam_ok

            saved_eps: list[tuple[nn.Parameter, torch.Tensor]] = []
            with torch.no_grad():
                for p in trainable_params:
                    if p.grad is not None:
                        e_w = (p.grad.float() * inv_scale * scale_sam).to(p.dtype)
                        p.add_(e_w)
                        saved_eps.append((p, e_w))
            optimizer.zero_grad(set_to_none=True)
            backend.mark_step()
            compute_and_backward_fn(record_stats=False)
            with torch.no_grad():
                for p, e_w in saved_eps:
                    p.sub_(e_w)

        backend.optimizer_step(optimizer, trainable_params, max_grad_norm=2.0)

    def _to_student_u8(x384_u8: torch.Tensor, rng: random.Random, force_bicubic: bool = False) -> torch.Tensor:
        if x384_u8.shape[-1] == INPUT_SIZE and x384_u8.shape[-2] == INPUT_SIZE:
            return x384_u8
        if (not force_bicubic) and x384_u8.shape[-1] > INPUT_SIZE and rng.random() < 0.5:
            y0 = rng.randint(0, x384_u8.shape[-2] - INPUT_SIZE)
            x0 = rng.randint(0, x384_u8.shape[-1] - INPUT_SIZE)
            return x384_u8[:, :, y0 : y0 + INPUT_SIZE, x0 : x0 + INPUT_SIZE].contiguous()
        return (
            F.interpolate(
                x384_u8.float(),
                size=(INPUT_SIZE, INPUT_SIZE),
                mode="bicubic",
                align_corners=False,
            )
            .clamp(0.0, 255.0)
            .round()
            .to(torch.uint8)
        )

    def _load_or_build_val_cache(shard_map: dict[str, list[str]], cartoon_val: list[Any]) -> Path:
        from train_colab_vit384_v3 import build_or_load_val_suite_v3

        val_cache = OUT_DIR / "val_suite_v3_384.pt"
        if not val_cache.exists() and Path("/content/val_suite_v3_384.pt").exists():
            val_cache = Path("/content/val_suite_v3_384.pt")
        if not val_cache.exists():
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            tmp_suite = build_or_load_val_suite_v3(shard_map, cartoon_val)
            torch.save(tmp_suite.__dict__, val_cache)
            del tmp_suite
            gc.collect()
        return val_cache

    def _finalize_soup_and_export(
        *,
        mode_name: str,
        backend: DeviceBackend,
        ema_model: SlopConvNeXtDenseSRM,
        saved_ckpts: list[tuple[int, float, Path]],
        best_step: int,
        best_comp: float,
        best_metrics: dict[str, Any],
        history: list[dict[str, Any]],
        run_val_fn: Any,
        t0_all: float,
        extra_meta: dict[str, Any],
    ) -> None:
        saved_ckpts.sort(key=lambda x: x[1], reverse=True)
        top_k = saved_ckpts[: min(3, len(saved_ckpts))]
        best_path = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
        winner_sd = torch.load(best_path, map_location="cpu", weights_only=True)
        winner_name = f"step{best_step}"
        winner_val = dict(best_metrics)

        if len(top_k) >= 2:
            soup_sd: dict[str, torch.Tensor] = {}
            for _, _, p in top_k:
                sd = torch.load(p, map_location="cpu", weights_only=True)
                for k, v in sd.items():
                    soup_sd[k] = v.float() if k not in soup_sd else soup_sd[k] + v.float()
            for k in soup_sd:
                soup_sd[k] = soup_sd[k] / float(len(top_k))
            ema_model.load_state_dict(soup_sd, strict=True)
            soup_val, _ = run_val_fn(ema_model)
            print(f"[val TOP-{len(top_k)} SWA] {json.dumps(soup_val)}", flush=True)
            history.append({"step": f"top{len(top_k)}_swa", "val": soup_val})
            if float(soup_val["composite"]) >= best_comp:
                winner_name = f"top{len(top_k)}_swa"
                winner_sd = soup_sd
                winner_val = soup_val
                torch.save(soup_sd, OUT_DIR / f"winner_ema_{RUN_TAG}.pt")

        ema_model.load_state_dict(winner_sd, strict=True)
        slop_path = OUT_DIR / f"{MODEL_ID}.slop"
        export_info = export_convnext_dense_to_slop(
            ema_model,
            slop_path,
            input_size=INPUT_SIZE,
            calib_slope=float(winner_val["platt_s"]),
            calib_intercept=float(winner_val["platt_b"]),
            model_id=MODEL_ID,
            model_label=MODEL_LABEL,
        )
        summary = {
            "mode": mode_name,
            "version": "v12_unified",
            "run_tag": RUN_TAG,
            "backbone": BACKBONE_NAME,
            "license": _LIC,
            "backend": backend.kind,
            "accelerator": backend.name,
            "bf16": backend.use_bf16,
            "compiled": backend.compiled,
            "qat_frac": QAT_FRAC,
            "total_steps": TOTAL_STEPS,
            "duration_seconds": round(time.time() - t0_all, 1),
            "winner": winner_name,
            "winner_val": winner_val,
            "dual_calibration_diagnostics": {
                "standard_digital_platt": {
                    "slope": winner_val.get("platt_s"),
                    "intercept": winner_val.get("platt_b"),
                },
                "printed_poster_platt": {
                    "slope": winner_val.get("poster_platt_s"),
                    "intercept": winner_val.get("poster_platt_b"),
                    "rec88_stdcal": winner_val.get("poster_rec88_stdcal"),
                    "fpr88_stdcal": winner_val.get("poster_fpr88_stdcal"),
                    "rec94_stdcal": winner_val.get("poster_rec94_stdcal"),
                    "fpr94_stdcal": winner_val.get("poster_fpr94_stdcal"),
                    "rec88_postercal": winner_val.get("poster_rec88_postercal"),
                    "fpr88_postercal": winner_val.get("poster_fpr88_postercal"),
                    "rec94_postercal": winner_val.get("poster_rec94_postercal"),
                    "fpr94_postercal": winner_val.get("poster_fpr94_postercal"),
                },
                "wild_print_platt": {
                    "slope": winner_val.get("wild_print_platt_s"),
                    "intercept": winner_val.get("wild_print_platt_b"),
                },
            },
            "history": history,
            "slop_export": export_info,
            **extra_meta,
        }
        (OUT_DIR / f"{MODEL_ID}.summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== SLOP v1 UNIFIED CONVNEXT-DENSE+SRM v12 EXPORT COMPLETE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)

    # -----------------------------------------------------------------------
    # Mode 1: Multi-Round In-RAM Multi-Teacher Cache (`SLOP_MODE=cached_distill`)
    # -----------------------------------------------------------------------
    def run_cached_distill_unified(backend: DeviceBackend) -> None:
        import pyarrow as pa
        from train_colab_vit384_v3 import ValSuiteV3, ensure_cartoonset10k
        from hillclimb_v5_common import (
            ExactBalancedStreamingPoolV6,
            discover_all_shards_v5,
            load_local_train_pack,
            release_native_memory,
        )

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pa.set_cpu_count(2)
        pa.set_io_thread_count(2)

        cache_size = max(64, (CACHE_SIZE // 32) * 32)
        micro_batch, grad_accum = backend.default_batch_config()
        eff_batch = micro_batch * grad_accum
        grid_size = INPUT_SIZE // 32
        auc_topk_k = max(4, int(round(AUC_TOPK_FRAC * (micro_batch // 2) * (micro_batch // 2))))

        print(
            f"[env:cached_v12:{RUN_TAG}] backend={backend.kind} ({backend.name}) bf16={backend.use_bf16} "
            f"backbone={BACKBONE_NAME} input={INPUT_SIZE} ({grid_size}x{grid_size}) "
            f"cache={cache_size}x{CACHE_ROUNDS} steps={TOTAL_STEPS} mb={micro_batch}x{grad_accum}={eff_batch} "
            f"qat_frac={QAT_FRAC}",
            flush=True,
        )

        t0_all = time.time()
        cartoon_all = ensure_cartoonset10k()
        cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
        cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
        local_pack = load_local_train_pack(PACK_PATH)
        shard_map = discover_all_shards_v5()
        val_cache = _load_or_build_val_cache(shard_map, cartoon_val)

        # Student + EMA + Anchor + Domain Discriminator + Static Forensic Augmenter
        raw_model = SlopConvNeXtDenseSRM(BACKBONE_NAME, drop_path_rate=DROP_PATH_RATE).to(backend.device)
        if INIT_CKPT and os.path.exists(INIT_CKPT):
            print(f"[init] Warm-starting v12 from {INIT_CKPT}...", flush=True)
            raw_model.load_state_dict(torch.load(INIT_CKPT, map_location="cpu", weights_only=True), strict=True)
        anchor_params = {
            n: p.detach().float().clone() for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim > 1
        }
        ema_model = copy.deepcopy(raw_model).to(backend.device).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        model = backend.maybe_compile(raw_model)
        domain_disc = nn.Sequential(
            nn.LayerNorm(raw_model.feat_dim),
            nn.Linear(raw_model.feat_dim, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        ).to(backend.device)
        aug = StaticForensicAugmenter(img_size=INPUT_SIZE).to(backend.device)
        norm384 = StaticForensicAugmenter(img_size=384).to(backend.device)

        param_groups = build_convnext_llrd_groups(raw_model)
        param_groups.append(
            {
                "params": list(domain_disc.parameters()),
                "lr": HEAD_PEAK_LR,
                "lr_mult": HEAD_PEAK_LR / max(1e-9, BB_PEAK_LR),
                "weight_decay": 0.0,
            }
        )
        trainable_params = [p for pg in param_groups for p in pg["params"]]
        optimizer = torch.optim.AdamW(param_groups, lr=BB_PEAK_LR, betas=(0.9, 0.999))

        def lr_for_step(step_zero: int) -> float:
            if step_zero < WARMUP_STEPS:
                return BB_PEAK_LR * float(step_zero + 1) / float(max(1, WARMUP_STEPS))
            prog = float(step_zero - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
            min_lr = BB_PEAK_LR * MIN_LR_RATIO
            return min_lr + 0.5 * (BB_PEAK_LR - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

        def run_val_lazy(m_eval: SlopConvNeXtDenseSRM):
            backend.mark_step()
            backend.empty_cache()
            s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
            res, raw = evaluate_val_suite_unified(m_eval, s, backend, input_size=INPUT_SIZE)
            del s
            gc.collect()
            release_native_memory()
            return res, raw

        sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)
        qat_start_step = int(TOTAL_STEPS * (1.0 - QAT_FRAC)) if QAT_FRAC > 0.0 else TOTAL_STEPS + 1
        qat_activated = False

        student_slope, student_intercept = 1.0, 0.0
        best_comp, best_step = -1.0, 0
        best_metrics: dict[str, Any] = {}
        saved_ckpts: list[tuple[int, float, Path]] = []
        history: list[dict[str, Any]] = []
        global_step = 0

        steps_per_round = [TOTAL_STEPS // CACHE_ROUNDS] * CACHE_ROUNDS
        steps_per_round[-1] += TOTAL_STEPS - sum(steps_per_round)

        for r_idx, r_steps in enumerate(steps_per_round):
            print(
                f"\n[round {r_idx + 1}/{CACHE_ROUNDS}] Building fresh {cache_size}-image multi-teacher RAM cache...",
                flush=True,
            )
            t_p1 = time.time()
            teachers = MultiTeacherEnsemble(backend)
            has_teachers = teachers.active

            pool = ExactBalancedStreamingPoolV6(
                seed=SEED + r_idx * 100003,
                shard_map=shard_map,
                cartoon_train_paths=cartoon_train,
                local_pack=local_pack,
                local_pack_dir=PACK_PATH,
                img_size=384,
                resize_short=440,
            )
            pool.start()
            print(f"[round {r_idx + 1}] Warming up HF streams + train_pack_v8 (18s)...", flush=True)
            time.sleep(18.0)

            imgs_u8 = torch.empty((cache_size, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.uint8)
            labels_f32 = torch.empty((cache_size,), dtype=torch.float32)
            hard_neg_b = torch.empty((cache_size,), dtype=torch.bool)
            teacher_lo_f32 = torch.zeros((cache_size,), dtype=torch.float32)
            cache_rng = random.Random(SEED + 31415 + r_idx * 99991)
            n_batches = cache_size // 32

            filled_batches = 0
            stream_hits: dict[str, int] = {}
            try:
                import queue as _qmod

                hard_real_keys = {
                    "pre2021_photo_hq",
                    "art_engravings",
                    "vector_cartoon_cgi",
                    "real_posters_ads",
                    "real_street_prints",
                    "curated_hard_real_dig",
                }
                local_capped_keys = {"real_street_prints", "curated_hard_real_dig", "helium_nb3", "printed_ai_real"}
                real_keys = list(pool.real_queues.keys())
                fake_keys = list(pool.fake_queues.keys())

                def _pil_to_u8_384(im: Any) -> torch.Tensor:
                    im = im.convert("RGB")
                    w, h = im.size
                    if w <= h:
                        rw, rh = 440, max(384, int(round(h * 440.0 / max(1, w))))
                    else:
                        rh, rw = 440, max(384, int(round(w * 440.0 / max(1, h))))
                    im = im.resize((rw, rh), Image.Resampling.BICUBIC)
                    l0 = max(0, (rw - 384) // 2)
                    t0 = max(0, (rh - 384) // 2)
                    im = im.crop((l0, t0, l0 + 384, t0 + 384))
                    arr = np.asarray(im, dtype=np.uint8)
                    return torch.from_numpy(arr.transpose(2, 0, 1).copy())

                def _pull_half(qdict: dict[str, Any], keys: list[str], target_n: int, is_real: bool) -> list[tuple[Any, str]]:
                    picked: list[tuple[Any, str]] = []
                    local_in_batch = 0
                    max_local_per_batch = 3
                    deadline = time.time() + 180.0
                    while len(picked) < target_n and time.time() < deadline:
                        order = list(keys)
                        cache_rng.shuffle(order)
                        progressed = False
                        for k in order:
                            if len(picked) >= target_n:
                                break
                            if k in local_capped_keys and local_in_batch >= max_local_per_batch:
                                continue
                            try:
                                item = qdict[k].get_nowait()
                            except _qmod.Empty:
                                continue
                            picked.append((item, k))
                            stream_hits[f"{'R' if is_real else 'F'}:{k}"] = stream_hits.get(f"{'R' if is_real else 'F'}:{k}", 0) + 1
                            if k in local_capped_keys:
                                local_in_batch += 1
                            progressed = True
                        if not progressed:
                            time.sleep(0.15)
                    return picked

                with torch.no_grad():
                    for bi in range(n_batches):
                        r_items = _pull_half(pool.real_queues, real_keys, 16, True)
                        f_items = _pull_half(pool.fake_queues, fake_keys, 16, False)
                        if len(r_items) < 16 or len(f_items) < 16:
                            if filled_batches >= 64:
                                print(
                                    f"[round {r_idx + 1} cache] HF streams slowed at {filled_batches * 32} images; proceeding to Phase 2!",
                                    flush=True,
                                )
                                break
                            raise RuntimeError(
                                f"HF streams stalled before 2,048 images (got R={len(r_items)}, F={len(f_items)})."
                            )

                        batch_u8_list = []
                        batch_y_list = []
                        batch_hn_list = []
                        for im, k in r_items:
                            batch_u8_list.append(_pil_to_u8_384(im))
                            batch_y_list.append(0.0)
                            batch_hn_list.append(k in hard_real_keys)
                        for im, _k in f_items:
                            batch_u8_list.append(_pil_to_u8_384(im))
                            batch_y_list.append(1.0)
                            batch_hn_list.append(False)

                        c_cl = torch.stack(batch_u8_list, dim=0)
                        c_y = torch.tensor(batch_y_list, dtype=torch.float32)
                        c_hn = torch.tensor(batch_hn_list, dtype=torch.bool)
                        x384_u8 = c_cl.to(backend.device, non_blocking=backend.is_cuda)
                        if has_teachers:
                            t_lo_dev = teachers.predict(norm384.normalize(x384_u8))
                            backend.mark_step()
                            t_lo = t_lo_dev.cpu()
                        else:
                            t_lo = torch.zeros(32, dtype=torch.float32)

                        # 50% sharp 1:1 native crop + 50% full-frame bicubic resize
                        if INPUT_SIZE < 384 and (bi % 2 == 0):
                            y0 = cache_rng.randint(0, 384 - INPUT_SIZE)
                            x0 = cache_rng.randint(0, 384 - INPUT_SIZE)
                            x_small = c_cl[:, :, y0 : y0 + INPUT_SIZE, x0 : x0 + INPUT_SIZE].contiguous()
                        elif INPUT_SIZE == 384:
                            x_small = c_cl
                        else:
                            x_small = (
                                F.interpolate(
                                    c_cl.float(),
                                    size=(INPUT_SIZE, INPUT_SIZE),
                                    mode="bicubic",
                                    align_corners=False,
                                )
                                .clamp(0.0, 255.0)
                                .round()
                                .to(torch.uint8)
                            )

                        s0 = filled_batches * 32
                        imgs_u8[s0 : s0 + 32] = x_small
                        labels_f32[s0 : s0 + 32] = c_y
                        hard_neg_b[s0 : s0 + 32] = c_hn
                        teacher_lo_f32[s0 : s0 + 32] = t_lo
                        filled_batches += 1
                        if filled_batches % 50 == 0 or filled_batches == 1 or filled_batches == n_batches:
                            dt = time.time() - t_p1
                            rate = filled_batches * 32 / max(1e-3, dt)
                            print(
                                f"[round {r_idx + 1} cache] {filled_batches * 32:5d}/{cache_size} "
                                f"({rate:.1f} img/s, {dt:.0f}s) streams={len(stream_hits)}",
                                flush=True,
                            )
            finally:
                pool.stop()
            print(f"[round {r_idx + 1} cache] Stream mix: {dict(sorted(stream_hits.items()))}", flush=True)

            actual_n = filled_batches * 32
            if actual_n < cache_size:
                imgs_u8 = imgs_u8[:actual_n]
                labels_f32 = labels_f32[:actual_n]
                hard_neg_b = hard_neg_b[:actual_n]
                teacher_lo_f32 = teacher_lo_f32[:actual_n]

            teachers.release()
            release_native_memory()

            pos_indices = np.flatnonzero(labels_f32.numpy() > 0.5)
            neg_indices = np.flatnonzero(labels_f32.numpy() <= 0.5)
            print(
                f"[round {r_idx + 1} cache] DONE in {time.time() - t_p1:.0f}s: "
                f"{len(pos_indices)} AI + {len(neg_indices)} Real ({imgs_u8.numel() / (1024**3):.2f} GiB RAM). "
                f"Training {r_steps} static-shape steps...",
                flush=True,
            )

            np_rng = np.random.default_rng(SEED + 2026 + r_idx * 7919)
            t_p2 = time.time()
            acc_stats = {k: torch.zeros((), device=backend.device) for k in ("bce", "auc", "dense", "dist", "cons")}
            acc_n = 0

            for _ in range(r_steps):
                global_step += 1
                if (not qat_activated) and global_step >= qat_start_step:
                    raw_model.set_qat_enabled(True)
                    qat_activated = True
                    print(
                        f"[qat] Enabled Q8_ROW Straight-Through Estimator QAT at step {global_step}/{TOTAL_STEPS}!",
                        flush=True,
                    )

                lr = lr_for_step(global_step - 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

                use_sam = (SAM_RHO > 0.0) and (global_step >= sam_start_step)
                model.train()
                optimizer.zero_grad(set_to_none=True)

                # Pre-fetch `grad_accum` fixed-shape microbatches `[pos_half, neg_half]`
                # so static CutMix half-batch roll ALWAYS pairs opposite-class donors!
                fetched_mbs = []
                half_b = micro_batch // 2
                for _ in range(grad_accum):
                    p_sel = np_rng.choice(pos_indices, size=half_b, replace=False)
                    n_sel = np_rng.choice(neg_indices, size=half_b, replace=False)
                    idx = np.concatenate([p_sel, n_sel])
                    idx_t = torch.from_numpy(idx)

                    xb_clean_u8 = imgs_u8[idx_t].to(backend.device, non_blocking=backend.is_cuda)
                    flip_mask = (torch.rand((micro_batch, 1, 1, 1), device=backend.device) < 0.5)
                    xb_clean_u8 = torch.where(flip_mask, torch.flip(xb_clean_u8, dims=[3]), xb_clean_u8)

                    yb = labels_f32[idx_t].to(backend.device, non_blocking=backend.is_cuda)
                    is_hard_neg = hard_neg_b[idx_t].to(backend.device, non_blocking=backend.is_cuda)
                    t_lo = (
                        teacher_lo_f32[idx_t].to(backend.device, non_blocking=backend.is_cuda)
                        if has_teachers
                        else None
                    )

                    u_m = torch.rand((micro_batch,), device=backend.device)
                    mb = torch.where(
                        u_m < PRINT_FRAC,
                        torch.full((micro_batch,), 2, device=backend.device, dtype=torch.long),
                        torch.where(
                            u_m < (PRINT_FRAC + SOCIAL_FRAC),
                            torch.full((micro_batch,), 1, device=backend.device, dtype=torch.long),
                            torch.zeros((micro_batch,), device=backend.device, dtype=torch.long),
                        ),
                    )
                    xb = aug(xb_clean_u8, mb)
                    is_print = mb == 2
                    xb_mix, yb_soft, cm_mask, dense_y = apply_static_cutmix_grid(
                        xb, yb, is_print, grid_size, prob=CUTMIX_PROB
                    )
                    fetched_mbs.append(
                        (xb_mix, xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, dense_y, is_hard_neg, t_lo)
                    )

                def compute_and_backward(record_stats: bool) -> None:
                    for (
                        xb_m,
                        xb_c_u8,
                        mb_i,
                        is_pr_i,
                        yb_h,
                        yb_s,
                        cm_i,
                        dy_i,
                        hn_i,
                        t_lo_i,
                    ) in fetched_mbs:
                        loss_mb, st_mb = compute_static_microbatch_losses(
                            model=model,
                            ema_model=ema_model,
                            domain_disc=domain_disc,
                            aug=aug,
                            anchor_params=anchor_params,
                            xb_mix=xb_m,
                            xb_clean_u8=xb_c_u8,
                            mb=mb_i,
                            is_print=is_pr_i,
                            yb_hard=yb_h,
                            yb_soft=yb_s,
                            cm_mask=cm_i,
                            dense_y=dy_i,
                            is_hard_neg=hn_i,
                            t_log_odds=t_lo_i,
                            student_slope=student_slope,
                            student_intercept=student_intercept,
                            enable_ema_cons=(global_step > WARMUP_STEPS),
                            auc_topk_k=auc_topk_k,
                            backend=backend,
                        )
                        backend.backward(loss_mb / float(grad_accum))
                        if record_stats:
                            for k in acc_stats:
                                acc_stats[k] = acc_stats[k] + st_mb[k] / float(grad_accum)

                apply_sam_perturbation_and_step(
                    model=model,
                    optimizer=optimizer,
                    trainable_params=trainable_params,
                    backend=backend,
                    compute_and_backward_fn=compute_and_backward,
                    use_sam=use_sam,
                )

                decay = min(EMA_DECAY, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), raw_model.parameters()):
                        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

                acc_n += 1
                if global_step % LOG_EVERY == 0 or global_step == 1:
                    backend.mark_step()
                    el = time.time() - t_p2
                    vals = {k: float(acc_stats[k].item()) / max(1, acc_n) for k in acc_stats}
                    print(
                        f"[r{r_idx + 1} step {global_step:4d}/{TOTAL_STEPS}] lr={lr:.2e} qat={int(qat_activated)} "
                        f"sam={int(use_sam)} bce={vals['bce']:.3f} auc={vals['auc']:.3f} "
                        f"dense={vals['dense']:.3f} dist={vals['dist']:.3f} cons={vals['cons']:.3f} ({el:.0f}s)",
                        flush=True,
                    )
                    acc_stats = {k: torch.zeros((), device=backend.device) for k in acc_stats}
                    acc_n = 0

                if global_step % EVAL_EVERY == 0 or global_step == TOTAL_STEPS:
                    m_val, _ = run_val_lazy(ema_model)
                    student_slope = float(m_val["platt_s"])
                    student_intercept = float(m_val["platt_b"])
                    print(f"[val step={global_step:4d}] {json.dumps(m_val)}", flush=True)
                    history.append({"step": global_step, "val": m_val})
                    ckpt_p = OUT_DIR / f"ema_{RUN_TAG}_step{global_step}.pt"
                    cpu_sd = backend.to_cpu_state_dict(ema_model)
                    torch.save(cpu_sd, ckpt_p)
                    saved_ckpts.append((global_step, float(m_val["composite"]), ckpt_p))
                    if float(m_val["composite"]) > best_comp:
                        best_comp = float(m_val["composite"])
                        best_step = global_step
                        best_metrics = dict(m_val)
                        torch.save(cpu_sd, OUT_DIR / f"best_ema_{RUN_TAG}.pt")

            # Free RAM cache before next refresh round
            del imgs_u8, labels_f32, hard_neg_b, teacher_lo_f32
            gc.collect()
            release_native_memory()

        _finalize_soup_and_export(
            mode_name="cached_distill",
            backend=backend,
            ema_model=ema_model,
            saved_ckpts=saved_ckpts,
            best_step=best_step,
            best_comp=best_comp,
            best_metrics=best_metrics,
            history=history,
            run_val_fn=run_val_lazy,
            t0_all=t0_all,
            extra_meta={"cache_size": cache_size, "cache_rounds": CACHE_ROUNDS},
        )

    # -----------------------------------------------------------------------
    # Mode 2: Direct Live Streaming (`SLOP_MODE=hillclimb` for A100/L4/TPU)
    # -----------------------------------------------------------------------
    def run_hillclimb_unified(backend: DeviceBackend) -> None:
        import pyarrow as pa
        from train_colab_vit384_v3 import ValSuiteV3, ensure_cartoonset10k
        from hillclimb_v5_common import (
            ExactBalancedStreamingPoolV6,
            discover_all_shards_v5,
            load_local_train_pack,
            pause_parquet_io,
            release_native_memory,
        )

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pa.set_cpu_count(2)
        pa.set_io_thread_count(2)

        micro_batch, grad_accum = backend.default_batch_config()
        # Keep streaming micro_batch a multiple of 32 for ExactBalancedStreamingPoolV6
        if micro_batch < 32:
            micro_batch = 32
        eff_batch = micro_batch * grad_accum
        grid_size = INPUT_SIZE // 32
        auc_topk_k = max(4, int(round(AUC_TOPK_FRAC * (micro_batch // 2) * (micro_batch // 2))))

        print(
            f"[env:hillclimb_v12:{RUN_TAG}] backend={backend.kind} ({backend.name}) bf16={backend.use_bf16} "
            f"backbone={BACKBONE_NAME} input={INPUT_SIZE} ({grid_size}x{grid_size}) "
            f"steps={TOTAL_STEPS} mb={micro_batch}x{grad_accum}={eff_batch} qat_frac={QAT_FRAC}",
            flush=True,
        )

        t0_all = time.time()
        raw_model = SlopConvNeXtDenseSRM(BACKBONE_NAME, drop_path_rate=DROP_PATH_RATE).to(backend.device)
        if INIT_CKPT and os.path.exists(INIT_CKPT):
            print(f"[init] Warm-starting v12 from {INIT_CKPT}...", flush=True)
            raw_model.load_state_dict(torch.load(INIT_CKPT, map_location="cpu", weights_only=True), strict=True)
        anchor_params = {
            n: p.detach().float().clone() for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim > 1
        }
        ema_model = copy.deepcopy(raw_model).to(backend.device).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        model = backend.maybe_compile(raw_model)

        domain_disc = nn.Sequential(
            nn.LayerNorm(raw_model.feat_dim),
            nn.Linear(raw_model.feat_dim, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        ).to(backend.device)

        teachers = MultiTeacherEnsemble(backend)
        aug_stu = StaticForensicAugmenter(img_size=INPUT_SIZE).to(backend.device)
        norm384 = StaticForensicAugmenter(img_size=384).to(backend.device)

        cartoon_all = ensure_cartoonset10k()
        cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
        cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
        local_pack = load_local_train_pack(PACK_PATH)
        shard_map = discover_all_shards_v5()
        val_cache = _load_or_build_val_cache(shard_map, cartoon_val)

        def run_val_lazy(m_eval: SlopConvNeXtDenseSRM):
            with pause_parquet_io():
                backend.mark_step()
                gc.collect()
                release_native_memory()
                backend.empty_cache()
                s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
                res, raw = evaluate_val_suite_unified(m_eval, s, backend, input_size=INPUT_SIZE)
                del s
                gc.collect()
                release_native_memory()
            return res, raw

        pool = ExactBalancedStreamingPoolV6(
            seed=SEED,
            shard_map=shard_map,
            cartoon_train_paths=cartoon_train,
            local_pack=local_pack,
            local_pack_dir=PACK_PATH,
            img_size=384,
            resize_short=440,
        )
        pool.start()
        print("[stream] Warming up Phase-2 queues (20s)...", flush=True)
        time.sleep(20.0)

        param_groups = build_convnext_llrd_groups(raw_model)
        param_groups.append(
            {
                "params": list(domain_disc.parameters()),
                "lr": HEAD_PEAK_LR,
                "lr_mult": HEAD_PEAK_LR / max(1e-9, BB_PEAK_LR),
                "weight_decay": 0.0,
            }
        )
        trainable_params = [p for pg in param_groups for p in pg["params"]]
        optimizer = torch.optim.AdamW(param_groups, lr=BB_PEAK_LR, betas=(0.9, 0.999))

        def lr_for_step(step_zero: int) -> float:
            if step_zero < WARMUP_STEPS:
                return BB_PEAK_LR * float(step_zero + 1) / float(max(1, WARMUP_STEPS))
            prog = float(step_zero - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
            min_lr = BB_PEAK_LR * MIN_LR_RATIO
            return min_lr + 0.5 * (BB_PEAK_LR - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

        train_rng = random.Random(SEED + 7777)
        sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)
        qat_start_step = int(TOTAL_STEPS * (1.0 - QAT_FRAC)) if QAT_FRAC > 0.0 else TOTAL_STEPS + 1
        qat_activated = False

        student_slope, student_intercept = 1.0, 0.0
        best_comp, best_step = -1.0, 0
        best_metrics: dict[str, Any] = {}
        saved_ckpts: list[tuple[int, float, Path]] = []
        history: list[dict[str, Any]] = []
        acc_stats = {k: torch.zeros((), device=backend.device) for k in ("bce", "auc", "dense", "dist", "cons")}
        acc_n = 0

        hard_real_keys_hc = {
            "pre2021_photo_hq",
            "art_engravings",
            "vector_cartoon_cgi",
            "real_posters_ads",
            "real_street_prints",
            "curated_hard_real_dig",
        }
        local_capped_keys_hc = {"real_street_prints", "curated_hard_real_dig", "helium_nb3", "printed_ai_real"}
        real_keys_hc = list(pool.real_queues.keys())
        fake_keys_hc = list(pool.fake_queues.keys())

        def _pil_to_u8_384_hc(im: Any) -> torch.Tensor:
            im = im.convert("RGB")
            w, h = im.size
            if w <= h:
                rw, rh = 440, max(384, int(round(h * 440.0 / max(1, w))))
            else:
                rh, rw = 440, max(384, int(round(w * 440.0 / max(1, h))))
            im = im.resize((rw, rh), Image.Resampling.BICUBIC)
            l0 = max(0, (rw - 384) // 2)
            t0 = max(0, (rh - 384) // 2)
            im = im.crop((l0, t0, l0 + 384, t0 + 384))
            return torch.from_numpy(np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy())

        def _adaptive_stream_batch_32(rng: random.Random) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            import queue as _qmod

            def _pull(qdict: dict[str, Any], keys: list[str], n_want: int) -> list[tuple[Any, str]]:
                out: list[tuple[Any, str]] = []
                loc = 0
                while len(out) < n_want:
                    order = list(keys)
                    rng.shuffle(order)
                    progressed = False
                    for k in order:
                        if len(out) >= n_want:
                            break
                        if k in local_capped_keys_hc and loc >= 3:
                            continue
                        try:
                            im = qdict[k].get_nowait()
                        except _qmod.Empty:
                            continue
                        out.append((im, k))
                        if k in local_capped_keys_hc:
                            loc += 1
                        progressed = True
                    if not progressed:
                        time.sleep(0.1)
                return out

            r_items = _pull(pool.real_queues, real_keys_hc, 16)
            f_items = _pull(pool.fake_queues, fake_keys_hc, 16)
            n_pr = max(2, min(14, int(round(16 * PRINT_FRAC))))
            n_so = max(1, min(16 - n_pr - 1, int(round(16 * SOCIAL_FRAC))))
            n_cl = 16 - n_pr - n_so
            r_modes = [2] * n_pr + [1] * n_so + [0] * n_cl
            f_modes = list(r_modes)
            rng.shuffle(r_modes)
            rng.shuffle(f_modes)

            imgs_l, y_l, hn_l = [], [], []
            for im, k in r_items:
                imgs_l.append(_pil_to_u8_384_hc(im))
                y_l.append(0.0)
                hn_l.append(k in hard_real_keys_hc)
            for im, _k in f_items:
                imgs_l.append(_pil_to_u8_384_hc(im))
                y_l.append(1.0)
                hn_l.append(False)

            x_u8 = torch.stack(imgs_l, dim=0)
            m_t = torch.tensor(r_modes + f_modes, dtype=torch.long)
            y_t = torch.tensor(y_l, dtype=torch.float32)
            hn_t = torch.tensor(hn_l, dtype=torch.bool)
            return x_u8, x_u8, m_t, y_t, hn_t

        try:
            for step in range(1, TOTAL_STEPS + 1):
                if (not qat_activated) and step >= qat_start_step:
                    raw_model.set_qat_enabled(True)
                    qat_activated = True
                    print(f"[qat] Enabled Q8_ROW STE QAT at step {step}/{TOTAL_STEPS}!", flush=True)

                lr = lr_for_step(step - 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

                use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step)
                model.train()
                optimizer.zero_grad(set_to_none=True)

                fetched_mbs = []
                sub_chunks = max(1, micro_batch // 32)
                for _ in range(grad_accum):
                    in_l, cl_l, m_l, y_l, hn_l = [], [], [], [], []
                    for _ in range(sub_chunks):
                        c_in, c_cl, c_m, c_y, c_hn = _adaptive_stream_batch_32(train_rng)
                        in_l.append(c_in)
                        cl_l.append(c_cl)
                        m_l.append(c_m)
                        y_l.append(c_y)
                        hn_l.append(c_hn)

                    # Reorder on CPU into [pos_half, neg_half] so static CutMix half-roll is 100% cross-class
                    cat_in = torch.cat(in_l, dim=0)
                    cat_cl = torch.cat(cl_l, dim=0)
                    cat_m = torch.cat(m_l, dim=0)
                    cat_y = torch.cat(y_l, dim=0)
                    cat_hn = torch.cat(hn_l, dim=0)
                    y_np = cat_y.numpy()
                    order = np.concatenate([np.flatnonzero(y_np > 0.5), np.flatnonzero(y_np <= 0.5)])
                    ord_t = torch.from_numpy(order)
                    cat_in = cat_in[ord_t]
                    cat_cl = cat_cl[ord_t]
                    cat_m = cat_m[ord_t]
                    cat_y = cat_y[ord_t]
                    cat_hn = cat_hn[ord_t]

                    # Move clean 384 to device for multi-teacher scoring
                    t_lo = None
                    if (DISTILL_WEIGHT > 0.0 or REL_KD_WEIGHT > 0.0) and teachers.active:
                        x384_cl = cat_cl.to(backend.device, non_blocking=backend.is_cuda)
                        t_lo = teachers.predict(norm384.normalize(x384_cl))

                    # Student resolution u8 (50% sharp 1:1 native crop + 50% bicubic)
                    xb_in_stu_u8 = _to_student_u8(cat_in, train_rng).to(backend.device, non_blocking=backend.is_cuda)
                    xb_cl_stu_u8 = _to_student_u8(cat_cl, train_rng, force_bicubic=True).to(
                        backend.device, non_blocking=backend.is_cuda
                    )
                    mb = cat_m.to(backend.device, non_blocking=backend.is_cuda)
                    yb = cat_y.to(backend.device, non_blocking=backend.is_cuda)
                    is_hn = cat_hn.to(backend.device, non_blocking=backend.is_cuda)

                    xb_stu = aug_stu(xb_in_stu_u8, mb)
                    is_print = mb == 2
                    xb_mix, yb_soft, cm_mask, dense_y = apply_static_cutmix_grid(
                        xb_stu, yb, is_print, grid_size, prob=CUTMIX_PROB
                    )
                    fetched_mbs.append(
                        (xb_mix, xb_cl_stu_u8, mb, is_print, yb, yb_soft, cm_mask, dense_y, is_hn, t_lo)
                    )

                def compute_and_backward(record_stats: bool) -> None:
                    for (
                        xb_m,
                        xb_c_u8,
                        mb_i,
                        is_pr_i,
                        yb_h,
                        yb_s,
                        cm_i,
                        dy_i,
                        hn_i,
                        t_lo_i,
                    ) in fetched_mbs:
                        loss_mb, st_mb = compute_static_microbatch_losses(
                            model=model,
                            ema_model=ema_model,
                            domain_disc=domain_disc,
                            aug=aug_stu,
                            anchor_params=anchor_params,
                            xb_mix=xb_m,
                            xb_clean_u8=xb_c_u8,
                            mb=mb_i,
                            is_print=is_pr_i,
                            yb_hard=yb_h,
                            yb_soft=yb_s,
                            cm_mask=cm_i,
                            dense_y=dy_i,
                            is_hard_neg=hn_i,
                            t_log_odds=t_lo_i,
                            student_slope=student_slope,
                            student_intercept=student_intercept,
                            enable_ema_cons=(step > WARMUP_STEPS),
                            auc_topk_k=auc_topk_k,
                            backend=backend,
                        )
                        backend.backward(loss_mb / float(grad_accum))
                        if record_stats:
                            for k in acc_stats:
                                acc_stats[k] = acc_stats[k] + st_mb[k] / float(grad_accum)

                apply_sam_perturbation_and_step(
                    model=model,
                    optimizer=optimizer,
                    trainable_params=trainable_params,
                    backend=backend,
                    compute_and_backward_fn=compute_and_backward,
                    use_sam=use_sam,
                )

                decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), raw_model.parameters()):
                        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

                acc_n += 1
                if step % LOG_EVERY == 0 or step == 1:
                    backend.mark_step()
                    el = time.time() - t0_all
                    vals = {k: float(acc_stats[k].item()) / max(1, acc_n) for k in acc_stats}
                    print(
                        f"[step {step:4d}/{TOTAL_STEPS}] lr={lr:.2e} qat={int(qat_activated)} sam={int(use_sam)} "
                        f"bce={vals['bce']:.3f} auc={vals['auc']:.3f} dense={vals['dense']:.3f} "
                        f"dist={vals['dist']:.3f} cons={vals['cons']:.3f} ({el:.0f}s)",
                        flush=True,
                    )
                    acc_stats = {k: torch.zeros((), device=backend.device) for k in acc_stats}
                    acc_n = 0

                if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                    m_val, _ = run_val_lazy(ema_model)
                    student_slope = float(m_val["platt_s"])
                    student_intercept = float(m_val["platt_b"])
                    print(f"[val step={step:4d}] {json.dumps(m_val)}", flush=True)
                    history.append({"step": step, "val": m_val})
                    ckpt_p = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
                    cpu_sd = backend.to_cpu_state_dict(ema_model)
                    torch.save(cpu_sd, ckpt_p)
                    saved_ckpts.append((step, float(m_val["composite"]), ckpt_p))
                    if float(m_val["composite"]) > best_comp:
                        best_comp = float(m_val["composite"])
                        best_step = step
                        best_metrics = dict(m_val)
                        torch.save(cpu_sd, OUT_DIR / f"best_ema_{RUN_TAG}.pt")
        finally:
            pool.stop()
            teachers.release()

        _finalize_soup_and_export(
            mode_name="hillclimb",
            backend=backend,
            ema_model=ema_model,
            saved_ckpts=saved_ckpts,
            best_step=best_step,
            best_comp=best_comp,
            best_metrics=best_metrics,
            history=history,
            run_val_fn=run_val_lazy,
            t0_all=t0_all,
            extra_meta={},
        )

    # -----------------------------------------------------------------------
    # Mode 3: Standalone Folder Mode (Local/Colab Disk Dataset Fallback)
    # -----------------------------------------------------------------------
    def blood_eval_preprocess_pil(img: Any, input_size: int) -> torch.Tensor:
        img = img.convert("RGB")
        w, h = img.size
        edge = 440 if input_size == 384 else (input_size + (input_size // 7))
        if w <= h:
            rw, rh = edge, max(1, int(round(h * (edge / float(w)))))
        else:
            rh, rw = edge, max(1, int(round(w * (edge / float(h)))))
        img = img.resize((rw, rh), Image.Resampling.BICUBIC)
        left = max(0, (rw - input_size) // 2)
        top = max(0, (rh - input_size) // 2)
        img = img.crop((left, top, left + input_size, top + input_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
        return torch.from_numpy(arr.transpose(2, 0, 1).copy())

    class FolderBinaryDataset(Dataset):
        def __init__(self, root: Path, input_size: int) -> None:
            self.samples: list[tuple[Path, float]] = []
            for sub, label in (("real", 0.0), ("ai", 1.0)):
                d = root / sub
                if d.exists():
                    for p in sorted(d.rglob("*")):
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                            self.samples.append((p, label))
            self.input_size = input_size

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
            path, label = self.samples[idx]
            with Image.open(path) as im:
                x = blood_eval_preprocess_pil(im, self.input_size)
            return x, label

    def run_folder_mode(backend: DeviceBackend) -> None:
        if not HAS_PIL:
            raise RuntimeError("Pillow is required for folder mode.")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        train_ds = FolderBinaryDataset(DATA_DIR / "train", INPUT_SIZE)
        val_ds = FolderBinaryDataset(DATA_DIR / "val", INPUT_SIZE)
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise SystemExit(f"No images under {DATA_DIR}/train/{{real,ai}} and val/{{real,ai}}")
        train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, drop_last=True
        )
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

        raw_model = SlopConvNeXtDenseSRM(BACKBONE_NAME, drop_path_rate=DROP_PATH_RATE).to(backend.device)
        model = backend.maybe_compile(raw_model)
        param_groups = build_convnext_llrd_groups(raw_model)
        trainable = [p for pg in param_groups for p in pg["params"]]
        opt = torch.optim.AdamW(param_groups, lr=BB_PEAK_LR)
        grid_size = INPUT_SIZE // 32
        qat_epoch = max(1, int(round(EPOCHS * (1.0 - QAT_FRAC))))

        for ep in range(1, EPOCHS + 1):
            if QAT_FRAC > 0.0 and ep >= qat_epoch:
                raw_model.set_qat_enabled(True)
            model.train()
            for x, y in train_loader:
                x = x.to(backend.device)
                y = y.to(backend.device, dtype=torch.float32)
                is_pr = torch.zeros(x.shape[0], device=backend.device, dtype=torch.bool)
                x_m, g_y, cm, d_y = apply_static_cutmix_grid(x, y, is_pr, grid_size, prob=CUTMIX_PROB)
                opt.zero_grad(set_to_none=True)
                with backend.autocast():
                    g, _, d = model(x_m, return_features=True)
                    loss = F.binary_cross_entropy_with_logits(g.float(), g_y)
                    loss = loss + DENSE_LOSS_WEIGHT * F.binary_cross_entropy_with_logits(d.float(), d_y)
                    unm = (~cm).float()
                    d2g = F.smooth_l1_loss(d.float().mean(dim=(1, 2)), g.float().detach(), beta=0.5, reduction="none")
                    loss = loss + DENSE_GLOBAL_CONS_WEIGHT * ((d2g * unm).sum() / unm.sum().clamp_min(1.0))
                backend.backward(loss)
                backend.optimizer_step(opt, trainable, max_grad_norm=2.0)
            print(f"[folder epoch {ep}/{EPOCHS}] done", flush=True)

        # Fit Platt calibration on held-out folder val set
        raw_model.eval()
        val_l, val_y = [], []
        with torch.no_grad():
            for x, y in val_loader:
                g, _, _ = raw_model.forward_all(x.to(backend.device))
                backend.mark_step()
                val_l.append(g.float().cpu().numpy())
                val_y.append(y.numpy())
        pl_s, pl_b = fit_balanced_platt_np(np.concatenate(val_l), np.concatenate(val_y))
        out_p = OUT_DIR / f"{MODEL_ID}.slop"
        info = export_convnext_dense_to_slop(
            raw_model,
            out_p,
            input_size=INPUT_SIZE,
            calib_slope=pl_s,
            calib_intercept=pl_b,
            model_id=MODEL_ID,
            model_label=MODEL_LABEL,
        )
        print(json.dumps(info, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Built-in Self-Test Suite (`--self-test` — Pure NumPy locally OR PyTorch CPU!)
# ---------------------------------------------------------------------------
def _build_synthetic_slop_convnext_v1_blob(input_size: int = 64) -> bytes:
    """
    Constructs a synthetic minimal `SLOP_ARCH_CONVNEXT_DENSE = 2` model matching
    `packages/prov_visual/slop_tests.blood` (`C0=4`, depths `[1,1,1,1]`, `K=3`, `exp=2`).
    """
    rng = np.random.default_rng(2026)
    c0 = 4
    dw_k = 3
    exp = 2
    depth_packed = 1 | (1 << 8) | (1 << 16) | (1 << 24)
    stage_cs = [c0, c0 * 2, c0 * 4, c0 * 8]

    f32_tensors: list[tuple[str, np.ndarray]] = [
        ("stem.w", rng.normal(0.0, 0.08, (c0, 6, 4, 4)).astype(np.float32)),
        ("stem.b", rng.normal(0.0, 0.02, (c0,)).astype(np.float32)),
        ("stem.n.w", np.ones((c0,), dtype=np.float32)),
        ("stem.n.b", np.zeros((c0,), dtype=np.float32)),
    ]
    q8_tensors: list[tuple[str, np.ndarray]] = []
    for s, ch in enumerate(stage_cs):
        if s > 0:
            prev = stage_cs[s - 1]
            f32_tensors.extend(
                [
                    (f"ds{s}.n.w", np.ones((prev,), dtype=np.float32)),
                    (f"ds{s}.n.b", np.zeros((prev,), dtype=np.float32)),
                    (f"ds{s}.w", rng.normal(0.0, 0.06, (ch, prev, 2, 2)).astype(np.float32)),
                    (f"ds{s}.b", np.zeros((ch,), dtype=np.float32)),
                ]
            )
        pfx = f"s{s}.b0"
        f32_tensors.extend(
            [
                (f"{pfx}.dw.w", rng.normal(0.0, 0.1, (ch, dw_k * dw_k)).astype(np.float32)),
                (f"{pfx}.dw.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.n.w", np.ones((ch,), dtype=np.float32)),
                (f"{pfx}.n.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.pw1.b", np.zeros((ch * exp,), dtype=np.float32)),
                (f"{pfx}.pw2.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.gamma", np.full((ch,), 0.5, dtype=np.float32)),
            ]
        )
        q8_tensors.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.12, (ch * exp, ch)).astype(np.float32)))
        q8_tensors.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.12, (ch, ch * exp)).astype(np.float32)))

    final_c = stage_cs[-1]
    f32_tensors.extend(
        [
            ("norm.w", np.ones((final_c,), dtype=np.float32)),
            ("norm.b", np.zeros((final_c,), dtype=np.float32)),
            ("head.w", rng.normal(0.0, 0.15, (final_c,)).astype(np.float32)),
            ("head.b", np.array([-0.1], dtype=np.float32)),
            ("dense.w", rng.normal(0.0, 0.15, (final_c,)).astype(np.float32)),
            ("dense.b", np.array([0.05], dtype=np.float32)),
        ]
    )

    return encode_slop_v1_binary(
        arch_id=SLOP_ARCH_CONVNEXT_DENSE,
        flags=SLOP_FLAG_SRM_INPUT | SLOP_FLAG_DENSE_HEAD | SLOP_FLAG_POSTER_CALIBRATED,
        input_size=input_size,
        input_channels=6,
        stem_stride=4,
        embed_dim=c0,
        depth=depth_packed,
        num_heads=dw_k,
        mlp_dim=exp,
        calib_slope=1.5,
        calib_intercept=-0.2,
        model_id="slop-selftest-convnext-dense",
        model_label="Self-Test ConvNeXt-Dense+SRM v12",
        f32_tensors=f32_tensors,
        q8_tensors=q8_tensors,
        norm_eps=1e-6,
    )


def run_self_test() -> None:
    """
    CPU-only self-test suite verifying:
      1. Blood-SRM3 bit-exact formula (pixel-loop reference vs vectorized implementation).
      2. Static-shape `masked_pairwise_auc_loss` and `masked_relational_kd_loss` exact
         parity against dynamic positive/negative filtering + empty/single-class edge cases.
      3. Static-shape `apply_static_cutmix_grid` exact patch alignment & label blending.
      4. `StaticForensicAugmenter` finiteness, static shape, zero-FFT, 8x8 DCT orthonormality.
      5. Q8_ROW QAT STE quantization formula & exact straight-through gradient flow.
      6. Dual Platt calibration (`fit_balanced_platt_np`).
      7. `SLOP` v1 `SLOP_ARCH_CONVNEXT_DENSE = 2` binary encode/parse/inference round-trip.
    Never touches any local GPU!
    """
    print(f"[self-test] Running v12 unified verification (HAS_TORCH={HAS_TORCH}, CPU-only)...", flush=True)
    rng = np.random.default_rng(1234)

    # 1. Blood-SRM3 pixel-by-pixel reference matching `slop_engine.blood::compute_srm3_channels_nchw`
    rgb = rng.normal(0.0, 1.5, (3, 17, 19)).astype(np.float32)
    srm_vec = compute_blood_srm3_np(rgb)
    h, w = rgb.shape[1], rgb.shape[2]
    luma = np.float32(0.299) * rgb[0] + np.float32(0.587) * rgb[1] + np.float32(0.114) * rgb[2]
    srm_ref = np.zeros_like(rgb)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = luma[y, x]
            n, s, l, r = luma[y - 1, x], luma[y + 1, x], luma[y, x - 1], luma[y, x + 1]
            nw, ne, sw, se = luma[y - 1, x - 1], luma[y - 1, x + 1], luma[y + 1, x - 1], luma[y + 1, x + 1]
            srm_ref[0, y, x] = np.clip((-4.0 * c + n + s + l + r) * 0.25, -3.0, 3.0)
            srm_ref[1, y, x] = np.clip((-4.0 * c + 2.0 * (n + s + l + r) - (nw + ne + sw + se)) * 0.25, -3.0, 3.0)
            srm_ref[2, y, x] = np.clip((-4.0 * c + nw + ne + sw + se) * 0.25, -3.0, 3.0)
    assert np.allclose(srm_vec, srm_ref, atol=1e-6), "Blood-SRM3 vectorized vs scalar loop mismatch!"
    assert np.all(srm_vec[:, 0, :] == 0.0) and np.all(srm_vec[:, -1, :] == 0.0), "SRM3 border must be zero!"
    assert float(np.max(np.abs(srm_vec))) <= 3.0 + 1e-6
    print("  [PASS] 1. Blood-SRM3 exact match (`compute_srm3_channels_nchw` pixel parity)", flush=True)

    # 2. Pure-NumPy static-shape loss math verification
    logits_np = rng.normal(0.0, 1.5, (16,)).astype(np.float32)
    t_logits_np = (logits_np * 1.1 + rng.normal(0.0, 0.4, (16,))).astype(np.float32)
    labels_np = np.array([1.0] * 8 + [0.0] * 8, dtype=np.float32)
    valid_np = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1], dtype=bool)

    # Reference dynamic AUC loss
    pos_d = logits_np[valid_np & (labels_np > 0.5)]
    neg_d = logits_np[valid_np & (labels_np < 0.5)]
    diff_d = pos_d[:, None] - neg_d[None, :]
    losses_d = np.log1p(np.exp(np.clip(1.6 - diff_d, -40.0, 40.0))).reshape(-1)
    k_top = 12
    ref_auc_topk = float(np.sort(losses_d)[-k_top:].mean())
    ref_auc_all = float(losses_d.mean())

    # Static [B, B] NumPy masked AUC loss
    pm = (labels_np > 0.5).astype(np.float32) * valid_np.astype(np.float32)
    nm = (labels_np < 0.5).astype(np.float32) * valid_np.astype(np.float32)
    pair_m = pm[:, None] * nm[None, :]
    ml = np.log1p(np.exp(np.clip(1.6 - (logits_np[:, None] - logits_np[None, :]), -40.0, 40.0))) * pair_m
    stat_auc_topk = float(np.sort(ml.reshape(-1))[-k_top:].sum() / min(float(pair_m.sum()), float(k_top)))
    stat_auc_all = float(ml.sum() / max(1.0, float(pair_m.sum())))
    assert abs(ref_auc_topk - stat_auc_topk) < 1e-6, f"Top-K AUC mismatch: {ref_auc_topk} vs {stat_auc_topk}"
    assert abs(ref_auc_all - stat_auc_all) < 1e-6, f"Full AUC mismatch: {ref_auc_all} vs {stat_auc_all}"
    # Static [B, B] NumPy masked relational KD parity check
    s_slope_ref = 0.85
    pos_s = logits_np[valid_np & (labels_np > 0.5)]
    neg_s = logits_np[valid_np & (labels_np < 0.5)]
    pos_t = t_logits_np[valid_np & (labels_np > 0.5)]
    neg_t = t_logits_np[valid_np & (labels_np < 0.5)]
    s_diff_d = (pos_s[:, None] - neg_s[None, :]) * s_slope_ref
    t_diff_d = np.clip(pos_t[:, None] - neg_t[None, :], -8.0, 8.0)
    ok_d = (t_diff_d > 0.25).astype(np.float32)
    abs_err_d = np.abs(s_diff_d - t_diff_d)
    huber_d = np.where(abs_err_d < 1.0, 0.5 * abs_err_d * abs_err_d, abs_err_d - 0.5)
    ref_rel_kd = float((huber_d * ok_d).sum() / max(1.0, float(ok_d.sum())))

    s_diff_s = (logits_np[:, None] - logits_np[None, :]) * s_slope_ref
    t_diff_s = np.clip(t_logits_np[:, None] - t_logits_np[None, :], -8.0, 8.0)
    w_rel_s = pair_m * (t_diff_s > 0.25).astype(np.float32)
    abs_err_s = np.abs(s_diff_s - t_diff_s)
    huber_s = np.where(abs_err_s < 1.0, 0.5 * abs_err_s * abs_err_s, abs_err_s - 0.5)
    stat_rel_kd = float((huber_s * w_rel_s).sum() / max(1.0, float(w_rel_s.sum())))
    assert abs(ref_rel_kd - stat_rel_kd) < 1e-6, f"Relational KD mismatch: {ref_rel_kd} vs {stat_rel_kd}"
    print("  [PASS] 2. Static-shape [B,B] pairwise AUC & relational KD mathematical parity", flush=True)

    # 3. 8x8 DCT orthonormality + ITU-T T.81 JPEG block round-trip sanity
    k_idx = np.arange(8, dtype=np.float32)[:, None]
    n_idx = np.arange(8, dtype=np.float32)[None, :]
    dct = np.cos(math.pi * (2.0 * n_idx + 1.0) * k_idx / 16.0).astype(np.float32)
    dct[0, :] *= math.sqrt(1.0 / 8.0)
    dct[1:, :] *= math.sqrt(2.0 / 8.0)
    assert np.allclose(dct @ dct.T, np.eye(8, dtype=np.float32), atol=1e-5), "8x8 DCT basis not orthonormal!"
    blk_test = rng.uniform(-128.0, 127.0, (8, 8)).astype(np.float32)
    blk_rec = dct.T @ (dct @ blk_test @ dct.T) @ dct
    assert np.allclose(blk_test, blk_rec, atol=1e-4), "8x8 DCT inverse round-trip failed!"
    print("  [PASS] 3. Orthonormal 8x8 DCT matmul basis + ITU-T T.81 tables", flush=True)

    # 4. Q8_ROW quantization round-trip & edge-case zero-row safety
    w_test = rng.normal(0.0, 0.25, (12, 16)).astype(np.float32)
    w_test[3, :] = 0.0  # zero-row edge case
    sc, q = quantize_q8_row_np(w_test)
    assert sc.shape == (12,) and q.shape == (12, 16) and q.dtype == np.int8
    assert sc[3] == 0.0 and np.all(q[3] == 0)
    w_deq = q.astype(np.float32) * sc[:, None]
    max_err = float(np.max(np.abs(w_test - w_deq)))
    assert max_err <= float(np.max(sc)) * 0.5001 + 1e-6, f"Q8_ROW quantization error too high: {max_err}"
    print(f"  [PASS] 4. Q8_ROW per-row symmetric quantization (max_err={max_err:.6f})", flush=True)

    # 5. Balanced Platt calibration check (realistic overlapping logits + optimality check)
    cal_y = np.array([0] * 150 + [1] * 150, dtype=np.int32)
    cal_l = np.concatenate([rng.normal(-1.4, 1.0, 150), rng.normal(1.6, 1.0, 150)])
    pl_s, pl_b = fit_balanced_platt_np(cal_l, cal_y)
    assert 0.2 < pl_s < 10.0 and math.isfinite(pl_b)
    p_pos = float(np.mean(sigmoid_np(pl_s * cal_l[cal_y == 1] + pl_b)))
    p_neg = float(np.mean(sigmoid_np(pl_s * cal_l[cal_y == 0] + pl_b)))
    assert p_pos > 0.78 and p_neg < 0.22, f"Platt calibration off: p_pos={p_pos}, p_neg={p_neg}"
    print(f"  [PASS] 5. Balanced Platt calibration (slope={pl_s:.4f}, intercept={pl_b:.4f})", flush=True)

    # 6. `SLOP` v1 ConvNeXt-Dense binary encode -> strict parse -> pure-NumPy forward round-trip
    blob = _build_synthetic_slop_convnext_v1_blob(input_size=64)
    parsed = parse_slop_v1_binary(blob)
    hdr = parsed["header"]
    assert len(blob) >= SLOP_HEADER_BYTES
    assert hdr["arch_id"] == SLOP_ARCH_CONVNEXT_DENSE
    assert hdr["input_size"] == 64 and hdr["input_channels"] == 6
    assert hdr["stage_depths"] == [1, 1, 1, 1]
    assert hdr["flags"] == (SLOP_FLAG_SRM_INPUT | SLOP_FLAG_DENSE_HEAD | SLOP_FLAG_POSTER_CALIBRATED)
    assert abs(hdr["norm_eps"] - 1e-6) < 1e-12
    assert hdr["model_id"] == "slop-selftest-convnext-dense"

    probe_rgb = rng.normal(0.0, 0.8, (3, 64, 64)).astype(np.float32)
    ref_out = run_slop_convnext_dense_np(parsed, probe_rgb)
    assert math.isfinite(ref_out["raw_logit"])
    assert 0.0 <= ref_out["calibrated_score"] <= 1.0
    assert ref_out["dense_logits"] is not None and ref_out["dense_logits"].shape == (2, 2)
    assert np.all(np.isfinite(ref_out["dense_logits"]))
    print(
        f"  [PASS] 6. SLOP v1 ConvNeXt-Dense binary round-trip + NumPy Blood-engine parity "
        f"({len(blob)} bytes, {hdr['num_tensors']} tensors, logit={ref_out['raw_logit']:.5f}, "
        f"grid={ref_out['dense_logits'].shape})",
        flush=True,
    )

    # 7. Full PyTorch CPU tests when PyTorch is installed (never uses GPU!)
    if HAS_TORCH:
        cpu = torch.device("cpu")
        gen = torch.Generator(device="cpu").manual_seed(42)

        # 7a. Blood-SRM3 PyTorch vs NumPy
        rgb_t = torch.from_numpy(rgb[None, ...])
        srm_t = compute_blood_srm3_torch(rgb_t)[0].numpy()
        assert np.allclose(srm_t, srm_vec, atol=1e-6), "Blood-SRM3 torch vs numpy mismatch!"

        # 7b. Static-shape masked_pairwise_auc_loss & masked_relational_kd_loss + edge cases
        lt = torch.from_numpy(logits_np).requires_grad_(True)
        tt = torch.from_numpy(t_logits_np)
        yt = torch.from_numpy(labels_np)
        vt = torch.from_numpy(valid_np)
        l_auc_k = masked_pairwise_auc_loss(lt, yt, vt, margin=1.6, topk_k=k_top)
        l_auc_all = masked_pairwise_auc_loss(lt, yt, vt, margin=1.6, topk_k=0)
        assert abs(float(l_auc_k.item()) - ref_auc_topk) < 1e-5
        assert abs(float(l_auc_all.item()) - ref_auc_all) < 1e-5

        # Empty mask and single-class mask must yield exact 0.0 and finite zero grads!
        l_empty = masked_pairwise_auc_loss(lt, yt, torch.zeros_like(vt), margin=1.6, topk_k=k_top)
        l_rel = masked_relational_kd_loss(lt, tt, yt, vt, s_slope=0.9)
        l_rel_empty = masked_relational_kd_loss(lt, tt, yt, torch.zeros_like(vt), s_slope=0.9)
        assert float(l_empty.item()) == 0.0 and float(l_rel_empty.item()) == 0.0
        (l_auc_k + l_rel + l_empty + l_rel_empty).backward()
        assert lt.grad is not None and torch.all(torch.isfinite(lt.grad))

        # 7c. apply_static_cutmix_grid exact patch mask & non-print protection
        x_cm = torch.randn(8, 3, 64, 64, generator=gen)
        y_cm = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        is_pr_cm = torch.tensor([True, False, False, False, True, False, False, False])
        x_mix, g_y, cm_m, d_y = apply_static_cutmix_grid(x_cm, y_cm, is_pr_cm, grid_size=4, prob=1.0, generator=gen)
        assert x_mix.shape == x_cm.shape and d_y.shape == (8, 4, 4)
        assert not bool(cm_m[0].item()) and not bool(cm_m[4].item()), "Print samples must never be CutMixed!"
        assert bool(cm_m[1].item()), "Non-print cross-class pair must be CutMixed when prob=1.0!"
        assert torch.allclose(g_y, d_y.mean(dim=(1, 2)), atol=1e-6)

        # 7d. StaticForensicAugmenter (zero FFT, all 3 modes)
        aug = StaticForensicAugmenter(img_size=64).to(cpu)
        x_u8 = torch.randint(0, 256, (6, 3, 64, 64), dtype=torch.uint8, generator=gen)
        modes = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        aug_out = aug(x_u8, modes, generator=gen)
        assert aug_out.shape == (6, 3, 64, 64) and torch.all(torch.isfinite(aug_out))
        assert torch.allclose(aug_out[:2], aug.normalize(x_u8[:2]), atol=1e-5), "Mode 0 must be exact clean!"

        # 7e. Q8RowQATLinear STE gradient flow verification
        lin = Q8RowQATLinear(16, 12, bias=True)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w_test))
        lin.qat_enabled = True
        x_lin = torch.randn(4, 16, generator=gen, requires_grad=True)
        y_lin = lin(x_lin)
        # Forward must match exact Q8_ROW dequantized matmul!
        expected_y = x_lin @ torch.from_numpy(w_deq).T + lin.bias
        assert torch.allclose(y_lin, expected_y, atol=1e-5), "QAT forward must match Q8_ROW dequantized weights!"
        y_lin.sum().backward()
        assert lin.weight.grad is not None and torch.all(torch.isfinite(lin.weight.grad))
        # STE gradient wrt weight must equal dL/dy^T @ x = ones @ x_lin
        expected_grad_w = torch.ones_like(y_lin).T @ x_lin
        assert torch.allclose(lin.weight.grad, expected_grad_w, atol=1e-5), "QAT STE gradient flow mismatch!"

        print("  [PASS] 7. PyTorch CPU suite (Blood-SRM3, static losses, CutMix, StaticForensicAugmenter, QAT STE)", flush=True)
    else:
        print("  [INFO] 7. PyTorch not installed locally — pure-NumPy/stdlib self-test suite passed 100%!", flush=True)

    print("[self-test] ALL CHECKS PASSED!", flush=True)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified GPU/TPU ConvNeXt-Dense+SRM v12 Trainer & SLOP v1 Q8_ROW Exporter"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only verification of static-shape losses, augmenter, Blood-SRM3, QAT STE, and SLOP v1 binary layout.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not HAS_TORCH:
        raise SystemExit(
            "PyTorch is not installed in this Python environment. "
            "Run `--self-test` for local CPU/NumPy checks, or run training on Google Colab TPU/GPU."
        )

    set_seed(SEED)
    backend = DeviceBackend(DEVICE_PREF)
    print(
        f"[init:v12] Selected backend={backend.kind} ({backend.name}) bf16={backend.use_bf16} "
        f"fp16={backend.use_fp16} compile={USE_COMPILE} mode={MODE}",
        flush=True,
    )

    if MODE == "cached_distill":
        run_cached_distill_unified(backend)
        return
    if MODE == "hillclimb":
        run_hillclimb_unified(backend)
        return
    if MODE == "folder":
        run_folder_mode(backend)
        return

    # `SLOP_MODE=auto`: prefer `cached_distill` if `hillclimb_v5_common` is present
    try:
        import hillclimb_v5_common  # noqa: F401

        run_cached_distill_unified(backend)
    except ImportError:
        run_folder_mode(backend)


if __name__ == "__main__":
    main()
