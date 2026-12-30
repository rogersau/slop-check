#!/usr/bin/env python3
"""
Google Colab Training & Direct `SLOP` v1 Q8_ROW Export Pipeline (v11):
  Compact Apache-2.0 / MIT Single-Pass **ConvNeXt-Dense + Blood-SRM** Detector
  (`SLOP_ARCH_CONVNEXT_DENSE = 2`).

DESIGNED FOR BLOOD-FIRST RUNTIME (runs 100% in `packages/prov_visual/slop_engine.blood`
on native x86-64 AVX2 and zero-import `prov_wasm.wasm`, with ZERO ONNX Runtime and ZERO sharding):
  1. **Permissive license:** Defaults to `convnext_nano.in12k_ft_in1k` (Apache-2.0, ~15.5 MiB Q8
     `.slop`, ~2.45 GMACs @ 256×256) or `convnext_tiny.fb_in22k_ft_in1k` (MIT, ~27 MiB Q8 `.slop`).
  2. **Blood-native SRM-3 forensic channels:** Prepends the exact 3 deterministic high-pass
     residual filters from `compute_srm3_channels_nchw` in `slop_engine.blood` (no extra runtime
     weights; 6-channel stem `[C0, 6, 4, 4]`).
  3. **Single-pass dual head (global + native dense spatial heatmap):** Final `[H/32, W/32]`
     feature map produces BOTH the global score AND an `8×8` (at 256px) or `12×12` (at 384px)
     spatial heatmap in ONE forward pass — eliminating the old 9-pass / 13-pass hotspot loop!
  4. **Phase-2 Super-Teacher Distillation + CutMix `8×8` Spatial Supervision:**
     When `hillclimb_v5_common.py` is available (`SLOP_MODE=hillclimb`, auto-detected), trains on
     the full Phase-2 zero-leakage streaming pool (38 HF Parquet streams + CartoonSet10k +
     `train_pack_v8` + Wild Camera-Print Physics v3) distilled from frozen `SigLIP2-SRM v7` and
     `ViT-384 v10` teachers, with patch-aligned `8×8` CutMix spatial supervision, pairwise ROC-AUC
     margin loss, clean-to-degraded EMA consistency, SAM, and Top-3 SWA soup on `ValSuiteV3`.
  5. **Direct `SLOP` v1 Q8_ROW export + numerical parity verification:** Fits balanced Platt
     calibration on held-out validation logits, writes the single `.slop` binary with embedded
     calibration and thresholds, verifies PyTorch FP32 vs dequantized Q8_ROW logit parity, and
     emits a deterministic probe vector for verifying Blood SIMD parity.

RUN ON GOOGLE COLAB (L4 / A100 / T4 GPU) — DO NOT RUN ON LOCAL CONSUMER GPU.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import random
import struct
import time
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Configuration (override via environment variables in Google Colab)
# ---------------------------------------------------------------------------
OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_convnext_v11_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_NAME = os.environ.get("SLOP_BACKBONE", "convnext_nano.in12k_ft_in1k")
INPUT_SIZE = int(os.environ.get("SLOP_INPUT_SIZE", "256"))  # 256 -> 8x8 heatmap; 384 -> 12x12
RUN_TAG = os.environ.get("SLOP_RUN_TAG", f"convnext_nano{INPUT_SIZE}_srm_v11")
MODEL_ID = os.environ.get("SLOP_MODEL_ID", f"slop-check-convnext-nano{INPUT_SIZE}-v11-q8")
MODEL_LABEL = os.environ.get(
    "SLOP_MODEL_LABEL",
    f"Slop Check ConvNeXt-Dense+SRM {INPUT_SIZE} v11 (Apache-2.0 · Q8)",
)

MODE = os.environ.get("SLOP_MODE", "auto").strip().lower()
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/train_pack_v8")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "").strip()
DATA_DIR = Path(os.environ.get("SLOP_DATA_DIR", "/content/slop_dataset"))

TEACHER_SIG2_CKPT = os.environ.get("SLOP_TEACHER_SIG2", "").strip()
TEACHER_SIG2_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_SIG2_PLATT", "0.93683,-0.688586").split(",")]
TEACHER_VIT10_CKPT = os.environ.get("SLOP_TEACHER_VIT10", "").strip()
TEACHER_VIT10_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_VIT10_PLATT", "2.362236,-0.888600").split(",")]
TEACHER_WEIGHTS = [float(x) for x in os.environ.get("SLOP_TEACHER_WEIGHTS", "0.55,0.45").split(",")]

SEED = int(os.environ.get("SLOP_SEED", "20261299"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1200"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "80"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "1.4e-4"))
HEAD_PEAK_LR = float(os.environ.get("SLOP_HEAD_PEAK_LR", "6.0e-4"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.06"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.02"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "1.5e-5"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.994"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
HARD_NEG_WEIGHT = float(os.environ.get("SLOP_HARD_NEG_WEIGHT", "1.30"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.40"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.26"))
AUC_MARGIN = float(os.environ.get("SLOP_AUC_MARGIN", "1.6"))
DENSE_LOSS_WEIGHT = float(os.environ.get("SLOP_DENSE_LOSS_WEIGHT", "0.42"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.30"))
DISTILL_WEIGHT = float(os.environ.get("SLOP_DISTILL_WEIGHT", "0.50"))
REL_KD_WEIGHT = float(os.environ.get("SLOP_REL_KD_WEIGHT", "0.25"))
DISTILL_TEMP = float(os.environ.get("SLOP_DISTILL_TEMP", "1.5"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.25"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.25"))
GRL_DOMAIN_WEIGHT = float(os.environ.get("SLOP_GRL_DOMAIN_WEIGHT", "0.04"))
SAM_START_FRAC = float(os.environ.get("SLOP_SAM_START_FRAC", "0.65"))
SAM_RHO = float(os.environ.get("SLOP_SAM_RHO", "0.025"))
PRINT_FRAC = float(os.environ.get("SLOP_PRINT_FRAC", "0.42"))
SOCIAL_FRAC = float(os.environ.get("SLOP_SOCIAL_FRAC", "0.28"))

# Standalone folder-mode defaults
EPOCHS = int(os.environ.get("SLOP_EPOCHS", "12"))
BATCH_SIZE = int(os.environ.get("SLOP_BATCH_SIZE", "48"))
NUM_WORKERS = int(os.environ.get("SLOP_NUM_WORKERS", "4"))

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif"}

# SLOP v1 constants matching `packages/prov_visual/slop_format.blood`
SLOP_MAGIC = b"SLOP"
SLOP_VERSION = 1
SLOP_ARCH_CONVNEXT_DENSE = 2
SLOP_FLAG_SRM_INPUT = 1
SLOP_FLAG_DENSE_HEAD = 2
SLOP_FLAG_POSTER_CALIBRATED = 4
SLOP_DTYPE_F32 = 0
SLOP_DTYPE_Q8_ROW = 2
SLOP_HEADER_BYTES = 256
SLOP_TENSOR_DESC_BYTES = 64
STD_THRESHOLDS = (0.35, 0.78, 0.85)
POSTER_THRESHOLDS = (0.35, 0.88, 0.94)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Bit-exact Blood-SRM3 residual channels (`compute_srm3_channels_nchw` parity)
# ---------------------------------------------------------------------------
def compute_blood_srm3_torch(rgb: torch.Tensor) -> torch.Tensor:
    """
    Matches `packages/prov_visual/slop_engine.blood::compute_srm3_channels_nchw`
    bit-for-bit on ImageNet-normalized NCHW RGB `[B, 3, H, W]` -> `[B, 3, H, W]`.
    Zero-bordered 3×3 interior filters clamped to `[-3.0, 3.0]`.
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
    f1 = torch.clamp((-4.0 * c + 2.0 * (n + s + l + r) - (nw + ne + sw + se)) * 0.25, -3.0, 3.0)
    f2 = torch.clamp((-4.0 * c + nw + ne + sw + se) * 0.25, -3.0, 3.0)

    out = torch.zeros_like(rgb)
    out[:, 0:1, 1:-1, 1:-1] = f0
    out[:, 1:2, 1:-1, 1:-1] = f1
    out[:, 2:3, 1:-1, 1:-1] = f2
    return out


# ---------------------------------------------------------------------------
# Model: ConvNeXt-Dense + Blood-SRM (exact match to `run_slop_convnext_dense`)
# ---------------------------------------------------------------------------
class SlopConvNeXtDenseSRM(nn.Module):
    """
    ConvNeXt v1 backbone adapted to 6 input channels (3 RGB + 3 deterministic Blood-SRM)
    with a shared final LayerNorm feeding BOTH:
      - global pooled head (`head.w`, `head.b`)
      - single-pass spatial dense head (`dense.w`, `dense.b`) -> `[B, H/32, W/32]`
    """

    def __init__(self, backbone_name: str = BACKBONE_NAME, drop_path_rate: float = 0.15) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        old_conv: nn.Conv2d = self.backbone.stem[0]
        if old_conv.in_channels != 3:
            raise ValueError(f"Expected 3-channel stem, got {old_conv.in_channels}")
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

        self.feat_dim = int(self.backbone.num_features)
        # Exact LayerNorm matching `norm.w`, `norm.b` in `slop_engine.blood`
        self.final_norm = nn.LayerNorm(self.feat_dim, eps=1e-6)
        self.global_head = nn.Linear(self.feat_dim, 1)
        self.dense_head = nn.Linear(self.feat_dim, 1)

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

    def forward(self, rgb_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g, _, d = self.forward_all(rgb_nchw)
        return g, d


class EvalResizeAdapter(nn.Module):
    """Adapts `SlopConvNeXtDenseSRM` (256px) for `ValSuiteV3` (384px) evaluation."""

    def __init__(self, inner: SlopConvNeXtDenseSRM, input_size: int) -> None:
        super().__init__()
        self.inner = inner
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False)
        g, _, _ = self.inner.forward_all(x)
        return g.unsqueeze(-1)


def apply_patch_aligned_cutmix_grid(
    x: torch.Tensor,
    y: torch.Tensor,
    is_print: torch.Tensor,
    grid_size: int,
    rng: random.Random,
    prob: float = CUTMIX_PROB,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Patch-aligned CutMix on non-print samples returning `(x_mix, y_soft, cm_mask, dense_y [B, G, G])`.
    Each cell `(gy, gx)` maps 1:1 to a `32×32` patch of the `256×256` input (or `384×384` for G=12).
    """
    bsz, _, h, w = x.shape
    stride_h = h // grid_size
    stride_w = w // grid_size
    dense_y = y.view(bsz, 1, 1).expand(bsz, grid_size, grid_size).clone()
    global_y = y.clone()
    cm_mask = torch.zeros_like(is_print)

    dig_idx = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
    if prob <= 0.0 or dig_idx.numel() < 4:
        return x, global_y, cm_mask, dense_y
    pos_d = dig_idx[y[dig_idx] > 0.5]
    neg_d = dig_idx[y[dig_idx] < 0.5]
    if pos_d.numel() < 1 or neg_d.numel() < 1:
        return x, global_y, cm_mask, dense_y

    x_mix = x.clone()
    pos_list = pos_d.tolist()
    neg_list = neg_d.tolist()
    for i in dig_idx.tolist():
        if rng.random() > prob:
            continue
        is_pos = y[i].item() > 0.5
        donor_pool = neg_list if is_pos else pos_list
        j = rng.choice(donor_pool)
        gh = rng.randint(max(2, grid_size // 4), max(2, (grid_size * 3) // 4))
        gw = rng.randint(max(2, grid_size // 4), max(2, (grid_size * 3) // 4))
        gy0 = rng.randint(0, grid_size - gh)
        gx0 = rng.randint(0, grid_size - gw)
        py0, py1 = gy0 * stride_h, (gy0 + gh) * stride_h
        px0, px1 = gx0 * stride_w, (gx0 + gw) * stride_w
        x_mix[i, :, py0:py1, px0:px1] = x[j, :, py0:py1, px0:px1]
        dense_y[i, gy0 : gy0 + gh, gx0 : gx0 + gw] = y[j]
        frac = float(gh * gw) / float(grid_size * grid_size)
        global_y[i] = (1.0 - frac) * y[i] + frac * y[j]
        cm_mask[i] = True
    return x_mix, global_y, cm_mask, dense_y


def build_convnext_llrd_groups(model: SlopConvNeXtDenseSRM) -> list[dict[str, Any]]:
    stage_mult = {"stem": 0.35, "stages.0": 0.45, "stages.1": 0.65, "stages.2": 0.85, "stages.3": 1.0}
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "gamma" in name or "norm" in name
        wd = 0.0 if is_no_decay else WEIGHT_DECAY
        if name.startswith("final_norm.") or name.startswith("global_head.") or name.startswith("dense_head."):
            lr_mult = HEAD_PEAK_LR / max(1e-9, BB_PEAK_LR)
            wd = 0.0
        elif name.startswith("backbone.stem.0."):
            # Allow 6-channel SRM stem to adapt faster than frozen RGB stages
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


# ---------------------------------------------------------------------------
# Direct `SLOP` v1 Q8_ROW Exporter (`SLOP_ARCH_CONVNEXT_DENSE = 2`)
# ---------------------------------------------------------------------------
def _quantize_q8_row(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(mat, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype("<f4")
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)
    q = np.floor((w * inv[:, None]).astype(np.float64) + 0.5).astype(np.int32)
    return scales, np.clip(q, -127, 127).astype(np.int8)


def _fixed_bytes(text: str, cap: int) -> bytes:
    raw = text.encode("utf-8")[:cap]
    return raw + b"\x00" * (cap - len(raw))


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
    matching every tensor name & shape in `packages/prov_visual/slop_engine.blood`.
    """
    m = copy.deepcopy(model).cpu().float().eval()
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

    total_tensors = len(f32_tensors) + len(q8_tensors)
    data_start = SLOP_HEADER_BYTES + total_tensors * SLOP_TENSOR_DESC_BYTES
    flags = SLOP_FLAG_SRM_INPUT | SLOP_FLAG_DENSE_HEAD | SLOP_FLAG_POSTER_CALIBRATED

    header = bytearray()
    header += SLOP_MAGIC
    header += struct.pack(
        "<11I8dfI",
        SLOP_VERSION,
        SLOP_ARCH_CONVNEXT_DENSE,
        flags,
        input_size,
        6,
        stem_stride,
        c0,
        depth_packed,
        dw_k,
        exp_ratio,
        total_tensors,
        calib_slope,
        calib_intercept,
        STD_THRESHOLDS[0],
        STD_THRESHOLDS[1],
        STD_THRESHOLDS[2],
        POSTER_THRESHOLDS[0],
        POSTER_THRESHOLDS[1],
        POSTER_THRESHOLDS[2],
        1e-6,
        0,
    )
    header += _fixed_bytes(model_id, 64)
    header += _fixed_bytes(model_label, 72)
    assert len(header) == SLOP_HEADER_BYTES

    table = bytearray()
    payload = bytearray()
    cursor = data_start
    for name, arr in f32_tensors:
        a = np.ascontiguousarray(arr, dtype="<f4")
        dims = list(a.shape) + [0] * (4 - a.ndim)
        raw = a.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_F32, a.ndim, dims[0], dims[1], dims[2], dims[3], cursor)
        payload += raw
        cursor += len(raw)

    for name, mat in q8_tensors:
        scales, q = _quantize_q8_row(mat)
        rows, cols = q.shape
        raw = scales.tobytes() + q.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q8_ROW, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    blob = bytes(header + table + payload)
    out_path.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()

    # Quantization parity check (dequantized Q8_ROW weights inside PyTorch vs FP32)
    m_q = copy.deepcopy(m)
    with torch.no_grad():
        for s in range(4):
            for blk in m_q.backbone.stages[s].blocks:
                for lin in (blk.mlp.fc1, blk.mlp.fc2):
                    orig = lin.weight.detach().numpy()
                    flat = orig.reshape(orig.shape[0], -1)
                    sc, q = _quantize_q8_row(flat)
                    deq = (q.astype(np.float32) * sc[:, None]).reshape(orig.shape)
                    lin.weight.copy_(torch.from_numpy(deq))
        torch.manual_seed(12345)
        probe = torch.randn(2, 3, input_size, input_size)
        g_fp32, d_fp32 = m(probe)
        g_q8, d_q8 = m_q(probe)
        max_global_delta = float((g_fp32 - g_q8).abs().max().item())
        max_dense_delta = float((d_fp32 - d_q8).abs().max().item())

    return {
        "path": str(out_path),
        "size_bytes": len(blob),
        "size_mib": round(len(blob) / 1048576.0, 2),
        "sha256": sha,
        "num_tensors": total_tensors,
        "stage_depths": stage_depths,
        "c0": c0,
        "input_size": input_size,
        "spatial_grid": f"{input_size // 32}x{input_size // 32}",
        "calib_slope": calib_slope,
        "calib_intercept": calib_intercept,
        "q8_max_global_logit_delta": round(max_global_delta, 5),
        "q8_max_dense_logit_delta": round(max_dense_delta, 5),
        "probe0_fp32_logit": round(float(g_fp32[0].item()), 6),
        "probe0_q8_logit": round(float(g_q8[0].item()), 6),
    }


# ---------------------------------------------------------------------------
# Phase-2 Hill-Climb Streaming + Super-Teacher Distillation Mode
# ---------------------------------------------------------------------------
def run_hillclimb_colab() -> None:
    import pyarrow as pa
    from train_colab_vit384_v3 import (
        ValSuiteV3,
        build_or_load_val_suite_v3,
        ensure_cartoonset10k,
        evaluate_suite,
        fit_balanced_platt,
        load_base_model,
    )
    from train_colab_vit384_distill_v8 import grad_reverse, pairwise_relational_kd_loss
    from train_colab_siglip2_srm_v7 import Siglip2SrmForensicDetector
    from hillclimb_v5_common import (
        ExactBalancedStreamingPoolV6,
        GpuWildCameraPrintAugmenterV5,
        discover_all_shards_v5,
        load_local_train_pack,
        pairwise_auc_margin_loss,
        pause_parquet_io,
        release_native_memory,
    )

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)

    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for Phase-2 hillclimb training on Colab."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    micro_batch, grad_accum = (32, 2) if vram_gb >= 18.0 else (16, 4)
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) bf16={use_bf16} "
        f"backbone={BACKBONE_NAME} input={INPUT_SIZE} steps={TOTAL_STEPS} eff_batch={eff_batch}",
        flush=True,
    )

    model = SlopConvNeXtDenseSRM(BACKBONE_NAME, drop_path_rate=0.15).to(device)
    if INIT_CKPT and os.path.exists(INIT_CKPT):
        print(f"[init] Warm-starting ConvNeXt-Dense+SRM v11 from {INIT_CKPT}...", flush=True)
        model.load_state_dict(torch.load(INIT_CKPT, map_location=device, weights_only=True), strict=True)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    domain_disc = nn.Sequential(
        nn.LayerNorm(model.feat_dim),
        nn.Linear(model.feat_dim, 128),
        nn.GELU(),
        nn.Linear(128, 3),
    ).to(device)

    # Load frozen Phase-2 Super-Teachers (`SigLIP2-SRM v7` + `ViT-384 v10`)
    teachers: list[dict[str, Any]] = []
    if TEACHER_SIG2_CKPT and os.path.exists(TEACHER_SIG2_CKPT):
        t_m = Siglip2SrmForensicDetector(
            backbone_name="vit_base_patch16_siglip_384.v2_webli",
            drop_path_rate=0.0,
        ).to(device)
        t_m.load_state_dict(torch.load(TEACHER_SIG2_CKPT, map_location=device, weights_only=True), strict=True)
        t_m.eval()
        for p in t_m.parameters():
            p.requires_grad_(False)
        teachers.append(
            {
                "name": "siglip2_srm_v7",
                "model": t_m,
                "slope": TEACHER_SIG2_PLATT[0],
                "intercept": TEACHER_SIG2_PLATT[1],
                "weight": TEACHER_WEIGHTS[0],
            }
        )
    if TEACHER_VIT10_CKPT and os.path.exists(TEACHER_VIT10_CKPT):
        t_v = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1).to(device)
        t_v.load_state_dict(torch.load(TEACHER_VIT10_CKPT, map_location=device, weights_only=True), strict=True)
        t_v.eval()
        for p in t_v.parameters():
            p.requires_grad_(False)
        teachers.append(
            {
                "name": "vit384_v10",
                "model": t_v,
                "slope": TEACHER_VIT10_PLATT[0],
                "intercept": TEACHER_VIT10_PLATT[1],
                "weight": TEACHER_WEIGHTS[1] if len(TEACHER_WEIGHTS) > 1 else 0.45,
            }
        )
    print(f"[teachers:v11] Loaded {len(teachers)} frozen Phase-2 teachers: {[(t['name'], t['weight']) for t in teachers]}", flush=True)

    @torch.no_grad()
    def predict_teachers(x384: torch.Tensor) -> torch.Tensor | None:
        if not teachers:
            return None
        num = torch.zeros(x384.shape[0], device=x384.device, dtype=torch.float32)
        den = 0.0
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for t in teachers:
                raw_l = t["model"](x384).squeeze(-1).float()
                cal_l = (raw_l * t["slope"] + t["intercept"]).clamp(-7.5, 7.5)
                num = num + t["weight"] * cal_l
                den += t["weight"]
        return num / max(1e-6, den)

    def to_student_res(x384: torch.Tensor, rng_opt: random.Random | None = None) -> torch.Tensor:
        if x384.shape[-1] == INPUT_SIZE and x384.shape[-2] == INPUT_SIZE:
            return x384
        # During training, mix 50% native 1:1 sharp crops (preserving high-freq SRM-3 sensor noise)
        # with 50% full-frame bicubic resize so small crisp photos don't trigger OOD SRM-3 spikes.
        if rng_opt is not None and x384.shape[-1] > INPUT_SIZE and x384.shape[-2] > INPUT_SIZE and rng_opt.random() < 0.5:
            max_y = x384.shape[-2] - INPUT_SIZE
            max_x = x384.shape[-1] - INPUT_SIZE
            y0 = rng_opt.randint(0, max_y)
            x0 = rng_opt.randint(0, max_x)
            return x384[:, :, y0 : y0 + INPUT_SIZE, x0 : x0 + INPUT_SIZE].contiguous()
        return F.interpolate(x384, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", align_corners=False)

    gpu_aug = GpuWildCameraPrintAugmenterV5(device, img_size=384, notch_prob=0.18)
    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
    local_pack = load_local_train_pack(PACK_PATH)
    shard_map = discover_all_shards_v5()

    val_cache = OUT_DIR / "val_suite_v3_384.pt"
    if not val_cache.exists() and Path("/content/val_suite_v3_384.pt").exists():
        val_cache = Path("/content/val_suite_v3_384.pt")
    if not val_cache.exists():
        tmp_suite = build_or_load_val_suite_v3(shard_map, cartoon_val)
        torch.save(tmp_suite.__dict__, val_cache)
        del tmp_suite
        gc.collect()

    def run_val_lazy(m_eval: SlopConvNeXtDenseSRM, return_raw: bool = False):
        wrapper = EvalResizeAdapter(m_eval, INPUT_SIZE).to(device).eval()
        with pause_parquet_io():
            gc.collect()
            release_native_memory()
            torch.cuda.empty_cache()
            s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
            res, raw = evaluate_suite(wrapper, s, device)
            del s
            gc.collect()
            release_native_memory()
        return (res, raw) if return_raw else res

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
    print("[stream] Warming up Phase-2 queues for ConvNeXt-Dense+SRM v11 (20s)...", flush=True)
    time.sleep(20.0)

    param_groups = build_convnext_llrd_groups(model)
    param_groups.append(
        {"params": list(domain_disc.parameters()), "lr": HEAD_PEAK_LR, "lr_mult": HEAD_PEAK_LR / BB_PEAK_LR, "weight_decay": 0.0}
    )
    optimizer = torch.optim.AdamW(param_groups, lr=BB_PEAK_LR, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    def lr_for_step(step: int) -> float:
        if step < WARMUP_STEPS:
            return BB_PEAK_LR * float(step + 1) / float(max(1, WARMUP_STEPS))
        prog = float(step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
        min_lr = BB_PEAK_LR * MIN_LR_RATIO
        return min_lr + 0.5 * (BB_PEAK_LR - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    grid_size = INPUT_SIZE // 32
    student_slope, student_intercept = 1.0, 0.0
    best_comp, best_step = -1.0, 0
    best_metrics: dict[str, Any] = {}
    saved_ckpts: list[tuple[int, float, Path]] = []
    history: list[dict[str, Any]] = []
    train_rng = random.Random(SEED + 7777)
    sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)
    t_start = time.time()
    r_bce = r_auc = r_dense = r_dist = r_cons = 0.0
    r_n = 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            lr = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_dense = s_dist = s_cons = 0.0

            chunks_needed = max(1, eff_batch // 32)
            raw_mbs = []
            for _ in range(chunks_needed):
                c_in, c_cl, c_m, c_y, c_hn = pool.next_exact_balanced_batch(
                    32, train_rng, print_frac=PRINT_FRAC, social_frac=SOCIAL_FRAC
                )
                if micro_batch == 32:
                    raw_mbs.append((c_in, c_cl, c_m, c_y, c_hn))
                else:
                    pos_i = torch.nonzero(c_y > 0.5, as_tuple=False).squeeze(-1)
                    neg_i = torch.nonzero(c_y <= 0.5, as_tuple=False).squeeze(-1)
                    hp, hn = pos_i.numel() // 2, neg_i.numel() // 2
                    for idx in (torch.cat([pos_i[:hp], neg_i[:hn]]), torch.cat([pos_i[hp:], neg_i[hn:]])):
                        raw_mbs.append((c_in[idx], c_cl[idx], c_m[idx], c_y[idx], c_hn[idx]))

            fetched_mbs = []
            for xb_in_u8, xb_clean_u8, mb, yb, is_hard_neg in raw_mbs:
                xb_in_u8 = xb_in_u8.to(device, non_blocking=True)
                xb_clean_u8 = xb_clean_u8.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                is_hard_neg = is_hard_neg.to(device, non_blocking=True)

                xb384 = gpu_aug(xb_in_u8, mb)
                is_print = mb == 2

                t_log_odds = None
                if (DISTILL_WEIGHT > 0.0 or REL_KD_WEIGHT > 0.0) and teachers:
                    xc384 = gpu_aug.normalize(xb_clean_u8)
                    t_in = torch.where((mb >= 1).view(-1, 1, 1, 1), xc384, xb384)
                    t_log_odds = predict_teachers(t_in)

                xb_stu = to_student_res(xb384, train_rng)
                xb_mix, yb_soft, cm_mask, dense_y = apply_patch_aligned_cutmix_grid(
                    xb_stu, yb, is_print, grid_size, train_rng, prob=CUTMIX_PROB
                )
                fetched_mbs.append((xb_mix, xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, dense_y, is_hard_neg, t_log_odds))

            def compute_and_backward(record_stats: bool) -> None:
                nonlocal s_bce, s_auc, s_dense, s_dist, s_cons
                for xb_m, xb_clean_u8, mb, is_print, yb_hard, yb_soft, cm_mask, dense_y, is_hard_neg, t_log_odds in fetched_mbs:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, feats, d_logits = model.forward_all(xb_m)

                        bce_ex = F.binary_cross_entropy_with_logits(logits, yb_soft, reduction="none")
                        if FOCAL_GAMMA > 0.0:
                            pt = torch.exp(-bce_ex)
                            bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex
                        sw = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                        sw = torch.where(is_hard_neg & (~cm_mask), sw * HARD_NEG_WEIGHT, sw)
                        bce = (bce_ex * sw).mean()

                        pure_dig = (~is_print) & (~cm_mask)
                        auc_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if AUC_LOSS_WEIGHT > 0.0:
                            l_dig = pairwise_auc_margin_loss(logits[pure_dig], yb_hard[pure_dig], margin=AUC_MARGIN, topk_frac=0.35)
                            l_pr = pairwise_auc_margin_loss(logits[is_print], yb_hard[is_print], margin=AUC_MARGIN, topk_frac=0.35)
                            auc_loss = AUC_LOSS_WEIGHT * (0.45 * l_dig + 0.55 * l_pr)

                        # Single-pass dense 8x8 spatial heatmap head supervision (2.5x on CutMix composites!)
                        dense_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if DENSE_LOSS_WEIGHT > 0.0:
                            d_bce = F.binary_cross_entropy_with_logits(d_logits.float(), dense_y.float(), reduction="none")
                            dw = torch.where(cm_mask, torch.tensor(2.5, device=device), torch.tensor(1.0, device=device)).view(-1, 1, 1)
                            dense_loss = DENSE_LOSS_WEIGHT * (d_bce * dw).mean()

                        dist_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if t_log_odds is not None:
                            valid_kd = ~cm_mask
                            if DISTILL_WEIGHT > 0.0 and valid_kd.any():
                                t_lo_v = t_log_odds[valid_kd]
                                y_v = yb_hard[valid_kd]
                                l_v = logits[valid_kd].float()
                                t_prob = torch.sigmoid(t_lo_v / DISTILL_TEMP)
                                agree = (((y_v > 0.5) & (t_lo_v > -0.25)) | ((y_v < 0.5) & (t_lo_v < 0.25))).float()
                                s_cal = (l_v * student_slope + student_intercept) / DISTILL_TEMP
                                kl_ex = F.binary_cross_entropy_with_logits(s_cal, t_prob, reduction="none") * (DISTILL_TEMP * DISTILL_TEMP)
                                dist_loss = dist_loss + DISTILL_WEIGHT * ((kl_ex * agree).sum() / agree.sum().clamp_min(1.0))
                            if REL_KD_WEIGHT > 0.0:
                                r_dig = pairwise_relational_kd_loss(logits[pure_dig], t_log_odds[pure_dig], yb_hard[pure_dig], s_slope=student_slope)
                                r_pr = pairwise_relational_kd_loss(logits[is_print], t_log_odds[is_print], yb_hard[is_print], s_slope=student_slope)
                                dist_loss = dist_loss + REL_KD_WEIGHT * (0.45 * r_dig + 0.55 * r_pr)

                        feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                        cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                        deg_idx = torch.nonzero((mb >= 1) & (~cm_mask), as_tuple=False).squeeze(-1)
                        if deg_idx.numel() > 0 and step > WARMUP_STEPS:
                            with torch.no_grad():
                                xc_stu = to_student_res(gpu_aug.normalize(xb_clean_u8[deg_idx]))
                                c_logits, c_feats, _ = ema_model.forward_all(xc_stu)
                                c_logits = c_logits.float()
                                c_feats_n = F.normalize(c_feats.float(), dim=-1)
                            r_feats_n = F.normalize(feats[deg_idx].float(), dim=-1)
                            mode_w = torch.where(mb[deg_idx] == 2, torch.tensor(1.0, device=device), torch.tensor(0.65, device=device))
                            feat_loss = FEAT_ALIGN_WEIGHT * (((1.0 - torch.sum(r_feats_n * c_feats_n, dim=-1)) * mode_w).sum() / mode_w.sum().clamp_min(1.0))
                            y_deg = yb_hard[deg_idx]
                            cm = (((y_deg > 0.5) & (c_logits > 1.5)) | ((y_deg < 0.5) & (c_logits < -1.5))).float() * mode_w
                            cons_loss = LOGIT_CONS_WEIGHT * (
                                (F.smooth_l1_loss(logits[deg_idx].float(), c_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * cm).sum()
                                / cm.sum().clamp_min(1.0)
                            )

                        grl_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if GRL_DOMAIN_WEIGHT > 0.0:
                            grl_idx = torch.nonzero(~cm_mask, as_tuple=False).squeeze(-1)
                            if grl_idx.numel() > 0:
                                dom_logits = domain_disc(grad_reverse(feats[grl_idx].float(), 1.0))
                                grl_loss = GRL_DOMAIN_WEIGHT * F.cross_entropy(dom_logits, mb[grl_idx].long())

                        l2sp = torch.zeros((), device=device, dtype=torch.float32)
                        if L2SP_LAMBDA > 0.0:
                            for name, p in model.named_parameters():
                                if p.requires_grad and p.ndim > 1:
                                    l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                            l2sp = 0.5 * L2SP_LAMBDA * l2sp

                        loss = (bce + auc_loss + dense_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp) / float(grad_accum)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    if record_stats:
                        s_bce += float(bce.item()) / float(grad_accum)
                        s_auc += float(auc_loss.item()) / float(grad_accum)
                        s_dense += float(dense_loss.item()) / float(grad_accum)
                        s_dist += float(dist_loss.item()) / float(grad_accum)
                        s_cons += float((feat_loss + cons_loss).item()) / float(grad_accum)

            compute_and_backward(record_stats=True)
            if use_sam:
                # Compute perturbation norm directly without calling scaler.unscale_() twice!
                grad_scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
                sq_sum = torch.zeros((), device=device, dtype=torch.float32)
                for p in model.parameters():
                    if p.requires_grad and p.grad is not None:
                        g_unscaled = p.grad.float() / max(1e-12, grad_scale)
                        sq_sum = sq_sum + torch.sum(g_unscaled * g_unscaled)
                gnorm = torch.sqrt(sq_sum)
                if torch.isfinite(gnorm) and gnorm > 1e-12:
                    scale_sam = SAM_RHO / (float(gnorm.item()) + 1e-12)
                    saved_eps = []
                    with torch.no_grad():
                        for p in model.parameters():
                            if p.requires_grad and p.grad is not None:
                                e_w = (p.grad.float() / max(1e-12, grad_scale)).to(p.dtype) * scale_sam
                                p.add_(e_w)
                                saved_eps.append((p, e_w))
                    optimizer.zero_grad(set_to_none=True)
                    compute_and_backward(record_stats=False)
                    with torch.no_grad():
                        for p, e_w in saved_eps:
                            p.sub_(e_w)

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

            r_bce += s_bce
            r_auc += s_auc
            r_dense += s_dense
            r_dist += s_dist
            r_cons += s_cons
            r_n += 1

            if step % 50 == 0 or step == 1:
                el = time.time() - t_start
                print(
                    f"[step {step:4d}/{TOTAL_STEPS}] lr={lr:.2e} bce={r_bce/r_n:.3f} auc={r_auc/r_n:.3f} "
                    f"dense={r_dense/r_n:.3f} dist={r_dist/r_n:.3f} cons={r_cons/r_n:.3f} ({el:.0f}s)",
                    flush=True,
                )
                r_bce = r_auc = r_dense = r_dist = r_cons = 0.0
                r_n = 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                m_val, raw_val = run_val_lazy(ema_model, return_raw=True)
                pl_s, pl_b = fit_balanced_platt(raw_val["dig_l"], raw_val["dig_y"])
                student_slope, student_intercept = float(pl_s), float(pl_b)
                m_val["platt_s"] = round(student_slope, 6)
                m_val["platt_b"] = round(student_intercept, 6)
                del raw_val
                print(f"[val step={step:4d}] {json.dumps(m_val)}", flush=True)
                history.append({"step": step, "val": m_val})
                ckpt_p = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
                torch.save(ema_model.state_dict(), ckpt_p)
                saved_ckpts.append((step, float(m_val["composite"]), ckpt_p))
                if float(m_val["composite"]) > best_comp:
                    best_comp = float(m_val["composite"])
                    best_step = step
                    best_metrics = dict(m_val)
                    torch.save(ema_model.state_dict(), OUT_DIR / f"best_ema_{RUN_TAG}.pt")
    finally:
        pool.stop()

    # Evaluate Top-3 SWA Model Soup vs best single checkpoint
    saved_ckpts.sort(key=lambda x: x[1], reverse=True)
    top_k = saved_ckpts[: min(3, len(saved_ckpts))]
    best_sd = torch.load(OUT_DIR / f"best_ema_{RUN_TAG}.pt", map_location="cpu", weights_only=True)
    winner_name = f"step{best_step}"
    winner_sd = best_sd
    winner_val = best_metrics

    if len(top_k) >= 2:
        soup_sd: dict[str, torch.Tensor] = {}
        for _, _, p in top_k:
            sd = torch.load(p, map_location="cpu", weights_only=True)
            for k, v in sd.items():
                soup_sd[k] = v.float() if k not in soup_sd else soup_sd[k] + v.float()
        for k in soup_sd:
            soup_sd[k] = soup_sd[k] / float(len(top_k))
        ema_model.load_state_dict(soup_sd, strict=True)
        soup_val, soup_raw = run_val_lazy(ema_model, return_raw=True)
        sp_s, sp_b = fit_balanced_platt(soup_raw["dig_l"], soup_raw["dig_y"])
        soup_val["platt_s"] = round(float(sp_s), 6)
        soup_val["platt_b"] = round(float(sp_b), 6)
        del soup_raw
        print(f"[val TOP-{len(top_k)} SWA] {json.dumps(soup_val)}", flush=True)
        history.append({"step": "top3_swa", "val": soup_val})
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
        "run_tag": RUN_TAG,
        "backbone": BACKBONE_NAME,
        "license": "Apache-2.0",
        "gpu": gpu_name,
        "total_steps": TOTAL_STEPS,
        "duration_seconds": round(time.time() - t_start, 1),
        "winner": winner_name,
        "winner_val": winner_val,
        "history": history,
        "slop_export": export_info,
    }
    (OUT_DIR / f"{MODEL_ID}.summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SLOP v1 CONVNEXT-DENSE+SRM EXPORT COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Standalone Folder Mode (when running outside the hillclimb streaming pack)
# ---------------------------------------------------------------------------
def blood_eval_preprocess_pil(img: Image.Image, input_size: int) -> torch.Tensor:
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
    def __init__(self, root: Path, input_size: int, is_train: bool) -> None:
        self.samples: list[tuple[Path, float]] = []
        for sub, label in (("real", 0.0), ("ai", 1.0)):
            d = root / sub
            if d.exists():
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                        self.samples.append((p, label))
        self.input_size = input_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            x = blood_eval_preprocess_pil(im, self.input_size)
        return x, label


def run_folder_mode() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = FolderBinaryDataset(DATA_DIR / "train", INPUT_SIZE, is_train=True)
    val_ds = FolderBinaryDataset(DATA_DIR / "val", INPUT_SIZE, is_train=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit(f"No images under {DATA_DIR}/train/{{real,ai}} and val/{{real,ai}}")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    model = SlopConvNeXtDenseSRM(BACKBONE_NAME).to(device)
    opt = torch.optim.AdamW(build_convnext_llrd_groups(model), lr=BB_PEAK_LR)
    rng = random.Random(SEED)
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device, dtype=torch.float32)
            x_m, g_y, _, d_y = apply_patch_aligned_cutmix_grid(x, y, torch.zeros_like(y, dtype=torch.bool), INPUT_SIZE // 32, rng)
            opt.zero_grad(set_to_none=True)
            g, d = model(x_m)
            loss = F.binary_cross_entropy_with_logits(g, g_y) + DENSE_LOSS_WEIGHT * F.binary_cross_entropy_with_logits(d, d_y)
            loss.backward()
            opt.step()
        print(f"[folder epoch {ep}/{EPOCHS}] done", flush=True)
    out_p = OUT_DIR / f"{MODEL_ID}.slop"
    info = export_convnext_dense_to_slop(model, out_p, input_size=INPUT_SIZE, calib_slope=1.0, calib_intercept=0.0, model_id=MODEL_ID, model_label=MODEL_LABEL)
    print(json.dumps(info, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Fast In-RAM Dual-Teacher Cache Mode (`SLOP_MODE=cached_distill`, T4 High-RAM)
# ---------------------------------------------------------------------------
def run_cached_distill_colab() -> None:
    """
    Two-phase training built specifically to get A100-class throughput on a
    5-second-allocation Colab T4 High-RAM VM (51 GiB RAM):
      Phase 1 (~6-8 min): Stream `SLOP_CACHE_SIZE` (default 16,000) balanced clean
        images across all 53 HF streams + CartoonSet10k + `train_pack_v8`, score
        every image ONCE with BOTH frozen super-teachers (`SigLIP2-SRM v7` +
        `ViT-384 v10`) at 384px, store `(uint8 256px, y, is_hard_neg, teacher_lo)`
        in ~3.2 GiB CPU RAM, then stop Parquet threads and evict both teachers.
      Phase 2 (~18-20 min): Train `convnext_tiny.fb_in22k_ft_in1k` (MIT, 28M) for
        `TOTAL_STEPS` (default 3,000) directly from RAM with fresh GPU Wild-Print,
        Social, random flip, and 8x8 patch-aligned CutMix every step (~0.35s/step),
        evaluate on `ValSuiteV3`, build Top-3 SWA soup, and export `SLOP` v1 Q8.
    """
    import pyarrow as pa
    from train_colab_vit384_v3 import (
        ValSuiteV3,
        build_or_load_val_suite_v3,
        ensure_cartoonset10k,
        evaluate_suite,
        fit_balanced_platt,
    )
    from train_colab_vit384_distill_v8 import grad_reverse, pairwise_relational_kd_loss
    from train_colab_siglip2_srm_v7 import Siglip2SrmForensicDetector
    from hillclimb_v5_common import (
        ExactBalancedStreamingPoolV6,
        GpuWildCameraPrintAugmenterV5,
        discover_all_shards_v5,
        load_local_train_pack,
        pairwise_auc_margin_loss,
        release_native_memory,
    )

    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)

    cache_size = int(os.environ.get("SLOP_CACHE_SIZE", "16000"))
    cache_size = (cache_size // 32) * 32
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    micro_batch, grad_accum = 32, 2
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:cached:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) bf16={use_bf16} "
        f"backbone={BACKBONE_NAME} input={INPUT_SIZE} cache={cache_size} steps={TOTAL_STEPS}",
        flush=True,
    )

    # ---- PHASE 1: Build ValSuiteV3 + In-RAM Dual-Teacher Cache ----
    t0_all = time.time()
    teachers: list[dict[str, Any]] = []
    if TEACHER_SIG2_CKPT and os.path.exists(TEACHER_SIG2_CKPT):
        t_m = Siglip2SrmForensicDetector(
            backbone_name="vit_base_patch16_siglip_384.v2_webli",
            drop_path_rate=0.0,
        ).to(device)
        t_m.load_state_dict(torch.load(TEACHER_SIG2_CKPT, map_location=device, weights_only=True), strict=True)
        t_m.eval()
        for p in t_m.parameters():
            p.requires_grad_(False)
        teachers.append(
            {
                "name": "siglip2_srm_v7",
                "model": t_m,
                "slope": TEACHER_SIG2_PLATT[0],
                "intercept": TEACHER_SIG2_PLATT[1],
                "weight": TEACHER_WEIGHTS[0],
            }
        )
    if TEACHER_VIT10_CKPT and os.path.exists(TEACHER_VIT10_CKPT):
        t_v = timm.create_model("vit_small_patch16_384", pretrained=False, num_classes=1).to(device)
        t_v.load_state_dict(torch.load(TEACHER_VIT10_CKPT, map_location=device, weights_only=True), strict=True)
        t_v.eval()
        for p in t_v.parameters():
            p.requires_grad_(False)
        teachers.append(
            {
                "name": "vit384_v10",
                "model": t_v,
                "slope": TEACHER_VIT10_PLATT[0],
                "intercept": TEACHER_VIT10_PLATT[1],
                "weight": TEACHER_WEIGHTS[1] if len(TEACHER_WEIGHTS) > 1 else 0.45,
            }
        )
    print(f"[phase1] Loaded {len(teachers)} teachers: {[(t['name'], t['weight']) for t in teachers]}", flush=True)

    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
    local_pack = load_local_train_pack(PACK_PATH)
    shard_map = discover_all_shards_v5()

    val_cache = OUT_DIR / "val_suite_v3_384.pt"
    if not val_cache.exists() and Path("/content/val_suite_v3_384.pt").exists():
        val_cache = Path("/content/val_suite_v3_384.pt")
    if not val_cache.exists():
        tmp_suite = build_or_load_val_suite_v3(shard_map, cartoon_val)
        torch.save(tmp_suite.__dict__, val_cache)
        del tmp_suite
        gc.collect()
        release_native_memory()

    gpu_norm384 = GpuWildCameraPrintAugmenterV5(device, img_size=384, notch_prob=0.18)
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
    print(f"[phase1] Warming up 53 HF streams + train_pack_v8 (20s) to cache {cache_size} images...", flush=True)
    time.sleep(20.0)

    imgs_u8 = torch.empty((cache_size, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.uint8)
    labels_f32 = torch.empty((cache_size,), dtype=torch.float32)
    hard_neg_b = torch.empty((cache_size,), dtype=torch.bool)
    teacher_lo_f32 = torch.zeros((cache_size,), dtype=torch.float32)
    cache_rng = random.Random(SEED + 31415)

    n_batches = cache_size // 32
    t_p1 = time.time()
    try:
        with torch.no_grad():
            for bi in range(n_batches):
                _, c_cl, _, c_y, c_hn = pool.next_exact_balanced_batch(32, cache_rng, print_frac=0.0, social_frac=0.0)
                x384_u8 = c_cl.to(device, non_blocking=True)
                x384_norm = gpu_norm384.normalize(x384_u8)

                if teachers:
                    num = torch.zeros(32, device=device, dtype=torch.float32)
                    den = 0.0
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        for t in teachers:
                            raw_l = t["model"](x384_norm).squeeze(-1).float()
                            cal_l = (raw_l * t["slope"] + t["intercept"]).clamp(-7.5, 7.5)
                            num = num + t["weight"] * cal_l
                            den += t["weight"]
                    t_lo = (num / max(1e-6, den)).cpu()
                else:
                    t_lo = torch.zeros(32, dtype=torch.float32)

                # Store 50% sharp 1:1 native 256px crops (for Blood-SRM3 sensor texture)
                # and 50% bicubic 384->256 full-frame views in uint8 CPU RAM!
                if INPUT_SIZE < 384 and (bi % 2 == 0):
                    y0 = cache_rng.randint(0, 384 - INPUT_SIZE)
                    x0 = cache_rng.randint(0, 384 - INPUT_SIZE)
                    x_small = x384_u8[:, :, y0 : y0 + INPUT_SIZE, x0 : x0 + INPUT_SIZE].contiguous().cpu()
                elif INPUT_SIZE == 384:
                    x_small = c_cl
                else:
                    x_f = F.interpolate(
                        x384_u8.float(),
                        size=(INPUT_SIZE, INPUT_SIZE),
                        mode="bicubic",
                        align_corners=False,
                    ).clamp(0.0, 255.0).round().to(torch.uint8).cpu()
                    x_small = x_f

                s0 = bi * 32
                imgs_u8[s0 : s0 + 32] = x_small
                labels_f32[s0 : s0 + 32] = c_y
                hard_neg_b[s0 : s0 + 32] = c_hn
                teacher_lo_f32[s0 : s0 + 32] = t_lo
                if (bi + 1) % 50 == 0 or bi == 0 or (bi + 1) == n_batches:
                    dt = time.time() - t_p1
                    rate = (bi + 1) * 32 / max(1e-3, dt)
                    print(f"[phase1] cached {(bi + 1) * 32:5d}/{cache_size} ({rate:.1f} img/s, {dt:.0f}s)", flush=True)
    finally:
        pool.stop()

    # Evict both teachers & 384 augmenter completely from VRAM!
    has_teachers = len(teachers) > 0
    for t in teachers:
        del t["model"]
    teachers.clear()
    del gpu_norm384
    gc.collect()
    release_native_memory()
    torch.cuda.empty_cache()

    pos_indices = torch.nonzero(labels_f32 > 0.5, as_tuple=False).squeeze(-1).numpy()
    neg_indices = torch.nonzero(labels_f32 <= 0.5, as_tuple=False).squeeze(-1).numpy()
    print(
        f"[phase1] DONE in {time.time() - t_p1:.0f}s! Cached {len(pos_indices)} AI + {len(neg_indices)} Real "
        f"({imgs_u8.numel() / (1024**3):.2f} GiB RAM). Teachers evicted; starting fast Phase 2!",
        flush=True,
    )

    # ---- PHASE 2: Fast In-RAM Training (zero HTTP/Parquet/teacher overhead!) ----
    model = SlopConvNeXtDenseSRM(BACKBONE_NAME, drop_path_rate=0.20).to(device)
    if INIT_CKPT and os.path.exists(INIT_CKPT):
        print(f"[init] Warm-starting from {INIT_CKPT}...", flush=True)
        model.load_state_dict(torch.load(INIT_CKPT, map_location=device, weights_only=True), strict=True)
    anchor_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    domain_disc = nn.Sequential(
        nn.LayerNorm(model.feat_dim),
        nn.Linear(model.feat_dim, 128),
        nn.GELU(),
        nn.Linear(128, 3),
    ).to(device)
    gpu_aug = GpuWildCameraPrintAugmenterV5(device, img_size=INPUT_SIZE, notch_prob=0.18)

    def run_val_lazy(m_eval: SlopConvNeXtDenseSRM, return_raw: bool = False):
        wrapper = EvalResizeAdapter(m_eval, INPUT_SIZE).to(device).eval()
        torch.cuda.empty_cache()
        s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
        res, raw = evaluate_suite(wrapper, s, device)
        del s
        gc.collect()
        return (res, raw) if return_raw else res

    param_groups = build_convnext_llrd_groups(model)
    param_groups.append(
        {"params": list(domain_disc.parameters()), "lr": HEAD_PEAK_LR, "lr_mult": HEAD_PEAK_LR / BB_PEAK_LR, "weight_decay": 0.0}
    )
    optimizer = torch.optim.AdamW(param_groups, lr=BB_PEAK_LR, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    def lr_for_step(step: int) -> float:
        if step < WARMUP_STEPS:
            return BB_PEAK_LR * float(step + 1) / float(max(1, WARMUP_STEPS))
        prog = float(step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
        min_lr = BB_PEAK_LR * MIN_LR_RATIO
        return min_lr + 0.5 * (BB_PEAK_LR - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    np_rng = np.random.default_rng(SEED + 2026)
    train_rng = random.Random(SEED + 7777)
    grid_size = INPUT_SIZE // 32
    student_slope, student_intercept = 1.0, 0.0
    best_comp, best_step = -1.0, 0
    best_metrics: dict[str, Any] = {}
    saved_ckpts: list[tuple[int, float, Path]] = []
    history: list[dict[str, Any]] = []
    sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)
    t_p2 = time.time()
    r_bce = r_auc = r_dense = r_dist = r_cons = 0.0
    r_n = 0

    for step in range(1, TOTAL_STEPS + 1):
        lr = lr_for_step(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        s_bce = s_auc = s_dense = s_dist = s_cons = 0.0

        fetched_mbs = []
        for _ in range(grad_accum):
            p_sel = np_rng.choice(pos_indices, size=micro_batch // 2, replace=False)
            n_sel = np_rng.choice(neg_indices, size=micro_batch // 2, replace=False)
            idx = np.concatenate([p_sel, n_sel])
            np_rng.shuffle(idx)
            idx_t = torch.from_numpy(idx)

            xb_clean_u8 = imgs_u8[idx_t].to(device, non_blocking=True)
            # Random horizontal flip per image
            flip_mask = torch.rand(micro_batch, device=device) < 0.5
            if flip_mask.any():
                xb_clean_u8 = torch.where(
                    flip_mask.view(-1, 1, 1, 1),
                    torch.flip(xb_clean_u8, dims=[3]),
                    xb_clean_u8,
                )

            yb = labels_f32[idx_t].to(device, non_blocking=True)
            is_hard_neg = hard_neg_b[idx_t].to(device, non_blocking=True)
            t_log_odds = teacher_lo_f32[idx_t].to(device, non_blocking=True) if has_teachers else None

            # Fresh GPU domain mode per image: 0=clean, 1=social, 2=wild camera-print
            u_m = torch.rand(micro_batch, device=device)
            mb = torch.where(
                u_m < PRINT_FRAC,
                torch.full((micro_batch,), 2, device=device, dtype=torch.long),
                torch.where(
                    u_m < (PRINT_FRAC + SOCIAL_FRAC),
                    torch.full((micro_batch,), 1, device=device, dtype=torch.long),
                    torch.zeros((micro_batch,), device=device, dtype=torch.long),
                ),
            )
            xb = gpu_aug(xb_clean_u8, mb)
            is_print = mb == 2
            xb_mix, yb_soft, cm_mask, dense_y = apply_patch_aligned_cutmix_grid(
                xb, yb, is_print, grid_size, train_rng, prob=CUTMIX_PROB
            )
            fetched_mbs.append((xb_mix, xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, dense_y, is_hard_neg, t_log_odds))

        def compute_and_backward(record_stats: bool) -> None:
            nonlocal s_bce, s_auc, s_dense, s_dist, s_cons
            for xb_m, xb_clean_u8, mb, is_print, yb_hard, yb_soft, cm_mask, dense_y, is_hard_neg, t_log_odds in fetched_mbs:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, feats, d_logits = model.forward_all(xb_m)

                    bce_ex = F.binary_cross_entropy_with_logits(logits, yb_soft, reduction="none")
                    if FOCAL_GAMMA > 0.0:
                        pt = torch.exp(-bce_ex)
                        bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex
                    sw = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                    sw = torch.where(is_hard_neg & (~cm_mask), sw * HARD_NEG_WEIGHT, sw)
                    bce = (bce_ex * sw).mean()

                    pure_dig = (~is_print) & (~cm_mask)
                    auc_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if AUC_LOSS_WEIGHT > 0.0:
                        l_dig = pairwise_auc_margin_loss(logits[pure_dig], yb_hard[pure_dig], margin=AUC_MARGIN, topk_frac=0.35)
                        l_pr = pairwise_auc_margin_loss(logits[is_print], yb_hard[is_print], margin=AUC_MARGIN, topk_frac=0.35)
                        auc_loss = AUC_LOSS_WEIGHT * (0.45 * l_dig + 0.55 * l_pr)

                    dense_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if DENSE_LOSS_WEIGHT > 0.0:
                        d_bce = F.binary_cross_entropy_with_logits(d_logits.float(), dense_y.float(), reduction="none")
                        dw = torch.where(cm_mask, torch.tensor(2.5, device=device), torch.tensor(1.0, device=device)).view(-1, 1, 1)
                        dense_loss = DENSE_LOSS_WEIGHT * (d_bce * dw).mean()

                    dist_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if t_log_odds is not None:
                        valid_kd = ~cm_mask
                        if DISTILL_WEIGHT > 0.0 and valid_kd.any():
                            t_lo_v = t_log_odds[valid_kd]
                            y_v = yb_hard[valid_kd]
                            l_v = logits[valid_kd].float()
                            t_prob = torch.sigmoid(t_lo_v / DISTILL_TEMP)
                            agree = (((y_v > 0.5) & (t_lo_v > -0.25)) | ((y_v < 0.5) & (t_lo_v < 0.25))).float()
                            s_cal = (l_v * student_slope + student_intercept) / DISTILL_TEMP
                            kl_ex = F.binary_cross_entropy_with_logits(s_cal, t_prob, reduction="none") * (DISTILL_TEMP * DISTILL_TEMP)
                            dist_loss = dist_loss + DISTILL_WEIGHT * ((kl_ex * agree).sum() / agree.sum().clamp_min(1.0))
                        if REL_KD_WEIGHT > 0.0:
                            r_dig = pairwise_relational_kd_loss(logits[pure_dig], t_log_odds[pure_dig], yb_hard[pure_dig], s_slope=student_slope)
                            r_pr = pairwise_relational_kd_loss(logits[is_print], t_log_odds[is_print], yb_hard[is_print], s_slope=student_slope)
                            dist_loss = dist_loss + REL_KD_WEIGHT * (0.45 * r_dig + 0.55 * r_pr)

                    feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                    cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                    deg_idx = torch.nonzero((mb >= 1) & (~cm_mask), as_tuple=False).squeeze(-1)
                    if deg_idx.numel() > 0 and step > WARMUP_STEPS:
                        with torch.no_grad():
                            xc_norm = gpu_aug.normalize(xb_clean_u8[deg_idx])
                            c_logits, c_feats, _ = ema_model.forward_all(xc_norm)
                            c_logits = c_logits.float()
                            c_feats_n = F.normalize(c_feats.float(), dim=-1)
                        r_feats_n = F.normalize(feats[deg_idx].float(), dim=-1)
                        mode_w = torch.where(mb[deg_idx] == 2, torch.tensor(1.0, device=device), torch.tensor(0.65, device=device))
                        feat_loss = FEAT_ALIGN_WEIGHT * (((1.0 - torch.sum(r_feats_n * c_feats_n, dim=-1)) * mode_w).sum() / mode_w.sum().clamp_min(1.0))
                        y_deg = yb_hard[deg_idx]
                        cm = (((y_deg > 0.5) & (c_logits > 1.5)) | ((y_deg < 0.5) & (c_logits < -1.5))).float() * mode_w
                        cons_loss = LOGIT_CONS_WEIGHT * (
                            (F.smooth_l1_loss(logits[deg_idx].float(), c_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * cm).sum()
                            / cm.sum().clamp_min(1.0)
                        )

                    grl_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if GRL_DOMAIN_WEIGHT > 0.0:
                        grl_idx = torch.nonzero(~cm_mask, as_tuple=False).squeeze(-1)
                        if grl_idx.numel() > 0:
                            dom_logits = domain_disc(grad_reverse(feats[grl_idx].float(), 1.0))
                            grl_loss = GRL_DOMAIN_WEIGHT * F.cross_entropy(dom_logits, mb[grl_idx].long())

                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
                    if L2SP_LAMBDA > 0.0:
                        for name, p in model.named_parameters():
                            if p.requires_grad and p.ndim > 1:
                                l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                        l2sp = 0.5 * L2SP_LAMBDA * l2sp

                    loss = (bce + auc_loss + dense_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp) / float(grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if record_stats:
                    s_bce += float(bce.item()) / float(grad_accum)
                    s_auc += float(auc_loss.item()) / float(grad_accum)
                    s_dense += float(dense_loss.item()) / float(grad_accum)
                    s_dist += float(dist_loss.item()) / float(grad_accum)
                    s_cons += float((feat_loss + cons_loss).item()) / float(grad_accum)

        compute_and_backward(record_stats=True)
        if use_sam:
            grad_scale = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            sq_sum = torch.zeros((), device=device, dtype=torch.float32)
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    g_unscaled = p.grad.float() / max(1e-12, grad_scale)
                    sq_sum = sq_sum + torch.sum(g_unscaled * g_unscaled)
            gnorm = torch.sqrt(sq_sum)
            if torch.isfinite(gnorm) and gnorm > 1e-12:
                scale_sam = SAM_RHO / (float(gnorm.item()) + 1e-12)
                saved_eps = []
                with torch.no_grad():
                    for p in model.parameters():
                        if p.requires_grad and p.grad is not None:
                            e_w = (p.grad.float() / max(1e-12, grad_scale)).to(p.dtype) * scale_sam
                            p.add_(e_w)
                            saved_eps.append((p, e_w))
                optimizer.zero_grad(set_to_none=True)
                compute_and_backward(record_stats=False)
                with torch.no_grad():
                    for p, e_w in saved_eps:
                        p.sub_(e_w)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(decay).add_(p, alpha=1.0 - decay)

        r_bce += s_bce
        r_auc += s_auc
        r_dense += s_dense
        r_dist += s_dist
        r_cons += s_cons
        r_n += 1

        if step % 100 == 0 or step == 1:
            el = time.time() - t_p2
            print(
                f"[p2 step {step:4d}/{TOTAL_STEPS}] lr={lr:.2e} bce={r_bce/r_n:.3f} auc={r_auc/r_n:.3f} "
                f"dense={r_dense/r_n:.3f} dist={r_dist/r_n:.3f} cons={r_cons/r_n:.3f} ({el:.0f}s)",
                flush=True,
            )
            r_bce = r_auc = r_dense = r_dist = r_cons = 0.0
            r_n = 0

        if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
            m_val, raw_val = run_val_lazy(ema_model, return_raw=True)
            pl_s, pl_b = fit_balanced_platt(raw_val["dig_l"], raw_val["dig_y"])
            student_slope, student_intercept = float(pl_s), float(pl_b)
            m_val["platt_s"] = round(student_slope, 6)
            m_val["platt_b"] = round(student_intercept, 6)
            del raw_val
            print(f"[val step={step:4d}] {json.dumps(m_val)}", flush=True)
            history.append({"step": step, "val": m_val})
            ckpt_p = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
            torch.save(ema_model.state_dict(), ckpt_p)
            saved_ckpts.append((step, float(m_val["composite"]), ckpt_p))
            if float(m_val["composite"]) > best_comp:
                best_comp = float(m_val["composite"])
                best_step = step
                best_metrics = dict(m_val)
                torch.save(ema_model.state_dict(), OUT_DIR / f"best_ema_{RUN_TAG}.pt")

    # Top-3 SWA Model Soup vs best single checkpoint
    saved_ckpts.sort(key=lambda x: x[1], reverse=True)
    top_k = saved_ckpts[: min(3, len(saved_ckpts))]
    best_sd = torch.load(OUT_DIR / f"best_ema_{RUN_TAG}.pt", map_location="cpu", weights_only=True)
    winner_name = f"step{best_step}"
    winner_sd = best_sd
    winner_val = best_metrics

    if len(top_k) >= 2:
        soup_sd: dict[str, torch.Tensor] = {}
        for _, _, p in top_k:
            sd = torch.load(p, map_location="cpu", weights_only=True)
            for k, v in sd.items():
                soup_sd[k] = v.float() if k not in soup_sd else soup_sd[k] + v.float()
        for k in soup_sd:
            soup_sd[k] = soup_sd[k] / float(len(top_k))
        ema_model.load_state_dict(soup_sd, strict=True)
        soup_val, soup_raw = run_val_lazy(ema_model, return_raw=True)
        sp_s, sp_b = fit_balanced_platt(soup_raw["dig_l"], soup_raw["dig_y"])
        soup_val["platt_s"] = round(float(sp_s), 6)
        soup_val["platt_b"] = round(float(sp_b), 6)
        del soup_raw
        print(f"[val TOP-{len(top_k)} SWA] {json.dumps(soup_val)}", flush=True)
        history.append({"step": "top3_swa", "val": soup_val})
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
        "mode": "cached_distill",
        "run_tag": RUN_TAG,
        "backbone": BACKBONE_NAME,
        "license": "MIT" if "fb_in22k" in BACKBONE_NAME else "Apache-2.0",
        "gpu": gpu_name,
        "cache_size": cache_size,
        "total_steps": TOTAL_STEPS,
        "duration_seconds": round(time.time() - t0_all, 1),
        "winner": winner_name,
        "winner_val": winner_val,
        "history": history,
        "slop_export": export_info,
    }
    (OUT_DIR / f"{MODEL_ID}.summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SLOP v1 CACHED-DISTILL EXPORT COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    if MODE == "cached_distill":
        run_cached_distill_colab()
        return
    use_hillclimb = MODE == "hillclimb"
    if MODE == "auto":
        try:
            import hillclimb_v5_common  # noqa: F401
            use_hillclimb = True
        except ImportError:
            use_hillclimb = False
    if use_hillclimb:
        run_hillclimb_colab()
    else:
        run_folder_mode()


if __name__ == "__main__":
    main()
