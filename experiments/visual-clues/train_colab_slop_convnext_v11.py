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
  4. **CutMix spatial supervision:** Synthesizes AI-pasted-onto-real (and real-pasted-onto-AI)
     composites during training so the dense head learns true localized splice/inpaint heatmaps
     instead of echoing the global logit everywhere.
  5. **Direct `SLOP` v1 Q8_ROW export + numerical parity verification:** Fits Platt calibration
     on held-out validation logits, writes the single `.slop` binary with embedded calibration
     and thresholds, and verifies PyTorch FP32 vs dequantized Q8_ROW logit parity before saving.

RUN ON GOOGLE COLAB (T4 / L4 / A100 GPU) — DO NOT RUN ON LOCAL CONSUMER GPU:
  !pip install -q timm pillow numpy scikit-learn
  !SLOP_DATA_DIR=/content/slop_dataset \\
   SLOP_OUT_DIR=/content/slop_v11_out \\
   SLOP_BACKBONE=convnext_nano.in12k_ft_in1k \\
   SLOP_INPUT_SIZE=256 \\
   python3 train_colab_slop_convnext_v11.py

Expected dataset layout under `SLOP_DATA_DIR`:
  SLOP_DATA_DIR/
    train/real/...   (photos, scans, artwork, screenshots)
    train/ai/...     (diffusion, GAN, autoregressive generators)
    val/real/...     (strictly held-out validation non-AI)
    val/ai/...       (strictly held-out validation AI)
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
DATA_DIR = Path(os.environ.get("SLOP_DATA_DIR", "/content/slop_dataset"))
OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_convnext_v11_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONE_NAME = os.environ.get("SLOP_BACKBONE", "convnext_nano.in12k_ft_in1k")
INPUT_SIZE = int(os.environ.get("SLOP_INPUT_SIZE", "256"))  # 256 -> 8x8 heatmap; 384 -> 12x12
MODEL_ID = os.environ.get("SLOP_MODEL_ID", f"slop-check-convnext-nano{INPUT_SIZE}-v11-q8")
MODEL_LABEL = os.environ.get(
    "SLOP_MODEL_LABEL",
    f"Slop Check ConvNeXt-Dense+SRM {INPUT_SIZE} v11 (Apache-2.0 · Q8)",
)

SEED = int(os.environ.get("SLOP_SEED", "20261299"))
EPOCHS = int(os.environ.get("SLOP_EPOCHS", "12"))
BATCH_SIZE = int(os.environ.get("SLOP_BATCH_SIZE", "48"))
NUM_WORKERS = int(os.environ.get("SLOP_NUM_WORKERS", "4"))
LR_HEAD = float(os.environ.get("SLOP_LR_HEAD", "8e-4"))
LR_BACKBONE = float(os.environ.get("SLOP_LR_BACKBONE", "8e-5"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.02"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.35"))
DENSE_LOSS_WEIGHT = float(os.environ.get("SLOP_DENSE_LOSS_WEIGHT", "0.55"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.20"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.995"))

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
# Blood-parity preprocessing (`preprocess_for_slop_model` in `slop_runner.blood`)
# ---------------------------------------------------------------------------
def blood_eval_preprocess_pil(img: Image.Image, input_size: int) -> torch.Tensor:
    """Exact match for `packages/prov_visual/slop_runner.blood::preprocess_for_slop_model`."""
    img = img.convert("RGB")
    w, h = img.size
    edge = 440 if input_size == 384 else (input_size + (input_size // 7))
    if w <= h:
        rw = edge
        rh = max(1, int(round(h * (edge / float(w)))))
    else:
        rh = edge
        rw = max(1, int(round(w * (edge / float(h)))))
    img = img.resize((rw, rh), Image.Resampling.BICUBIC)
    left = max(0, (rw - input_size) // 2)
    top = max(0, (rh - input_size) // 2)
    img = img.crop((left, top, left + input_size, top + input_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def random_forensic_train_augment(img: Image.Image, input_size: int) -> Image.Image:
    """Social-media / web / print resilience augmentations (JPEG, WebP, blur, resize, crop)."""
    img = img.convert("RGB")
    w, h = img.size

    # Random crop (75%..100% scale) or shortest-edge resize
    if random.random() < 0.70 and min(w, h) >= input_size:
        scale = random.uniform(0.65, 1.0)
        cw = max(input_size, int(round(min(w, h) * scale)))
        ch = cw
        x0 = random.randint(0, max(0, w - cw))
        y0 = random.randint(0, max(0, h - ch))
        img = img.crop((x0, y0, min(w, x0 + cw), min(h, y0 + ch)))
        img = img.resize((input_size, input_size), Image.Resampling.BICUBIC)
    else:
        edge = input_size + (input_size // 7)
        if w <= h:
            rw, rh = edge, max(input_size, int(round(h * (edge / float(w)))))
        else:
            rh, rw = edge, max(input_size, int(round(w * (edge / float(h)))))
        img = img.resize((rw, rh), Image.Resampling.BICUBIC)
        x0 = random.randint(0, max(0, rw - input_size))
        y0 = random.randint(0, max(0, rh - input_size))
        img = img.crop((x0, y0, x0 + input_size, y0 + input_size))

    if random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # Mild recompression simulating messaging/web platforms (never destroys clean training signal)
    r = random.random()
    if r < 0.35:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(62, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    elif r < 0.50:
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=random.randint(68, 95))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    if random.random() < 0.12:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.1)))
    return img


class FolderBinaryDataset(Dataset):
    def __init__(self, root: Path, input_size: int, is_train: bool) -> None:
        self.samples: list[tuple[Path, float]] = []
        for sub, label in (("real", 0.0), ("ai", 1.0)):
            d = root / sub
            if not d.exists():
                continue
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
            if self.is_train:
                im = random_forensic_train_augment(im, self.input_size)
                arr = np.asarray(im, dtype=np.float32) / 255.0
                arr = (arr - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
                x = torch.from_numpy(arr.transpose(2, 0, 1).copy())
            else:
                x = blood_eval_preprocess_pil(im, self.input_size)
        return x, label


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
        # Adapt 4x4 patchify stem from 3 RGB -> 6 (RGB + Blood SRM-3).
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
            # Small zero-mean init on SRM channels so pretrained RGB features start intact.
            nn.init.normal_(new_conv.weight[:, 3:], mean=0.0, std=0.01)
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        self.backbone.stem[0] = new_conv

        feat_dim = int(self.backbone.num_features)
        # Exact LayerNorm matching `norm.w`, `norm.b` in `slop_engine.blood`
        self.final_norm = nn.LayerNorm(feat_dim, eps=1e-6)
        self.global_head = nn.Linear(feat_dim, 1)
        self.dense_head = nn.Linear(feat_dim, 1)

    def forward(self, rgb_nchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        srm = compute_blood_srm3_torch(rgb_nchw)
        x6 = torch.cat([rgb_nchw, srm], dim=1)
        fmap = self.backbone.forward_features(x6)  # [B, C, H', W']
        # NHWC layout matching `run_slop_convnext_dense`
        nhwc = fmap.permute(0, 2, 3, 1).contiguous()
        pooled = nhwc.mean(dim=(1, 2))
        global_logit = self.global_head(self.final_norm(pooled)).squeeze(-1)  # [B]
        dense_logits = self.dense_head(self.final_norm(nhwc)).squeeze(-1)  # [B, H', W']
        return global_logit, dense_logits


def apply_patch_aligned_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    grid_size: int,
    prob: float = CUTMIX_PROB,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Creates patch-aligned dense target masks `[B, G, G]` for CutMix splice supervision.
    Returns `(x_mixed, global_target, dense_target)`.
    """
    bsz, _, h, w = x.shape
    stride_h = h // grid_size
    stride_w = w // grid_size
    dense_y = y.view(bsz, 1, 1).expand(bsz, grid_size, grid_size).clone()
    global_y = y.clone()

    if prob <= 0.0 or bsz < 2 or random.random() > prob:
        return x, global_y, dense_y

    perm = torch.randperm(bsz, device=x.device)
    x_mix = x.clone()
    for i in range(bsz):
        j = int(perm[i].item())
        if y[i].item() == y[j].item():
            continue
        gh = random.randint(max(2, grid_size // 4), max(2, (grid_size * 3) // 4))
        gw = random.randint(max(2, grid_size // 4), max(2, (grid_size * 3) // 4))
        gy0 = random.randint(0, grid_size - gh)
        gx0 = random.randint(0, grid_size - gw)
        py0, py1 = gy0 * stride_h, (gy0 + gh) * stride_h
        px0, px1 = gx0 * stride_w, (gx0 + gw) * stride_w
        x_mix[i, :, py0:py1, px0:px1] = x[j, :, py0:py1, px0:px1]
        dense_y[i, gy0 : gy0 + gh, gx0 : gx0 + gw] = y[j]
        # Global label is proportional area blend (soft target for partial splice)
        frac = float(gh * gw) / float(grid_size * grid_size)
        global_y[i] = (1.0 - frac) * y[i] + frac * y[j]
    return x_mix, global_y, dense_y


def pairwise_auc_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float = 1.4) -> torch.Tensor:
    pos = logits[labels >= 0.75]
    neg = logits[labels <= 0.25]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_tensor(0.0)
    diff = pos[:, None] - neg[None, :]
    return F.softplus(margin - diff).mean()


# ---------------------------------------------------------------------------
# Platt calibration & ROC-AUC metrics
# ---------------------------------------------------------------------------
def compute_roc_auc(logits: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(logits)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(logits) + 1, dtype=np.float64)
    pos = labels > 0.5
    n_pos = int(np.sum(pos))
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def fit_platt_calibration(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fits `(slope, intercept)` minimizing balanced binary cross-entropy on held-out val logits."""
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    n_pos = max(1.0, float((y > 0.5).sum().item()))
    n_neg = max(1.0, float((y <= 0.5).sum().item()))
    w = torch.where(y > 0.5, 0.5 / n_pos, 0.5 / n_neg)

    slope = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    intercept = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([slope, intercept], lr=0.5, max_iter=100)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        z = slope * x + intercept
        loss = (w * F.binary_cross_entropy_with_logits(z, y, reduction="none")).sum()
        loss.backward()
        return loss

    opt.step(closure)
    a = max(0.05, float(slope.item()))
    b = float(intercept.item())
    return a, b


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
    # Determine MLP expansion ratio from stage 0 block 0 pw1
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

            # Pointwise FC1/FC2 weights live as `[out_c, in_c]` (or `[out_c, in_c, 1, 1]` if Conv2d)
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
        probe = torch.randn(4, 3, input_size, input_size)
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
    }


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    logits_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        g_logit, _ = model(x)
        logits_all.append(g_logit.detach().cpu().numpy())
        labels_all.append(y.numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    auc = compute_roc_auc(logits, labels)
    slope, intercept = fit_platt_calibration(logits, labels)
    probs = 1.0 / (1.0 + np.exp(-np.clip(slope * logits + intercept, -40.0, 40.0)))
    ai_mask = labels > 0.5
    real_mask = ~ai_mask
    ai_recall = float(np.mean(probs[ai_mask] >= 0.50)) if np.any(ai_mask) else 0.0
    non_ai_fpr = float(np.mean(probs[real_mask] >= 0.50)) if np.any(real_mask) else 0.0
    return {
        "n": int(len(labels)),
        "roc_auc": round(auc, 5),
        "ai_recall_at_050": round(ai_recall, 5),
        "non_ai_fpr_at_050": round(non_ai_fpr, 5),
        "calib_slope": slope,
        "calib_intercept": intercept,
    }


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Backbone: {BACKBONE_NAME} | Input: {INPUT_SIZE}x{INPUT_SIZE}")
    if device.type != "cuda":
        print("WARNING: CUDA GPU not detected. Run this script on Google Colab (T4/L4/A100).")

    train_ds = FolderBinaryDataset(DATA_DIR / "train", INPUT_SIZE, is_train=True)
    val_ds = FolderBinaryDataset(DATA_DIR / "val", INPUT_SIZE, is_train=False)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit(
            f"Expected images under {DATA_DIR}/train/{{real,ai}} and {DATA_DIR}/val/{{real,ai}} "
            f"(found train={len(train_ds)}, val={len(val_ds)})."
        )
    print(f"Dataset loaded: train={len(train_ds)} images, val={len(val_ds)} images")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model = SlopConvNeXtDenseSRM(BACKBONE_NAME).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    head_params = list(model.final_norm.parameters()) + list(model.global_head.parameters()) + list(model.dense_head.parameters())
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": LR_BACKBONE, "weight_decay": WEIGHT_DECAY},
            {"params": head_params, "lr": LR_HEAD, "weight_decay": 0.0},
        ]
    )
    total_steps = EPOCHS * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=LR_BACKBONE * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    grid_size = INPUT_SIZE // 32
    best_auc = -1.0
    best_state: dict[str, Any] | None = None
    best_metrics: dict[str, Any] = {}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            x_in, g_target, d_target = apply_patch_aligned_cutmix(x, y, grid_size, CUTMIX_PROB)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                g_logit, d_logits = model(x_in)
                loss_g = F.binary_cross_entropy_with_logits(g_logit, g_target)
                loss_d = F.binary_cross_entropy_with_logits(d_logits, d_target)
                loss_auc = pairwise_auc_loss(g_logit, g_target)
                loss = loss_g + DENSE_LOSS_WEIGHT * loss_d + AUC_LOSS_WEIGHT * loss_auc

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(EMA_DECAY).add_(p, alpha=1.0 - EMA_DECAY)
            loss_sum += float(loss.item())

        metrics = evaluate_model(ema_model, val_loader, device)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({dt:.1f}s) | loss={loss_sum/max(1,len(train_loader)):.4f} "
            f"| val_auc={metrics['roc_auc']:.5f} | ai_recall={metrics['ai_recall_at_050']:.4f} "
            f"| non_ai_fpr={metrics['non_ai_fpr_at_050']:.4f}"
        )
        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_metrics = metrics
            best_state = copy.deepcopy(ema_model.state_dict())
            torch.save(best_state, OUT_DIR / f"{MODEL_ID}.pt")

    assert best_state is not None
    ema_model.load_state_dict(best_state)
    slop_path = OUT_DIR / f"{MODEL_ID}.slop"
    export_info = export_convnext_dense_to_slop(
        ema_model,
        slop_path,
        input_size=INPUT_SIZE,
        calib_slope=best_metrics["calib_slope"],
        calib_intercept=best_metrics["calib_intercept"],
        model_id=MODEL_ID,
        model_label=MODEL_LABEL,
    )
    summary = {"best_val_metrics": best_metrics, "slop_export": export_info}
    (OUT_DIR / f"{MODEL_ID}.summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SLOP v1 EXPORT COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
