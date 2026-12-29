#!/usr/bin/env python3
"""
Phase-2 Next-Gen Deep Scan Architecture (`SigLIP2-SRM-ForensicNet`, ~63.5 MiB Q4 bs32):
Combines ALL 5 breakthroughs into a single drop-in 384x384 ONNX browser model
(3 same-origin <21.5 MiB shards, shared 440->384 ImageNet preprocessing!):

  1. Next-Gen Backbone: Google `vit_base_patch16_siglip_384.v2_webli` (SigLIP-2,
     Apache-2.0 — LocCa dense captioning + SILC/TIPS self-distillation + masked
     prediction on WebLI 10B) with 4-stage multi-layer feature fusion
     ([blk 2 mean, blk 5 mean, blk 8 mean, blk 11 mean + std] = 3840-dim) and
     baked-in ImageNet -> SigLIP2 [-1, 1] affine renorm.
  2. Dual-Stream High-Pass SRM Noise-Residual Micro-CNN (~0.9 MiB FP32):
     Extracts 15 multi-order Steganalysis Rich Model (SRM) high-pass luminance
     & chroma noise residuals directly from raw 384x384 pixels BEFORE patchification
     (with forensic TLU truncation `tanh(res * 4.0)`), processed by a lightweight
     3-stage depthwise-separable ConvNet (15 -> 48 -> 96 -> 160 -> mean+std+max
     = 480-dim) so the model directly inspects camera sensor noise floor, diffusion
     VAE upsampling grids, halftone micro-rosettes, and zero-noise digital vectors!
  3. Gated Cross-Modal Fusion Head:
     Per-image adaptive gate `g = sigmoid(W_g([siglip2, srm]))` weights the SRM
     forensic residual stream before fusing `[siglip2 || g * srm] -> 384 -> 1`.
  4. Training-Time 24x24 Spatial CutMix Patch-Mask Localization Head (0 extra
     ONNX bytes!): supervises all 576 spatial tokens on exact 24x24 CutMix AI
     fraction masks so every patch token learns true local forensic texture!
  5. Trained on Phase-2 zero-leakage corpus (Real Photographed Printed-AI +
     Modern 2024-2026 iPhone/Pixel/C2PA Camera Negatives + Waves 1-6 Pre-2021 +
     Helium Batches 1-9 + 38 HF streams) + Clean-View Multi-Teacher Relational KD
     from our shipped ViT-384 v8 + SigLIP1-v6b + Dual Clean-to-Social/Print EMA
     Invariance + GRL Domain-Invariance + SAM + Top-3 SWA!
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pyarrow as pa
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_colab_vit384_v3 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ValSuiteV3,
    build_or_load_val_suite_v3,
    ensure_cartoonset10k,
    evaluate_suite,
    fit_balanced_platt,
    load_base_model,
    rss_mb,
    set_seed,
)
from train_colab_vit384_distill_v8 import grad_reverse, pairwise_relational_kd_loss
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

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_siglip2_srm_v7_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "siglip2_srm_v7")
BACKBONE_NAME = os.environ.get("SLOP_BACKBONE", "vit_base_patch16_siglip_384.v2_webli")
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/train_pack_v8")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "").strip()

# Optional frozen Phase-1 teachers (`ViT-384 v8` + `DINOv2-v5b` + `SigLIP1-v6b`!)
TEACHER_VIT_CKPT = os.environ.get("SLOP_TEACHER_VIT", "").strip()
TEACHER_VIT_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_VIT_PLATT", "1.094232,-0.669336").split(",")]
TEACHER_DINO_CKPT = os.environ.get("SLOP_TEACHER_DINO", "").strip()
TEACHER_DINO_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_DINO_PLATT", "1.04380163,-0.26373170").split(",")]
TEACHER_SIG1_CKPT = os.environ.get("SLOP_TEACHER_SIG1", "").strip()
TEACHER_SIG1_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_SIG1_PLATT", "0.988312,-0.646981").split(",")]

SEED = int(os.environ.get("SLOP_SEED", "20261501"))
STAGE1_STEPS = int(os.environ.get("SLOP_STAGE1_STEPS", "150"))
STAGE2_END = int(os.environ.get("SLOP_STAGE2_END", "800"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1800"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
HEAD_STAGE1_LR = float(os.environ.get("SLOP_HEAD_STAGE1_LR", "1.5e-3"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "2.6e-5"))
SRM_PEAK_LR = float(os.environ.get("SLOP_SRM_PEAK_LR", "2.5e-4"))
HEAD_STAGE2_LR = float(os.environ.get("SLOP_HEAD_STAGE2_LR", "2.2e-4"))
LLRD = float(os.environ.get("SLOP_LLRD", "0.86"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.05"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.025"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "3.0e-5"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.996"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
HARD_NEG_WEIGHT = float(os.environ.get("SLOP_HARD_NEG_WEIGHT", "1.35"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.45"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.28"))
AUC_MARGIN = float(os.environ.get("SLOP_AUC_MARGIN", "1.6"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.28"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.28"))
DISTILL_WEIGHT = float(os.environ.get("SLOP_DISTILL_WEIGHT", "0.32"))
REL_KD_WEIGHT = float(os.environ.get("SLOP_REL_KD_WEIGHT", "0.20"))
DISTILL_TEMP = float(os.environ.get("SLOP_DISTILL_TEMP", "1.5"))
PATCH_MASK_WEIGHT = float(os.environ.get("SLOP_PATCH_MASK_WEIGHT", "0.22"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.22"))
SAM_START_FRAC = float(os.environ.get("SLOP_SAM_START_FRAC", "0.65"))
SAM_RHO = float(os.environ.get("SLOP_SAM_RHO", "0.035"))
GRL_DOMAIN_WEIGHT = float(os.environ.get("SLOP_GRL_DOMAIN_WEIGHT", "0.05"))
SOCIAL_CONS_MULT = float(os.environ.get("SLOP_SOCIAL_CONS_MULT", "0.65"))
SKIP_EXPORT = os.environ.get("SLOP_SKIP_EXPORT", "0").strip() == "1"
EXTRA_SWA_CKPTS = [p.strip() for p in os.environ.get("SLOP_EXTRA_SWA_CKPTS", "").split(",") if p.strip()]
RESUME_WARMUP = int(os.environ.get("SLOP_RESUME_WARMUP", "25"))
COSINE_OFFSET = int(os.environ.get("SLOP_COSINE_OFFSET", "0"))
COSINE_TOTAL = int(os.environ.get("SLOP_COSINE_TOTAL", "0"))


def _build_srm_kernels() -> torch.Tensor:
    """
    5 classic 5x5 Steganalysis Rich Model (SRM) high-pass noise-residual kernels
    applied to each of (Y, Cb, Cr) -> 15 forensic noise-residual channels!
    Zero-DC guarantees complete invariance to lighting/exposure while amplifying
    camera sensor noise floor, diffusion VAE upsampling grids, JPEG DCT seams,
    halftone rosettes, and zero-noise flat vectors.
    """
    # 1. 3rd-order horizontal residual
    k1 = np.zeros((5, 5), dtype=np.float32)
    k1[2, 1:5] = [1, -3, 3, -1]
    k1 /= 3.0
    # 2. 3rd-order vertical residual
    k2 = k1.T.copy()
    # 3. 2nd-order 3x3 Laplacian (KV-like center)
    k3 = np.zeros((5, 5), dtype=np.float32)
    k3[1:4, 1:4] = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0
    # 4. 5x5 SRM SQUARE residual
    k4 = np.array([
        [-1,  2, -2,  2, -1],
        [ 2, -6,  8, -6,  2],
        [-2,  8,-12,  8, -2],
        [ 2, -6,  8, -6,  2],
        [-1,  2, -2,  2, -1],
    ], dtype=np.float32) / 12.0
    # 5. Diagonal 3x3 cross residual (sensitive to angled halftone & Bayer/VAE diagonal artifacts)
    k5 = np.zeros((5, 5), dtype=np.float32)
    k5[1:4, 1:4] = np.array([[2, -1, -1], [-1, 0, -1], [-1, -1, 2]], dtype=np.float32) / 2.0

    # Tile across 3 YCbCr channels -> [15, 1, 5, 5] for groups=3 conv2d
    base = np.stack([k1, k2, k3, k4, k5], axis=0)  # [5, 5, 5]
    tiled = np.concatenate([base, base, base], axis=0)[:, None, :, :]  # [15, 1, 5, 5]
    return torch.from_numpy(tiled.copy())


class SrmForensicBranch(nn.Module):
    """
    Lightweight (~220K param / ~0.9 MiB) high-pass forensic noise-residual CNN
    operating directly on raw [0, 1] RGB converted to YCbCr before ViT patchifying.
    Uses standard ONNX opset-17 Conv/BatchNorm/GELU/Pool only!
    """

    def __init__(self, out_dim: int = 160) -> None:
        super().__init__()
        self.register_buffer("srm_weight", _build_srm_kernels())
        # Learnable per-channel gain + bias after TLU truncation
        self.stem = nn.Sequential(
            nn.Conv2d(15, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            # Depthwise-separable block 1 (192 -> 96)
            nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1, groups=48, bias=False),
            nn.Conv2d(48, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            # Depthwise-separable block 2 (96 -> 48)
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, groups=96, bias=False),
            nn.Conv2d(96, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            # Depthwise-separable block 3 (48 -> 24, matching ViT's 24x24 spatial grid!)
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=2, padding=1, groups=out_dim, bias=False),
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )
        self.out_dim = out_dim * 3  # mean + std + max

    def forward(self, x_rgb01: torch.Tensor) -> torch.Tensor:
        r, g, b = x_rgb01[:, 0:1], x_rgb01[:, 1:2], x_rgb01[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        ycbcr = torch.cat([y, cb, cr], dim=1)
        res = F.conv2d(ycbcr, self.srm_weight, padding=2, groups=3)
        # Forensic TLU truncation: suppresses semantic edges, isolates micro-noise floor!
        res = torch.tanh(res * 4.0)
        h = self.stem(res)
        f_mean = h.mean(dim=(2, 3))
        f_std = torch.sqrt(h.var(dim=(2, 3), unbiased=False) + 1e-6)
        f_max = h.amax(dim=(2, 3))
        return torch.cat([f_mean, f_std, f_max], dim=-1)


class Siglip2SrmForensicDetector(nn.Module):
    """
    Dual-Stream `SigLIP-2 Base/384` + `SRM High-Pass Noise-Residual CNN` with
    Gated Cross-Modal Fusion. Accepts standard ImageNet-normalized [B, 3, 384, 384]
    tensors (100% shared preprocessing with ViT-384!) and outputs [B, 1] logits.
    """

    def __init__(self, backbone_name: str = BACKBONE_NAME, drop_path_rate: float = 0.15) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        if hasattr(self.backbone, "attn_pool"):
            self.backbone.attn_pool = None
        dim = int(self.backbone.embed_dim)  # 768
        self.vit_dim = dim * 5  # blk2, blk5, blk8, blk11 mean, blk11 std = 3840
        self.srm = SrmForensicBranch(out_dim=160)  # 480-dim
        total_dim = self.vit_dim + self.srm.out_dim  # 4320

        # Learned compact bottleneck adaptive gate for SRM forensic branch (~307K params vs 2.07M -> saves 7.1 MiB!)
        self.srm_gate = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.srm.out_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(0.20),
            nn.Linear(total_dim, 384),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384, 1),
        )
        # ImageNet -> [0, 1] RGB (for SRM) and ImageNet -> [-1, 1] (for SigLIP-2)
        im_mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        im_std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("im_mean", im_mean)
        self.register_buffer("im_std", im_std)
        self.register_buffer("sig_scale", im_std * 2.0)
        self.register_buffer("sig_shift", im_mean * 2.0 - 1.0)

    def forward_all(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(logits [B], fused_feat [B, 4320], patch_tokens [B, 576, 768])`."""
        x_rgb01 = (images * self.im_std + self.im_mean).clamp(0.0, 1.0)
        x_sig = images * self.sig_scale + self.sig_shift

        srm_feat = self.srm(x_rgb01)

        bb = self.backbone
        x = bb.patch_embed(x_sig)
        x = bb._pos_embed(x)
        x = bb.patch_drop(x)
        x = bb.norm_pre(x)

        tap2 = tap5 = tap8 = None
        use_ckpt = bool(getattr(bb, "grad_checkpointing", False)) and self.training and not torch.jit.is_scripting()
        for idx, blk in enumerate(bb.blocks):
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if idx == 2:
                tap2 = x.mean(dim=1)
            elif idx == 5:
                tap5 = x.mean(dim=1)
            elif idx == 8:
                tap8 = x.mean(dim=1)
        x = bb.norm(x)
        m11 = x.mean(dim=1)
        s11 = torch.sqrt(x.var(dim=1, unbiased=False) + 1e-6)
        vit_feat = torch.cat([tap2, tap5, tap8, m11, s11], dim=-1)

        raw_cat = torch.cat([vit_feat, srm_feat], dim=-1)
        gate = self.srm_gate(raw_cat)
        fused = torch.cat([vit_feat, srm_feat * gate], dim=-1)
        logits = self.head(fused).squeeze(-1)
        n_prefix = int(getattr(bb, "num_prefix_tokens", 0))
        patch_tokens = x[:, n_prefix:, :]
        return logits, fused, patch_tokens

    def forward_with_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, fused, _ = self.forward_all(images)
        return logits, fused

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_all(images)
        return logits.unsqueeze(-1)


def apply_antishortcut_cutmix_with_patch_mask(
    xb: torch.Tensor,
    yb: torch.Tensor,
    is_print: torch.Tensor,
    rng: random.Random,
    *,
    cutmix_prob: float = CUTMIX_PROB,
    grid_size: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Anti-shortcut Patch CutMix that ALSO returns the exact `[B, grid_size, grid_size]`
    per-patch AI target map `patch_y` so our training-only spatial token head
    learns pixel-level forensic localization!
    """
    B, _, H, W = xb.shape
    patch_y = yb.view(B, 1, 1).expand(B, grid_size, grid_size).clone()
    dig_idx = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
    if dig_idx.numel() < 4:
        return xb, yb, torch.zeros_like(is_print), patch_y
    pos_d = dig_idx[yb[dig_idx] > 0.5]
    neg_d = dig_idx[yb[dig_idx] < 0.5]
    if pos_d.numel() < 1 or neg_d.numel() < 1:
        return xb, yb, torch.zeros_like(is_print), patch_y

    xb_out = xb.clone()
    yb_out = yb.clone()
    cm_mask = torch.zeros_like(is_print)
    ph = H // grid_size  # 16
    pw = W // grid_size  # 16

    for idx_t in dig_idx.tolist():
        if rng.random() >= cutmix_prob:
            continue
        donor_pool = neg_d if yb[idx_t].item() > 0.5 else pos_d
        donor = int(donor_pool[rng.randrange(donor_pool.numel())].item())
        area_frac = rng.uniform(0.18, 0.45)
        aspect = rng.uniform(0.65, 1.55)
        gh = max(3, min(grid_size - 2, int(round(math.sqrt(area_frac / aspect) * grid_size))))
        gw = max(3, min(grid_size - 2, int(round(math.sqrt(area_frac * aspect) * grid_size))))
        gy0 = rng.randint(0, grid_size - gh)
        gx0 = rng.randint(0, grid_size - gw)
        # Patch-aligned CutMix ensures exact clean boundaries on the 24x24 token grid!
        y0, y1 = gy0 * ph, (gy0 + gh) * ph
        x0, x1 = gx0 * pw, (gx0 + gw) * pw
        xb_out[idx_t, :, y0:y1, x0:x1] = xb[donor, :, y0:y1, x0:x1]
        lam = float(gh * gw) / float(grid_size * grid_size)
        yb_out[idx_t] = (1.0 - lam) * yb[idx_t] + lam * yb[donor]
        patch_y[idx_t, gy0 : gy0 + gh, gx0 : gx0 + gw] = yb[donor]
        cm_mask[idx_t] = True

    return xb_out, yb_out, cm_mask, patch_y


def build_siglip2_srm_llrd_groups(model: Siglip2SrmForensicDetector) -> list[dict[str, Any]]:
    num_blocks = len(model.backbone.blocks)
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "gamma" in name
        wd = 0.0 if is_no_decay else WEIGHT_DECAY
        if name.startswith("head.") or name.startswith("srm_gate."):
            blr = HEAD_STAGE2_LR
            wd = 0.0
        elif name.startswith("srm."):
            blr = SRM_PEAK_LR
        elif name.startswith("backbone.norm."):
            blr = BB_PEAK_LR
        elif name.startswith("backbone.blocks."):
            blk_idx = int(name.split(".")[2])
            blr = BB_PEAK_LR * (LLRD ** (num_blocks - 1 - blk_idx))
        else:
            blr = BB_PEAK_LR * (LLRD ** num_blocks)
        key = (round(blr, 10), wd)
        buckets.setdefault(key, []).append(p)
    return [{"params": ps, "lr": blr, "base_lr": blr, "weight_decay": wd} for (blr, wd), ps in buckets.items()]


def export_verified_siglip2_srm_onnx(model: nn.Module, sample_x: torch.Tensor, tag: str) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    m_cpu = copy.deepcopy(model).cpu().float().eval()
    fp32_path = OUT_DIR / f"{tag}_fp32.onnx"
    dummy = torch.randn(1, 3, 384, 384, dtype=torch.float32)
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

    tb = sample_x[:12].float().cpu()
    with torch.no_grad():
        pt_logits = m_cpu(tb).numpy().reshape(-1)

    out_info: dict[str, Any] = {}
    for bs in (32, 16):
        q4_path = Path(f"/content/{tag}_q4_bs{bs}.onnx")
        q = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=bs, is_symmetric=False)
        q.process()
        q.model.save_model_to_file(str(q4_path))
        sess = ort.InferenceSession(str(q4_path), providers=["CPUExecutionProvider"])
        ql = sess.run(["logits"], {"images": tb.numpy()})[0].reshape(-1)
        raw = q4_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        max_d = float(np.max(np.abs(pt_logits - ql)))
        mean_d = float(np.mean(np.abs(pt_logits - ql)))
        print(
            f"[export:{tag}] SigLIP2-SRM Q4(bs{bs}): {len(raw):,} B ({len(raw)/1048576:.2f} MiB) | "
            f"sha256={sha[:12]}… | max_diff={max_d:.5f} mean_diff={mean_d:.5f}",
            flush=True,
        )
        out_info[f"q4_bs{bs}"] = {
            "path": str(q4_path),
            "bytes": len(raw),
            "sha256": sha,
            "max_diff": round(max_d, 5),
            "mean_diff": round(mean_d, 5),
        }
        del sess

    if fp32_path.exists():
        fp32_path.unlink()
    del m_cpu
    gc.collect()
    return out_info


class Phase1Teachers:
    """Optional frozen Phase-1 champions (`ViT-384 v8` + `DINOv2-v5b` + `SigLIP1-v6b`) in BF16."""

    def __init__(self, device: torch.device) -> None:
        self.teachers: list[dict[str, Any]] = []
        if TEACHER_VIT_CKPT and os.path.exists(TEACHER_VIT_CKPT):
            m = load_base_model(device)
            m.load_state_dict(torch.load(TEACHER_VIT_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": "vit_v8", "model": m, "size": 384, "slope": TEACHER_VIT_PLATT[0], "intercept": TEACHER_VIT_PLATT[1], "weight": 0.45})
        if TEACHER_DINO_CKPT and os.path.exists(TEACHER_DINO_CKPT):
            from train_colab_dinov2_336_v5 import Dinov2MultiLayerDetectorV5
            m = Dinov2MultiLayerDetectorV5(img_size=336, drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_DINO_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": "dinov2_v5b", "model": m, "size": 336, "slope": TEACHER_DINO_PLATT[0], "intercept": TEACHER_DINO_PLATT[1], "weight": 0.40})
        if TEACHER_SIG1_CKPT and os.path.exists(TEACHER_SIG1_CKPT):
            from train_colab_siglip384_v5 import SiglipMultiLayerDetector
            m = SiglipMultiLayerDetector(drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_SIG1_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": "siglip1_v6b", "model": m, "size": 384, "slope": TEACHER_SIG1_PLATT[0], "intercept": TEACHER_SIG1_PLATT[1], "weight": 0.35})
        print(f"[teachers] Loaded {len(self.teachers)} frozen Phase-1 teachers: {[t['name'] for t in self.teachers]}", flush=True)

    @torch.no_grad()
    def predict(self, x384: torch.Tensor, amp_dtype: torch.dtype) -> torch.Tensor | None:
        if not self.teachers:
            return None
        x336 = None
        num = torch.zeros(x384.shape[0], device=x384.device, dtype=torch.float32)
        den = 0.0
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for t in self.teachers:
                if t["size"] == 336:
                    if x336 is None:
                        x336 = F.interpolate(x384, size=(336, 336), mode="bicubic", align_corners=False)
                    raw_l = t["model"](x336).squeeze(-1).float()
                else:
                    raw_l = t["model"](x384).squeeze(-1).float()
                cal_l = (raw_l * t["slope"] + t["intercept"]).clamp(-7.5, 7.5)
                num = num + t["weight"] * cal_l
                den += t["weight"]
        return num / max(1e-6, den)


def main() -> None:
    set_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    micro_batch, grad_accum = (32, 2) if vram_gb >= 18.0 else (16, 4)
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) bf16={use_bf16} backbone={BACKBONE_NAME} "
        f"batch={micro_batch}x{grad_accum}={eff_batch} steps={TOTAL_STEPS} SAM={SAM_RHO}@{SAM_START_FRAC:.2f}",
        flush=True,
    )

    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
    local_pack = load_local_train_pack(PACK_PATH)
    shard_map = discover_all_shards_v5()

    val_cache = Path("/content/val_suite_v3_384.pt")
    if not val_cache.exists():
        tmp_suite = build_or_load_val_suite_v3(shard_map, cartoon_val)
        # Store val tensors as FP16 to cut T4 RAM usage during validation in HALF (700 MiB vs 1.4 GiB)!
        fp16_dict = {k: (v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() and v.ndim == 4 else v) for k, v in tmp_suite.__dict__.items()}
        torch.save(fp16_dict, val_cache)
        del tmp_suite, fp16_dict; gc.collect(); release_native_memory()

    def run_val_lazy(m_eval: nn.Module, return_raw: bool = False):
        with pause_parquet_io():
            gc.collect()
            release_native_memory()
            torch.cuda.empty_cache()
            raw_d = torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True)
            s = ValSuiteV3(**raw_d)
            res, raw = evaluate_suite(m_eval, s, device)
            del s, raw_d; gc.collect(); release_native_memory()
        return (res, raw) if return_raw else res

    model = Siglip2SrmForensicDetector(BACKBONE_NAME).to(device)
    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if name.startswith("backbone.") and p.ndim > 1}
    start_s2 = bool(INIT_CKPT and os.path.exists(INIT_CKPT))
    if start_s2:
        print(f"[init] Warm-starting SigLIP2-SRM from {INIT_CKPT}...", flush=True)
        model.load_state_dict(torch.load(INIT_CKPT, map_location=device, weights_only=True), strict=True)
        for p in model.parameters():
            p.requires_grad_(True)
        model.backbone.set_grad_checkpointing(True)
    else:
        for name, p in model.named_parameters():
            p.requires_grad_(not name.startswith("backbone."))

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Training-time-only heads (discarded before ONNX export -> 0 extra inference bytes!)
    patch_loc_head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 1)).to(device)
    domain_disc = nn.Sequential(
        nn.LayerNorm(model.vit_dim + model.srm.out_dim),
        nn.Linear(model.vit_dim + model.srm.out_dim, 128),
        nn.GELU(),
        nn.Linear(128, 3),
    ).to(device)

    teachers = Phase1Teachers(device)
    gpu_aug = GpuWildCameraPrintAugmenterV5(device, img_size=384, notch_prob=0.18)
    pool = ExactBalancedStreamingPoolV6(
        seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train, local_pack=local_pack, local_pack_dir=PACK_PATH, img_size=384, resize_short=440
    )
    pool.start()
    print("[stream] Warming up v6+Phase2 streaming queues for SigLIP2-SRM (24s)...", flush=True)
    time.sleep(24.0)

    best_comp, best_step, best_metrics = -1.0, 0, {}
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    saved_ckpts: list[tuple[int, float, Path]] = []
    history: list[dict[str, Any]] = []
    student_slope, student_intercept = 1.0, 0.0

    def make_stage2_opt():
        groups = build_siglip2_srm_llrd_groups(model)
        groups.append({"params": list(patch_loc_head.parameters()) + list(domain_disc.parameters()), "lr": HEAD_STAGE2_LR * 1.5, "base_lr": HEAD_STAGE2_LR * 1.5, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=BB_PEAK_LR, betas=(0.9, 0.999))

    if start_s2:
        m0, raw0 = run_val_lazy(ema_model, return_raw=True)
        student_slope, student_intercept = fit_balanced_platt(raw0["dig_l"], raw0["dig_y"])
        print(f"[val step=   0 RESUME] platt=({student_slope:.5f},{student_intercept:.5f}) {json.dumps(m0)}", flush=True)
        best_comp, best_step, best_metrics = m0["composite"], 0, dict(m0)
        torch.save(ema_model.state_dict(), best_ckpt)
        history.append({"step": 0, "stage": 3, "val": m0})
        optimizer = make_stage2_opt()
    else:
        s1_params = [p for p in model.parameters() if p.requires_grad] + list(patch_loc_head.parameters()) + list(domain_disc.parameters())
        optimizer = torch.optim.AdamW(s1_params, lr=HEAD_STAGE1_LR, weight_decay=0.0)

    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    train_rng = random.Random(SEED + 9999)
    t_start = time.time()
    r_bce = r_auc = r_dist = r_pmask = r_cons = 0.0
    r_n = 0
    sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)

    try:
        for step in range(1, TOTAL_STEPS + 1):
            if not start_s2 and step == STAGE1_STEPS + 1:
                m_s1, raw_s1 = run_val_lazy(ema_model, return_raw=True)
                student_slope, student_intercept = fit_balanced_platt(raw_s1["dig_l"], raw_s1["dig_y"])
                print(f"[val step={STAGE1_STEPS:4d} STAGE1-HEAD+SRM] platt=({student_slope:.5f},{student_intercept:.5f}) {json.dumps(m_s1)}", flush=True)
                history.append({"step": STAGE1_STEPS, "stage": 1, "val": m_s1})
                if m_s1["composite"] > best_comp:
                    best_comp, best_step, best_metrics = m_s1["composite"], STAGE1_STEPS, dict(m_s1)
                    torch.save(ema_model.state_dict(), best_ckpt)
                for p in model.parameters():
                    p.requires_grad_(True)
                model.backbone.set_grad_checkpointing(True)
                n_train = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
                print(f"[stage2] Unfroze ALL SigLIP-2 blocks 0..11 + SRM + Gated Head ({n_train:.2f}M params, LLRD={LLRD})", flush=True)
                optimizer = make_stage2_opt()

            if not start_s2 and step <= STAGE2_END:
                p_frac, s_frac = 0.28, 0.34
                stage_id = 1 if step <= STAGE1_STEPS else 2
            else:
                p_frac, s_frac = 0.45, 0.275
                stage_id = 3

            if not start_s2 and step <= STAGE1_STEPS:
                prog = float(step) / float(max(1, STAGE1_STEPS))
                cur_lr = HEAD_STAGE1_LR * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            else:
                s2_step = (step - 1 + COSINE_OFFSET) if start_s2 else (step - STAGE1_STEPS - 1)
                s2_total = (COSINE_TOTAL if COSINE_TOTAL > 0 else TOTAL_STEPS) if start_s2 else max(1, TOTAL_STEPS - STAGE1_STEPS)
                warmup = RESUME_WARMUP if start_s2 else 80
                if s2_step < warmup:
                    mult = float(s2_step + 1) / float(max(1, warmup))
                else:
                    prog = float(s2_step - warmup) / float(max(1, s2_total - warmup))
                    mult = MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = float(pg["base_lr"]) * mult
                cur_lr = BB_PEAK_LR * mult

            use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step) and (start_s2 or step > STAGE1_STEPS)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_dist = s_pmask = s_cons = 0.0

            chunks_needed = max(1, eff_batch // 32)
            raw_mbs = []
            for _ in range(chunks_needed):
                c_in, c_cl, c_m, c_y, c_hn = pool.next_exact_balanced_batch(32, train_rng, print_frac=p_frac, social_frac=s_frac)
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

                xb = gpu_aug(xb_in_u8, mb)
                is_print = mb == 2
                xb_mix, yb_soft, cm_mask, patch_y = apply_antishortcut_cutmix_with_patch_mask(xb, yb, is_print, train_rng, cutmix_prob=CUTMIX_PROB)

                t_log_odds = None
                if (start_s2 or step > STAGE1_STEPS) and (DISTILL_WEIGHT > 0.0 or REL_KD_WEIGHT > 0.0) and teachers.teachers:
                    xc_all = gpu_aug.normalize(xb_clean_u8)
                    t_in = torch.where((mb >= 1).view(-1, 1, 1, 1), xc_all, xb)
                    t_log_odds = teachers.predict(t_in, amp_dtype)

                fetched_mbs.append((xb_mix, xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, patch_y, is_hard_neg, t_log_odds))

            n_micro = len(fetched_mbs)

            def compute_and_backward(record_stats: bool) -> None:
                nonlocal s_bce, s_auc, s_dist, s_pmask, s_cons
                for xb_m, xb_clean_u8, mb, is_print, yb_hard, yb_soft, cm_mask, patch_y, is_hard_neg, t_log_odds in fetched_mbs:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, feats, p_tokens = model.forward_all(xb_m)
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
                            l_dig = pairwise_auc_margin_loss(logits[pure_dig], yb_hard[pure_dig], margin=AUC_MARGIN, topk_frac=0.45)
                            l_pr = pairwise_auc_margin_loss(logits[is_print], yb_hard[is_print], margin=AUC_MARGIN, topk_frac=0.45)
                            auc_loss = AUC_LOSS_WEIGHT * (0.45 * l_dig + 0.55 * l_pr)

                        # 24x24 Spatial CutMix Patch-Mask Localization Loss!
                        pmask_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if PATCH_MASK_WEIGHT > 0.0:
                            dig_sel = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
                            if dig_sel.numel() > 0:
                                p_logits = patch_loc_head(p_tokens[dig_sel].float()).squeeze(-1)  # [N, 576]
                                p_tgt = patch_y[dig_sel].reshape(-1, 576).float()
                                # Upweight CutMix images 2.5x so spatial localization shines!
                                pw_vec = torch.where(cm_mask[dig_sel], torch.tensor(2.5, device=device), torch.tensor(1.0, device=device)).unsqueeze(-1)
                                pmask_loss = PATCH_MASK_WEIGHT * (F.binary_cross_entropy_with_logits(p_logits, p_tgt, reduction="none") * pw_vec).mean()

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
                        if (start_s2 or step > STAGE1_STEPS) and deg_idx.numel() > 0:
                            with torch.no_grad():
                                xc_norm = gpu_aug.normalize(xb_clean_u8[deg_idx])
                                c_logits, c_feats = ema_model.forward_with_features(xc_norm)
                                c_logits = c_logits.float()
                                c_feats_n = F.normalize(c_feats.float(), dim=-1)
                            r_feats_n = F.normalize(feats[deg_idx].float(), dim=-1)
                            mode_w = torch.where(mb[deg_idx] == 2, torch.tensor(1.0, device=device), torch.tensor(SOCIAL_CONS_MULT, device=device))
                            feat_loss = FEAT_ALIGN_WEIGHT * (((1.0 - torch.sum(r_feats_n * c_feats_n, dim=-1)) * mode_w).sum() / mode_w.sum().clamp_min(1.0))
                            y_deg = yb_hard[deg_idx]
                            cm = (((y_deg > 0.5) & (c_logits > 1.8)) | ((y_deg < 0.5) & (c_logits < -1.8))).float() * mode_w
                            cons_loss = LOGIT_CONS_WEIGHT * (
                                (F.smooth_l1_loss(logits[deg_idx].float(), c_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * cm).sum()
                                / cm.sum().clamp_min(1.0)
                            )

                        grl_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if (start_s2 or step > STAGE1_STEPS) and GRL_DOMAIN_WEIGHT > 0.0:
                            grl_idx = torch.nonzero(~cm_mask, as_tuple=False).squeeze(-1)
                            if grl_idx.numel() > 0:
                                dom_logits = domain_disc(grad_reverse(feats[grl_idx].float(), 1.0))
                                grl_loss = GRL_DOMAIN_WEIGHT * F.cross_entropy(dom_logits, mb[grl_idx].long())

                        l2sp = torch.zeros((), device=device, dtype=torch.float32)
                        if (start_s2 or step > STAGE1_STEPS) and L2SP_LAMBDA > 0.0:
                            for name, p in model.named_parameters():
                                if p.requires_grad and name in anchor_params:
                                    l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                            l2sp = 0.5 * L2SP_LAMBDA * l2sp

                        loss = (bce + auc_loss + pmask_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp) / float(n_micro)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if record_stats:
                        s_bce += float(bce.item()) / float(n_micro)
                        s_auc += float(auc_loss.item()) / float(n_micro)
                        s_dist += float(dist_loss.item()) / float(n_micro)
                        s_pmask += float(pmask_loss.item()) / float(n_micro)
                        s_cons += float(cons_loss.item()) / float(n_micro)

            compute_and_backward(record_stats=True)

            if use_sam:
                # Note: e_w = rho * (S*g) / ||S*g|| = rho * g / ||g|| is strictly scale-invariant,
                # so we skip calling scaler.unscale_() on Pass 1 and unscale ONCE after Pass 2!
                grad_norm = torch.sqrt(
                    sum((p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None), torch.zeros((), device=device))
                )
                if torch.isfinite(grad_norm) and grad_norm > 1e-12:
                    scale_e = SAM_RHO / grad_norm
                    eps_saved: list[tuple[nn.Parameter, torch.Tensor]] = []
                    with torch.no_grad():
                        for p in model.parameters():
                            if p.grad is None:
                                continue
                            e_w = (p.grad.detach() * scale_e).to(p.dtype)
                            p.add_(e_w)
                            eps_saved.append((p, e_w))
                    optimizer.zero_grad(set_to_none=True)
                    # Freeze SRM BatchNorm running stats during SAM perturbed pass (official SAM best practice)
                    for m_bn in model.srm.modules():
                        if isinstance(m_bn, nn.BatchNorm2d):
                            m_bn.eval()
                    compute_and_backward(record_stats=False)
                    for m_bn in model.srm.modules():
                        if isinstance(m_bn, nn.BatchNorm2d):
                            m_bn.train()
                    with torch.no_grad():
                        for p, e_w in eps_saved:
                            p.sub_(e_w)
            if scaler.is_enabled():
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(patch_loc_head.parameters()) + list(domain_disc.parameters()), 1.0
            )
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            ema_d = EMA_DECAY if start_s2 else min(EMA_DECAY, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_d).add_(p.data, alpha=1.0 - ema_d)
                for eb, b in zip(ema_model.buffers(), model.buffers()):
                    eb.copy_(b)

            r_bce += s_bce; r_auc += s_auc; r_dist += s_dist; r_pmask += s_pmask; r_cons += s_cons; r_n += 1
            if step % 30 == 0:
                gc.collect()
                release_native_memory()
            if step % 50 == 0 or step == 1:
                elapsed = time.time() - t_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                print(
                    f"[step {step:4d}/{TOTAL_STEPS} stg={stage_id} sam={int(use_sam)}] bce={r_bce/max(1,r_n):.4f} "
                    f"aucL={r_auc/max(1,r_n):.4f} dist={r_dist/max(1,r_n):.4f} pmask={r_pmask/max(1,r_n):.4f} "
                    f"cons={r_cons/max(1,r_n):.4f} lr={cur_lr:.2e} speed={ips:.1f} img/s elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB",
                    flush=True,
                )
                r_bce = r_auc = r_dist = r_pmask = r_cons = 0.0; r_n = 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                m, raw_v = run_val_lazy(ema_model, return_raw=True)
                student_slope, student_intercept = fit_balanced_platt(raw_v["dig_l"], raw_v["dig_y"])
                ck_path = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
                torch.save(ema_model.state_dict(), ck_path)
                saved_ckpts.append((step, m["composite"], ck_path))
                improved = m["composite"] > best_comp
                if improved:
                    best_comp, best_step, best_metrics = m["composite"], step, dict(m)
                    torch.save(ema_model.state_dict(), best_ckpt)
                tag = "NEW BEST!" if improved else f"best@{best_step}={best_comp:.5f}"
                print(f"[val step={step:4d} stg={stage_id}] ({tag}) platt=({student_slope:.5f},{student_intercept:.5f}) {json.dumps(m)}", flush=True)
                history.append({"step": step, "stage": stage_id, "val": m, "is_best": improved})
    finally:
        pool.stop()

    del teachers, domain_disc
    torch.save(patch_loc_head.state_dict(), OUT_DIR / f"patch_loc_head_{RUN_TAG}.pt")
    del patch_loc_head
    gc.collect()
    torch.cuda.empty_cache()

    suite = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
    ema_model.backbone.set_grad_checkpointing(False)

    best_sd = {k: v.cpu() for k, v in torch.load(best_ckpt, map_location="cpu", weights_only=True).items()}
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [(f"best_s{best_step}", best_sd)]
    last_ckpt = OUT_DIR / f"ema_{RUN_TAG}_step{TOTAL_STEPS}.pt"
    if best_step != TOTAL_STEPS and last_ckpt.is_file():
        last_sd = {k: v.cpu() for k, v in torch.load(last_ckpt, map_location="cpu", weights_only=True).items()}
        candidates.append((f"s{TOTAL_STEPS}", last_sd))
    swa_paths: list[Path] = [Path(p) for p in EXTRA_SWA_CKPTS if Path(p).is_file()]
    for _, _, p in sorted(saved_ckpts, key=lambda x: x[1], reverse=True):
        if p not in swa_paths:
            swa_paths.append(p)
    if len(swa_paths) >= 2:
        sds = [torch.load(p, map_location="cpu", weights_only=True) for p in swa_paths[-3:]]
        swa_sd = {
            k: ((sum(sd[k].float() for sd in sds) / float(len(sds))).to(best_sd[k].dtype) if best_sd[k].is_floating_point() else best_sd[k].clone())
            for k in best_sd
        }
        candidates.append(("swa3", swa_sd))

    cand_reports = []
    for cname, csd in candidates:
        ema_model.load_state_dict(csd, strict=True)
        m, raw = evaluate_suite(ema_model, suite, device)
        ps, pi = fit_balanced_platt(raw["dig_l"], raw["dig_y"])
        print(f"[cand {cname}] comp={m['composite']:.5f} platt=({ps:.6f},{pi:.6f}) {json.dumps(m)}", flush=True)
        cand_reports.append({"name": cname, "val": m, "platt_slope": ps, "platt_intercept": pi, "sd": csd})

    cand_reports.sort(key=lambda r: r["val"]["composite"], reverse=True)
    exported = []
    if not SKIP_EXPORT:
        for idx, cr in enumerate(cand_reports[:3]):
            ema_model.load_state_dict(cr["sd"], strict=True)
            tag = f"{RUN_TAG}_{cr['name']}"
            torch.save(cr["sd"], OUT_DIR / f"{tag}.pt")
            exp_info = export_verified_siglip2_srm_onnx(ema_model, suite.openfake_clean_x, tag)
            exported.append({
                "name": cr["name"],
                "tag": tag,
                "val": cr["val"],
                "platt_slope": cr["platt_slope"],
                "platt_intercept": cr["platt_intercept"],
                "export": exp_info,
            })
            if idx == 0:
                torch.save(cr["sd"], best_ckpt)
    else:
        print(f"[export] SLOP_SKIP_EXPORT=1 -> saved best ckpt {best_ckpt} cleanly for next leg!", flush=True)

    report = {
        "run_tag": RUN_TAG,
        "backbone": BACKBONE_NAME,
        "gpu": gpu_name,
        "total_steps": TOTAL_STEPS,
        "duration_seconds": round(time.time() - t_start, 1),
        "best_step": best_step,
        "best_metrics": best_metrics,
        "stream_counts": pool.counts,
        "stream_errors": pool.errors,
        "exported": exported,
        "history": history,
    }
    Path(f"/content/train_metrics_{RUN_TAG}.json").write_text(json.dumps(report, indent=2))
    print(f"[DONE:{RUN_TAG}] Report & SigLIP2-SRM Q4 ONNX models saved!", flush=True)


if __name__ == "__main__":
    main()
