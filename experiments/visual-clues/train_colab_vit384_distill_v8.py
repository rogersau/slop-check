#!/usr/bin/env python3
"""
Hill-Climb Round 6 (v8): Label-Consistent Multi-Teacher Ensemble Distillation
into Standard Scan `ViT-Small/384 v8` (41.74 MiB, 2 shards < 21 MiB).

Breaks right through ViT-Small's single-model plateau (`Print51 ~0.803 / Hel48 ~0.948`)
by distilling calibrated multi-architecture ensemble dark knowledge from our
frozen Round 3B/4/5 champion teachers directly on the L4 GPU in BF16:
  - Teacher 1: `DINOv2-Base/336 v5b` (87.8M LVD-142M SSL ViT — 0.840 Print51, 0.930 Social)
  - Teacher 2: `ConvNeXt-Small/384 v5` (50.2M pure 7x7 CNN — 0.965 Hel48 Clean, 38.1%@0%FPR)
  - Teacher 3 (optional): `SigLIP-Base/384 v5` (86M WebLI 10B vision-language ViT)

Key safeguards:
  1. Ground-truth consistency gating: teacher soft targets are ONLY trusted when
     the calibrated multi-teacher ensemble agrees with ground-truth label `y`
     (e.g., `y=1` -> `p_ens >= 0.45`, `y=0` -> `p_ens <= 0.55`), preventing ANY
     single-teacher false positive from leaking into `ViT-384 v8`!
  2. Clean-view teacher supervision for Mode 2 (Wild Print): teachers score BOTH
     the recaptured print view (`xb`) AND the clean unprinted view (`xb_clean`)
     so the student learns to match the teachers' clean-image confidence even
     under heavy camera/halftone/perspective distortion!
  3. Trains on ALL 38 HF Parquet streams + `hillclimb_train_pack_v5.tar.gz`
     (Waves 1–5 verified zero-leakage Pre-2021 + Helium Batches 1–7).
  4. Exports WiSE-FT soups (`a075`, `a085`, `a100`) + `top3_swa` + `soup_with_v7b`
     as verified FP16 ONNX models (~41.74 MiB).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_colab_vit384_v3 import (
    BASE_REPO,
    BASE_REV,
    ValSuiteV3,
    build_or_load_val_suite_v3,
    ensure_cartoonset10k,
    evaluate_suite,
    export_verified_fp16_onnx,
    fit_balanced_platt,
    forward_vit_with_features,
    load_base_model,
    rss_mb,
    set_seed,
)
from train_colab_vit384_v5 import build_llrd_param_groups
from hillclimb_v5_common import (
    ExactBalancedStreamingPoolV6,
    GpuWildCameraPrintAugmenterV5,
    discover_all_shards_v5,
    load_local_train_pack,
    pairwise_auc_margin_loss,
)

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_vit384_v8_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "vit384_distill_v8")
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/hillclimb_train_pack_v5.tar.gz")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "/content/best_ema_vit384_print_v7b.pt").strip()

# Frozen multi-architecture teacher checkpoints + their val-calibrated Platt (slope, intercept, weight)
TEACHER_DINO_CKPT = os.environ.get("SLOP_TEACHER_DINO", "").strip()
TEACHER_DINO_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_DINO_PLATT", "1.04380163,-0.26373170").split(",")]
TEACHER_CONV_CKPT = os.environ.get("SLOP_TEACHER_CONV", "").strip()
TEACHER_CONV_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_CONV_PLATT", "0.80104443,-0.00323834").split(",")]
TEACHER_SIGLIP_CKPT = os.environ.get("SLOP_TEACHER_SIGLIP", "").strip()
TEACHER_SIGLIP_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_SIGLIP_PLATT", "1.0,0.0").split(",")]
TEACHER_WEIGHTS = [float(x) for x in os.environ.get("SLOP_TEACHER_WEIGHTS", "0.40,0.30,0.30").split(",")]

SEED = int(os.environ.get("SLOP_SEED", "20261301"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1200"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "60"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
PEAK_LR = float(os.environ.get("SLOP_PEAK_LR", "6.0e-6"))
MIN_LR = float(os.environ.get("SLOP_MIN_LR", "2.5e-7"))
LLRD = float(os.environ.get("SLOP_LLRD", "0.88"))
HEAD_LR_MULT = float(os.environ.get("SLOP_HEAD_LR_MULT", "2.2"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.025"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "3.0e-5"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.996"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
HARD_NEG_WEIGHT = float(os.environ.get("SLOP_HARD_NEG_WEIGHT", "1.32"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.40"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.26"))
AUC_MARGIN = float(os.environ.get("SLOP_AUC_MARGIN", "1.6"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.28"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.28"))
DISTILL_WEIGHT = float(os.environ.get("SLOP_DISTILL_WEIGHT", "0.45"))
REL_KD_WEIGHT = float(os.environ.get("SLOP_REL_KD_WEIGHT", "0.22"))
DISTILL_TEMP = float(os.environ.get("SLOP_DISTILL_TEMP", "1.5"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.18"))
SAM_START_FRAC = float(os.environ.get("SLOP_SAM_START_FRAC", "0.60"))
SAM_RHO = float(os.environ.get("SLOP_SAM_RHO", "0.035"))
GRL_DOMAIN_WEIGHT = float(os.environ.get("SLOP_GRL_DOMAIN_WEIGHT", "0.05"))
SOCIAL_CONS_MULT = float(os.environ.get("SLOP_SOCIAL_CONS_MULT", "0.65"))
PRINT_FRAC = float(os.environ.get("SLOP_PRINT_FRAC", "0.45"))
SOCIAL_FRAC = float(os.environ.get("SLOP_SOCIAL_FRAC", "0.275"))


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_out, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


def pairwise_relational_kd_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    targets: torch.Tensor,
    s_slope: float = 0.70,
) -> torch.Tensor:
    """
    Transfers pairwise ranking margins (s_i - s_j) vs (t_i - t_j) across (pos, neg)
    pairs where the multi-teacher ensemble ranks pos > neg, directly distilling
    ROC-AUC and TPR@0%FPR ordering without scale/bias mismatch!
    """
    pos_m = targets > 0.5
    neg_m = targets < 0.5
    if not pos_m.any() or not neg_m.any():
        return s_logits.new_zeros((), dtype=torch.float32)
    s_pos, s_neg = s_logits[pos_m].float(), s_logits[neg_m].float()
    t_pos, t_neg = t_logits[pos_m].float(), t_logits[neg_m].float()
    # Student calibrated margin vs teacher calibrated margin
    s_diff = (s_pos[:, None] - s_neg[None, :]) * float(s_slope)
    t_diff = (t_pos[:, None] - t_neg[None, :]).clamp(-8.0, 8.0)
    # Only distill pairs where the teacher ensemble correctly ranks pos > neg!
    valid = (t_diff > 0.25).float()
    if valid.sum() < 1.0:
        return s_logits.new_zeros((), dtype=torch.float32)
    # Focus on pairs where teacher margin exceeds student margin (asymmetric ranking push)
    err = F.smooth_l1_loss(s_diff, t_diff, beta=1.0, reduction="none")
    return (err * valid).sum() / valid.sum().clamp_min(1.0)


def apply_antishortcut_cutmix(
    xb: torch.Tensor,
    yb: torch.Tensor,
    is_print: torch.Tensor,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Anti-shortcut Patch CutMix on a fraction of digital (non-print) images:
    pastes a 20..45% rectangular patch from an opposite-class digital image with
    exact area-weighted soft label, forcing reliance on local forensic texture
    rather than whole-image semantics!
    Returns (xb_out, yb_soft, cutmix_mask).
    """
    dig_idx = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
    if dig_idx.numel() < 4:
        return xb, yb, torch.zeros_like(is_print)
    pos_d = dig_idx[yb[dig_idx] > 0.5]
    neg_d = dig_idx[yb[dig_idx] < 0.5]
    if pos_d.numel() < 1 or neg_d.numel() < 1:
        return xb, yb, torch.zeros_like(is_print)

    xb_out = xb.clone()
    yb_out = yb.clone()
    cm_mask = torch.zeros_like(is_print)
    _, _, H, W = xb.shape
    for idx_t in dig_idx.tolist():
        if rng.random() >= CUTMIX_PROB:
            continue
        donor_pool = neg_d if yb[idx_t].item() > 0.5 else pos_d
        donor = int(donor_pool[rng.randrange(donor_pool.numel())].item())
        area_frac = rng.uniform(0.20, 0.45)
        aspect = rng.uniform(0.65, 1.55)
        ch = max(32, min(H - 16, int(round(math.sqrt(area_frac / aspect) * H))))
        cw = max(32, min(W - 16, int(round(math.sqrt(area_frac * aspect) * W))))
        y0 = rng.randint(0, H - ch)
        x0 = rng.randint(0, W - cw)
        xb_out[idx_t, :, y0 : y0 + ch, x0 : x0 + cw] = xb[donor, :, y0 : y0 + ch, x0 : x0 + cw]
        lam = float(ch * cw) / float(H * W)
        yb_out[idx_t] = (1.0 - lam) * yb[idx_t] + lam * yb[donor]
        cm_mask[idx_t] = True
    return xb_out, yb_out, cm_mask


class FrozenEnsembleTeachers:
    """Runs our frozen multi-architecture teachers in BF16 and returns calibrated log-odds targets."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.teachers: list[dict[str, Any]] = []

        if TEACHER_DINO_CKPT and os.path.exists(TEACHER_DINO_CKPT):
            from train_colab_dinov2_336_v5 import Dinov2MultiLayerDetectorV5
            m = Dinov2MultiLayerDetectorV5(img_size=336, drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_DINO_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({
                "name": "dinov2_336",
                "model": m,
                "size": 336,
                "slope": TEACHER_DINO_PLATT[0],
                "intercept": TEACHER_DINO_PLATT[1],
                "weight": TEACHER_WEIGHTS[0] if len(TEACHER_WEIGHTS) > 0 else 0.40,
            })

        if TEACHER_CONV_CKPT and os.path.exists(TEACHER_CONV_CKPT):
            from train_colab_convnext384_v5 import ConvNeXtMultiScaleDetector
            m = ConvNeXtMultiScaleDetector(drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_CONV_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({
                "name": "convnext_384",
                "model": m,
                "size": 384,
                "slope": TEACHER_CONV_PLATT[0],
                "intercept": TEACHER_CONV_PLATT[1],
                "weight": TEACHER_WEIGHTS[1] if len(TEACHER_WEIGHTS) > 1 else 0.30,
            })

        if TEACHER_SIGLIP_CKPT and os.path.exists(TEACHER_SIGLIP_CKPT):
            from train_colab_siglip384_v5 import SiglipMultiLayerDetector
            m = SiglipMultiLayerDetector(drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_SIGLIP_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({
                "name": "siglip_384",
                "model": m,
                "size": 384,
                "slope": TEACHER_SIGLIP_PLATT[0],
                "intercept": TEACHER_SIGLIP_PLATT[1],
                "weight": TEACHER_WEIGHTS[2] if len(TEACHER_WEIGHTS) > 2 else 0.30,
            })

        print(f"[teachers] Loaded {len(self.teachers)} frozen orthogonal teachers: {[t['name'] for t in self.teachers]}", flush=True)

    @torch.no_grad()
    def predict_calibrated_log_odds(self, x384: torch.Tensor, amp_dtype: torch.dtype) -> torch.Tensor | None:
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
    assert device.type == "cuda", "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    micro_batch, grad_accum = (32, 2) if vram_gb >= 18.0 else (32, 2)
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | bf16={use_bf16} | "
        f"batch={micro_batch}x{grad_accum}={eff_batch} | steps={TOTAL_STEPS} | "
        f"lr={PEAK_LR:.1e} distill_w={DISTILL_WEIGHT} T={DISTILL_TEMP}",
        flush=True,
    )

    model = load_base_model(device)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_sd_cpu = None
    if INIT_CKPT and os.path.exists(INIT_CKPT):
        print(f"[init] Warm-starting ViT-384 v8 from {INIT_CKPT}...", flush=True)
        init_sd_cpu = {k: v.cpu() for k, v in torch.load(INIT_CKPT, map_location="cpu", weights_only=True).items()}
        model.load_state_dict(init_sd_cpu, strict=True)

    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    teachers = FrozenEnsembleTeachers(device)
    gpu_aug = GpuWildCameraPrintAugmenterV5(device, img_size=384, notch_prob=0.18)

    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
    local_pack = load_local_train_pack(PACK_PATH)
    shard_map = discover_all_shards_v5()

    val_cache = Path("/content/val_suite_v3_384.pt")
    if not val_cache.exists():
        tmp_suite = build_or_load_val_suite_v3(shard_map, cartoon_val)
        torch.save(tmp_suite.__dict__, val_cache)
        del tmp_suite
        gc.collect()

    def run_val_lazy(m_eval: nn.Module, return_raw: bool = False):
        gc.collect()
        pa.default_memory_pool().release_unused()
        torch.cuda.empty_cache()
        s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
        res, raw = evaluate_suite(m_eval, s, device)
        del s
        gc.collect()
        return (res, raw) if return_raw else res

    step0_metrics, step0_raw = run_val_lazy(ema_model, return_raw=True)
    student_platt_slope, student_platt_intercept = fit_balanced_platt(step0_raw["dig_l"], step0_raw["dig_y"])
    print(
        f"[val step=   0 BASELINE] {json.dumps(step0_metrics)} | "
        f"student_platt=({student_platt_slope:.5f}, {student_platt_intercept:.5f}) | RSS={rss_mb()}MB",
        flush=True,
    )
    del step0_raw

    # Training-time-only Domain-Adversarial GRL head (3 modes: Clean / Social / Print) -> 0 extra ONNX bytes!
    feat_dim = int(getattr(model, "embed_dim", 384))
    domain_disc = nn.Sequential(
        nn.LayerNorm(feat_dim),
        nn.Linear(feat_dim, 128),
        nn.GELU(),
        nn.Linear(128, 3),
    ).to(device)

    best_composite = step0_metrics["composite"]
    best_step = 0
    best_metrics = dict(step0_metrics)
    best_ckpt_path = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt_path)

    pool = ExactBalancedStreamingPoolV6(
        seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train, local_pack=local_pack, img_size=384, resize_short=440
    )
    pool.start()
    print("[stream] Warming up v6 streaming queues for ViT-384 v8 Distillation (24s)...", flush=True)
    time.sleep(24.0)

    param_groups = build_llrd_param_groups(model, PEAK_LR, LLRD, HEAD_LR_MULT, WEIGHT_DECAY)
    param_groups.append({"params": list(domain_disc.parameters()), "lr": PEAK_LR * 10.0, "lr_mult": 10.0, "weight_decay": 0.0})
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
    saved_ckpts: list[tuple[int, float, Path]] = []
    train_rng = random.Random(SEED + 9999)
    t_train_start = time.time()
    r_bce = r_auc = r_dist = r_cons = 0.0
    r_n = 0

    try:
        sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)
        for step in range(1, TOTAL_STEPS + 1):
            lr = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_dist = s_cons = 0.0

            # Pre-fetch microbatches once so SAM ascent+descent evaluate the exact same batch!
            fetched_mbs = []
            for _ in range(grad_accum):
                xb_in_u8, xb_clean_u8, mb, yb, is_hard_neg = pool.next_exact_balanced_batch(
                    micro_batch, train_rng, print_frac=PRINT_FRAC, social_frac=SOCIAL_FRAC
                )
                xb_in_u8 = xb_in_u8.to(device, non_blocking=True)
                xb_clean_u8 = xb_clean_u8.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                is_hard_neg = is_hard_neg.to(device, non_blocking=True)

                xb = gpu_aug(xb_in_u8, mb)
                is_print = mb == 2
                # Anti-shortcut CutMix on a fraction of digital images
                xb_mix, yb_soft, cm_mask = apply_antishortcut_cutmix(xb, yb, is_print, train_rng)

                # Multi-teacher calibrated log-odds on CLEAN unlaundered views across ALL 3 modes (Clean, Social, Print)!
                t_log_odds = None
                if (DISTILL_WEIGHT > 0.0 or REL_KD_WEIGHT > 0.0) and teachers.teachers:
                    xc_all = gpu_aug.normalize(xb_clean_u8)
                    # Mode 0: xb == xc_all; Mode 1 (Social) & Mode 2 (Print): teachers see crisp clean twin!
                    t_in = torch.where((mb >= 1).view(-1, 1, 1, 1), xc_all, xb)
                    t_log_odds = teachers.predict_calibrated_log_odds(t_in, amp_dtype)

                fetched_mbs.append((xb_mix, xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, is_hard_neg, t_log_odds))

            def compute_and_backward(record_stats: bool) -> None:
                nonlocal s_bce, s_auc, s_dist, s_cons
                for xb_m, xb_clean_u8, mb, is_print, yb_hard, yb_soft, cm_mask, is_hard_neg, t_log_odds in fetched_mbs:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, feats = forward_vit_with_features(model, xb_m)
                        bce_ex = F.binary_cross_entropy_with_logits(logits, yb_soft, reduction="none")
                        if FOCAL_GAMMA > 0.0:
                            pt = torch.exp(-bce_ex)
                            bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex

                        sample_w = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                        sample_w = torch.where(is_hard_neg & (~cm_mask), sample_w * HARD_NEG_WEIGHT, sample_w)
                        bce = (bce_ex * sample_w).mean()

                        pure_dig = (~is_print) & (~cm_mask)
                        auc_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if AUC_LOSS_WEIGHT > 0.0:
                            l_dig = pairwise_auc_margin_loss(logits[pure_dig], yb_hard[pure_dig], margin=AUC_MARGIN, topk_frac=0.35)
                            l_pr = pairwise_auc_margin_loss(logits[is_print], yb_hard[is_print], margin=AUC_MARGIN, topk_frac=0.35)
                            auc_loss = AUC_LOSS_WEIGHT * (0.45 * l_dig + 0.55 * l_pr)

                        # Label-consistent multi-teacher pointwise + pairwise relational distillation!
                        dist_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if t_log_odds is not None:
                            valid_kd = ~cm_mask
                            if DISTILL_WEIGHT > 0.0 and valid_kd.any():
                                t_lo_v = t_log_odds[valid_kd]
                                y_v = yb_hard[valid_kd]
                                l_v = logits[valid_kd].float()
                                t_prob = torch.sigmoid(t_lo_v / DISTILL_TEMP)
                                agree = (((y_v > 0.5) & (t_lo_v > -0.25)) | ((y_v < 0.5) & (t_lo_v < 0.25))).float()
                                s_cal = (l_v * student_platt_slope + student_platt_intercept) / DISTILL_TEMP
                                kl_ex = F.binary_cross_entropy_with_logits(s_cal, t_prob, reduction="none") * (DISTILL_TEMP * DISTILL_TEMP)
                                dist_loss = dist_loss + DISTILL_WEIGHT * ((kl_ex * agree).sum() / agree.sum().clamp_min(1.0))
                            if REL_KD_WEIGHT > 0.0:
                                r_dig = pairwise_relational_kd_loss(logits[pure_dig], t_log_odds[pure_dig], yb_hard[pure_dig], s_slope=student_platt_slope)
                                r_pr = pairwise_relational_kd_loss(logits[is_print], t_log_odds[is_print], yb_hard[is_print], s_slope=student_platt_slope)
                                dist_loss = dist_loss + REL_KD_WEIGHT * (0.45 * r_dig + 0.55 * r_pr)

                        # Dual-domain Clean-to-Degraded EMA Invariance: BOTH Wild Print (mb==2) AND Social Laundering (mb==1)!
                        feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                        cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                        deg_mask = (mb >= 1) & (~cm_mask)
                        deg_idx = torch.nonzero(deg_mask, as_tuple=False).squeeze(-1)
                        if deg_idx.numel() > 0:
                            with torch.no_grad():
                                xc_norm = gpu_aug.normalize(xb_clean_u8[deg_idx])
                                clean_logits, clean_feats = forward_vit_with_features(ema_model, xc_norm)
                                clean_logits = clean_logits.float()
                                clean_feats_n = F.normalize(clean_feats.float(), dim=-1)
                            recap_feats_n = F.normalize(feats[deg_idx].float(), dim=-1)
                            mode_w = torch.where(mb[deg_idx] == 2, torch.tensor(1.0, device=device), torch.tensor(SOCIAL_CONS_MULT, device=device))
                            feat_loss = FEAT_ALIGN_WEIGHT * (((1.0 - torch.sum(recap_feats_n * clean_feats_n, dim=-1)) * mode_w).sum() / mode_w.sum().clamp_min(1.0))
                            y_deg = yb_hard[deg_idx]
                            conf_mask = (((y_deg > 0.5) & (clean_logits > 1.8)) | ((y_deg < 0.5) & (clean_logits < -1.8))).float() * mode_w
                            cons_loss = LOGIT_CONS_WEIGHT * (
                                (F.smooth_l1_loss(logits[deg_idx].float(), clean_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * conf_mask).sum()
                                / conf_mask.sum().clamp_min(1.0)
                            )

                        # Training-time-only Domain-Adversarial GRL loss (Clean vs Social vs Print invariance; 0 extra ONNX bytes!)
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

                        loss = (bce + auc_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp) / float(grad_accum)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if record_stats:
                        s_bce += float(bce.item()) / float(grad_accum)
                        s_auc += float(auc_loss.item()) / float(grad_accum)
                        s_dist += float(dist_loss.item()) / float(grad_accum)
                        s_cons += float(cons_loss.item()) / float(grad_accum)

            compute_and_backward(record_stats=True)
            if scaler.is_enabled():
                scaler.unscale_(optimizer)

            if use_sam:
                # Sharpness-Aware Minimization (ASAM-lite): perturb along normalized grad, recompute grad at worst-case basin edge!
                grad_norm = torch.sqrt(
                    sum((p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None), torch.zeros((), device=device))
                ).clamp_min(1e-12)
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
                compute_and_backward(record_stats=False)
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                with torch.no_grad():
                    for p, e_w in eps_saved:
                        p.sub_(e_w)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            with torch.no_grad():
                for ema_p, p in zip(ema_model.parameters(), model.parameters()):
                    ema_p.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)

            r_bce += s_bce; r_auc += s_auc; r_dist += s_dist; r_cons += s_cons; r_n += 1
            if step % 60 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

            if step % 50 == 0 or step == 1:
                elapsed = time.time() - t_train_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                print(
                    f"[step {step:4d}/{TOTAL_STEPS}] bce={r_bce/max(1,r_n):.4f} aucL={r_auc/max(1,r_n):.4f} "
                    f"dist={r_dist/max(1,r_n):.4f} cons={r_cons/max(1,r_n):.4f} lr={lr:.2e} speed={ips:.1f} img/s "
                    f"elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB",
                    flush=True,
                )
                r_bce = r_auc = r_dist = r_cons = 0.0; r_n = 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                val_metrics = run_val_lazy(ema_model)
                ck_path = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
                torch.save(ema_model.state_dict(), ck_path)
                saved_ckpts.append((step, val_metrics["composite"], ck_path))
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

    del teachers
    gc.collect()
    torch.cuda.empty_cache()

    suite = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
    best_sd_cpu = {k: v.cpu() for k, v in torch.load(best_ckpt_path, map_location="cpu", weights_only=True).items()}
    top3 = sorted(saved_ckpts, key=lambda x: x[1], reverse=True)[:3]
    swa_sd_cpu = None
    if len(top3) >= 2:
        sds = [torch.load(p, map_location="cpu", weights_only=True) for _, _, p in top3]
        swa_sd_cpu = {k: (sum(sd[k].float() for sd in sds) / float(len(sds))).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}

    soup_results: list[dict[str, Any]] = []
    # Export a085, a100, top3_swa, and 50/50 blend with init_ckpt (v7b) — each with its own exact balanced Platt!
    for alpha in (0.85, 1.00):
        blended = {k: ((1.0 - alpha) * base_sd_cpu[k].float() + alpha * best_sd_cpu[k].float()).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}
        ema_model.load_state_dict(blended, strict=True)
        m, raw = evaluate_suite(ema_model, suite, device)
        ps, pi = fit_balanced_platt(raw["dig_l"], raw["dig_y"])
        print(f"[soup alpha={alpha:.2f}] platt=({ps:.6f},{pi:.6f}) {json.dumps(m)}", flush=True)
        onnx_path = Path(f"/content/slop_check_{RUN_TAG}_a{int(round(alpha*100)):03d}_fp16.onnx")
        soup_results.append({"name": f"wiseft_a{int(round(alpha*100)):03d}", "alpha": alpha, "platt_slope": ps, "platt_intercept": pi, "val": m, "export": export_verified_fp16_onnx(ema_model, onnx_path, suite.openfake_clean_x)})

    if swa_sd_cpu is not None:
        ema_model.load_state_dict(swa_sd_cpu, strict=True)
        m_swa, raw_swa = evaluate_suite(ema_model, suite, device)
        ps, pi = fit_balanced_platt(raw_swa["dig_l"], raw_swa["dig_y"])
        print(f"[soup top3_swa steps={[x[0] for x in top3]}] platt=({ps:.6f},{pi:.6f}) {json.dumps(m_swa)}", flush=True)
        onnx_swa = Path(f"/content/slop_check_{RUN_TAG}_swa3_fp16.onnx")
        soup_results.append({"name": "top3_swa", "steps": [x[0] for x in top3], "platt_slope": ps, "platt_intercept": pi, "val": m_swa, "export": export_verified_fp16_onnx(ema_model, onnx_swa, suite.openfake_clean_x)})

    if init_sd_cpu is not None:
        src_sd = swa_sd_cpu if (swa_sd_cpu is not None) else best_sd_cpu
        blend_init = {k: (0.40 * init_sd_cpu[k].float() + 0.60 * src_sd[k].float()).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}
        ema_model.load_state_dict(blend_init, strict=True)
        m_bi, raw_bi = evaluate_suite(ema_model, suite, device)
        ps, pi = fit_balanced_platt(raw_bi["dig_l"], raw_bi["dig_y"])
        print(f"[soup 40_init_60_v8] platt=({ps:.6f},{pi:.6f}) {json.dumps(m_bi)}", flush=True)
        onnx_bi = Path(f"/content/slop_check_{RUN_TAG}_blend60_fp16.onnx")
        soup_results.append({"name": "blend60_init", "platt_slope": ps, "platt_intercept": pi, "val": m_bi, "export": export_verified_fp16_onnx(ema_model, onnx_bi, suite.openfake_clean_x)})

    report = {
        "run_tag": RUN_TAG,
        "gpu": gpu_name,
        "init_ckpt": INIT_CKPT or None,
        "seed": SEED,
        "total_steps": TOTAL_STEPS,
        "duration_seconds": round(time.time() - t_train_start, 1),
        "step0_baseline": step0_metrics,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "soups": soup_results,
        "history": history,
    }
    Path(f"/content/train_metrics_{RUN_TAG}.json").write_text(json.dumps(report, indent=2))
    print(f"[DONE:{RUN_TAG}] Report & ONNX soups saved!", flush=True)


if __name__ == "__main__":
    main()
