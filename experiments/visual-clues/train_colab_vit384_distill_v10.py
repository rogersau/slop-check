#!/usr/bin/env python3
"""
Phase-2 Next-Gen Standard Scan (`ViT-Small/384 v10`, 41.74 MiB FP16, 0 extra bytes!):
Breaks past our Phase-1 `ViT-384 v8` plateau by adding:
  1. Phase-2 Super-Teacher Distillation: frozen BF16 `SigLIP2-SRM-ForensicNet`
     (SigLIP-2 + 15-ch SRM high-pass forensic CNN!) + `SigLIP1-v6b` + `DINOv2-v5b`
  2. Training-Time 24x24 Spatial CutMix Patch-Mask Localization Head (0 extra
     ONNX bytes!): supervises all 576 spatial tokens of ViT-Small/384 on exact
     patch-aligned CutMix masks so ViT-Small learns local pixel-level forensics!
  3. Phase-2 Zero-Leakage Data: Real Photographed Printed-AI + Modern 2024-2026
     iPhone/Pixel/C2PA Hardware-Camera Negatives + Helium Batches 1-9 + Pre-2021
     Waves 1-6 + 38 HF streams!
  4. Dual Clean-to-Social & Clean-to-Print EMA Alignment + GRL Domain-Invariance
     + Pairwise Relational Margin KD + SAM (`rho=0.035`) + Model Ratatouille Soups!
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
    ValSuiteV3,
    build_or_load_val_suite_v3,
    ensure_cartoonset10k,
    evaluate_suite,
    export_verified_fp16_onnx,
    fit_balanced_platt,
    load_base_model,
    rss_mb,
    set_seed,
)
from train_colab_vit384_v5 import build_llrd_param_groups
from train_colab_vit384_distill_v8 import grad_reverse, pairwise_relational_kd_loss
from train_colab_siglip2_srm_v7 import (
    Siglip2SrmForensicDetector,
    apply_antishortcut_cutmix_with_patch_mask,
)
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

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_vit384_v10_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "vit384_distill_v10")
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/train_pack_v8")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "/content/init_vit384_v8_swa3.pt").strip()

TEACHER_SIG2_CKPT = os.environ.get("SLOP_TEACHER_SIG2", "").strip()
TEACHER_SIG2_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_SIG2_PLATT", "1.0,0.0").split(",")]
TEACHER_SIG1_CKPT = os.environ.get("SLOP_TEACHER_SIG1", "").strip()
TEACHER_SIG1_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_SIG1_PLATT", "0.988312,-0.646981").split(",")]
TEACHER_DINO_CKPT = os.environ.get("SLOP_TEACHER_DINO", "").strip()
TEACHER_DINO_PLATT = [float(x) for x in os.environ.get("SLOP_TEACHER_DINO_PLATT", "1.043802,-0.263732").split(",")]
TEACHER_WEIGHTS = [float(x) for x in os.environ.get("SLOP_TEACHER_WEIGHTS", "0.50,0.25,0.25").split(",")]

SEED = int(os.environ.get("SLOP_SEED", "20261601"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "900"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "50"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
PEAK_LR = float(os.environ.get("SLOP_PEAK_LR", "6.0e-6"))
MIN_LR = float(os.environ.get("SLOP_MIN_LR", "2.5e-7"))
LLRD = float(os.environ.get("SLOP_LLRD", "0.88"))
HEAD_LR_MULT = float(os.environ.get("SLOP_HEAD_LR_MULT", "2.2"))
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
DISTILL_WEIGHT = float(os.environ.get("SLOP_DISTILL_WEIGHT", "0.45"))
REL_KD_WEIGHT = float(os.environ.get("SLOP_REL_KD_WEIGHT", "0.25"))
DISTILL_TEMP = float(os.environ.get("SLOP_DISTILL_TEMP", "1.5"))
PATCH_MASK_WEIGHT = float(os.environ.get("SLOP_PATCH_MASK_WEIGHT", "0.22"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.22"))
SAM_START_FRAC = float(os.environ.get("SLOP_SAM_START_FRAC", "0.55"))
SAM_RHO = float(os.environ.get("SLOP_SAM_RHO", "0.032"))
GRL_DOMAIN_WEIGHT = float(os.environ.get("SLOP_GRL_DOMAIN_WEIGHT", "0.05"))
SOCIAL_CONS_MULT = float(os.environ.get("SLOP_SOCIAL_CONS_MULT", "0.65"))
PRINT_FRAC = float(os.environ.get("SLOP_PRINT_FRAC", "0.45"))
SOCIAL_FRAC = float(os.environ.get("SLOP_SOCIAL_FRAC", "0.275"))


def forward_vit_with_tokens(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = model.forward_features(x)
    pooled = model.forward_head(tokens, pre_logits=True)
    logits = model.head(pooled).squeeze(-1)
    n_prefix = int(getattr(model, "num_prefix_tokens", 1))
    patch_tokens = tokens[:, n_prefix:, :]  # [B, 576, 384]
    return logits, pooled, patch_tokens


class Phase2SuperTeachers:
    def __init__(self, device: torch.device) -> None:
        self.teachers: list[dict[str, Any]] = []
        if TEACHER_SIG2_CKPT and os.path.exists(TEACHER_SIG2_CKPT):
            m = Siglip2SrmForensicDetector(drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_SIG2_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": "siglip2_srm", "model": m, "size": 384, "slope": TEACHER_SIG2_PLATT[0], "intercept": TEACHER_SIG2_PLATT[1], "weight": TEACHER_WEIGHTS[0]})
        if TEACHER_SIG1_CKPT and os.path.exists(TEACHER_SIG1_CKPT):
            from train_colab_siglip384_v5 import SiglipMultiLayerDetector
            m = SiglipMultiLayerDetector(drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_SIG1_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": "siglip1_v6b", "model": m, "size": 384, "slope": TEACHER_SIG1_PLATT[0], "intercept": TEACHER_SIG1_PLATT[1], "weight": TEACHER_WEIGHTS[1]})
        if TEACHER_DINO_CKPT and os.path.exists(TEACHER_DINO_CKPT):
            from train_colab_dinov2_336_v5 import Dinov2MultiLayerDetectorV5
            m = Dinov2MultiLayerDetectorV5(img_size=336, drop_path_rate=0.0).to(device)
            m.load_state_dict(torch.load(TEACHER_DINO_CKPT, map_location=device, weights_only=True), strict=True)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": "dinov2_336", "model": m, "size": 336, "slope": TEACHER_DINO_PLATT[0], "intercept": TEACHER_DINO_PLATT[1], "weight": TEACHER_WEIGHTS[2]})
        print(f"[teachers:v10] Loaded {len(self.teachers)} frozen Phase-2 teachers: {[(t['name'], t['weight']) for t in self.teachers]}", flush=True)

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

    print(f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) bf16={use_bf16} steps={TOTAL_STEPS} lr={PEAK_LR:.1e}", flush=True)

    model = load_base_model(device)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_sd_cpu = None
    if INIT_CKPT and os.path.exists(INIT_CKPT):
        print(f"[init] Warm-starting ViT-384 v10 from {INIT_CKPT}...", flush=True)
        init_sd_cpu = {k: v.cpu() for k, v in torch.load(INIT_CKPT, map_location="cpu", weights_only=True).items()}
        model.load_state_dict(init_sd_cpu, strict=True)

    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    feat_dim = int(getattr(model, "embed_dim", 384))
    patch_loc_head = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 1)).to(device)
    domain_disc = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 128), nn.GELU(), nn.Linear(128, 3)).to(device)

    teachers = Phase2SuperTeachers(device)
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
        del tmp_suite; gc.collect()

    def run_val_lazy(m_eval: nn.Module, return_raw: bool = False):
        with pause_parquet_io():
            gc.collect()
            release_native_memory()
            torch.cuda.empty_cache()
            s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
            res, raw = evaluate_suite(m_eval, s, device)
            del s; gc.collect(); release_native_memory()
        return (res, raw) if return_raw else res

    step0_metrics, step0_raw = run_val_lazy(ema_model, return_raw=True)
    student_slope, student_intercept = fit_balanced_platt(step0_raw["dig_l"], step0_raw["dig_y"])
    print(f"[val step=   0 BASELINE] platt=({student_slope:.5f},{student_intercept:.5f}) {json.dumps(step0_metrics)}", flush=True)
    del step0_raw

    best_comp, best_step, best_metrics = step0_metrics["composite"], 0, dict(step0_metrics)
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt)

    pool = ExactBalancedStreamingPoolV6(
        seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train, local_pack=local_pack, local_pack_dir=PACK_PATH, img_size=384, resize_short=440
    )
    pool.start()
    print("[stream] Warming up Phase-2 queues for ViT-384 v10 (24s)...", flush=True)
    time.sleep(24.0)

    param_groups = build_llrd_param_groups(model, PEAK_LR, LLRD, HEAD_LR_MULT, WEIGHT_DECAY)
    param_groups.append({"params": list(patch_loc_head.parameters()) + list(domain_disc.parameters()), "lr": PEAK_LR * 12.0, "lr_mult": 12.0, "weight_decay": 0.0})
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
    t_start = time.time()
    r_bce = r_auc = r_dist = r_pmask = r_cons = 0.0
    r_n = 0
    sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)

    try:
        for step in range(1, TOTAL_STEPS + 1):
            lr = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_dist = s_pmask = s_cons = 0.0

            chunks_needed = max(1, eff_batch // 32)
            raw_mbs = []
            for _ in range(chunks_needed):
                c_in, c_cl, c_m, c_y, c_hn = pool.next_exact_balanced_batch(32, train_rng, print_frac=PRINT_FRAC, social_frac=SOCIAL_FRAC)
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
                if (DISTILL_WEIGHT > 0.0 or REL_KD_WEIGHT > 0.0) and teachers.teachers:
                    xc_all = gpu_aug.normalize(xb_clean_u8)
                    t_in = torch.where((mb >= 1).view(-1, 1, 1, 1), xc_all, xb)
                    t_log_odds = teachers.predict(t_in, amp_dtype)

                fetched_mbs.append((xb_mix, xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, patch_y, is_hard_neg, t_log_odds))

            def compute_and_backward(record_stats: bool) -> None:
                nonlocal s_bce, s_auc, s_dist, s_pmask, s_cons
                for xb_m, xb_clean_u8, mb, is_print, yb_hard, yb_soft, cm_mask, patch_y, is_hard_neg, t_log_odds in fetched_mbs:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, feats, p_tokens = forward_vit_with_tokens(model, xb_m)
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

                        pmask_loss = torch.zeros((), device=device, dtype=torch.float32)
                        if PATCH_MASK_WEIGHT > 0.0:
                            dig_sel = torch.nonzero(~is_print, as_tuple=False).squeeze(-1)
                            if dig_sel.numel() > 0:
                                p_logits = patch_loc_head(p_tokens[dig_sel].float()).squeeze(-1)
                                p_tgt = patch_y[dig_sel].reshape(-1, 576).float()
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
                        if deg_idx.numel() > 0:
                            with torch.no_grad():
                                xc_norm = gpu_aug.normalize(xb_clean_u8[deg_idx])
                                c_logits, c_feats, _ = forward_vit_with_tokens(ema_model, xc_norm)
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

                        loss = (bce + auc_loss + pmask_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp) / float(grad_accum)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if record_stats:
                        s_bce += float(bce.item()) / float(grad_accum)
                        s_auc += float(auc_loss.item()) / float(grad_accum)
                        s_dist += float(dist_loss.item()) / float(grad_accum)
                        s_pmask += float(pmask_loss.item()) / float(grad_accum)
                        s_cons += float(cons_loss.item()) / float(grad_accum)

            compute_and_backward(record_stats=True)

            if use_sam:
                # Scale-invariant SAM direction: skip Pass-1 unscale_ and unscale ONCE after Pass 2!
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
                    compute_and_backward(record_stats=False)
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

            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)

            r_bce += s_bce; r_auc += s_auc; r_dist += s_dist; r_pmask += s_pmask; r_cons += s_cons; r_n += 1
            if step % 30 == 0:
                gc.collect()
                release_native_memory()
            if step % 50 == 0 or step == 1:
                elapsed = time.time() - t_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                print(
                    f"[step {step:4d}/{TOTAL_STEPS} sam={int(use_sam)}] bce={r_bce/max(1,r_n):.4f} aucL={r_auc/max(1,r_n):.4f} "
                    f"dist={r_dist/max(1,r_n):.4f} pmask={r_pmask/max(1,r_n):.4f} cons={r_cons/max(1,r_n):.4f} lr={lr:.2e} "
                    f"speed={ips:.1f} img/s elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB",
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
                print(f"[val step={step:4d}] ({tag}) platt=({student_slope:.5f},{student_intercept:.5f}) {json.dumps(m)}", flush=True)
                history.append({"step": step, "val": m, "is_best": improved})
    finally:
        pool.stop()

    del teachers, domain_disc
    torch.save(patch_loc_head.state_dict(), OUT_DIR / f"patch_loc_head_{RUN_TAG}.pt")
    del patch_loc_head
    gc.collect()
    torch.cuda.empty_cache()

    suite = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
    best_sd_cpu = {k: v.cpu() for k, v in torch.load(best_ckpt, map_location="cpu", weights_only=True).items()}
    top3 = sorted(saved_ckpts, key=lambda x: x[1], reverse=True)[:3]
    swa_sd_cpu = None
    if len(top3) >= 2:
        sds = [torch.load(p, map_location="cpu", weights_only=True) for _, _, p in top3]
        swa_sd_cpu = {k: (sum(sd[k].float() for sd in sds) / float(len(sds))).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}

    soup_results: list[dict[str, Any]] = []
    for name, sd in [("best", best_sd_cpu)] + ([("top3_swa", swa_sd_cpu)] if swa_sd_cpu is not None else []):
        ema_model.load_state_dict(sd, strict=True)
        m, raw = evaluate_suite(ema_model, suite, device)
        ps, pi = fit_balanced_platt(raw["dig_l"], raw["dig_y"])
        print(f"[soup {name}] platt=({ps:.6f},{pi:.6f}) {json.dumps(m)}", flush=True)
        onnx_p = Path(f"/content/slop_check_{RUN_TAG}_{name}_fp16.onnx")
        soup_results.append({"name": name, "platt_slope": ps, "platt_intercept": pi, "val": m, "export": export_verified_fp16_onnx(ema_model, onnx_p, suite.openfake_clean_x)})

    if init_sd_cpu is not None:
        src_sd = swa_sd_cpu if swa_sd_cpu is not None else best_sd_cpu
        for w_new, btag in ((0.55, "blend55"), (0.35, "blend35")):
            blend_sd = {k: ((1.0 - w_new) * init_sd_cpu[k].float() + w_new * src_sd[k].float()).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}
            ema_model.load_state_dict(blend_sd, strict=True)
            m, raw = evaluate_suite(ema_model, suite, device)
            ps, pi = fit_balanced_platt(raw["dig_l"], raw["dig_y"])
            print(f"[soup {btag}_init] platt=({ps:.6f},{pi:.6f}) {json.dumps(m)}", flush=True)
            onnx_p = Path(f"/content/slop_check_{RUN_TAG}_{btag}_fp16.onnx")
            soup_results.append({"name": f"{btag}_init", "platt_slope": ps, "platt_intercept": pi, "val": m, "export": export_verified_fp16_onnx(ema_model, onnx_p, suite.openfake_clean_x)})

    report = {
        "run_tag": RUN_TAG,
        "gpu": gpu_name,
        "init_ckpt": INIT_CKPT or None,
        "total_steps": TOTAL_STEPS,
        "duration_seconds": round(time.time() - t_start, 1),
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
