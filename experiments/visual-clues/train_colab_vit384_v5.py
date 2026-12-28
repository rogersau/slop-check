#!/usr/bin/env python3
"""
Hill-Climb Round 1+ (v5): Pre-2021 Anti-AI + Helium/Frontier-2026 + Native-Crop +
Pairwise-AUC-Margin ViT-Small/384 Trainer & WiSE-FT/SWA Soup Exporter.

Key upgrades over v4 (which is live `slop-check-vit384-v3-fp16`):
  1. 11 NEW DeepSeek-verified permissive Pre-2021 REAL HF Parquet streams
     (DIV2K 2017, COCO2017, Flickr30k 2014, FairFace 2019, ImageNet-A 2019,
     Cooper Hewitt <2021, LOC Beyond Words, Illustrated Ads, OpenMoji <2021,
     PubLayNet 2019, CLEVR 2016) + 6 NEW 2025/2026 Frontier AI Rapidata streams
     (FLUX.2-Pro, Imagen-4-Ultra, Recraft-v3, Seedream-3, OpenAI-4o, Bananamark)
     + local zero-leakage Pre-2021 Real & Helium Nano Banana 3 train pack!
  2. Native 1:1 440px patch training (35% of Mode 0, 22% of Mode 1) matching
     production Standard Multi-Crop!
  3. Print-Recapture Physics v3: ACTUALLY lowers rFFT notch to 18%, adds 2x2/2x3
     multi-card menu/grid layouts (15%) & outdoor weathered haze (18%)!
  4. Differentiable Pairwise ROC-AUC Margin Loss separately on Digital & Print
     + disables legacy CommFor KD on paintings/vectors/posters/CGI so old FPs
     (`death-of-socrates`, `digital-illustrated-avatar`, station ads/menus) drop!
  5. Layer-Wise LR Decay (LLRD=0.88), longer schedule (2,400 steps = 153,600
     images), and BOTH WiSE-FT soups AND multi-checkpoint EMA SWA soup!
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
    forward_vit_with_features,
    load_base_model,
    rss_mb,
    set_seed,
)
from hillclimb_v5_common import (
    ExactBalancedStreamingPoolV6,
    GpuWildCameraPrintAugmenterV5,
    discover_all_shards_v5,
    load_local_train_pack,
    pairwise_auc_margin_loss,
)

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_vit384_v5_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "vit384_print_v5")
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/hillclimb_train_pack_v1.tar.gz")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "").strip()

SEED = int(os.environ.get("SLOP_SEED", "20261241"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "2400"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "120"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
PEAK_LR = float(os.environ.get("SLOP_PEAK_LR", "9.0e-6"))
LLRD = float(os.environ.get("SLOP_LLRD", "0.88"))
HEAD_LR_MULT = float(os.environ.get("SLOP_HEAD_LR_MULT", "2.2"))
MIN_LR = float(os.environ.get("SLOP_MIN_LR", "4.0e-7"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.025"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "6.0e-5"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.997"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
HARD_NEG_WEIGHT = float(os.environ.get("SLOP_HARD_NEG_WEIGHT", "1.18"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.40"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.22"))
AUC_MARGIN = float(os.environ.get("SLOP_AUC_MARGIN", "1.6"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.30"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.30"))
KD_DIGITAL_WEIGHT = float(os.environ.get("SLOP_KD_DIGITAL_WEIGHT", "0.14"))
KD_MARGIN = float(os.environ.get("SLOP_KD_MARGIN", "2.8"))
PRINT_FRAC = float(os.environ.get("SLOP_PRINT_FRAC", "0.45"))
SOCIAL_FRAC = float(os.environ.get("SLOP_SOCIAL_FRAC", "0.275"))


def build_llrd_param_groups(model: nn.Module, peak_lr: float, llrd: float, head_mult: float, wd: float) -> list[dict[str, Any]]:
    num_blocks = len(model.blocks)
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "pos_embed" in name or "cls_token" in name or "gamma" in name
        w_decay = 0.0 if is_no_decay else wd
        if name.startswith("head."):
            lr_mult = head_mult
            w_decay = 0.0
        elif name.startswith("norm."):
            lr_mult = 1.0
        elif name.startswith("blocks."):
            blk_idx = int(name.split(".")[1])
            lr_mult = llrd ** (num_blocks - 1 - blk_idx)
        else:
            # patch_embed, cls_token, pos_embed
            lr_mult = llrd ** num_blocks
        key = (round(lr_mult, 6), w_decay)
        buckets.setdefault(key, []).append(p)
    return [{"params": ps, "lr": peak_lr * mult, "lr_mult": mult, "weight_decay": w_d} for (mult, w_d), ps in buckets.items()]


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
        f"lr={PEAK_LR:.1e} llrd={LLRD} auc_w={AUC_LOSS_WEIGHT} hard_neg_w={HARD_NEG_WEIGHT} print_frac={PRINT_FRAC}",
        flush=True,
    )

    model = load_base_model(device)
    base_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    teacher_model = copy.deepcopy(model).eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    if INIT_CKPT and os.path.exists(INIT_CKPT):
        print(f"[init] Warm-starting weights from {INIT_CKPT}...", flush=True)
        model.load_state_dict(torch.load(INIT_CKPT, map_location=device, weights_only=True), strict=True)

    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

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

    def run_val_lazy(m_eval: nn.Module) -> dict[str, float]:
        gc.collect()
        pa.default_memory_pool().release_unused()
        torch.cuda.empty_cache()
        s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
        res, _ = evaluate_suite(m_eval, s, device)
        del s
        gc.collect()
        return res

    step0_metrics = run_val_lazy(ema_model)
    print(f"[val step=   0 BASELINE] {json.dumps(step0_metrics)} | RSS={rss_mb()}MB", flush=True)

    best_composite = step0_metrics["composite"]
    best_step = 0
    best_metrics = dict(step0_metrics)
    best_ckpt_path = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt_path)

    pool = ExactBalancedStreamingPoolV6(
        seed=SEED,
        shard_map=shard_map,
        cartoon_train_paths=cartoon_train,
        local_pack=local_pack,
        img_size=384,
        resize_short=440,
    )
    pool.start()
    print("[stream] Warming up v6 pre-2021 + frontier + Helium streaming queues (26s)...", flush=True)
    time.sleep(26.0)

    param_groups = build_llrd_param_groups(model, PEAK_LR, LLRD, HEAD_LR_MULT, WEIGHT_DECAY)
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
    r_bce = r_auc = r_feat = r_cons = 0.0
    r_n = 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            lr = lr_for_step(step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_feat = s_cons = 0.0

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

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, feats = forward_vit_with_features(model, xb)
                    bce_ex = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    if FOCAL_GAMMA > 0.0:
                        pt = torch.exp(-bce_ex)
                        bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex

                    sample_w = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                    sample_w = torch.where(is_hard_neg, sample_w * HARD_NEG_WEIGHT, sample_w)
                    bce = (bce_ex * sample_w).mean()

                    # Differentiable Pairwise ROC-AUC Margin Loss (separately on Digital & Wild-Print!)
                    auc_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if AUC_LOSS_WEIGHT > 0.0:
                        dig_m = ~is_print
                        pr_m = is_print
                        l_dig = pairwise_auc_margin_loss(logits[dig_m], yb[dig_m], margin=AUC_MARGIN, topk_frac=0.5)
                        l_pr = pairwise_auc_margin_loss(logits[pr_m], yb[pr_m], margin=AUC_MARGIN, topk_frac=0.5)
                        auc_loss = AUC_LOSS_WEIGHT * (0.45 * l_dig + 0.55 * l_pr)

                    # Selective frozen-teacher KD ONLY on clean/social NON-hard-neg natural photos (never paintings/vectors/posters!)
                    kd_dig = torch.zeros((), device=device, dtype=torch.float32)
                    kd_idx = torch.nonzero((~is_print) & (~is_hard_neg), as_tuple=False).squeeze(-1)
                    if KD_DIGITAL_WEIGHT > 0.0 and kd_idx.numel() > 0:
                        with torch.no_grad():
                            t_dig = teacher_model(xb[kd_idx]).squeeze(-1).float()
                        y_kd = yb[kd_idx]
                        kd_mask = (((y_kd > 0.5) & (t_dig > KD_MARGIN)) | ((y_kd < 0.5) & (t_dig < -KD_MARGIN))).float()
                        kd_dig = KD_DIGITAL_WEIGHT * (
                            (F.smooth_l1_loss(logits[kd_idx].float(), t_dig.clamp(-10.0, 10.0), beta=1.0, reduction="none") * kd_mask).sum()
                            / kd_mask.sum().clamp_min(1.0)
                        )

                    # Dual-View Clean-to-Recapture Representation & Logit Consistency (Mode 2)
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

                    loss = (bce + auc_loss + kd_dig + feat_loss + cons_loss + l2sp) / float(grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                s_bce += float(bce.item()) / float(grad_accum)
                s_auc += float(auc_loss.item()) / float(grad_accum)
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

            with torch.no_grad():
                for ema_p, p in zip(ema_model.parameters(), model.parameters()):
                    ema_p.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)

            r_bce += s_bce; r_auc += s_auc; r_feat += s_feat; r_cons += s_cons; r_n += 1
            if step % 60 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

            if step % 50 == 0 or step == 1:
                elapsed = time.time() - t_train_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                q_r = {k: q.qsize() for k, q in pool.real_queues.items()}
                q_f = {k: q.qsize() for k, q in pool.fake_queues.items()}
                print(
                    f"[step {step:4d}/{TOTAL_STEPS}] bce={r_bce/max(1,r_n):.4f} aucL={r_auc/max(1,r_n):.4f} "
                    f"feat={r_feat/max(1,r_n):.4f} cons={r_cons/max(1,r_n):.4f} lr={lr:.2e} speed={ips:.1f} img/s "
                    f"elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB qR={q_r} qF={q_f}",
                    flush=True,
                )
                r_bce = r_auc = r_feat = r_cons = 0.0; r_n = 0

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

    gc.collect()
    pa.default_memory_pool().release_unused()
    suite = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
    # Build top-3 checkpoint SWA soup in addition to WiSE-FT soups!
    best_sd_cpu = {k: v.cpu() for k, v in torch.load(best_ckpt_path, map_location="cpu", weights_only=True).items()}
    top3 = sorted(saved_ckpts, key=lambda x: x[1], reverse=True)[:3]
    swa_sd_cpu = None
    if len(top3) >= 2:
        sds = [torch.load(p, map_location="cpu", weights_only=True) for _, _, p in top3]
        swa_sd_cpu = {k: (sum(sd[k].float() for sd in sds) / float(len(sds))).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}

    soup_results: list[dict[str, Any]] = []
    export_alphas = {0.75, 0.85, 1.00}
    for alpha in (0.50, 0.75, 0.85, 1.00):
        blended = {k: ((1.0 - alpha) * base_sd_cpu[k].float() + alpha * best_sd_cpu[k].float()).to(base_sd_cpu[k].dtype) for k in base_sd_cpu}
        ema_model.load_state_dict(blended, strict=True)
        m, _ = evaluate_suite(ema_model, suite, device)
        print(f"[soup alpha={alpha:.2f}] {json.dumps(m)}", flush=True)
        entry: dict[str, Any] = {"name": f"wiseft_a{int(round(alpha*100)):03d}", "alpha": alpha, "val": m}
        if alpha in export_alphas:
            onnx_path = Path(f"/content/slop_check_{RUN_TAG}_a{int(round(alpha*100)):03d}_fp16.onnx")
            entry["export"] = export_verified_fp16_onnx(ema_model, onnx_path, suite.openfake_clean_x)
        soup_results.append(entry)

    if swa_sd_cpu is not None:
        ema_model.load_state_dict(swa_sd_cpu, strict=True)
        m_swa, _ = evaluate_suite(ema_model, suite, device)
        print(f"[soup top3_swa steps={[x[0] for x in top3]}] {json.dumps(m_swa)}", flush=True)
        onnx_swa = Path(f"/content/slop_check_{RUN_TAG}_swa3_fp16.onnx")
        soup_results.append({
            "name": "top3_swa",
            "steps": [x[0] for x in top3],
            "val": m_swa,
            "export": export_verified_fp16_onnx(ema_model, onnx_swa, suite.openfake_clean_x),
        })

    report = {
        "run_tag": RUN_TAG,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "base_repo": BASE_REPO,
        "base_rev": BASE_REV,
        "init_ckpt": INIT_CKPT or None,
        "seed": SEED,
        "total_steps": TOTAL_STEPS,
        "effective_batch_size": eff_batch,
        "samples_seen": TOTAL_STEPS * eff_batch,
        "peak_lr": PEAK_LR,
        "llrd": LLRD,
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
