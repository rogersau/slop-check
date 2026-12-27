#!/usr/bin/env python3
"""
Round 4 Hill-Climb: Warm-started 600-step polish of DINOv2-Base/336 (v4) on
Colab L4 bf16 using all 5 new DeepSeek-verified permissive HF Parquet datasets
(Rapidata 61-model text/sign benchmark, bitmind/nano-banana, British Library
covers/engravings, AdGaze-3500 real ads, and TextOCR_OCR real street scenes) +
exact class-symmetric per-batch Mode quotas (40% wild print / 60% digital to
lift digital accuracy alongside real physical-print ROC-AUC).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_colab_dinov2_336_v3 import (
    Dinov2MultiLayerDetector,
    GpuWildCameraPrintAugmenter336,
    IMG_SIZE,
    ValSuiteV3_336,
    build_or_load_val_suite_336_v3,
    ensure_cartoonset10k,
    evaluate_suite_336,
    export_verified_q4_onnx,
    fit_balanced_platt,
    rss_mb,
    set_seed,
)
from train_colab_vit384_v4 import (
    ExactBalancedStreamingPoolV5,
    discover_all_shards_v4,
)

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_dinov2_v4_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "dinov2_b336_print_v4")
RESUME_CKPT = os.environ.get("SLOP_RESUME_CKPT", "/content/slop_dinov2_v3_out/best_ema_dinov2_b336_print_v3.pt")

SEED = int(os.environ.get("SLOP_SEED", "20261234"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "600"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "200"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "1.0e-5"))
HEAD_LR = float(os.environ.get("SLOP_HEAD_LR", "8.0e-5"))
MIN_LR_RATIO = 0.10
WEIGHT_DECAY = 0.02
L2SP_LAMBDA = 6.0e-5
EMA_DECAY = 0.995
FOCAL_GAMMA = 0.5
PRINT_BCE_WEIGHT = 1.25
FEAT_ALIGN_WEIGHT = 0.25
LOGIT_CONS_WEIGHT = 0.25


def resize_u8_batch_336(x_u8: torch.Tensor) -> torch.Tensor:
    if x_u8.shape[-1] == IMG_SIZE and x_u8.shape[-2] == IMG_SIZE:
        return x_u8
    return (
        F.interpolate(x_u8.float(), size=(IMG_SIZE, IMG_SIZE), mode="bicubic", align_corners=False, antialias=True)
        .clamp_(0.0, 255.0)
        .to(torch.uint8)
    )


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
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | bf16={use_bf16} | steps={TOTAL_STEPS} "
        f"({TOTAL_STEPS*eff_batch:,} imgs) | resume={RESUME_CKPT}",
        flush=True,
    )

    cartoon_all = ensure_cartoonset10k()
    cartoon_train = cartoon_all[:-500] if len(cartoon_all) > 600 else []
    cartoon_val = cartoon_all[-500:] if len(cartoon_all) > 600 else []
    shard_map = discover_all_shards_v4()

    v3_val = Path("/content/slop_dinov2_v3_out/val_suite_v3_336.pt")
    if v3_val.exists():
        print(f"[val] Reusing exact cached 336x336 val suite from {v3_val}...", flush=True)
        suite = ValSuiteV3_336(**torch.load(v3_val, map_location="cpu", weights_only=False))
    else:
        suite = build_or_load_val_suite_336_v3(shard_map, cartoon_val)

    model = Dinov2MultiLayerDetector(img_size=IMG_SIZE, drop_path_rate=0.15).to(device)
    anchor_params = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if name.startswith("backbone.") and p.ndim > 1
    }
    assert os.path.exists(RESUME_CKPT), f"Missing resume checkpoint {RESUME_CKPT}"
    model.load_state_dict(torch.load(RESUME_CKPT, map_location=device, weights_only=True), strict=True)
    model.backbone.set_grad_checkpointing(True)
    for name, p in model.named_parameters():
        is_blk = name.startswith("backbone.blocks.") and int(name.split(".")[2]) >= 4
        p.requires_grad_(name.startswith("head.") or is_blk or name.startswith("backbone.norm."))

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    m0, _ = evaluate_suite_336(ema_model, suite, device)
    print(f"[val step=   0 RESUME-V3] {json.dumps(m0)}", flush=True)
    best_comp, best_step, best_metrics = m0["composite"], 0, dict(m0)
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt)

    gpu_aug = GpuWildCameraPrintAugmenter336(device)
    pool = ExactBalancedStreamingPoolV5(seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train)
    pool.start()
    print("[stream] Warming up v5 exact-balanced streaming queues for DINOv2 v4 (22s)...", flush=True)
    time.sleep(22.0)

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
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_d, "weight_decay": WEIGHT_DECAY, "base_lr": BB_PEAK_LR},
            {"params": bb_nd, "weight_decay": 0.0, "base_lr": BB_PEAK_LR},
            {"params": head_p, "weight_decay": 0.0, "base_lr": HEAD_LR},
        ],
        lr=BB_PEAK_LR,
        betas=(0.9, 0.999),
    )
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    train_rng = random.Random(SEED + 9999)
    t_start = time.time()
    history: list[dict[str, Any]] = [{"step": 0, "val": m0}]
    r_bce = r_feat = r_cons = 0.0
    r_n = 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            warmup = 50
            if step <= warmup:
                mult = float(step) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, TOTAL_STEPS - warmup))
                mult = MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg["base_lr"]) * mult
            cur_lr = BB_PEAK_LR * mult

            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_feat = s_cons = 0.0

            for _ in range(grad_accum):
                xb_in_u8, xb_clean_u8, mb, yb = pool.next_exact_balanced_batch(micro_batch, train_rng)
                xb_in_u8 = resize_u8_batch_336(xb_in_u8.to(device, non_blocking=True))
                xb_clean_u8 = resize_u8_batch_336(xb_clean_u8.to(device, non_blocking=True))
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
                    if pr_idx.numel() > 0:
                        with torch.no_grad():
                            xc_norm = gpu_aug.normalize(xb_clean_u8[pr_idx])
                            c_logits, c_feats = ema_model.forward_with_features(xc_norm)
                            c_logits = c_logits.float()
                            c_feats_n = F.normalize(c_feats.float(), dim=-1)
                        r_feats_n = F.normalize(feats[pr_idx].float(), dim=-1)
                        feat_loss = FEAT_ALIGN_WEIGHT * (1.0 - torch.sum(r_feats_n * c_feats_n, dim=-1)).mean()
                        y_pr = yb[pr_idx]
                        cm = (((y_pr > 0.5) & (c_logits > 1.8)) | ((y_pr < 0.5) & (c_logits < -1.8))).float()
                        cons_loss = LOGIT_CONS_WEIGHT * (
                            (F.smooth_l1_loss(logits[pr_idx].float(), c_logits.clamp(-8.0, 8.0), beta=1.0, reduction="none") * cm).sum()
                            / cm.sum().clamp_min(1.0)
                        )

                    l2sp = torch.zeros((), device=device, dtype=torch.float32)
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

            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)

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
                history.append({"step": step, "val": m, "is_best": improved})
    finally:
        pool.stop()

    print(f"\n[final:v4] Reloading best EMA checkpoint from step {best_step} (composite={best_comp:.5f})...", flush=True)
    ema_model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    ema_model.backbone.set_grad_checkpointing(False)
    final_metrics, final_raw = evaluate_suite_336(ema_model, suite, device)
    slope, intercept = fit_balanced_platt(final_raw["dig_l"], final_raw["dig_y"])
    print(f"[calibration] Class-balanced Platt: slope={slope:.8f}, intercept={intercept:.8f}", flush=True)

    # Set global RUN_TAG in v3 exporter module so export path matches v4!
    import train_colab_dinov2_336_v3 as v3m
    v3m.RUN_TAG = RUN_TAG
    v3m.OUT_DIR = OUT_DIR
    export_info = export_verified_q4_onnx(ema_model, suite.openfake_clean_x)
    report = {
        "run_tag": RUN_TAG,
        "resume_ckpt": RESUME_CKPT,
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
    print(f"[DONE:{RUN_TAG}] Saved report & Q4 ONNX!", flush=True)


if __name__ == "__main__":
    main()
