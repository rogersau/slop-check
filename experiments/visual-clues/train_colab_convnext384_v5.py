#!/usr/bin/env python3
"""
Hill-Climb Round 2/3 (v5): Pure-Convolutional Orthogonal Deep-Scan Candidate:
  `convnext_small.fb_in22k_ft_in1k_384` (50.2M params, 384x384)
  with 4-Stage Multi-Scale Feature Fusion Head ([stage1 mean+std, stage2 mean+std,
  stage3 mean+std]) and exact v6 Pre-2021 + Helium + Wild-Print Physics v3 pipeline.

Why ConvNeXt-Small/384 is maximally orthogonal to BOTH ViT-Small/384 and DINOv2-Base/336:
  - Pure hierarchical 7x7 depthwise convolutions (no 16x16 / 14x14 patch grid!)
  - Naturally captures multi-scale local texture: brush craquelure, sensor grain,
    CMYK halftone rosettes, smartphone ISP halos, and diffusion upsampling residuals.
  - Because >92% of ConvNeXt parameters live in pointwise Linear (MatMul) layers,
    Q4 MatMulNBits exports at ~33 MiB (2 shards <17 MiB) with tiny parity drift,
    AND FP16 exports cleanly at ~96 MiB if needed.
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
    ValSuiteV3,
    build_or_load_val_suite_v3,
    ensure_cartoonset10k,
    evaluate_suite,
    fit_balanced_platt,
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

OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", "/content/slop_convnext384_v5_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_TAG = os.environ.get("SLOP_RUN_TAG", "convnext_s384_print_v5")
BACKBONE_NAME = os.environ.get("SLOP_BACKBONE", "convnext_small.fb_in22k_ft_in1k_384")
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/hillclimb_train_pack_v3.tar.gz")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "").strip()

SEED = int(os.environ.get("SLOP_SEED", "20261245"))
STAGE1_STEPS = int(os.environ.get("SLOP_STAGE1_STEPS", "120"))
STAGE2_END = int(os.environ.get("SLOP_STAGE2_END", "900"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "1800"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
HEAD_STAGE1_LR = float(os.environ.get("SLOP_HEAD_STAGE1_LR", "1.5e-3"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "6.0e-5"))
HEAD_STAGE2_LR = float(os.environ.get("SLOP_HEAD_STAGE2_LR", "3.0e-4"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.06"))
WEIGHT_DECAY = float(os.environ.get("SLOP_WEIGHT_DECAY", "0.025"))
L2SP_LAMBDA = float(os.environ.get("SLOP_L2SP_LAMBDA", "3.0e-5"))
EMA_DECAY = float(os.environ.get("SLOP_EMA_DECAY", "0.996"))
FOCAL_GAMMA = float(os.environ.get("SLOP_FOCAL_GAMMA", "0.5"))
HARD_NEG_WEIGHT = float(os.environ.get("SLOP_HARD_NEG_WEIGHT", "1.18"))
PRINT_BCE_WEIGHT = float(os.environ.get("SLOP_PRINT_BCE_WEIGHT", "1.35"))
AUC_LOSS_WEIGHT = float(os.environ.get("SLOP_AUC_LOSS_WEIGHT", "0.24"))
AUC_MARGIN = float(os.environ.get("SLOP_AUC_MARGIN", "1.6"))
FEAT_ALIGN_WEIGHT = float(os.environ.get("SLOP_FEAT_ALIGN_WEIGHT", "0.28"))
LOGIT_CONS_WEIGHT = float(os.environ.get("SLOP_LOGIT_CONS_WEIGHT", "0.28"))


class ConvNeXtMultiScaleDetector(nn.Module):
    """Multi-scale ConvNeXt forensic detector fusing stages 1, 2, 3 (mean + spatial std)."""

    def __init__(self, backbone_name: str = BACKBONE_NAME, drop_path_rate: float = 0.2) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            features_only=True,
            out_indices=(1, 2, 3),
            drop_path_rate=drop_path_rate,
        )
        chs = self.backbone.feature_info.channels()  # e.g. [192, 384, 768]
        total_dim = sum(chs) * 2  # mean + std per stage = 2688
        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(0.20),
            nn.Linear(total_dim, 384),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(384, 1),
        )

    def forward_with_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats_list = self.backbone(images)
        pooled = []
        for f in feats_list:
            m = f.mean(dim=(2, 3))
            s = torch.sqrt(f.var(dim=(2, 3), unbiased=False) + 1e-6)
            pooled.append(m)
            pooled.append(s)
        feat = torch.cat(pooled, dim=-1)
        logits = self.head(feat).squeeze(-1)
        return logits, feat

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(images)
        return logits.unsqueeze(-1)


def build_convnext_llrd_groups(model: ConvNeXtMultiScaleDetector) -> list[dict[str, Any]]:
    stage_mult = {"stem": 0.25, "stages_0": 0.35, "stages_1": 0.55, "stages_2": 0.80, "stages_3": 1.0}
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias") or "gamma" in name
        wd = 0.0 if is_no_decay else WEIGHT_DECAY
        if name.startswith("head."):
            blr = HEAD_STAGE2_LR
            wd = 0.0
        else:
            mult = 1.0
            for k, v in stage_mult.items():
                if k in name:
                    mult = v
                    break
            blr = BB_PEAK_LR * mult
        key = (round(blr, 10), wd)
        buckets.setdefault(key, []).append(p)
    return [{"params": ps, "lr": blr, "base_lr": blr, "weight_decay": wd} for (blr, wd), ps in buckets.items()]


def export_verified_convnext_onnx(model: nn.Module, sample_x: torch.Tensor) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    m_cpu = copy.deepcopy(model).cpu().float().eval()
    fp32_path = OUT_DIR / f"{RUN_TAG}_fp32.onnx"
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

    test_batch = sample_x[:12].float().cpu()
    with torch.no_grad():
        pt_logits = m_cpu(test_batch).numpy().reshape(-1)

    out_info: dict[str, Any] = {}
    for bs in (32, 16):
        q4_path = Path(f"/content/{RUN_TAG}_q4_bs{bs}.onnx")
        q = MatMulNBitsQuantizer(model=str(fp32_path), bits=4, block_size=bs, is_symmetric=False)
        q.process()
        q.model.save_model_to_file(str(q4_path))
        sess = ort.InferenceSession(str(q4_path), providers=["CPUExecutionProvider"])
        q_logits = sess.run(["logits"], {"images": test_batch.numpy()})[0].reshape(-1)
        raw = q4_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        max_d = float(np.max(np.abs(pt_logits - q_logits)))
        mean_d = float(np.mean(np.abs(pt_logits - q_logits)))
        print(
            f"[export] ConvNeXt Q4(bs{bs}): {len(raw):,} B ({len(raw)/1048576:.2f} MiB) | "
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
        f"[env:{RUN_TAG}] GPU={gpu_name} ({vram_gb:.1f} GiB) | backbone={BACKBONE_NAME} | "
        f"batch={micro_batch}x{grad_accum}={eff_batch} | steps={TOTAL_STEPS} ({TOTAL_STEPS*eff_batch:,} imgs)",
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

    model = ConvNeXtMultiScaleDetector(BACKBONE_NAME).to(device)
    if INIT_CKPT and os.path.exists(INIT_CKPT):
        print(f"[init] Warm-starting ConvNeXt weights from {INIT_CKPT}...", flush=True)
        model.load_state_dict(torch.load(INIT_CKPT, map_location=device, weights_only=True), strict=True)
    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if name.startswith("backbone.") and p.ndim > 1}
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("head.") or STAGE1_STEPS <= 0)
    if STAGE1_STEPS <= 0 and hasattr(model.backbone, "set_grad_checkpointing"):
        model.backbone.set_grad_checkpointing(True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gpu_aug = GpuWildCameraPrintAugmenterV5(device, img_size=384, notch_prob=0.18)
    pool = ExactBalancedStreamingPoolV6(
        seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train, local_pack=local_pack, img_size=384, resize_short=440
    )
    pool.start()
    print("[stream] Warming up v6 streaming queues for ConvNeXt (24s)...", flush=True)
    time.sleep(24.0)

    if STAGE1_STEPS <= 0:
        optimizer = torch.optim.AdamW(build_convnext_llrd_groups(model), lr=BB_PEAK_LR, betas=(0.9, 0.999))
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=HEAD_STAGE1_LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    train_rng = random.Random(SEED + 9999)
    t_start = time.time()
    best_comp, best_step, best_metrics = -1.0, 0, {}
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    saved_ckpts: list[tuple[int, float, Path]] = []
    history: list[dict[str, Any]] = []
    r_bce = r_auc = r_feat = r_cons = 0.0
    r_n = 0

    try:
        for step in range(1, TOTAL_STEPS + 1):
            if step == STAGE1_STEPS + 1:
                m_s1 = run_val_lazy(ema_model)
                print(f"[val step={STAGE1_STEPS:4d} STAGE1-HEAD] {json.dumps(m_s1)}", flush=True)
                history.append({"step": STAGE1_STEPS, "stage": 1, "val": m_s1})
                if m_s1["composite"] > best_comp:
                    best_comp, best_step, best_metrics = m_s1["composite"], STAGE1_STEPS, dict(m_s1)
                    torch.save(ema_model.state_dict(), best_ckpt)
                for p in model.parameters():
                    p.requires_grad_(True)
                if hasattr(model.backbone, "set_grad_checkpointing"):
                    model.backbone.set_grad_checkpointing(True)
                optimizer = torch.optim.AdamW(build_convnext_llrd_groups(model), lr=BB_PEAK_LR, betas=(0.9, 0.999))

            p_frac, s_frac = (0.25, 0.35) if step <= STAGE2_END else (0.45, 0.275)
            stage_id = 1 if step <= STAGE1_STEPS else (2 if step <= STAGE2_END else 3)

            if step <= STAGE1_STEPS:
                prog = float(step) / float(max(1, STAGE1_STEPS))
                cur_lr = HEAD_STAGE1_LR * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
            else:
                s2_step = step - STAGE1_STEPS - 1
                s2_total = max(1, TOTAL_STEPS - STAGE1_STEPS)
                warmup = 80
                mult = float(s2_step + 1) / float(warmup) if s2_step < warmup else MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s2_step - warmup) / float(max(1, s2_total - warmup)))))
                for pg in optimizer.param_groups:
                    pg["lr"] = float(pg["base_lr"]) * mult
                cur_lr = BB_PEAK_LR * mult

            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_feat = s_cons = 0.0

            # Pool returns exact-balanced 32-image chunks; slice into micro_batch (16 or 32)
            chunks_needed = max(1, eff_batch // 32)
            micro_batches_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for _ in range(chunks_needed):
                c_in, c_cl, c_m, c_y, c_hn = pool.next_exact_balanced_batch(
                    32, train_rng, print_frac=p_frac, social_frac=s_frac
                )
                if micro_batch == 32:
                    micro_batches_list.append((c_in, c_cl, c_m, c_y, c_hn))
                else:
                    # Preserve class balance across each 16-image half-chunk
                    pos_i = torch.nonzero(c_y > 0.5, as_tuple=False).squeeze(-1)
                    neg_i = torch.nonzero(c_y <= 0.5, as_tuple=False).squeeze(-1)
                    half_p = pos_i.numel() // 2
                    half_n = neg_i.numel() // 2
                    idx1 = torch.cat([pos_i[:half_p], neg_i[:half_n]], dim=0)
                    idx2 = torch.cat([pos_i[half_p:], neg_i[half_n:]], dim=0)
                    for idx in (idx1, idx2):
                        micro_batches_list.append((c_in[idx], c_cl[idx], c_m[idx], c_y[idx], c_hn[idx]))

            n_micro = len(micro_batches_list)
            for xb_in_u8, xb_clean_u8, mb, yb, is_hard_neg in micro_batches_list:
                xb_in_u8 = xb_in_u8.to(device, non_blocking=True)
                xb_clean_u8 = xb_clean_u8.to(device, non_blocking=True)
                mb = mb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                is_hard_neg = is_hard_neg.to(device, non_blocking=True)

                xb = gpu_aug(xb_in_u8, mb)
                is_print = mb == 2

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, feats = model.forward_with_features(xb)
                    bce_ex = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                    if FOCAL_GAMMA > 0.0:
                        pt = torch.exp(-bce_ex)
                        bce_ex = ((1.0 - pt).clamp_(0.0, 1.0) ** FOCAL_GAMMA) * bce_ex
                    sw = torch.where(is_print, torch.tensor(PRINT_BCE_WEIGHT, device=device), torch.tensor(1.0, device=device))
                    sw = torch.where(is_hard_neg, sw * HARD_NEG_WEIGHT, sw)
                    task_loss = (bce_ex * sw).mean()

                    auc_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if AUC_LOSS_WEIGHT > 0.0:
                        l_dig = pairwise_auc_margin_loss(logits[~is_print], yb[~is_print], margin=AUC_MARGIN, topk_frac=0.5)
                        l_pr = pairwise_auc_margin_loss(logits[is_print], yb[is_print], margin=AUC_MARGIN, topk_frac=0.5)
                        auc_loss = AUC_LOSS_WEIGHT * (0.50 * l_dig + 0.50 * l_pr)

                    feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                    cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                    pr_idx = torch.nonzero(is_print, as_tuple=False).squeeze(-1)
                    if step > STAGE1_STEPS and pr_idx.numel() > 0:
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
                    if step > STAGE1_STEPS and L2SP_LAMBDA > 0.0:
                        for name, p in model.named_parameters():
                            if p.requires_grad and name in anchor_params:
                                l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                        l2sp = 0.5 * L2SP_LAMBDA * l2sp

                    loss = (task_loss + auc_loss + feat_loss + cons_loss + l2sp) / float(n_micro)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                s_bce += float(task_loss.item()) / float(n_micro)
                s_auc += float(auc_loss.item()) / float(n_micro)
                s_feat += float(feat_loss.item()) / float(n_micro)
                s_cons += float(cons_loss.item()) / float(n_micro)

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            ema_d = min(EMA_DECAY, float(1 + step) / float(10 + step))
            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(ema_d).add_(p.data, alpha=1.0 - ema_d)

            r_bce += s_bce; r_auc += s_auc; r_feat += s_feat; r_cons += s_cons; r_n += 1
            if step % 60 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()
            if step % 50 == 0 or step == 1:
                elapsed = time.time() - t_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                print(
                    f"[step {step:4d}/{TOTAL_STEPS} stg={stage_id}] bce={r_bce/max(1,r_n):.4f} aucL={r_auc/max(1,r_n):.4f} "
                    f"feat={r_feat/max(1,r_n):.4f} cons={r_cons/max(1,r_n):.4f} lr={cur_lr:.2e} speed={ips:.1f} img/s "
                    f"elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB",
                    flush=True,
                )
                r_bce = r_auc = r_feat = r_cons = 0.0; r_n = 0

            if step % EVAL_EVERY == 0 or step == TOTAL_STEPS:
                m = run_val_lazy(ema_model)
                ck_path = OUT_DIR / f"ema_{RUN_TAG}_step{step}.pt"
                torch.save(ema_model.state_dict(), ck_path)
                saved_ckpts.append((step, m["composite"], ck_path))
                improved = m["composite"] > best_comp
                if improved:
                    best_comp, best_step, best_metrics = m["composite"], step, dict(m)
                    torch.save(ema_model.state_dict(), best_ckpt)
                tag = "NEW BEST!" if improved else f"best@{best_step}={best_comp:.5f}"
                print(f"[val step={step:4d} stg={stage_id}] ({tag}) {json.dumps(m)}", flush=True)
                history.append({"step": step, "stage": stage_id, "val": m, "is_best": improved})
    finally:
        pool.stop()

    suite = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
    best_sd = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    top3 = sorted(saved_ckpts, key=lambda x: x[1], reverse=True)[:3]
    selected_name = f"best_step{best_step}"
    if len(top3) >= 2:
        sds = [torch.load(p, map_location="cpu", weights_only=True) for _, _, p in top3]
        swa_sd = {k: (sum(sd[k].float() for sd in sds) / float(len(sds))).to(best_sd[k].dtype) for k in best_sd}
        ema_model.load_state_dict(swa_sd, strict=True)
        m_swa, _ = evaluate_suite(ema_model, suite, device)
        print(f"[soup top3_swa steps={[x[0] for x in top3]}] {json.dumps(m_swa)}", flush=True)
        if m_swa["composite"] > best_comp:
            best_comp = m_swa["composite"]
            best_metrics = dict(m_swa)
            best_sd = swa_sd
            selected_name = f"top3_swa_{[x[0] for x in top3]}"
            torch.save(best_sd, best_ckpt)
    print(f"\n[final] Exporting ConvNeXt {selected_name} (composite={best_comp:.5f})...", flush=True)
    ema_model.load_state_dict(best_sd, strict=True)
    if hasattr(ema_model.backbone, "set_grad_checkpointing"):
        ema_model.backbone.set_grad_checkpointing(False)
    final_metrics, final_raw = evaluate_suite(ema_model, suite, device)
    slope, intercept = fit_balanced_platt(final_raw["dig_l"], final_raw["dig_y"])
    print(f"[calibration] ConvNeXt Platt: slope={slope:.8f}, intercept={intercept:.8f}", flush=True)
    export_info = export_verified_convnext_onnx(ema_model, suite.openfake_clean_x)
    report = {
        "run_tag": RUN_TAG,
        "backbone": BACKBONE_NAME,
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
    print(f"[DONE:{RUN_TAG}] Report & ConvNeXt Q4 ONNX saved!", flush=True)


if __name__ == "__main__":
    main()
