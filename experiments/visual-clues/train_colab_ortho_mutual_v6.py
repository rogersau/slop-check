#!/usr/bin/env python3
"""
Hill-Climb Round 6B/6C (v6): Born-Again Cross-Architecture Mutual Teaching +
Clean-View Multi-Teacher Relational KD + Dual Social/Print EMA Invariance +
GRL Domain-Adversarial Head (0 extra ONNX bytes) + Anti-Shortcut CutMix + SAM
for our Deep Scan Orthogonal Champion (`siglip` | `dinov2` | `convnext`).

Takes ANY of our three orthogonal Deep Scan architectures (`SigLIP-Base/384`,
`DINOv2-Base/336`, or `ConvNeXt-Small/384`), warm-starts from its Round 3B/4/5
champion checkpoint, and distills the combined 3-sibling ensemble dark knowledge
(e.g., `ViT-384 v8 + the other two orthogonal backbones`) into ONE compact
~48–66 MiB Q4 browser model!

All training-only auxiliaries (GRL domain head, teachers, EMA) are discarded
before ONNX export — 0 extra inference bytes!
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
    fit_balanced_platt,
    load_base_model,
    rss_mb,
    set_seed,
)
from train_colab_vit384_distill_v8 import (
    apply_antishortcut_cutmix,
    grad_reverse,
    pairwise_relational_kd_loss,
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

STUDENT_ARCH = os.environ.get("SLOP_STUDENT_ARCH", "dinov2").strip().lower()
assert STUDENT_ARCH in ("dinov2", "siglip", "convnext"), f"Unknown SLOP_STUDENT_ARCH={STUDENT_ARCH}"
RUN_TAG = os.environ.get("SLOP_RUN_TAG", f"{STUDENT_ARCH}_mutual_v6")
OUT_DIR = Path(os.environ.get("SLOP_OUT_DIR", f"/content/slop_{RUN_TAG}_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
PACK_PATH = os.environ.get("SLOP_TRAIN_PACK", "/content/hillclimb_train_pack_v5.tar.gz")
INIT_CKPT = os.environ.get("SLOP_INIT_CKPT", "").strip()

# Up to 4 frozen sibling teachers (omit whichever arch is the student!)
TEACHER_SPECS = [
    ("vit", os.environ.get("SLOP_TEACHER_VIT", "").strip(), os.environ.get("SLOP_TEACHER_VIT_PLATT", "0.635226,-0.264322"), float(os.environ.get("SLOP_TEACHER_VIT_W", "0.35"))),
    ("dinov2", os.environ.get("SLOP_TEACHER_DINO", "").strip(), os.environ.get("SLOP_TEACHER_DINO_PLATT", "1.043802,-0.263732"), float(os.environ.get("SLOP_TEACHER_DINO_W", "0.35"))),
    ("convnext", os.environ.get("SLOP_TEACHER_CONV", "").strip(), os.environ.get("SLOP_TEACHER_CONV_PLATT", "0.801044,-0.003238"), float(os.environ.get("SLOP_TEACHER_CONV_W", "0.30"))),
    ("siglip", os.environ.get("SLOP_TEACHER_SIGLIP", "").strip(), os.environ.get("SLOP_TEACHER_SIGLIP_PLATT", "1.0,0.0"), float(os.environ.get("SLOP_TEACHER_SIGLIP_W", "0.35"))),
]

SEED = int(os.environ.get("SLOP_SEED", "20261401"))
TOTAL_STEPS = int(os.environ.get("SLOP_TOTAL_STEPS", "900"))
WARMUP_STEPS = int(os.environ.get("SLOP_WARMUP_STEPS", "60"))
EVAL_EVERY = int(os.environ.get("SLOP_EVAL_EVERY", "300"))
BB_PEAK_LR = float(os.environ.get("SLOP_BB_PEAK_LR", "1.2e-5"))
HEAD_LR = float(os.environ.get("SLOP_HEAD_LR", "8.0e-5"))
MIN_LR_RATIO = float(os.environ.get("SLOP_MIN_LR_RATIO", "0.06"))
LLRD = float(os.environ.get("SLOP_LLRD", "0.88"))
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
DISTILL_WEIGHT = float(os.environ.get("SLOP_DISTILL_WEIGHT", "0.42"))
REL_KD_WEIGHT = float(os.environ.get("SLOP_REL_KD_WEIGHT", "0.22"))
DISTILL_TEMP = float(os.environ.get("SLOP_DISTILL_TEMP", "1.5"))
CUTMIX_PROB = float(os.environ.get("SLOP_CUTMIX_PROB", "0.18"))
SAM_START_FRAC = float(os.environ.get("SLOP_SAM_START_FRAC", "0.60"))
SAM_RHO = float(os.environ.get("SLOP_SAM_RHO", "0.035"))
GRL_DOMAIN_WEIGHT = float(os.environ.get("SLOP_GRL_DOMAIN_WEIGHT", "0.05"))
SOCIAL_CONS_MULT = float(os.environ.get("SLOP_SOCIAL_CONS_MULT", "0.65"))
PRINT_FRAC = float(os.environ.get("SLOP_PRINT_FRAC", "0.45"))
SOCIAL_FRAC = float(os.environ.get("SLOP_SOCIAL_FRAC", "0.275"))


def build_student_and_helpers(arch: str, device: torch.device):
    if arch == "dinov2":
        from train_colab_dinov2_336_v5 import Dinov2MultiLayerDetectorV5, build_dinov2_llrd_groups
        import train_colab_dinov2_336_v5 as dino_mod
        model = Dinov2MultiLayerDetectorV5(img_size=336, drop_path_rate=0.15).to(device)
        feat_dim = int(model.backbone.embed_dim) * 6
        img_size = 336

        def make_groups(m):
            dino_mod.BB_PEAK_LR = BB_PEAK_LR
            dino_mod.HEAD_STAGE2_LR = HEAD_LR
            dino_mod.LLRD = LLRD
            dino_mod.WEIGHT_DECAY = WEIGHT_DECAY
            return build_dinov2_llrd_groups(m)

        def export_fn(m, sample_x, tag):
            # Export both Q4 bs32 and Q4 bs16 under /content/{tag}_q4_bs*.onnx
            import hashlib, inspect, numpy as np, onnx, onnxruntime as ort
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
            m_cpu = copy.deepcopy(m).cpu().float().eval()
            fp32_p = OUT_DIR / f"{tag}_fp32.onnx"
            kw: dict[str, Any] = {
                "export_params": True, "opset_version": 17, "do_constant_folding": True,
                "input_names": ["images"], "output_names": ["logits"],
                "dynamic_axes": {"images": {0: "batch"}, "logits": {0: "batch"}},
            }
            if "dynamo" in inspect.signature(torch.onnx.export).parameters:
                kw["dynamo"] = False
            torch.onnx.export(m_cpu, torch.randn(1, 3, 336, 336), str(fp32_p), **kw)
            onnx.checker.check_model(str(fp32_p))
            tb = sample_x[:12].float().cpu()
            with torch.no_grad():
                pt_l = m_cpu(tb).numpy().reshape(-1)
            info = {}
            for bs in (32, 16):
                q4_p = Path(f"/content/{tag}_q4_bs{bs}.onnx")
                q = MatMulNBitsQuantizer(model=str(fp32_p), bits=4, block_size=bs, is_symmetric=False)
                q.process()
                q.model.save_model_to_file(str(q4_p))
                sess = ort.InferenceSession(str(q4_p), providers=["CPUExecutionProvider"])
                ql = sess.run(["logits"], {"images": tb.numpy()})[0].reshape(-1)
                raw = q4_p.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                info[f"q4_bs{bs}"] = {
                    "path": str(q4_p), "bytes": len(raw), "sha256": sha,
                    "max_diff": round(float(np.max(np.abs(pt_l - ql))), 5),
                    "mean_diff": round(float(np.mean(np.abs(pt_l - ql))), 5),
                }
                print(f"[export:{tag}] Q4(bs{bs}) {len(raw):,} B ({len(raw)/1048576:.2f} MiB) sha={sha[:12]} max_d={info[f'q4_bs{bs}']['max_diff']:.5f}", flush=True)
                del sess
            if fp32_p.exists():
                fp32_p.unlink()
            del m_cpu; gc.collect()
            return info

        def set_gc(m, flag: bool):
            m.backbone.set_grad_checkpointing(flag)

        return model, feat_dim, img_size, make_groups, export_fn, set_gc

    if arch == "siglip":
        from train_colab_siglip384_v5 import SiglipMultiLayerDetector, build_siglip_llrd_groups
        import train_colab_siglip384_v5 as sig_mod
        model = SiglipMultiLayerDetector(drop_path_rate=0.15).to(device)
        feat_dim = int(model.backbone.embed_dim) * 5
        img_size = 384

        def make_groups(m):
            sig_mod.BB_PEAK_LR = BB_PEAK_LR
            sig_mod.HEAD_STAGE2_LR = HEAD_LR
            sig_mod.LLRD = LLRD
            sig_mod.WEIGHT_DECAY = WEIGHT_DECAY
            return build_siglip_llrd_groups(m)

        def export_fn(m, sample_x, tag):
            sig_mod.RUN_TAG = tag
            sig_mod.OUT_DIR = OUT_DIR
            return sig_mod.export_verified_siglip_onnx(m, sample_x)

        def set_gc(m, flag: bool):
            m.backbone.set_grad_checkpointing(flag)

        return model, feat_dim, img_size, make_groups, export_fn, set_gc

    # convnext
    from train_colab_convnext384_v5 import ConvNeXtMultiScaleDetector, build_convnext_llrd_groups
    import train_colab_convnext384_v5 as cnx_mod
    model = ConvNeXtMultiScaleDetector(drop_path_rate=0.20).to(device)
    feat_dim = sum(model.backbone.feature_info.channels()) * 2
    img_size = 384

    def make_groups(m):
        cnx_mod.BB_PEAK_LR = BB_PEAK_LR
        cnx_mod.HEAD_STAGE2_LR = HEAD_LR
        cnx_mod.WEIGHT_DECAY = WEIGHT_DECAY
        return build_convnext_llrd_groups(m)

    def export_fn(m, sample_x, tag):
        cnx_mod.RUN_TAG = tag
        cnx_mod.OUT_DIR = OUT_DIR
        return cnx_mod.export_verified_convnext_onnx(m, sample_x)

    def set_gc(m, flag: bool):
        if hasattr(m.backbone, "set_grad_checkpointing"):
            m.backbone.set_grad_checkpointing(flag)

    return model, feat_dim, img_size, make_groups, export_fn, set_gc


class MultiArchTeachers:
    """Loads up to 3 frozen orthogonal sibling teachers in BF16 and predicts calibrated log-odds on 384px clean inputs."""

    def __init__(self, device: torch.device, exclude_arch: str) -> None:
        self.teachers: list[dict[str, Any]] = []
        for name, ckpt, platt_s, w in TEACHER_SPECS:
            if name == exclude_arch or not ckpt or not os.path.exists(ckpt) or w <= 0.0:
                continue
            slope, intercept = [float(x) for x in platt_s.split(",")]
            if name == "vit":
                m = load_base_model(device)
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
                size = 384
            elif name == "dinov2":
                from train_colab_dinov2_336_v5 import Dinov2MultiLayerDetectorV5
                m = Dinov2MultiLayerDetectorV5(img_size=336, drop_path_rate=0.0).to(device)
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
                size = 336
            elif name == "convnext":
                from train_colab_convnext384_v5 import ConvNeXtMultiScaleDetector
                m = ConvNeXtMultiScaleDetector(drop_path_rate=0.0).to(device)
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
                size = 384
            elif name == "siglip":
                from train_colab_siglip384_v5 import SiglipMultiLayerDetector
                m = SiglipMultiLayerDetector(drop_path_rate=0.0).to(device)
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
                size = 384
            else:
                continue
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.teachers.append({"name": name, "model": m, "size": size, "slope": slope, "intercept": intercept, "weight": w})
        print(f"[teachers:{exclude_arch}] Loaded {len(self.teachers)} frozen sibling teachers: {[(t['name'], t['weight']) for t in self.teachers]}", flush=True)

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
    assert device.type == "cuda", "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    micro_batch, grad_accum = (32, 2) if vram_gb >= 18.0 else (16, 4)
    eff_batch = micro_batch * grad_accum

    print(
        f"[env:{RUN_TAG}] arch={STUDENT_ARCH} GPU={gpu_name} ({vram_gb:.1f} GiB) bf16={use_bf16} "
        f"batch={micro_batch}x{grad_accum}={eff_batch} steps={TOTAL_STEPS} lr={BB_PEAK_LR:.1e}/{HEAD_LR:.1e} "
        f"SAM={SAM_RHO}@{SAM_START_FRAC:.2f} CutMix={CUTMIX_PROB} GRL={GRL_DOMAIN_WEIGHT}",
        flush=True,
    )

    model, feat_dim, img_size, make_groups, export_fn, set_gc = build_student_and_helpers(STUDENT_ARCH, device)
    assert INIT_CKPT and os.path.exists(INIT_CKPT), f"Missing SLOP_INIT_CKPT={INIT_CKPT}"
    print(f"[init] Warm-starting {STUDENT_ARCH} from {INIT_CKPT}...", flush=True)
    init_sd_cpu = {k: v.cpu() for k, v in torch.load(INIT_CKPT, map_location="cpu", weights_only=True).items()}
    model.load_state_dict(init_sd_cpu, strict=True)
    for p in model.parameters():
        p.requires_grad_(True)
    set_gc(model, True)
    anchor_params = {name: p.detach().clone() for name, p in model.named_parameters() if name.startswith("backbone.") and p.ndim > 1}

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    domain_disc = nn.Sequential(
        nn.LayerNorm(feat_dim),
        nn.Linear(feat_dim, 128),
        nn.GELU(),
        nn.Linear(128, 3),
    ).to(device)

    teachers = MultiArchTeachers(device, exclude_arch=STUDENT_ARCH)
    # Always synthesize at 384px so 384px teachers see crisp native resolution, then bicubic-resize -> 336px if student is DINOv2!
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

    class _Resize336Wrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[-1] != 336:
                x = F.interpolate(x, size=(336, 336), mode="bicubic", align_corners=False)
            return self.inner(x)

    def run_val_lazy(m_eval: nn.Module, return_raw: bool = False):
        gc.collect()
        pa.default_memory_pool().release_unused()
        torch.cuda.empty_cache()
        s = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
        wrapped = _Resize336Wrapper(m_eval) if img_size == 336 else m_eval
        res, raw = evaluate_suite(wrapped, s, device)
        del s; gc.collect()
        return (res, raw) if return_raw else res

    step0_metrics, step0_raw = run_val_lazy(ema_model, return_raw=True)
    student_platt_slope, student_platt_intercept = fit_balanced_platt(step0_raw["dig_l"], step0_raw["dig_y"])
    print(
        f"[val step=   0 BASELINE] {json.dumps(step0_metrics)} | "
        f"platt=({student_platt_slope:.5f},{student_platt_intercept:.5f}) | RSS={rss_mb()}MB",
        flush=True,
    )
    del step0_raw

    best_comp, best_step, best_metrics = step0_metrics["composite"], 0, dict(step0_metrics)
    best_ckpt = OUT_DIR / f"best_ema_{RUN_TAG}.pt"
    torch.save(ema_model.state_dict(), best_ckpt)

    pool = ExactBalancedStreamingPoolV6(
        seed=SEED, shard_map=shard_map, cartoon_train_paths=cartoon_train, local_pack=local_pack, img_size=384, resize_short=440
    )
    pool.start()
    print(f"[stream] Warming up v6 streaming queues for {RUN_TAG} (24s)...", flush=True)
    time.sleep(24.0)

    param_groups = make_groups(model)
    param_groups.append({"params": list(domain_disc.parameters()), "lr": HEAD_LR * 2.0, "base_lr": HEAD_LR * 2.0, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=BB_PEAK_LR, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    history: list[dict[str, Any]] = [{"step": 0, "val": step0_metrics}]
    saved_ckpts: list[tuple[int, float, Path]] = []
    train_rng = random.Random(SEED + 9999)
    t_start = time.time()
    r_bce = r_auc = r_dist = r_cons = 0.0
    r_n = 0

    def to_student_res(x384: torch.Tensor) -> torch.Tensor:
        if img_size == 384:
            return x384
        return F.interpolate(x384, size=(img_size, img_size), mode="bicubic", align_corners=False)

    try:
        sam_start_step = int(TOTAL_STEPS * SAM_START_FRAC)
        for step in range(1, TOTAL_STEPS + 1):
            if step <= WARMUP_STEPS:
                mult = float(step) / float(max(1, WARMUP_STEPS))
            else:
                prog = float(step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
                mult = MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg["base_lr"]) * mult
            cur_lr = BB_PEAK_LR * mult

            use_sam = (SAM_RHO > 0.0) and (step >= sam_start_step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            s_bce = s_auc = s_dist = s_cons = 0.0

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
                xb_mix384, yb_soft, cm_mask = apply_antishortcut_cutmix(xb384, yb, is_print, train_rng)

                t_log_odds = None
                if (DISTILL_WEIGHT > 0.0 or REL_KD_WEIGHT > 0.0) and teachers.teachers:
                    xc384 = gpu_aug.normalize(xb_clean_u8)
                    t_in = torch.where((mb >= 1).view(-1, 1, 1, 1), xc384, xb384)
                    t_log_odds = teachers.predict_calibrated_log_odds(t_in, amp_dtype)

                fetched_mbs.append((to_student_res(xb_mix384), xb_clean_u8, mb, is_print, yb, yb_soft, cm_mask, is_hard_neg, t_log_odds))

            n_micro = len(fetched_mbs)

            def compute_and_backward(record_stats: bool) -> None:
                nonlocal s_bce, s_auc, s_dist, s_cons
                for xb_m, xb_clean_u8, mb, is_print, yb_hard, yb_soft, cm_mask, is_hard_neg, t_log_odds in fetched_mbs:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, feats = model.forward_with_features(xb_m)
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

                        feat_loss = torch.zeros((), device=device, dtype=torch.float32)
                        cons_loss = torch.zeros((), device=device, dtype=torch.float32)
                        deg_idx = torch.nonzero((mb >= 1) & (~cm_mask), as_tuple=False).squeeze(-1)
                        if deg_idx.numel() > 0:
                            with torch.no_grad():
                                xc_stu = to_student_res(gpu_aug.normalize(xb_clean_u8[deg_idx]))
                                c_logits, c_feats = ema_model.forward_with_features(xc_stu)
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
                                if p.requires_grad and name in anchor_params:
                                    l2sp = l2sp + torch.sum((p.float() - anchor_params[name].float()) ** 2)
                            l2sp = 0.5 * L2SP_LAMBDA * l2sp

                        loss = (bce + auc_loss + dist_loss + feat_loss + cons_loss + grl_loss + l2sp) / float(n_micro)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if record_stats:
                        s_bce += float(bce.item()) / float(n_micro)
                        s_auc += float(auc_loss.item()) / float(n_micro)
                        s_dist += float(dist_loss.item()) / float(n_micro)
                        s_cons += float(cons_loss.item()) / float(n_micro)

            compute_and_backward(record_stats=True)
            if scaler.is_enabled():
                scaler.unscale_(optimizer)

            if use_sam:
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
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)

            r_bce += s_bce; r_auc += s_auc; r_dist += s_dist; r_cons += s_cons; r_n += 1
            if step % 60 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()
            if step % 50 == 0 or step == 1:
                elapsed = time.time() - t_start
                ips = (step * eff_batch) / max(1e-3, elapsed)
                print(
                    f"[step {step:4d}/{TOTAL_STEPS} sam={int(use_sam)}] bce={r_bce/max(1,r_n):.4f} aucL={r_auc/max(1,r_n):.4f} "
                    f"dist={r_dist/max(1,r_n):.4f} cons={r_cons/max(1,r_n):.4f} lr={cur_lr:.2e} speed={ips:.1f} img/s "
                    f"elapsed={elapsed/60:.1f}m RSS={rss_mb()}MB",
                    flush=True,
                )
                r_bce = r_auc = r_dist = r_cons = 0.0; r_n = 0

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
                print(f"[val step={step:4d}] ({tag}) {json.dumps(m)}", flush=True)
                history.append({"step": step, "val": m, "is_best": improved})
    finally:
        pool.stop()

    del teachers, domain_disc
    gc.collect()
    torch.cuda.empty_cache()

    # Evaluate candidates: best single checkpoint, top3_swa, and 40/60 Ratatouille blend with init_ckpt!
    suite = ValSuiteV3(**torch.load(val_cache, map_location="cpu", weights_only=False, mmap=True))
    set_gc(ema_model, False)
    eval_wrapped = _Resize336Wrapper(ema_model) if img_size == 336 else ema_model

    best_sd = {k: v.cpu() for k, v in torch.load(best_ckpt, map_location="cpu", weights_only=True).items()}
    candidates: list[tuple[str, dict[str, torch.Tensor]]] = [(f"best_s{best_step}", best_sd)]

    top3 = sorted(saved_ckpts, key=lambda x: x[1], reverse=True)[:3]
    if len(top3) >= 2:
        sds = [torch.load(p, map_location="cpu", weights_only=True) for _, _, p in top3]
        swa_sd = {k: (sum(sd[k].float() for sd in sds) / float(len(sds))).to(best_sd[k].dtype) for k in best_sd}
        candidates.append((f"swa3", swa_sd))
        blend_sd = {k: (0.40 * init_sd_cpu[k].float() + 0.60 * swa_sd[k].float()).to(best_sd[k].dtype) for k in best_sd}
        candidates.append(("blend60", blend_sd))
    else:
        blend_sd = {k: (0.40 * init_sd_cpu[k].float() + 0.60 * best_sd[k].float()).to(best_sd[k].dtype) for k in best_sd}
        candidates.append(("blend60", blend_sd))

    cand_reports = []
    sample_x = F.interpolate(suite.openfake_clean_x[:12], size=(336, 336), mode="bicubic", align_corners=False) if img_size == 336 else suite.openfake_clean_x[:12]

    for cname, csd in candidates:
        ema_model.load_state_dict(csd, strict=True)
        m, raw = evaluate_suite(eval_wrapped, suite, device)
        ps, pi = fit_balanced_platt(raw["dig_l"], raw["dig_y"])
        print(f"[cand {cname}] comp={m['composite']:.5f} platt=({ps:.6f},{pi:.6f}) {json.dumps(m)}", flush=True)
        cand_reports.append({"name": cname, "val": m, "platt_slope": ps, "platt_intercept": pi, "sd": csd})

    cand_reports.sort(key=lambda r: r["val"]["composite"], reverse=True)
    # Export top 2 candidates (e.g. winner + runner-up if distinct) so we can verify both on held-out eval!
    exported = []
    for idx, cr in enumerate(cand_reports[:2]):
        ema_model.load_state_dict(cr["sd"], strict=True)
        tag = f"{RUN_TAG}_{cr['name']}"
        torch.save(cr["sd"], OUT_DIR / f"{tag}.pt")
        exp_info = export_fn(ema_model, sample_x, tag)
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

    report = {
        "run_tag": RUN_TAG,
        "student_arch": STUDENT_ARCH,
        "init_ckpt": INIT_CKPT,
        "gpu": gpu_name,
        "total_steps": TOTAL_STEPS,
        "duration_seconds": round(time.time() - t_start, 1),
        "step0_baseline": step0_metrics,
        "best_step": best_step,
        "best_metrics": best_metrics,
        "exported": exported,
        "history": history,
    }
    Path(f"/content/train_metrics_{RUN_TAG}.json").write_text(json.dumps(report, indent=2))
    print(f"[DONE:{RUN_TAG}] Report & exported Q4 ONNX models saved!", flush=True)


if __name__ == "__main__":
    main()
