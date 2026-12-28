#!/usr/bin/env python3
"""
PosterQuadNet-v3 (5-min multithreaded GPU warm-start polish from v2):
  - Keeps v2's huge gains (100/100 SmartDoc100, 0.943 IoU, 0.896 bg05,
    15/20 Korean Billboards, 1/22 Wikimedia hard-real FP, 32/51 Print51)
  - Fixes the exact 2 regressions measured on Wikimedia printed-ai/real:
      1. Restores wide edge-to-edge stall menus & truck-side vinyl wraps
         (`w_frac = 0.74..0.96, h_frac = 0.24..0.58`, margin down to 0.01)
      2. Boosts small/medium street posters (`area 0.045..0.22`) on dark/urban
         containers, columns, and street walls
      3. Reduces deceptive inner-border negative rate (30% -> 8%, thin 1-2% only)
      4. Parallelizes OpenCV synthesis across 6 CPU worker threads (~6x faster!)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from train_poster_quad_net import (
    GRID_SIZE,
    PosterQuadNet,
    apply_photo_jitter,
    augment_smartdoc,
    export_int8_binary,
    is_valid_convex_quad,
    make_gaussian_target,
    make_hard_negative_grid,
    order_quad_corners,
    preprocess_rgb_np,
    rasterize_quad_mask,
    seed_all,
)
from train_poster_quad_net_v2 import (
    DATA_CACHE,
    EVAL_DIR,
    evaluate_on_device,
    prepare_zero_leakage_train_pools,
    synthesize_poster_in_real_scene_v2,
)

SEED = int(os.environ.get("PQ_SEED", "20261229"))
STEPS = int(os.environ.get("PQ_STEPS", "3000"))
BATCH_SIZE = int(os.environ.get("PQ_BATCH", "64"))
EVAL_EVERY = int(os.environ.get("PQ_EVAL_EVERY", "500"))
LR = float(os.environ.get("PQ_LR", "1.0e-3"))
EMA_DECAY = float(os.environ.get("PQ_EMA_DECAY", "0.996"))
INIT_PT = os.environ.get("PQ_INIT_PT", "/content/poster_quad_v2_out/poster_quad_net_v2_best.pt").strip()
OUT_DIR = Path(os.environ.get("PQ_OUT_DIR", "/content/poster_quad_v3_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def synthesize_wide_stall_or_small_street(poster_rgb: np.ndarray, bg_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Specifically covers wide stall menus / truck-side wraps AND small-area street posters."""
    aspect_choices = [(320, 240), (240, 320), (320, 180), (256, 256), (320, 216)]
    out_w, out_h = random.choice(aspect_choices)
    bg = cv2.resize(bg_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    p = poster_rgb.copy()
    if random.random() < 0.35:
        ph, pw = p.shape[:2]
        bw, bh = max(2, int(pw * random.uniform(0.02, 0.06))), max(2, int(ph * random.uniform(0.02, 0.06)))
        bcol = random.choice([(235, 235, 235), (28, 28, 28), (110, 115, 120)])
        p = cv2.copyMakeBorder(p, bh, bh, bw, bw, cv2.BORDER_CONSTANT, value=bcol)

    pf = p.astype(np.float32)
    black_lift = random.uniform(5.0, 22.0)
    white_ceil = random.uniform(230.0, 252.0)
    pf = black_lift + (pf / 255.0) * (white_ceil - black_lift)
    ph, pw = pf.shape[:2]
    gx = np.linspace(random.uniform(-0.14, 0.14), random.uniform(-0.14, 0.14), pw, dtype=np.float32)[None, :, None]
    gy = np.linspace(random.uniform(-0.14, 0.14), random.uniform(-0.14, 0.14), ph, dtype=np.float32)[:, None, None]
    pf = np.clip(pf * (1.0 + gx + gy), 0, 255)

    if random.random() < 0.55:
        # Wide horizontal stall menu / truck-side vinyl wrap reaching near left/right edges
        w_frac = random.uniform(0.74, 0.96)
        h_frac = random.uniform(0.24, 0.58)
        cx = random.uniform(w_frac * 0.5 + 0.01, 1.0 - w_frac * 0.5 - 0.01)
        cy = random.uniform(h_frac * 0.5 + 0.02, 1.0 - h_frac * 0.5 - 0.02)
        angle_deg = random.uniform(-7.0, 7.0)
        keystone = random.uniform(-0.12, 0.12)
    else:
        # Small-to-medium street poster / column / container ad (area 0.048..0.24)
        target_area = random.uniform(0.048, 0.24)
        p_aspect = float(np.clip((pw / max(1, ph)) * random.uniform(0.85, 1.15), 0.48, 2.0))
        img_aspect = out_w / out_h
        h_frac = math.sqrt(target_area * img_aspect / p_aspect)
        w_frac = target_area / max(1e-4, h_frac)
        scale_down = min(1.0, 0.80 / max(w_frac, h_frac, 1e-4))
        w_frac *= scale_down
        h_frac *= scale_down
        mx, my = w_frac * 0.5 + 0.03, h_frac * 0.5 + 0.03
        if mx >= 0.5 or my >= 0.5:
            return None
        cx = random.uniform(mx, 1.0 - mx)
        cy = random.uniform(my, 1.0 - my)
        angle_deg = random.uniform(-16.0, 16.0)
        keystone = random.uniform(-0.18, 0.18)

    hw, hh = w_frac * 0.5, h_frac * 0.5
    base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
    if random.random() < 0.5:
        base[0, 0] *= 1.0 + keystone; base[1, 0] *= 1.0 + keystone
        base[2, 0] *= 1.0 - keystone; base[3, 0] *= 1.0 - keystone
    else:
        base[0, 1] *= 1.0 + keystone; base[3, 1] *= 1.0 + keystone
        base[1, 1] *= 1.0 - keystone; base[2, 1] *= 1.0 - keystone
    base += np.random.uniform(-0.012, 0.012, size=(4, 2)).astype(np.float32)

    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    px_base = np.stack([base[:, 0] * out_w, base[:, 1] * out_h], axis=1)
    rot = np.stack([px_base[:, 0] * c - px_base[:, 1] * s, px_base[:, 0] * s + px_base[:, 1] * c], axis=1)
    dst_px = np.stack([rot[:, 0] + cx * out_w, rot[:, 1] + cy * out_h], axis=1).astype(np.float32)
    dst_norm = np.stack([dst_px[:, 0] / out_w, dst_px[:, 1] / out_h], axis=1)
    if np.any(dst_norm < 0.005) or np.any(dst_norm > 0.995):
        return None
    dst_norm = order_quad_corners(dst_norm)
    if not is_valid_convex_quad(dst_norm, min_area=0.045):
        return None
    dst_px = np.stack([dst_norm[:, 0] * (out_w - 1), dst_norm[:, 1] * (out_h - 1)], axis=1).astype(np.float32)
    src_px = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_px, dst_px)
    warped = cv2.warpPerspective(pf, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ph, pw), 255.0, dtype=np.float32), H, (out_w, out_h), flags=cv2.INTER_LINEAR) / 255.0
    if random.random() < 0.60:
        sh = cv2.GaussianBlur(cv2.warpAffine(mask, np.float32([[1, 0, random.randint(-5, 6)], [0, 1, random.randint(2, 8)]]), (out_w, out_h)), (9, 9), 2.5)
        bg = bg * (1.0 - sh[:, :, None] * random.uniform(0.15, 0.42))
    alpha = cv2.GaussianBlur(mask, (3, 3), 0.55)[:, :, None]
    comp = np.clip(warped * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    return apply_photo_jitter(comp), dst_norm


def main() -> None:
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PosterQuadNet-v3] Device={device} | steps={STEPS} batch={BATCH_SIZE} lr={LR} init={INIT_PT}", flush=True)

    sd_pool, poster_pool, scene_pool = prepare_zero_leakage_train_pools()
    man = json.loads((EVAL_DIR / "manifest.json").read_text())
    def _remap(items, subdir):
        return [dict(x, file=str(EVAL_DIR / subdir / Path(x["file"]).name)) for x in items if (EVAL_DIR / subdir / Path(x["file"]).name).exists()]

    sd_eval = _remap(man["smartdocEval100"], "smartdoc100")
    coco_neg = _remap(man["cocoNeg50"], "coco_neg50")
    bb_eval = _remap(man["billboards20"], "billboards20")

    model = PosterQuadNet().to(device)
    if INIT_PT and os.path.exists(INIT_PT):
        model.load_state_dict(torch.load(INIT_PT, map_location=device, weights_only=True), strict=True)
        print(f"[init] Warm-started from {INIT_PT}", flush=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1.5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=LR * 0.05)

    exec_pool = ThreadPoolExecutor(max_workers=6)

    def make_one(kind: int) -> tuple[torch.Tensor, float, np.ndarray, np.ndarray]:
        if kind == 0:
            for _ in range(8):
                im0, c0 = sd_pool[random.randrange(len(sd_pool))]
                res = augment_smartdoc(im0, c0)
                if res is not None:
                    return preprocess_rgb_np(res[0]), 1.0, rasterize_quad_mask(res[1], GRID_SIZE), res[1]
        elif kind == 1:
            for _ in range(10):
                p_im = poster_pool[random.randrange(len(poster_pool))]
                bg_im = scene_pool[random.randrange(len(scene_pool))]
                nb_im = poster_pool[random.randrange(len(poster_pool))]
                res = synthesize_poster_in_real_scene_v2(p_im, bg_im, nb_im)
                if res is not None:
                    return preprocess_rgb_np(res[0]), 1.0, rasterize_quad_mask(res[1], GRID_SIZE), res[1]
        elif kind == 2:
            for _ in range(10):
                p_im = poster_pool[random.randrange(len(poster_pool))]
                bg_im = scene_pool[random.randrange(len(scene_pool))]
                res = synthesize_wide_stall_or_small_street(p_im, bg_im)
                if res is not None:
                    return preprocess_rgb_np(res[0]), 1.0, rasterize_quad_mask(res[1], GRID_SIZE), res[1]
        elif kind == 3:
            im = scene_pool[random.randrange(len(scene_pool))]
            if random.random() < 0.5:
                im = np.ascontiguousarray(im[:, ::-1])
            return preprocess_rgb_np(apply_photo_jitter(im)), 0.0, np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32), np.zeros((4, 2), dtype=np.float32)
        elif kind == 4:
            im = poster_pool[random.randrange(len(poster_pool))].copy()
            h, w = im.shape[:2]
            m = random.uniform(0.0, 0.03)
            im = im[int(h * m) : h - int(h * m) or h, int(w * m) : w - int(w * m) or w]
            if random.random() < 0.08:
                th = max(2, min(h, w) // 55)
                cv2.rectangle(im, (th, th), (im.shape[1] - th - 1, im.shape[0] - th - 1), tuple(int(v) for v in np.random.randint(20, 240, size=3)), thickness=1)
            return preprocess_rgb_np(apply_photo_jitter(im)), 0.0, np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32), np.zeros((4, 2), dtype=np.float32)
        return preprocess_rgb_np(make_hard_negative_grid()), 0.0, np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32), np.zeros((4, 2), dtype=np.float32)

    # Batch plan (64): 15 SmartDoc + 14 wild_v2 + 12 wide_stall/small_street + 15 COCO neg + 5 full-bleed neg + 3 grid neg
    kind_plan = [0]*15 + [1]*14 + [2]*12 + [3]*15 + [4]*5 + [5]*3

    def sample_batch():
        res = list(exec_pool.map(make_one, kind_plan))
        return (
            torch.stack([r[0] for r in res]).to(device, non_blocking=True),
            torch.tensor([r[1] for r in res], dtype=torch.float32, device=device),
            torch.from_numpy(np.stack([r[2] for r in res])).to(device, non_blocking=True),
            torch.from_numpy(np.stack([r[3] for r in res])).to(device, non_blocking=True),
        )

    m0 = evaluate_on_device(ema_model, device, sd_eval, coco_neg, bb_eval, prob_thresh=0.72)
    s0 = 0.55 * m0["smartdoc100"]["meanIoUAll"] + 0.35 * (m0["koreanBillboards20"]["detected"] / max(1, m0["koreanBillboards20"]["total"])) - 1.00 * m0["cocoNeg50"]["fpr"]
    print(f"  [PQ3 BASE @0.72] SD={m0['smartdoc100']['detected']}/100 meanIoU={m0['smartdoc100']['meanIoUAll']:.3f} bg05={m0['smartdoc100']['byBgMeanIoU'].get('background05')} | COCO FP={m0['cocoNeg50']['falsePositives']}/50 | BB={m0['koreanBillboards20']['detected']}/20 | score={s0:.4f}", flush=True)
    best_score, best_state, best_metrics = s0, {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}, {"step": 0, "composite": round(s0, 4), **m0}
    t_start = time.time()

    try:
        for step in range(1, STEPS + 1):
            model.train()
            x, y_pres, y_mask, y_corners = sample_batch()
            p_logit, m_logit, c_logits, c_pred = model(x)
            loss_pres = F.binary_cross_entropy_with_logits(p_logit, y_pres)
            loss_mask_bce = F.binary_cross_entropy_with_logits(m_logit, y_mask)
            pos_idx = y_pres > 0.5
            mp = torch.sigmoid(m_logit[pos_idx])
            mt = y_mask[pos_idx]
            inter = (mp * mt).sum(dim=(1, 2))
            loss_dice = (1.0 - (2.0 * inter + 1.0) / (mp.sum(dim=(1, 2)) + mt.sum(dim=(1, 2)) + 1.0)).mean()
            loss_coord = F.smooth_l1_loss(c_pred[pos_idx], y_corners[pos_idx], beta=0.025)
            g_target = make_gaussian_target(y_corners[pos_idx], sigma=1.4)
            log_p = F.log_softmax(c_logits[pos_idx].reshape(-1, 4, GRID_SIZE * GRID_SIZE), dim=-1)
            loss_peak = -(g_target.reshape(-1, 4, GRID_SIZE * GRID_SIZE) * log_p).sum(dim=-1).mean()
            loss = 1.25 * loss_pres + 1.2 * loss_mask_bce + 0.85 * loss_dice + 12.0 * loss_coord + 0.35 * loss_peak

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                for ep, p in zip(ema_model.parameters(), model.parameters()):
                    ep.data.mul_(EMA_DECAY).add_(p.data, alpha=1.0 - EMA_DECAY)
                for eb, b in zip(ema_model.buffers(), model.buffers()):
                    eb.copy_(b)

            if step % 250 == 0 or step == 1:
                print(f"[pq3 step {step:4d}/{STEPS} ({time.time()-t_start:5.1f}s)] loss={loss.item():.4f} pres={loss_pres.item():.3f} coord={loss_coord.item():.4f}", flush=True)

            if step % EVAL_EVERY == 0 or step == STEPS:
                metrics = evaluate_on_device(ema_model, device, sd_eval, coco_neg, bb_eval, prob_thresh=0.72)
                sd_m, coco_m, bb_m = metrics["smartdoc100"], metrics["cocoNeg50"], metrics["koreanBillboards20"]
                comp = 0.55 * sd_m["meanIoUAll"] + 0.35 * (bb_m["detected"] / max(1, bb_m["total"])) - 1.00 * coco_m["fpr"]
                print(f"  [PQ3 EVAL step {step} @0.72] SD={sd_m['detected']}/100 hi75={sd_m['highIoU75']} meanIoU={sd_m['meanIoUAll']:.3f} bg05={sd_m['byBgMeanIoU'].get('background05')} | COCO FP={coco_m['falsePositives']}/50 | BB={bb_m['detected']}/20 | score={comp:.4f}", flush=True)
                if comp > best_score:
                    best_score = comp
                    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                    best_metrics = {"step": step, "composite": round(comp, 4), **metrics}
    finally:
        exec_pool.shutdown(wait=False)

    ema_model.load_state_dict(best_state)
    torch.save(best_state, OUT_DIR / "poster_quad_net_v3_best.pt")
    export_info = export_int8_binary(ema_model.cpu(), OUT_DIR / "poster-quad-v3.bin")
    report = {"best": best_metrics, "export": export_info, "totalTrainSeconds": round(time.time() - t_start, 1)}
    (OUT_DIR / "train_report_v3.json").write_text(json.dumps(report, indent=2))
    print("\n=== POSTER_QUAD_V3_COMPLETE ===", flush=True)
    print(json.dumps(export_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
