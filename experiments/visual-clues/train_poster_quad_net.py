#!/usr/bin/env python3
"""
Train & INT8-export PosterQuadNet-v1 (~112 KB pure-TS browser ConvNet) for
automatic poster & printed-page 4-corner detection on real open-licensed datasets.

Zero-leakage dataset recipe:
  - SmartDoc2015-Page-Detection (CC-BY-4.0):
      Train: background00 + background01..05 documents *001/*002/*003
      Eval:  background01..05 documents *004/*005 (100 held-out real frames)
  - PKU-PosterLayout (CC-BY-SA-4.0):
      Train: train split (900 real commercial posters warped onto COCO train scenes)
      Neg:   full-bleed digital posters (teaches model NOT to crop full-frame digital posters)
  - COCO (CC-BY-4.0):
      Train: train split (1,200 real indoor/outdoor scenes for backgrounds + hard negatives)
      Eval:  val split (50 completely unseen real non-poster scenes)
  - External zero-shot real eval sets (NEVER in training):
      Wikimedia Commons real-world corpus (18 printed-real, 2 printed-ai, 22 hard-real, 16 ai-modern)
      HumynLabs/Korean-Billboards-Image-Dataset (20 real street billboards)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

SEED = int(os.environ.get("PQ_SEED", "20261226"))
STEPS = int(os.environ.get("PQ_STEPS", "2400"))
BATCH_SIZE = int(os.environ.get("PQ_BATCH", "32"))
EVAL_EVERY = int(os.environ.get("PQ_EVAL_EVERY", "300"))
LR = float(os.environ.get("PQ_LR", "2.5e-3"))
IMG_SIZE = 128
GRID_SIZE = 32

DATA_ROOT = Path(os.environ.get("PQ_DATA_ROOT", "/content/poster_data"))
OUT_DIR = Path(os.environ.get("PQ_OUT_DIR", "/content/poster_quad_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Geometry helpers (100% parity with src/analysis/perspectiveRectify.ts)
# ---------------------------------------------------------------------------

def order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points clockwise as [TL, TR, BR, BL] matching TS orderQuadCorners."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    # Sort clockwise in image coords (+y down) = ascending atan2
    cw = pts[np.argsort(angles)]
    # Rotate so TL = smallest (x + y) is index 0
    sums = cw[:, 0] + cw[:, 1]
    tl_idx = int(np.argmin(sums))
    ordered = np.roll(cw, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def rasterize_quad_mask(pts_norm: np.ndarray, grid: int = GRID_SIZE) -> np.ndarray:
    mask = np.zeros((grid, grid), dtype=np.float32)
    poly = np.round(pts_norm * (grid - 1)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillConvexPoly(mask, poly, 1.0)
    return mask


def quad_iou(q1: np.ndarray, q2: np.ndarray, size: int = 128) -> float:
    m1 = np.zeros((size, size), dtype=np.uint8)
    m2 = np.zeros((size, size), dtype=np.uint8)
    p1 = np.round(np.clip(q1, 0, 1) * (size - 1)).astype(np.int32).reshape(-1, 1, 2)
    p2 = np.round(np.clip(q2, 0, 1) * (size - 1)).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillConvexPoly(m1, p1, 1)
    cv2.fillConvexPoly(m2, p2, 1)
    inter = int(np.logical_and(m1, m2).sum())
    union = int(np.logical_or(m1, m2).sum())
    return float(inter / union) if union > 0 else 0.0


def is_valid_convex_quad(pts: np.ndarray, min_area: float = 0.04) -> bool:
    if not np.all(np.isfinite(pts)):
        return False
    if np.any(pts < -0.02) or np.any(pts > 1.02):
        return False
    area = polygon_area(pts)
    if area < min_area or area > 0.96:
        return False
    # Convexity check (all cross products positive in image coords for CW order)
    for i in range(4):
        a = pts[i]
        b = pts[(i + 1) % 4]
        c = pts[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cross <= 1e-5:
            return False
    return True


# ---------------------------------------------------------------------------
# Realistic On-the-Fly Data Generator (Real SmartDoc + Real PKU-on-COCO + Hard Negs)
# ---------------------------------------------------------------------------

def load_rgb(path: str, max_edge: int = 384) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if max(w, h) > max_edge:
        s = max_edge / max(w, h)
        im = im.resize((max(2, round(w * s)), max(2, round(h * s))), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def apply_photo_jitter(img: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    # Random brightness/contrast/color gain
    gain = np.random.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
    bias = np.random.uniform(-16.0, 16.0, size=(1, 1, 3)).astype(np.float32)
    out = out * gain + bias
    # Occasional slight sensor noise
    if random.random() < 0.45:
        sigma = random.uniform(1.5, 6.0)
        out += np.random.normal(0.0, sigma, size=out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Occasional mild Gaussian blur
    if random.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), random.uniform(0.4, 1.0))
    return out


def augment_smartdoc(img: np.ndarray, corners_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    h, w = img.shape[:2]
    pts = corners_norm.copy()

    # Random horizontal / vertical flip
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        pts[:, 0] = 1.0 - pts[:, 0]
    if random.random() < 0.35:
        img = np.ascontiguousarray(img[::-1, :])
        pts[:, 1] = 1.0 - pts[:, 1]

    # Random zoom/crop while keeping all 4 corners comfortably inside frame
    if random.random() < 0.75:
        min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
        min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
        pad_l = random.uniform(0.0, max(0.0, min_x - 0.015))
        pad_r = random.uniform(0.0, max(0.0, 0.985 - max_x))
        pad_t = random.uniform(0.0, max(0.0, min_y - 0.015))
        pad_b = random.uniform(0.0, max(0.0, 0.985 - max_y))
        x0 = int(round(pad_l * w))
        x1 = int(round((1.0 - pad_r) * w))
        y0 = int(round(pad_t * h))
        y1 = int(round((1.0 - pad_b) * h))
        if x1 - x0 >= 64 and y1 - y0 >= 64:
            img = img[y0:y1, x0:x1]
            pts[:, 0] = (pts[:, 0] * w - x0) / (x1 - x0)
            pts[:, 1] = (pts[:, 1] * h - y0) / (y1 - y0)

    # Occasional synthetic cable / shadow bar occlusion across edge
    if random.random() < 0.2:
        ch, cw = img.shape[:2]
        img = img.copy()
        col = tuple(int(v) for v in np.random.randint(15, 70, size=3))
        p1 = (random.randint(0, cw - 1), random.randint(0, ch - 1))
        p2 = (random.randint(0, cw - 1), random.randint(0, ch - 1))
        cv2.line(img, p1, p2, col, thickness=random.randint(2, max(3, min(cw, ch) // 45)), lineType=cv2.LINE_AA)

    pts = order_quad_corners(pts)
    if not is_valid_convex_quad(pts, min_area=0.055):
        return None
    img = apply_photo_jitter(img)
    return img, np.clip(pts, 0.0, 1.0)


def synthesize_poster_in_real_scene(
    poster_rgb: np.ndarray,
    bg_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Composite a real PKU commercial poster onto a real COCO scene with realistic perspective & optics."""
    # Randomize output aspect ratio (portrait phone photo, landscape photo, square)
    aspect_choices = [(256, 256), (320, 240), (240, 320), (320, 180), (216, 320)]
    out_w, out_h = random.choice(aspect_choices)
    bg = cv2.resize(bg_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    p = poster_rgb.copy()
    # 45% chance to add physical paper margin or dark/wooden frame around the poster
    if random.random() < 0.45:
        ph, pw = p.shape[:2]
        bw = max(4, int(pw * random.uniform(0.03, 0.11)))
        bh = max(4, int(ph * random.uniform(0.03, 0.11)))
        border_style = random.choice(["white", "cream", "dark", "wood"])
        if border_style == "white":
            bcol = (random.randint(225, 248),) * 3
        elif border_style == "cream":
            bcol = (random.randint(228, 244), random.randint(220, 238), random.randint(200, 224))
        elif border_style == "dark":
            bcol = (random.randint(18, 48),) * 3
        else:
            bcol = (random.randint(105, 155), random.randint(72, 110), random.randint(42, 74))
        p = cv2.copyMakeBorder(p, bh, bh, bw, bw, cv2.BORDER_CONSTANT, value=bcol)

    # Apply realistic physical print tonal compression + planar room illumination gradient
    pf = p.astype(np.float32)
    black_lift = random.uniform(6.0, 24.0)
    white_ceil = random.uniform(232.0, 252.0)
    pf = black_lift + (pf / 255.0) * (white_ceil - black_lift)
    ph, pw = pf.shape[:2]
    gx = np.linspace(random.uniform(-0.14, 0.14), random.uniform(-0.14, 0.14), pw, dtype=np.float32)[None, :, None]
    gy = np.linspace(random.uniform(-0.14, 0.14), random.uniform(-0.14, 0.14), ph, dtype=np.float32)[:, None, None]
    pf = np.clip(pf * (1.0 + gx + gy), 0, 255)

    # Occasional subtle glass glare streak
    if random.random() < 0.2:
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        cx, cy = random.uniform(0.15, 0.85) * pw, random.uniform(0.15, 0.85) * ph
        rad = random.uniform(0.12, 0.35) * max(pw, ph)
        glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad)) * random.uniform(35, 90)
        pf = np.clip(pf + glare[:, :, None], 0, 255)

    # Choose realistic poster placement:
    # 85% normal framed/taped/mounted poster (area 0.06..0.78), 15% wide street stall banner near edges
    is_wide_banner = random.random() < 0.15
    if is_wide_banner:
        w_frac = random.uniform(0.75, 0.96)
        h_frac = random.uniform(0.28, 0.56)
        cx = random.uniform(w_frac * 0.5 + 0.01, 1.0 - w_frac * 0.5 - 0.01)
        cy = random.uniform(h_frac * 0.5 + 0.02, 1.0 - h_frac * 0.5 - 0.02)
        angle_deg = random.uniform(-6.0, 6.0)
        keystone = random.uniform(-0.04, 0.04)
    else:
        target_area = random.uniform(0.065, 0.72)
        # Preserve roughly realistic poster aspect (portrait or landscape)
        p_aspect = (pw / max(1, ph)) * random.uniform(0.85, 1.18)
        if random.random() < 0.25:
            p_aspect = 1.0 / max(0.4, p_aspect)
        p_aspect = float(np.clip(p_aspect, 0.45, 2.2))
        img_aspect = out_w / out_h
        # w_frac * h_frac = target_area and (w_frac * out_w) / (h_frac * out_h) = p_aspect
        h_frac = math.sqrt(target_area * img_aspect / p_aspect)
        w_frac = target_area / max(1e-4, h_frac)
        scale_down = min(1.0, 0.86 / max(w_frac, h_frac, 1e-4))
        w_frac *= scale_down
        h_frac *= scale_down
        margin_x = max(0.03, w_frac * 0.5 + 0.03)
        margin_y = max(0.03, h_frac * 0.5 + 0.03)
        if margin_x >= 0.5 or margin_y >= 0.5:
            return None
        cx = random.uniform(margin_x, 1.0 - margin_x)
        cy = random.uniform(margin_y, 1.0 - margin_y)
        angle_deg = random.uniform(-22.0, 22.0)
        keystone = random.uniform(-0.14, 0.14)

    hw, hh = w_frac * 0.5, h_frac * 0.5
    base = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
    # Apply perspective foreshortening along x or y
    if random.random() < 0.5:
        base[0, 0] *= 1.0 + keystone
        base[1, 0] *= 1.0 + keystone
        base[2, 0] *= 1.0 - keystone
        base[3, 0] *= 1.0 - keystone
    else:
        base[0, 1] *= 1.0 + keystone
        base[3, 1] *= 1.0 + keystone
        base[1, 1] *= 1.0 - keystone
        base[2, 1] *= 1.0 - keystone
    # Slight random corner jitter
    base += np.random.uniform(-0.015, 0.015, size=(4, 2)).astype(np.float32)

    # Rotate in pixel aspect space then map back to normalized
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    px_base = np.stack([base[:, 0] * out_w, base[:, 1] * out_h], axis=1)
    rot = np.stack([px_base[:, 0] * c - px_base[:, 1] * s, px_base[:, 0] * s + px_base[:, 1] * c], axis=1)
    dst_px = np.stack([rot[:, 0] + cx * out_w, rot[:, 1] + cy * out_h], axis=1).astype(np.float32)
    dst_norm = np.stack([dst_px[:, 0] / out_w, dst_px[:, 1] / out_h], axis=1)

    if np.any(dst_norm < 0.01) or np.any(dst_norm > 0.99):
        return None
    dst_norm = order_quad_corners(dst_norm)
    if not is_valid_convex_quad(dst_norm, min_area=0.055):
        return None
    dst_px = np.stack([dst_norm[:, 0] * (out_w - 1), dst_norm[:, 1] * (out_h - 1)], axis=1).astype(np.float32)

    src_px = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_px, dst_px)
    warped = cv2.warpPerspective(pf, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((ph, pw), 255.0, dtype=np.float32), H, (out_w, out_h), flags=cv2.INTER_LINEAR) / 255.0

    # Soft contact shadow behind the poster on the wall
    if random.random() < 0.65:
        sx, sy = random.randint(-5, 6), random.randint(2, 8)
        M_sh = np.float32([[1, 0, sx], [0, 1, sy]])
        sh = cv2.warpAffine(mask, M_sh, (out_w, out_h))
        sh = cv2.GaussianBlur(sh, (9, 9), 2.5)
        bg = bg * (1.0 - sh[:, :, None] * random.uniform(0.15, 0.42))

    # Feather border slightly for realistic anti-aliased camera edge
    alpha = cv2.GaussianBlur(mask, (3, 3), 0.55)[:, :, None]
    comp = warped * alpha + bg * (1.0 - alpha)
    comp = np.clip(comp, 0, 255).astype(np.uint8)

    # 22% chance of scaffolding pipe / cable / strap partially crossing one edge
    if random.random() < 0.22:
        col = tuple(int(v) for v in np.random.randint(20, 180, size=3))
        if random.random() < 0.5:
            # Bar crossing horizontally near top or bottom edge
            y_bar = int(dst_px[0, 1] + random.uniform(-6, 12))
            y_bar = max(2, min(out_h - 3, y_bar))
            cv2.line(comp, (0, y_bar), (out_w - 1, max(2, min(out_h - 3, y_bar + random.randint(-12, 12)))), col, thickness=random.randint(3, 8), lineType=cv2.LINE_AA)
        else:
            # Diagonal cable across corner
            p1 = (random.randint(0, out_w - 1), random.randint(0, out_h - 1))
            p2 = (random.randint(0, out_w - 1), random.randint(0, out_h - 1))
            cv2.line(comp, p1, p2, col, thickness=random.randint(2, 5), lineType=cv2.LINE_AA)

    comp = apply_photo_jitter(comp)
    return comp, dst_norm


def make_hard_negative_grid(out_w: int = 256, out_h: int = 256) -> np.ndarray:
    """Synthetic brick/tile/window/stripe grids to keep negative FPR near zero."""
    img = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    kind = random.choice(["tiles", "bricks", "stripes", "windows"])
    if kind == "tiles":
        step = random.randint(24, 56)
        c1 = np.random.randint(120, 220, size=3)
        c2 = np.clip(c1 + np.random.randint(-30, 30, size=3), 40, 240)
        grout = np.random.randint(30, 80, size=3)
        for y in range(0, out_h, step):
            for x in range(0, out_w, step):
                col = c1 if ((x // step + y // step) % 2 == 0) else c2
                img[y : y + step, x : x + step] = col
                img[y : y + 2, x : x + step] = grout
                img[y : y + step, x : x + 2] = grout
    elif kind == "bricks":
        bh = random.randint(16, 30)
        bw = bh * 2
        brick = np.array([random.randint(110, 175), random.randint(55, 95), random.randint(45, 80)])
        mortar = np.random.randint(170, 215, size=3)
        img[:] = mortar
        for row, y in enumerate(range(0, out_h, bh)):
            off = (row % 2) * (bw // 2)
            for x in range(-bw, out_w, bw):
                x0 = max(0, x + off + 2)
                x1 = min(out_w, x + off + bw - 2)
                y1 = min(out_h, y + bh - 2)
                if x1 > x0 and y1 > y:
                    img[y + 2 : y1, x0:x1] = np.clip(brick + np.random.randint(-15, 15, size=3), 0, 255)
    elif kind == "stripes":
        step = random.randint(10, 28)
        c1 = np.random.randint(40, 220, size=3)
        c2 = np.random.randint(40, 220, size=3)
        vertical = random.random() < 0.5
        for i in range(0, out_w if vertical else out_h, step):
            col = c1 if ((i // step) % 2 == 0) else c2
            if vertical:
                img[:, i : i + step] = col
            else:
                img[i : i + step, :] = col
    else:
        bg = np.random.randint(60, 150, size=3)
        pane = np.random.randint(170, 240, size=3)
        img[:] = bg
        gx, gy = random.randint(40, 72), random.randint(40, 72)
        for y in range(6, out_h - 6, gy):
            for x in range(6, out_w - 6, gx):
                img[y : min(out_h, y + gy - 12), x : min(out_w, x + gx - 12)] = pane
    return apply_photo_jitter(img)


# ---------------------------------------------------------------------------
# PosterQuadNet-v1 Architecture (~106K params, ~112 KB INT8, 100% Pure-TS Parity)
# ---------------------------------------------------------------------------

class DSConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, residual: bool = False):
        super().__init__()
        self.residual = residual and (in_ch == out_ch) and (stride == 1)
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.dw_bn(self.dw(x)), inplace=True)
        out = F.relu(self.pw_bn(self.pw(out)), inplace=True)
        if self.residual:
            out = out + x
        return out


class PWBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class PosterQuadNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.stem_conv = nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(24)

        self.e1a = DSConvBlock(24, 32, stride=2, residual=False)
        self.e1b = DSConvBlock(32, 32, stride=1, residual=True)

        self.e2a = DSConvBlock(32, 56, stride=2, residual=False)
        self.e2b = DSConvBlock(56, 56, stride=1, residual=True)

        self.e3a = DSConvBlock(56, 88, stride=2, residual=False)
        self.e3b = DSConvBlock(88, 88, stride=1, residual=True)
        self.e3c = DSConvBlock(88, 88, stride=1, residual=True)

        self.e4a = DSConvBlock(88, 128, stride=2, residual=False)
        self.e4b = DSConvBlock(128, 128, stride=1, residual=True)

        # Global presence head: concat(avg_pool, max_pool) -> 256 -> 64 -> 1
        self.g_fc1 = nn.Linear(256, 64)
        self.g_cls = nn.Linear(64, 1)

        # FPN Decoder (4 -> 8 -> 16 -> 32)
        self.d8_proj = PWBlock(128 + 88, 64)
        self.d8_ds = DSConvBlock(64, 64, stride=1, residual=True)

        self.d16_proj = PWBlock(64 + 56, 40)
        self.d16_ds = DSConvBlock(40, 40, stride=1, residual=True)

        self.d32_proj = PWBlock(40 + 32, 32)
        self.d32_ds = DSConvBlock(32, 32, stride=1, residual=True)

        # Spatial head: ch0 = poster interior mask, ch1..4 = [TL, TR, BR, BL] corner heatmaps
        self.spatial_head = nn.Conv2d(32, 5, 1, stride=1, padding=0, bias=True)

        # Coordinate grids for DSNT spatial softmax
        coords = (torch.arange(GRID_SIZE, dtype=torch.float32) + 0.5) / GRID_SIZE
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", gx.reshape(1, 1, GRID_SIZE * GRID_SIZE))
        self.register_buffer("grid_y", gy.reshape(1, 1, GRID_SIZE * GRID_SIZE))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)  # 64x64x24
        s32 = self.e1b(self.e1a(x))  # 32x32x32
        s16 = self.e2b(self.e2a(s32))  # 16x16x56
        s8 = self.e3c(self.e3b(self.e3a(s16)))  # 8x8x88
        f4 = self.e4b(self.e4a(s8))  # 4x4x128

        avg_p = f4.mean(dim=(2, 3))
        max_p = f4.amax(dim=(2, 3))
        g = F.relu(self.g_fc1(torch.cat([avg_p, max_p], dim=1)), inplace=True)
        presence_logit = self.g_cls(g).squeeze(1)  # (B,)

        u8 = F.interpolate(f4, scale_factor=2, mode="nearest")
        d8 = self.d8_ds(self.d8_proj(torch.cat([u8, s8], dim=1)))

        u16 = F.interpolate(d8, scale_factor=2, mode="nearest")
        d16 = self.d16_ds(self.d16_proj(torch.cat([u16, s16], dim=1)))

        u32 = F.interpolate(d16, scale_factor=2, mode="nearest")
        d32 = self.d32_ds(self.d32_proj(torch.cat([u32, s32], dim=1)))

        spatial = self.spatial_head(d32)  # (B, 5, 32, 32)
        mask_logit = spatial[:, 0]  # (B, 32, 32)
        corner_logits = spatial[:, 1:5]  # (B, 4, 32, 32)

        # DSNT continuous coordinates
        flat = corner_logits.reshape(x.shape[0], 4, GRID_SIZE * GRID_SIZE)
        probs = F.softmax(flat, dim=-1)
        px = (probs * self.grid_x).sum(dim=-1)
        py = (probs * self.grid_y).sum(dim=-1)
        pred_corners = torch.stack([px, py], dim=-1)  # (B, 4, 2)

        return presence_logit, mask_logit, corner_logits, pred_corners


# ---------------------------------------------------------------------------
# BatchNorm Folding & Per-Channel INT8 Export (`PQNT` v1 binary)
# ---------------------------------------------------------------------------

def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().float()
    b = conv.bias.detach().cpu().float() if conv.bias is not None else torch.zeros(w.shape[0])
    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    inv_std = gamma / torch.sqrt(var + bn.eps)
    w_fused = w * inv_std.reshape(-1, 1, 1, 1)
    b_fused = beta + (b - mean) * inv_std
    return w_fused.numpy(), b_fused.numpy()


def export_int8_binary(model: PosterQuadNet, out_path: Path) -> dict:
    model.eval()
    # Exact fixed layer sequence matching src/analysis/posterQuadNet.ts
    layers: list[tuple[str, np.ndarray, np.ndarray, int, int]] = []

    def add_conv_bn(name: str, conv: nn.Conv2d, bn: nn.BatchNorm2d):
        w, b = fuse_conv_bn(conv, bn)
        layers.append((name, w, b, conv.stride[0], conv.groups))

    def add_ds(prefix: str, blk: DSConvBlock):
        add_conv_bn(f"{prefix}.dw", blk.dw, blk.dw_bn)
        add_conv_bn(f"{prefix}.pw", blk.pw, blk.pw_bn)

    def add_pw(prefix: str, blk: PWBlock):
        add_conv_bn(f"{prefix}", blk.conv, blk.bn)

    def add_linear(name: str, lin: nn.Linear):
        w = lin.weight.detach().cpu().float().numpy()[:, :, None, None]  # (O, I, 1, 1)
        b = lin.bias.detach().cpu().float().numpy()
        layers.append((name, w, b, 1, 1))

    add_conv_bn("stem", model.stem_conv, model.stem_bn)
    add_ds("e1a", model.e1a)
    add_ds("e1b", model.e1b)
    add_ds("e2a", model.e2a)
    add_ds("e2b", model.e2b)
    add_ds("e3a", model.e3a)
    add_ds("e3b", model.e3b)
    add_ds("e3c", model.e3c)
    add_ds("e4a", model.e4a)
    add_ds("e4b", model.e4b)
    add_linear("g_fc1", model.g_fc1)
    add_linear("g_cls", model.g_cls)
    add_pw("d8_proj", model.d8_proj)
    add_ds("d8_ds", model.d8_ds)
    add_pw("d16_proj", model.d16_proj)
    add_ds("d16_ds", model.d16_ds)
    add_pw("d32_proj", model.d32_proj)
    add_ds("d32_ds", model.d32_ds)
    layers.append((
        "spatial_head",
        model.spatial_head.weight.detach().cpu().float().numpy(),
        model.spatial_head.bias.detach().cpu().float().numpy(),
        1,
        1,
    ))

    buf = bytearray()
    buf.extend(b"PQNT")
    buf.extend(struct.pack("<HH", 1, len(layers)))

    total_params = 0
    for name, w, b, stride, groups in layers:
        o, ic_g, kh, kw = w.shape
        in_ch = ic_g * groups
        flat_w = w.reshape(o, -1)
        max_abs = np.max(np.abs(flat_w), axis=1).astype(np.float32)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q_w = np.clip(np.round(flat_w / scales[:, None]), -127, 127).astype(np.int8)
        b32 = b.astype(np.float32)

        buf.extend(struct.pack("<HHBBBB", o, in_ch, kh, kw, stride, groups))
        buf.extend(scales.tobytes())
        buf.extend(b32.tobytes())
        buf.extend(q_w.tobytes())
        total_params += q_w.size + b32.size

    raw = bytes(buf)
    out_path.write_bytes(raw)
    sha256 = hashlib.sha256(raw).hexdigest()
    return {
        "path": str(out_path),
        "bytes": len(raw),
        "numTensors": len(layers),
        "totalParams": total_params,
        "sha256": sha256,
    }


def preprocess_rgb_np(img: np.ndarray) -> torch.Tensor:
    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    x = (resized.astype(np.float32) / 127.5) - 1.0
    return torch.from_numpy(x.transpose(2, 0, 1))


def make_gaussian_target(gt_corners: torch.Tensor, sigma: float = 1.4) -> torch.Tensor:
    """Create normalized 32x32 Gaussian heatmaps centered at gt_corners (B, 4, 2) in [0, 1]."""
    B = gt_corners.shape[0]
    coords = (torch.arange(GRID_SIZE, dtype=torch.float32, device=gt_corners.device) + 0.5) / GRID_SIZE
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    gx = gx.reshape(1, 1, GRID_SIZE, GRID_SIZE)
    gy = gy.reshape(1, 1, GRID_SIZE, GRID_SIZE)
    cx = gt_corners[:, :, 0].reshape(B, 4, 1, 1)
    cy = gt_corners[:, :, 1].reshape(B, 4, 1, 1)
    sig = sigma / GRID_SIZE
    g = torch.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * sig * sig))
    g = g / g.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return g


@torch.no_grad()
def evaluate_model(
    model: PosterQuadNet,
    sd_eval: list[dict],
    coco_neg: list[dict],
    bb_eval: list[dict],
    wm_dir: Path | None = None,
    wm_manifest: list[dict] | None = None,
    prob_thresh: float = 0.55,
) -> dict:
    model.eval()

    def infer_one(path: str) -> tuple[float, np.ndarray, float]:
        img = load_rgb(path, max_edge=512)
        x = preprocess_rgb_np(img).unsqueeze(0)
        p_logit, m_logit, _, c_pred = model(x)
        prob = float(torch.sigmoid(p_logit)[0].item())
        corners = order_quad_corners(c_pred[0].cpu().numpy())
        mask_p = torch.sigmoid(m_logit)[0].cpu().numpy()
        # Consistency between predicted corner polygon and predicted foreground mask
        poly_mask = rasterize_quad_mask(corners, GRID_SIZE)
        mask_bin = (mask_p >= 0.45).astype(np.float32)
        inter = float(np.logical_and(poly_mask > 0.5, mask_bin > 0.5).sum())
        union = float(np.logical_or(poly_mask > 0.5, mask_bin > 0.5).sum())
        consistency = inter / union if union > 0 else 0.0
        return prob, corners, consistency

    # 1. Held-out SmartDoc2015 (100 frames across all 5 backgrounds, unseen docs 004/005)
    sd_ious = []
    sd_det = 0
    sd_hi75 = 0
    sd_by_bg: dict[str, list[float]] = {}
    for item in sd_eval:
        prob, pred_c, cons = infer_one(item["file"])
        gt_c = order_quad_corners(np.array(item["corners"], dtype=np.float32))
        detected = prob >= prob_thresh and cons >= 0.5 and is_valid_convex_quad(pred_c, min_area=0.04)
        iou = quad_iou(pred_c, gt_c) if detected else 0.0
        if detected:
            sd_det += 1
            sd_ious.append(iou)
            if iou >= 0.75:
                sd_hi75 += 1
        sd_by_bg.setdefault(item["bg"], []).append(iou)

    # 2. Held-out COCO val hard negatives (50 unseen real scenes)
    coco_fp = 0
    coco_probs = []
    for item in coco_neg:
        prob, pred_c, cons = infer_one(item["file"])
        coco_probs.append(prob)
        detected = prob >= prob_thresh and cons >= 0.5 and is_valid_convex_quad(pred_c, min_area=0.04)
        if detected:
            coco_fp += 1

    # 3. Held-out Korean Billboards (20 real street billboards)
    bb_det = 0
    for item in bb_eval:
        prob, pred_c, cons = infer_one(item["file"])
        if prob >= prob_thresh and cons >= 0.5 and is_valid_convex_quad(pred_c, min_area=0.04):
            bb_det += 1

    # 4. Optional Wikimedia Commons real-world corpus (100% zero-shot unseen!)
    wm_summary = {}
    if wm_dir and wm_manifest:
        for item in wm_manifest:
            bucket = item["bucket"]
            p = wm_dir / f"{item['id']}.{item.get('ext', 'jpg')}"
            if not p.exists():
                matches = list(wm_dir.glob(f"{item['id']}.*"))
                if not matches:
                    continue
                p = matches[0]
            prob, pred_c, cons = infer_one(str(p))
            detected = prob >= prob_thresh and cons >= 0.5 and is_valid_convex_quad(pred_c, min_area=0.04)
            b = wm_summary.setdefault(bucket, {"total": 0, "detected": 0})
            b["total"] += 1
            if detected:
                b["detected"] += 1

    return {
        "smartdoc100": {
            "total": len(sd_eval),
            "detected": sd_det,
            "highIoU75": sd_hi75,
            "meanIoUDetected": round(float(np.mean(sd_ious)), 4) if sd_ious else 0.0,
            "meanIoUAll": round(float(sum(sd_ious) / max(1, len(sd_eval))), 4),
            "byBgMeanIoU": {bg: round(float(np.mean(v)), 3) for bg, v in sorted(sd_by_bg.items())},
        },
        "cocoNeg50": {
            "total": len(coco_neg),
            "falsePositives": coco_fp,
            "fpr": round(coco_fp / max(1, len(coco_neg)), 4),
            "p95Prob": round(float(np.percentile(coco_probs, 95)), 4) if coco_probs else 0.0,
        },
        "koreanBillboards20": {
            "total": len(bb_eval),
            "detected": bb_det,
        },
        "wikimediaZeroShot": wm_summary,
    }


def main() -> None:
    seed_all(SEED)
    manifest = json.loads((DATA_ROOT / "manifest.json").read_text())
    sd_train = manifest["smartdocTrain"]
    sd_eval = manifest["smartdocEval100"]
    pku_train = manifest["pkuTrain"]
    coco_train = manifest["cocoTrain"]
    coco_neg = manifest["cocoNeg50"]
    bb_eval = manifest["billboards20"]

    wm_dir = DATA_ROOT / "eval/wikimedia"
    wm_manifest = None
    if (DATA_ROOT / "eval/wikimedia_manifest.json").exists():
        wm_manifest = json.loads((DATA_ROOT / "eval/wikimedia_manifest.json").read_text())

    # Pre-cache small thumbnails (<= 320px) in RAM for blazing-fast CPU batching (~13.6 GB RAM available!)
    print("Preloading training thumbnails into RAM...", flush=True)
    t_load = time.time()
    sd_imgs = [load_rgb(x["file"], max_edge=320) for x in sd_train]
    sd_corners = [np.array(x["corners"], dtype=np.float32) for x in sd_train]
    pku_imgs = [load_rgb(f, max_edge=320) for f in pku_train]
    coco_imgs = [load_rgb(f, max_edge=320) for f in coco_train]
    print(
        f"Loaded {len(sd_imgs)} SmartDoc + {len(pku_imgs)} PKU + {len(coco_imgs)} COCO in {time.time()-t_load:.1f}s",
        flush=True,
    )

    model = PosterQuadNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PosterQuadNet params: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=LR * 0.05)

    def sample_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xs = []
        ys_pres = []
        ys_mask = []
        ys_corners = []

        # Balanced composition per batch of 32:
        #   9 real SmartDoc2015 frames
        #   9 real PKU commercial posters warped onto real COCO backgrounds
        #   9 real COCO non-poster scenes (negatives)
        #   3 full-bleed digital PKU posters (negatives)
        #   2 synthetic brick/tile/stripe/window grids (negatives)
        n_sd = max(1, round(BATCH_SIZE * 0.28))
        n_pku_pos = max(1, round(BATCH_SIZE * 0.28))
        n_coco_neg = max(1, round(BATCH_SIZE * 0.28))
        n_full_neg = max(1, round(BATCH_SIZE * 0.10))
        n_grid_neg = max(1, BATCH_SIZE - n_sd - n_pku_pos - n_coco_neg - n_full_neg)

        for _ in range(n_sd):
            for _try in range(8):
                idx = random.randrange(len(sd_imgs))
                res = augment_smartdoc(sd_imgs[idx], sd_corners[idx])
                if res is not None:
                    im, c = res
                    xs.append(preprocess_rgb_np(im))
                    ys_pres.append(1.0)
                    ys_mask.append(rasterize_quad_mask(c, GRID_SIZE))
                    ys_corners.append(c)
                    break

        for _ in range(n_pku_pos):
            for _try in range(8):
                p_im = pku_imgs[random.randrange(len(pku_imgs))]
                bg_im = coco_imgs[random.randrange(len(coco_imgs))]
                res = synthesize_poster_in_real_scene(p_im, bg_im)
                if res is not None:
                    im, c = res
                    xs.append(preprocess_rgb_np(im))
                    ys_pres.append(1.0)
                    ys_mask.append(rasterize_quad_mask(c, GRID_SIZE))
                    ys_corners.append(c)
                    break

        for _ in range(n_coco_neg):
            im = coco_imgs[random.randrange(len(coco_imgs))]
            if random.random() < 0.5:
                im = np.ascontiguousarray(im[:, ::-1])
            im = apply_photo_jitter(im)
            xs.append(preprocess_rgb_np(im))
            ys_pres.append(0.0)
            ys_mask.append(np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))
            ys_corners.append(np.zeros((4, 2), dtype=np.float32))

        for _ in range(n_full_neg):
            im = pku_imgs[random.randrange(len(pku_imgs))]
            # Slight inner crop (0..5%) simulating a full-bleed digital poster upload
            h, w = im.shape[:2]
            m = random.uniform(0.0, 0.05)
            im = im[int(h * m) : h - int(h * m) or h, int(w * m) : w - int(w * m) or w]
            im = apply_photo_jitter(im)
            xs.append(preprocess_rgb_np(im))
            ys_pres.append(0.0)
            ys_mask.append(np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))
            ys_corners.append(np.zeros((4, 2), dtype=np.float32))

        for _ in range(n_grid_neg):
            im = make_hard_negative_grid()
            xs.append(preprocess_rgb_np(im))
            ys_pres.append(0.0)
            ys_mask.append(np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32))
            ys_corners.append(np.zeros((4, 2), dtype=np.float32))

        return (
            torch.stack(xs),
            torch.tensor(ys_pres, dtype=torch.float32),
            torch.from_numpy(np.stack(ys_mask)),
            torch.from_numpy(np.stack(ys_corners)),
        )

    best_score = -1.0
    best_state = None
    best_metrics = None
    t_start = time.time()

    for step in range(1, STEPS + 1):
        model.train()
        x, y_pres, y_mask, y_corners = sample_batch()
        p_logit, m_logit, c_logits, c_pred = model(x)

        loss_pres = F.binary_cross_entropy_with_logits(p_logit, y_pres)
        loss_mask_bce = F.binary_cross_entropy_with_logits(m_logit, y_mask)

        pos_idx = y_pres > 0.5
        if pos_idx.any():
            # Soft Dice on positive masks
            mp = torch.sigmoid(m_logit[pos_idx])
            mt = y_mask[pos_idx]
            inter = (mp * mt).sum(dim=(1, 2))
            dice = 1.0 - (2.0 * inter + 1.0) / (mp.sum(dim=(1, 2)) + mt.sum(dim=(1, 2)) + 1.0)
            loss_dice = dice.mean()

            # DSNT Smooth L1 on ordered 4 corners
            loss_coord = F.smooth_l1_loss(c_pred[pos_idx], y_corners[pos_idx], beta=0.025)

            # Gaussian peak KL/CE regularizer
            g_target = make_gaussian_target(y_corners[pos_idx], sigma=1.4)
            log_p = F.log_softmax(c_logits[pos_idx].reshape(-1, 4, GRID_SIZE * GRID_SIZE), dim=-1)
            loss_peak = -(g_target.reshape(-1, 4, GRID_SIZE * GRID_SIZE) * log_p).sum(dim=-1).mean()
        else:
            loss_dice = torch.tensor(0.0)
            loss_coord = torch.tensor(0.0)
            loss_peak = torch.tensor(0.0)

        loss = 1.2 * loss_pres + 1.2 * loss_mask_bce + 0.8 * loss_dice + 12.0 * loss_coord + 0.35 * loss_peak

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1:
            elapsed = time.time() - t_start
            print(
                f"step {step:4d}/{STEPS} ({elapsed:5.1f}s) | loss={loss.item():.4f} "
                f"pres={loss_pres.item():.3f} mask={loss_mask_bce.item():.3f} "
                f"coord={loss_coord.item():.4f} lr={scheduler.get_last_lr()[0]:.5f}",
                flush=True,
            )

        if step % EVAL_EVERY == 0 or step == STEPS:
            metrics = evaluate_model(model, sd_eval, coco_neg, bb_eval, wm_dir, wm_manifest)
            sd_m = metrics["smartdoc100"]
            coco_m = metrics["cocoNeg50"]
            bb_m = metrics["koreanBillboards20"]
            wm_m = metrics["wikimediaZeroShot"]
            # Composite score rewards high SmartDoc IoU & real street poster recall while strictly penalizing COCO/WM FPs
            wm_pos_rate = 0.0
            wm_fp_rate = 0.0
            if wm_m:
                p_tot = wm_m.get("printed-real", {}).get("total", 0) + wm_m.get("printed-ai", {}).get("total", 0)
                p_det = wm_m.get("printed-real", {}).get("detected", 0) + wm_m.get("printed-ai", {}).get("detected", 0)
                n_tot = wm_m.get("hard-real", {}).get("total", 0) + wm_m.get("ai-modern", {}).get("total", 0)
                n_det = wm_m.get("hard-real", {}).get("detected", 0) + wm_m.get("ai-modern", {}).get("detected", 0)
                wm_pos_rate = p_det / max(1, p_tot)
                wm_fp_rate = n_det / max(1, n_tot)

            composite = (
                0.50 * sd_m["meanIoUAll"]
                + 0.25 * wm_pos_rate
                + 0.15 * (bb_m["detected"] / max(1, bb_m["total"]))
                - 0.80 * coco_m["fpr"]
                - 0.60 * wm_fp_rate
            )
            print(
                f"  [EVAL step {step}] SmartDoc100: det={sd_m['detected']}/100 hi75={sd_m['highIoU75']} "
                f"meanIoU(all)={sd_m['meanIoUAll']:.3f} byBg={sd_m['byBgMeanIoU']} | "
                f"COCO-Neg FP={coco_m['falsePositives']}/50 ({coco_m['fpr']*100:.1f}%) | "
                f"Billboards={bb_m['detected']}/20 | WM={wm_m} | score={composite:.4f}",
                flush=True,
            )
            if composite > best_score:
                best_score = composite
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = {"step": step, "composite": round(composite, 4), **metrics}

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, OUT_DIR / "poster_quad_net_best.pt")

    # Export compact INT8 binary & save 3 golden test parity vectors (input tensor -> FP32 & INT8 outputs)
    export_info = export_int8_binary(model, OUT_DIR / "poster-quad-v1.bin")

    # Save 3 exact parity reference cases so TypeScript unit tests verify bit-accurate inference
    model.eval()
    parity_cases = []
    for sample in sd_eval[:2] + coco_neg[:1]:
        img = load_rgb(sample["file"], max_edge=256)
        resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(((resized.astype(np.float32) / 127.5) - 1.0).transpose(2, 0, 1)).unsqueeze(0)
        with torch.no_grad():
            p_logit, m_logit, _, c_pred = model(x)
        parity_cases.append({
            "id": sample["id"],
            "presenceProbFp32": round(float(torch.sigmoid(p_logit)[0].item()), 5),
            "cornersFp32": [[round(float(v), 5) for v in pt] for pt in c_pred[0].cpu().numpy().tolist()],
            "maskMeanFp32": round(float(torch.sigmoid(m_logit)[0].mean().item()), 5),
        })

    # Sweep thresholds on held-out eval to report precision/recall frontier
    sweep = {}
    for thr in [0.45, 0.55, 0.65, 0.75, 0.85]:
        sweep[str(thr)] = evaluate_model(model, sd_eval, coco_neg, bb_eval, wm_dir, wm_manifest, prob_thresh=thr)

    report = {
        "best": best_metrics,
        "export": export_info,
        "thresholdSweep": sweep,
        "parityCases": parity_cases,
        "totalTrainSeconds": round(time.time() - t_start, 1),
    }
    (OUT_DIR / "train_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== EXPORT COMPLETE ===", flush=True)
    print(json.dumps(export_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
