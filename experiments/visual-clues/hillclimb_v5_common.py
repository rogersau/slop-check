#!/usr/bin/env python3
"""
Shared v5/v6 Hill-Climb Data Pipeline, Wild Camera-Print Physics v3,
and Differentiable Pairwise ROC-AUC Loss for Slop Check Colab Training.

Integrates:
  - All proven v3/v4 HF Parquet streams (OpenFake core/reddit/civitai,
    Frontier-2026, Rapidata T2I benchmark, bitmind/nano-banana, WikiArt,
    British Library CC0, MMSVG, CartoonSet10k, PKU-PosterLayout, Pre-2021
    Movie Posters, AdGaze-3500, TextOCR_OCR)
  - NEW DeepSeek Flash High live-verified permissive Pre-2021 REAL Parquet
    datasets (DIV2K 2017, COCO2017, Flickr30k 2014, FairFace 2019, ImageNet-A
    2019, Cooper Hewitt <2021, LOC Beyond Words, Illustrated Ads 1860-1900,
    OpenMoji <2021, PubLayNet 2019, ComicsPAP 1938-1954, CLEVR 2016)
  - NEW DeepSeek Flash High live-verified 2025/2026 Frontier AI Parquet
    datasets (Rapidata FLUX.2-Pro, Imagen-4-Ultra, Recraft-v3, Seedream-3,
    OpenAI-4o, Bananamark)
  - Local zero-leakage curated train pack (`hillclimb_train_pack_v1.tar.gz`,
    strictly `split == "train"` ONLY: 35 pre-2021 photographed prints, 36
    pre-2021 hard digital real, 50 brand-new Helium/Nano Banana 3 AI images)
  - Native 1:1 patch training in Modes 0/1 (matching production multi-crop!)
  - Multi-card 2x2/2x3 printed menu/grid synthesis + outdoor weathered haze +
    fixed 18% rFFT notch probability (matching real camera prints!)
  - Differentiable Pairwise ROC-AUC Margin Loss for direct low-FPR optimization
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from contextlib import contextmanager
import ctypes
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import queue
import random
import re
import tarfile
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfFileSystem

from train_colab_vit384_v3 import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    JPEG_CHROMA_Q,
    JPEG_LUMA_Q,
    REDDIT_FAKE_RICH_SUFFIXES,
    REDDIT_PURE_REAL_SUFFIXES,
    _apply_perspective_roundtrip,
    _jpeg_or_webp_reencode,
    _load_bold_font,
    _put_with_stop,
    composite_cartoon_avatar,
    randomize_svg_white_bg,
    rss_mb,
    to_rgb_pil,
)
import pyarrow as pa
import pyarrow.parquet as pq

# Bound concurrent PyArrow batch decodes (NOT shard sleeps/retries!) so 12 GiB Colab T4 VMs never OOM or starve!
_MAX_PARQUET_CONC = int(os.environ.get("SLOP_MAX_PARQUET_CONCURRENCY", "2"))
_PARQUET_IO_SEM = threading.Semaphore(_MAX_PARQUET_CONC)
_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except Exception:
    _LIBC = None


@contextmanager
def pause_parquet_io():
    """Acquires all Parquet IO slots during validation so 1.4 GiB val_suite never collides with Arrow row-group spikes."""
    acquired = 0
    try:
        for _ in range(_MAX_PARQUET_CONC):
            _PARQUET_IO_SEM.acquire()
            acquired += 1
        release_native_memory()
        yield
    finally:
        for _ in range(acquired):
            _PARQUET_IO_SEM.release()


def release_native_memory() -> None:
    pa.default_memory_pool().release_unused()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def iter_parquet_rows(
    shard_paths: list[str],
    columns: list[str],
    rng: random.Random,
    stop_event: threading.Event | None = None,
    *,
    infinite: bool = True,
    max_rgs_per_shard: int | None = 1,
    on_error: Any = None,
):
    """
    Bounded-RAM streaming Parquet row iterator (safe on 12.7 GiB T4 VMs!):
      - Holds `_PARQUET_IO_SEM` (default 2) around the brief shard open + reading
        `max_rows_rg` (default 24) rows so AT MOST 2 Arrow row groups ever live
        in RAM at once (instead of 16 threads x 300 MiB = 4.8 GiB!).
      - Closes `ParquetFile` and calls `release_native_memory()` (`malloc_trim(0)`)
        IMMEDIATELY before releasing the semaphore and yielding rows!
      - Never holds `_PARQUET_IO_SEM` across exception retries/sleeps!
    """
    fs = HfFileSystem(skip_instance_cache=True)
    batch_rows = int(os.environ.get("SLOP_PARQUET_BATCH_ROWS", "4"))
    max_rows_rg = int(os.environ.get("SLOP_PARQUET_MAX_ROWS_PER_RG", "24"))
    max_rg_mib = float(os.environ.get("SLOP_MAX_RG_MIB", "220"))
    while True:
        shards = list(shard_paths)
        rng.shuffle(shards)
        for path in shards:
            if stop_event is not None and stop_event.is_set():
                return
            try:
                rows_buf: list[dict[str, Any]] = []
                with _PARQUET_IO_SEM:
                    if stop_event is not None and stop_event.is_set():
                        return
                    with fs.open(path, "rb", block_size=1024 * 1024) as f:
                        pf = pq.ParquetFile(f, pre_buffer=False)
                        rgs = [
                            i for i in range(pf.num_row_groups)
                            if (pf.metadata.row_group(i).total_byte_size / 1048576.0) <= max_rg_mib
                        ]
                        if not rgs:
                            del pf
                            continue
                        rng.shuffle(rgs)
                        if max_rgs_per_shard is not None:
                            rgs = rgs[:max_rgs_per_shard]
                        for rg_idx in rgs:
                            if stop_event is not None and stop_event.is_set():
                                return
                            taken = 0
                            for batch in pf.iter_batches(
                                batch_size=batch_rows,
                                row_groups=[rg_idx],
                                columns=columns,
                                use_threads=False,
                            ):
                                if stop_event is not None and stop_event.is_set():
                                    return
                                cols = batch.to_pydict()
                                n = len(cols[columns[0]])
                                for i in range(n):
                                    row_d: dict[str, Any] = {}
                                    for c in columns:
                                        v = cols[c][i]
                                        # Skip ultra-huge >3.5MB raw PNGs before buffering!
                                        if isinstance(v, dict) and isinstance(v.get("bytes"), (bytes, bytearray)) and len(v["bytes"]) > 3_500_000:
                                            v = None
                                        elif isinstance(v, (bytes, bytearray)) and len(v) > 3_500_000:
                                            v = None
                                        row_d[c] = v
                                    rows_buf.append(row_d)
                                del cols, batch
                                taken += n
                                if taken >= max_rows_rg:
                                    break
                        del pf
                    release_native_memory()
                rng.shuffle(rows_buf)
                for row in rows_buf:
                    if stop_event is not None and stop_event.is_set():
                        return
                    yield row
                del rows_buf
                release_native_memory()
            except Exception as exc:
                if on_error is not None:
                    on_error(exc)
                time.sleep(2.0)
        if not infinite:
            return
from train_colab_vit384_v4 import (
    _MENU_LINES,
    RealSceneDonorRing,
    add_dense_poster_typography,
    wrap_in_wild_poster_mount,
)


def resize_and_crop_square_uint8(
    img: Image.Image,
    img_size: int = 384,
    resize_short: int = 440,
    *,
    jitter_crop: bool = False,
    rng: random.Random | None = None,
) -> np.ndarray:
    w, h = img.size
    if w <= h:
        new_w = resize_short
        new_h = max(img_size, int(round(h * (float(resize_short) / max(1, w)))))
    else:
        new_h = resize_short
        new_w = max(img_size, int(round(w * (float(resize_short) / max(1, h)))))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    max_x, max_y = max(0, new_w - img_size), max(0, new_h - img_size)
    if jitter_crop and rng is not None and (max_x > 0 or max_y > 0) and rng.random() < 0.5:
        cx, cy = max_x // 2, max_y // 2
        left = min(max_x, max(0, cx + rng.randint(-min(24, cx), min(24, max_x - cx))))
        top = min(max_y, max(0, cy + rng.randint(-min(24, cy), min(24, max_y - cy))))
    else:
        left, top = max_x // 2, max_y // 2
    arr = np.asarray(resized.crop((left, top, left + img_size, top + img_size)), dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1)).copy()


def extract_native_patch_pil(img: Image.Image, patch_size: int, rng: random.Random) -> Image.Image:
    """Extracts a random native 1:1 patch matching production `extractNativeDetailPatches`."""
    w, h = img.size
    ps = min(patch_size, w, h)
    mx = int(w * 0.04)
    my = int(h * 0.04)
    x_hi = max(mx, w - mx - ps)
    y_hi = max(my, h - my - ps)
    x0 = rng.randint(mx, x_hi) if x_hi > mx else max(0, (w - ps) // 2)
    y0 = rng.randint(my, y_hi) if y_hi > my else max(0, (h - ps) // 2)
    return img.crop((x0, y0, x0 + ps, y0 + ps))


def build_multicard_menu_board(
    primary: Image.Image,
    donors: list[Image.Image],
    rng: random.Random,
) -> Image.Image:
    """
    Class-symmetric 2x2 or 2x3 printed food-menu / exhibition-card grid board
    (directly matching Shanghai AIGC menu boards & real bilingual printed menus!).
    """
    cols = rng.choice([2, 2, 3])
    rows = 2
    cell_w = rng.randint(150, 210)
    cell_h = int(round(cell_w * rng.uniform(0.78, 1.05)))
    gap = rng.randint(10, 20)
    header_h = rng.randint(36, 62)
    pad = rng.randint(14, 24)
    label_h = rng.randint(20, 30)

    dark_theme = rng.random() < 0.45
    bg_c = (
        (rng.randint(18, 42), rng.randint(18, 42), rng.randint(22, 48))
        if dark_theme
        else (rng.randint(232, 252), rng.randint(226, 248), rng.randint(212, 242))
    )
    txt_c = (246, 242, 232) if dark_theme else (28, 28, 34)
    accent_c = (228, 178, 48) if dark_theme else (182, 42, 36)

    cw = 2 * pad + cols * cell_w + (cols - 1) * gap
    ch = 2 * pad + header_h + rows * (cell_h + label_h) + (rows - 1) * gap
    canvas = Image.new("RGB", (cw, ch), bg_c)
    draw = ImageDraw.Draw(canvas)
    h_font = _load_bold_font(max(14, min(26, int(header_h * 0.55))))
    draw.text((pad + rng.randint(4, 24), pad + max(2, (header_h - 22) // 2)), rng.choice(_MENU_LINES), fill=accent_c, font=h_font)

    cards: list[Image.Image] = [primary]
    for k in range(cols * rows - 1):
        if donors:
            cards.append(donors[k % len(donors)])
        else:
            cards.append(ImageOps.mirror(primary) if k % 2 == 1 else primary)
    rng.shuffle(cards)

    l_font = _load_bold_font(max(10, min(15, int(label_h * 0.58))))
    for idx, card in enumerate(cards[: cols * rows]):
        r_i, c_i = divmod(idx, cols)
        x0 = pad + c_i * (cell_w + gap)
        y0 = pad + header_h + r_i * (cell_h + label_h + gap)
        thumb = ImageOps.fit(card, (cell_w, cell_h), method=Image.Resampling.BICUBIC)
        canvas.paste(thumb, (x0, y0))
        draw.text((x0 + 3, y0 + cell_h + 3), rng.choice(_MENU_LINES)[:16], fill=txt_c, font=l_font)

    return canvas


def prepare_sample_for_mode_v6(
    img: Image.Image,
    mode: int,
    rng: random.Random,
    *,
    img_size: int = 384,
    resize_short: int = 440,
    scene_ring: RealSceneDonorRing | None = None,
    same_class_donors: list[Image.Image] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluation-pipeline-matched CPU preparation for Modes 0, 1, 2:
      - Mode 0 (Clean / Mild Web): 35% native 1:1 patch crop on >=560px images
        (matching production Standard Multi-Crop!) + 65% global view.
      - Mode 1 (Social / Low-Q Laundering): downscale + blur/sharpen + JPEG/WebP
        + 25% native 1:1 patch crop before recompression.
      - Mode 2 (Wild Camera Print-Recapture v3): 34% close-up rectified, 28%
        exhibition/2-panel board, 23% street/backlit on real scene, 15% 2x2/2x3
        multi-card menu board + 35% interior zoom crop!
    """
    orig = img
    if rng.random() < 0.5:
        orig = ImageOps.mirror(orig)

    # For Mode 0/1, allow native 1:1 patch BEFORE thumbnailing so true 1:1 micro-texture is preserved!
    if mode == 0:
        im = orig
        if min(im.width, im.height) >= 560 and rng.random() < 0.35:
            im = extract_native_patch_pil(im, resize_short, rng)
        else:
            if max(im.width, im.height) > 960:
                im = im.copy()
                im.thumbnail((960, 960), Image.Resampling.BILINEAR)
            if rng.random() < 0.10:
                im = add_dense_poster_typography(im, rng)
            if rng.random() < 0.30:
                w, h = im.size
                scale = rng.uniform(0.84, 0.99)
                cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
                x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
                im = im.crop((x0, y0, x0 + cw, y0 + ch))
        if rng.random() < 0.35:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(84, 98))
        u8 = resize_and_crop_square_uint8(im, img_size, resize_short, jitter_crop=True, rng=rng)
        return u8, u8

    if mode == 1:
        im = orig
        if min(im.width, im.height) >= 560 and rng.random() < 0.22:
            im = extract_native_patch_pil(im, resize_short, rng)
        else:
            if max(im.width, im.height) > 960:
                im = im.copy()
                im.thumbnail((960, 960), Image.Resampling.BILINEAR)
            if rng.random() < 0.12:
                im = add_dense_poster_typography(im, rng)
        w, h = im.size
        if rng.random() < 0.45:
            scale = rng.uniform(0.75, 0.98)
            cw, ch = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
            x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
            im = im.crop((x0, y0, x0 + cw, y0 + ch))
            w, h = im.size
        # Capture clean pre-laundering twin for Clean-to-Social invariance & clean-view teacher KD!
        u8_clean = resize_and_crop_square_uint8(im, img_size, resize_short, jitter_crop=False)
        target_short = int(round(math.exp(rng.uniform(math.log(72.0), math.log(360.0)))))
        if min(w, h) > target_short:
            if w <= h:
                nw, nh = target_short, max(32, int(round(h * (target_short / w))))
            else:
                nh, nw = target_short, max(32, int(round(w * (target_short / h))))
            im = im.resize(
                (nw, nh),
                rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BOX]),
            )
        if rng.random() < 0.25:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
        elif rng.random() < 0.25:
            im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(0.8, 1.6), percent=rng.randint(60, 130), threshold=3))
        if rng.random() < 0.12:
            bw, bh = im.size
            bar = max(6, int(round(bh * rng.uniform(0.05, 0.12))))
            bg_c = rng.choice([(0, 0, 0), (20, 20, 24), (245, 245, 248), (255, 255, 255)])
            canvas = Image.new("RGB", (bw, bh + 2 * bar), bg_c)
            canvas.paste(im, (0, bar))
            im = canvas
        fmt = "WEBP" if rng.random() < 0.30 else "JPEG"
        im = _jpeg_or_webp_reencode(im, fmt, rng.randint(46, 92))
        if rng.random() < 0.25:
            im = _jpeg_or_webp_reencode(im, "JPEG", rng.randint(58, 90))
        u8 = resize_and_crop_square_uint8(im, img_size, resize_short, jitter_crop=True, rng=rng)
        return u8, u8_clean

    # Mode 2: Wild Camera Print-and-Recapture v3
    base_art = orig
    if max(base_art.width, base_art.height) > 960:
        base_art = base_art.copy()
        base_art.thumbnail((960, 960), Image.Resampling.BILINEAR)
    if rng.random() < 0.26:
        base_art = add_dense_poster_typography(base_art, rng)
    if rng.random() < 0.28:
        w, h = base_art.size
        scale = rng.uniform(0.72, 0.96)
        cw, ch = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
        x0, y0 = rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))
        base_art = base_art.crop((x0, y0, x0 + cw, y0 + ch))

    u8_clean = resize_and_crop_square_uint8(base_art, img_size, resize_short, jitter_crop=False)

    sub = rng.random()
    im = base_art
    if sub < 0.34:
        # 2A: Close-up / auto-rectified print artwork
        if rng.random() < 0.25:
            im = wrap_in_wild_poster_mount(im, rng, scene_ring=scene_ring, strong_scene_border=False)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(155, 385), tilt_frac_range=(0.03, 0.14), simulate_rectify_roundtrip=(rng.random() < 0.65)
        )
    elif sub < 0.62:
        # 2B: Exhibition stand / framed / 2-panel poster board
        im = wrap_in_wild_poster_mount(
            im, rng, scene_ring=scene_ring, strong_scene_border=False, multi_panel=(rng.random() < 0.38)
        )
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(160, 355), tilt_frac_range=(0.03, 0.16), simulate_rectify_roundtrip=(rng.random() < 0.55)
        )
    elif sub < 0.85:
        # 2C: Street signage / backlit poster on real street scene
        im = wrap_in_wild_poster_mount(im, rng, scene_ring=scene_ring, strong_scene_border=True)
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(135, 330), tilt_frac_range=(0.04, 0.19), simulate_rectify_roundtrip=(rng.random() < 0.45)
        )
    else:
        # 2D: 2x2 / 2x3 Multi-Card Menu / Exhibition Grid Board (100% class-symmetric!)
        im = build_multicard_menu_board(im, same_class_donors or [], rng)
        if rng.random() < 0.50:
            im = wrap_in_wild_poster_mount(im, rng, scene_ring=scene_ring, strong_scene_border=(rng.random() < 0.4))
        im = _apply_perspective_roundtrip(
            im, rng, optical_short_range=(165, 360), tilt_frac_range=(0.03, 0.16), simulate_rectify_roundtrip=(rng.random() < 0.55)
        )

    # 35% interior zoom crop (58..85%) simulating production c75 + 55% interior tiles!
    if rng.random() < 0.35:
        w, h = im.size
        zf = rng.uniform(0.58, 0.85)
        cw, ch = max(64, int(round(w * zf))), max(64, int(round(h * zf)))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        im = im.crop((x0, y0, x0 + cw, y0 + ch))

    u8_recap = resize_and_crop_square_uint8(im, img_size, resize_short, jitter_crop=True, rng=rng)
    return u8_recap, u8_clean


class GpuWildCameraPrintAugmenterV5(nn.Module):
    """
    Unified Wild Camera-Print Physics v3 CUDA augmenter (works for any multiple-of-8
    `img_size`: 384 for ViT-Small/384, 336 for DINOv2-Base/336!):
      - Fixes rFFT notch rate to 18% (matching real camera prints!)
      - Adds 30% non-flat paper/vinyl wave shading
      - Adds 18% outdoor weathered / sun-faded / atmospheric haze contrast drop
      - Full CMYK AM/FM/sub-pixel substrate + glass reflection + backlit bloom +
        smartphone bilateral denoising + unsharp halos + ITU-T T.81 8x8 DCT JPEG.
    """

    def __init__(self, device: torch.device, img_size: int = 384, notch_prob: float = 0.18) -> None:
        super().__init__()
        assert img_size % 8 == 0
        self.img_size = img_size
        self.n_blocks = img_size // 8
        self.notch_prob = notch_prob

        yy, xx = torch.meshgrid(
            torch.arange(img_size, device=device, dtype=torch.float32),
            torch.arange(img_size, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("xx", xx[None, :, :])
        self.register_buffer("yy", yy[None, :, :])
        self.register_buffer("u_norm", (xx / float(img_size))[None, :, :])
        self.register_buffer("v_norm", (yy / float(img_size))[None, :, :])

        fy = torch.fft.fftfreq(img_size, device=device, dtype=torch.float32)[:, None] * 2.0
        fx = torch.fft.rfftfreq(img_size, device=device, dtype=torch.float32)[None, :] * 2.0
        r_fft = torch.sqrt(fy * fy + fx * fx)
        self.register_buffer("fft_annulus", (r_fft >= 0.18) & (r_fft <= 0.92))

        k_idx = np.arange(8, dtype=np.float32)[:, None]
        n_idx = np.arange(8, dtype=np.float32)[None, :]
        dct = np.cos(math.pi * (2.0 * n_idx + 1.0) * k_idx / 16.0)
        dct[0, :] *= math.sqrt(1.0 / 8.0)
        dct[1:, :] *= math.sqrt(2.0 / 8.0)
        self.register_buffer("dct8", torch.from_numpy(dct).to(device))
        self.register_buffer("q_luma", torch.from_numpy(JPEG_LUMA_Q).to(device))
        self.register_buffer("q_chroma", torch.from_numpy(JPEG_CHROMA_Q).to(device))

        k1d = torch.tensor([0.25, 0.5, 0.25], device=device, dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        self.register_buffer("blur_k2d", k2d)
        k5_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device, dtype=torch.float32) / 16.0
        k5_2d = (k5_1d[:, None] * k5_1d[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        self.register_buffer("blur_k5", k5_2d)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    def normalize(self, x_u8: torch.Tensor) -> torch.Tensor:
        return (x_u8.float().mul_(1.0 / 255.0) - self.mean) / self.std

    def _block_dct_quantize(self, plane: torch.Tensor, q_mat: torch.Tensor) -> torch.Tensor:
        n = plane.shape[0]
        nb = self.n_blocks
        blocks = plane.view(n, nb, 8, nb, 8).permute(0, 1, 3, 2, 4).contiguous()
        d = self.dct8
        coeffs = torch.einsum("ij,nabjk,lk->nabil", d, blocks, d)
        coeffs_q = torch.round(coeffs / q_mat) * q_mat
        rec = torch.einsum("ji,nabjk,kl->nabil", d, coeffs_q, d)
        return rec.permute(0, 1, 3, 2, 4).contiguous().view(n, self.img_size, self.img_size)

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor, modes: torch.Tensor) -> torch.Tensor:
        x = x_u8.float().mul_(1.0 / 255.0)
        print_idx = torch.nonzero(modes == 2, as_tuple=False).squeeze(-1)
        if print_idx.numel() > 0:
            p = x[print_idx]
            n = p.shape[0]
            dev = p.device
            s = self.img_size

            # 0. Non-flat vinyl/paper wave ripple (30%)
            wave_on = (torch.rand((n, 1, 1), device=dev) < 0.30).float()
            if wave_on.sum() > 0:
                wang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
                wfreq = torch.empty((n, 1, 1), device=dev).uniform_(4.0, 14.0)
                wph = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
                wcoord = self.u_norm * torch.cos(wang) + self.v_norm * torch.sin(wang)
                ripple = 1.0 + wave_on * torch.empty((n, 1, 1), device=dev).uniform_(0.03, 0.09) * torch.sin(wcoord * wfreq + wph)
                p = (p * ripple.unsqueeze(1)).clamp_(0.0, 1.0)

            r, g, b = p[:, 0], p[:, 1], p[:, 2]

            # 1. CMYK gamut compression + crosstalk + GCR + dot gain
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            sat = torch.empty((n, 1, 1), device=dev).uniform_(0.78, 0.97)
            r = (luma + (r - luma) * sat).clamp_(0.0, 1.0)
            g = (luma + (g - luma) * sat).clamp_(0.0, 1.0)
            b = (luma + (b - luma) * sat).clamp_(0.0, 1.0)

            r_in = (0.96 * r + 0.03 * g + 0.01 * b).clamp_(0.0, 1.0)
            g_in = (0.02 * r + 0.94 * g + 0.04 * b).clamp_(0.0, 1.0)
            b_in = (0.01 * r + 0.05 * g + 0.91 * b + 0.03 * luma).clamp_(0.0, 1.0)

            max_rgb = torch.maximum(torch.maximum(r_in, g_in), b_in)
            k = 0.65 * (1.0 - max_rgb)
            inv_1mk = 1.0 / (1.0 - k).clamp_min(1e-3)
            c = ((1.0 - r_in - k) * inv_1mk).clamp_(0.0, 1.0)
            m = ((1.0 - g_in - k) * inv_1mk).clamp_(0.0, 1.0)
            yl = ((1.0 - b_in - k) * inv_1mk).clamp_(0.0, 1.0)

            c = (c + 0.08 * c * (1.0 - c)).clamp_(0.0, 1.0)
            m = (m + 0.08 * m * (1.0 - m)).clamp_(0.0, 1.0)
            yl = (yl + 0.08 * yl * (1.0 - yl)).clamp_(0.0, 1.0)
            k = (k + 0.06 * k * (1.0 - k)).clamp_(0.0, 1.0)

            # 2. Sub-pixel (38%) / AM CMYK halftone (38%) / FM stochastic inkjet (24%)
            reg_u = torch.rand((n, 1, 1), device=dev)
            is_am = (reg_u < 0.38).float()
            is_fm = ((reg_u >= 0.38) & (reg_u < 0.62)).float()

            base_deg = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 90.0)
            period = torch.empty((n, 1, 1), device=dev).uniform_(2.4, 6.4)
            freq = (2.0 * math.pi) / period
            amp = torch.empty((n, 1, 1), device=dev).uniform_(0.10, 0.34)
            px = self.xx + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)
            py = self.yy + torch.empty((n, 1, 1), device=dev).uniform_(0.0, 6.28)

            def am_spot(offset_deg: float) -> torch.Tensor:
                rad = (base_deg + offset_deg) * (math.pi / 180.0)
                ca, sa = torch.cos(rad), torch.sin(rad)
                return 0.5 * (torch.cos((px * ca + py * sa) * freq) + torch.cos((-px * sa + py * ca) * freq))

            white = torch.empty((n, 1, s, s), device=dev).uniform_(-1.0, 1.0)
            fm = (white - F.avg_pool2d(white, kernel_size=3, stride=1, padding=1)).squeeze(1).mul_(1.35).clamp_(-1.0, 1.0)
            fm_amp = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.26)

            spot_c = is_am * (amp * am_spot(15.0)) + is_fm * (fm_amp * fm)
            spot_m = is_am * (amp * am_spot(75.0)) + is_fm * (fm_amp * (-0.8 * fm))
            spot_y = is_am * (amp * 0.85 * am_spot(0.0)) + is_fm * (fm_amp * (0.7 * fm))
            spot_k = is_am * (amp * 0.90 * am_spot(45.0)) + is_fm * (fm_amp * fm)

            c = (c + 3.0 * c * (1.0 - c) * spot_c).clamp_(0.0, 1.0)
            m = (m + 3.0 * m * (1.0 - m) * spot_m).clamp_(0.0, 1.0)
            yl = (yl + 2.8 * yl * (1.0 - yl) * spot_y).clamp_(0.0, 1.0)
            k = (k + 2.9 * k * (1.0 - k) * spot_k).clamp_(0.0, 1.0)

            ref_r = (1.0 - c) * (1.0 - k)
            ref_g = (1.0 - m) * (1.0 - k)
            ref_b = (1.0 - yl) * (1.0 - k)

            # 3. Paper/vinyl substrate grain + black floor + white cap
            black_floor = torch.empty((n, 1, 1), device=dev).uniform_(8.0 / 255.0, 30.0 / 255.0)
            white_cap = torch.empty((n, 1, 1), device=dev).uniform_(220.0 / 255.0, 250.0 / 255.0)
            rng_scale = white_cap - black_floor
            grain_lo = F.interpolate(torch.randn((n, 1, 84, 84), device=dev), size=(s, s), mode="bilinear", align_corners=False).squeeze(1)
            grain = grain_lo * torch.empty((n, 1, 1), device=dev).uniform_(0.004, 0.020)

            pr = (black_floor + ref_r * rng_scale + grain).clamp_(0.0, 1.0)
            pg = (black_floor + ref_g * rng_scale * torch.empty((n, 1, 1), device=dev).uniform_(0.96, 1.02) + grain).clamp_(0.0, 1.0)
            pb = (black_floor + ref_b * rng_scale * torch.empty((n, 1, 1), device=dev).uniform_(0.93, 1.02) + grain).clamp_(0.0, 1.0)

            # 4. Lighting + white balance + cast shadow + glossy sheen + outdoor haze
            wb_r = torch.empty((n, 1, 1), device=dev).uniform_(0.88, 1.12)
            wb_g = torch.empty((n, 1, 1), device=dev).uniform_(0.94, 1.06)
            wb_b = torch.empty((n, 1, 1), device=dev).uniform_(0.85, 1.13)

            ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            slope = torch.empty((n, 1, 1), device=dev).uniform_(0.05, 0.22)
            grad = 1.0 + slope * ((self.u_norm - 0.5) * torch.cos(ang) + (self.v_norm - 0.5) * torch.sin(ang))

            sh_on = (torch.rand((n, 1, 1), device=dev) < 0.35).float()
            sh_ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
            sh_pos = torch.empty((n, 1, 1), device=dev).uniform_(-0.35, 0.35)
            sh_coord = (self.u_norm - 0.5) * torch.cos(sh_ang) + (self.v_norm - 0.5) * torch.sin(sh_ang)
            sh_mask = torch.sigmoid((sh_coord - sh_pos) * torch.empty((n, 1, 1), device=dev).uniform_(6.0, 18.0))
            grad = grad * (1.0 - sh_on * torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.32) * sh_mask)

            sheen_on = (torch.rand((n, 1, 1), device=dev) < 0.45).float()
            sx = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.88)
            sy = torch.empty((n, 1, 1), device=dev).uniform_(0.12, 0.88)
            ssig = torch.empty((n, 1, 1), device=dev).uniform_(0.16, 0.44)
            sheen = sheen_on * torch.empty((n, 1, 1), device=dev).uniform_(0.04, 0.18) * torch.exp(
                -((self.u_norm - sx) ** 2 + (self.v_norm - sy) ** 2) / (2.0 * ssig * ssig)
            )

            p = torch.stack(
                [pr * wb_r * grad + sheen, pg * wb_g * grad + sheen * 0.99, pb * wb_b * grad + sheen * 0.96],
                dim=1,
            ).clamp_(0.0, 1.0)

            # 4a. Outdoor sun-faded / weathered / atmospheric veil (18%!)
            haze_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.18).float()
            if haze_on.sum() > 0:
                h_str = haze_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.08, 0.24)
                h_col = torch.empty((n, 3, 1, 1), device=dev).uniform_(0.68, 0.92)
                p = (p * (1.0 - h_str) + h_col * h_str).clamp_(0.0, 1.0)

            # 4b. Backlit LED bloom (18%)
            bloom_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.18).float()
            if bloom_on.sum() > 0:
                bright = (p - 0.55).clamp_min(0.0)
                glow = F.interpolate(F.avg_pool2d(bright, 8, 8), size=(s, s), mode="bilinear", align_corners=False)
                p = (p + bloom_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.15, 0.35) * glow).clamp_(0.0, 1.0)

            # 4c. Class-symmetric glass reflection overlay (38%)
            refl_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.38).float()
            if refl_on.sum() > 0 and x.shape[0] > 1:
                perm = torch.randint(0, x.shape[0], (n,), device=dev)
                refl_src = x[perm]
                if torch.rand(1, device=dev).item() < 0.5:
                    refl_src = torch.flip(refl_src, dims=[3])
                refl_blur = F.interpolate(F.avg_pool2d(refl_src, 12, 12), size=(s, s), mode="bilinear", align_corners=False)
                r_ang = torch.empty((n, 1, 1), device=dev).uniform_(0.0, 2.0 * math.pi)
                fresnel = (0.55 + 0.45 * ((self.u_norm - 0.5) * torch.cos(r_ang) + (self.v_norm - 0.5) * torch.sin(r_ang))).clamp_(0.15, 1.0).unsqueeze(1)
                r_alpha = refl_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.05, 0.22) * fresnel
                p = (1.0 - (1.0 - p) * (1.0 - r_alpha * refl_blur)).clamp_(0.0, 1.0)

            # 5. Smartphone optics + ISP pipeline
            ca_sel = torch.nonzero(torch.rand(n, device=dev) < 0.35, as_tuple=False).squeeze(-1)
            if ca_sel.numel() > 0:
                sub = p[ca_sel]
                p[ca_sel] = torch.stack(
                    [0.5 * sub[:, 0] + 0.5 * torch.roll(sub[:, 0], 1, dims=2), sub[:, 1], 0.5 * sub[:, 2] + 0.5 * torch.roll(sub[:, 2], -1, dims=2)],
                    dim=1,
                )

            blur3 = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
            blur5 = F.conv2d(F.pad(p, (2, 2, 2, 2), mode="reflect"), self.blur_k5, groups=3)
            use5 = (torch.rand((n, 1, 1, 1), device=dev) < 0.45).float()
            opt_blur = blur3 * (1.0 - use5) + blur5 * use5
            blur_alpha = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.20, 0.90)
            p = p * (1.0 - blur_alpha) + opt_blur * blur_alpha

            den_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.55).float()
            if den_on.sum() > 0:
                p_smooth = F.conv2d(F.pad(p, (2, 2, 2, 2), mode="reflect"), self.blur_k5, groups=3)
                diff2 = torch.mean((p - p_smooth) ** 2, dim=1, keepdim=True)
                edge_keep = torch.exp(-diff2 / torch.empty((n, 1, 1, 1), device=dev).uniform_(0.0015, 0.012))
                den_str = den_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.35, 0.85) * edge_keep
                p = p * (1.0 - den_str) + p_smooth * den_str

            usm_on = (torch.rand((n, 1, 1, 1), device=dev) < 0.65).float()
            if usm_on.sum() > 0:
                p_low = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), self.blur_k2d, groups=3)
                p = (p + usm_on * torch.empty((n, 1, 1, 1), device=dev).uniform_(0.30, 1.35) * (p - p_low)).clamp_(0.0, 1.0)

            hdr_amt = torch.empty((n, 1, 1, 1), device=dev).uniform_(-0.08, 0.22)
            p = (p + hdr_amt * p * (1.0 - p) * (p - 0.5) * 4.0).clamp_(0.0, 1.0)
            knee = 236.0 / 255.0
            p = torch.where(p > knee, knee + (19.0 / 255.0) * torch.tanh((p - knee) / (24.0 / 255.0)), p).clamp_(0.0, 1.0)

            luma_sig = torch.empty((n, 1, 1, 1), device=dev).uniform_(1.5 / 255.0, 7.5 / 255.0)
            chroma_sig = torch.empty((n, 1, 1, 1), device=dev).uniform_(1.0 / 255.0, 3.8 / 255.0)
            p = (p + torch.randn((n, 1, s, s), device=dev) * luma_sig + torch.randn_like(p) * chroma_sig).clamp_(0.0, 1.0)

            # 6. ITU-T T.81 8x8 Block-DCT JPEG (Q56..Q92) + 4:2:0
            qual = torch.empty((n, 1, 1, 1, 1), device=dev).uniform_(56.0, 92.0)
            q_scale = 200.0 - 2.0 * qual
            q_y = torch.floor((self.q_luma.view(1, 1, 1, 8, 8) * q_scale + 50.0) / 100.0).clamp_(1.0, 255.0)
            q_c = torch.floor((self.q_chroma.view(1, 1, 1, 8, 8) * q_scale + 50.0) / 100.0).clamp_(1.0, 255.0)

            p255 = p * 255.0
            y_ch = 0.299 * p255[:, 0] + 0.587 * p255[:, 1] + 0.114 * p255[:, 2] - 128.0
            cb = -0.168736 * p255[:, 0] - 0.331264 * p255[:, 1] + 0.5 * p255[:, 2]
            cr = 0.5 * p255[:, 0] - 0.418688 * p255[:, 1] - 0.081312 * p255[:, 2]

            cb_sub = F.interpolate(F.avg_pool2d(cb.unsqueeze(1), 2, 2), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)
            cr_sub = F.interpolate(F.avg_pool2d(cr.unsqueeze(1), 2, 2), scale_factor=2, mode="bilinear", align_corners=False).squeeze(1)

            y_q = self._block_dct_quantize(y_ch, q_y) + 128.0
            cb_q = self._block_dct_quantize(cb_sub, q_c)
            cr_q = self._block_dct_quantize(cr_sub, q_c)

            p = torch.stack(
                [y_q + 1.402 * cr_q, y_q - 0.344136 * cb_q - 0.714136 * cr_q, y_q + 1.772 * cb_q],
                dim=1,
            ).mul_(1.0 / 255.0).clamp_(0.0, 1.0)

            # 7. ACTUALLY fixed 18% selective 2D rFFT halftone notch!
            if self.notch_prob > 0.0:
                notch_sel = torch.nonzero(torch.rand(n, device=dev) < self.notch_prob, as_tuple=False).squeeze(-1)
                if notch_sel.numel() > 0:
                    sub = p[notch_sel]
                    y_sub = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
                    f = torch.fft.rfft2(y_sub)
                    mag = torch.abs(f)
                    med = torch.median(mag[:, self.fft_annulus], dim=1).values.view(-1, 1, 1)
                    peaks = self.fft_annulus.unsqueeze(0) & (mag > med * 6.0)
                    atten = torch.empty((notch_sel.numel(), 1, 1), device=dev).uniform_(0.20, 0.55)
                    y_clean = torch.fft.irfft2(torch.where(peaks, f * atten, f), s=(s, s))
                    p[notch_sel] = (sub + (y_clean - y_sub).unsqueeze(1)).clamp_(0.0, 1.0)

            x[print_idx] = p

        return (x - self.mean) / self.std


def pairwise_auc_margin_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    margin: float = 1.5,
    topk_frac: float = 0.5,
) -> torch.Tensor:
    """
    Differentiable pairwise ranking loss directly optimizing ROC-AUC and
    low-FPR recall by focusing on the hardest (positive, negative) pairs.
    """
    pos = logits[targets > 0.5].float()
    neg = logits[targets < 0.5].float()
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.zeros((), device=logits.device, dtype=torch.float32)
    diff = pos[:, None] - neg[None, :]  # [P, N]
    losses = F.softplus(margin - diff).reshape(-1)
    if 0.0 < topk_frac < 1.0 and losses.numel() >= 4:
        k = max(2, int(round(losses.numel() * topk_frac)))
        vals, _ = torch.topk(losses, k=k, largest=True, sorted=False)
        return vals.mean()
    return losses.mean()


def _safe_glob(fs: HfFileSystem, pattern: str) -> list[str]:
    try:
        return sorted(fs.glob(pattern))
    except Exception as exc:
        print(f"[shards:v5] WARN glob failed for {pattern}: {exc}", flush=True)
        return []


def discover_all_shards_v5() -> dict[str, list[str]]:
    print("[shards:v5] Resolving v4 + NEW DeepSeek-verified Pre-2021 REAL & 2025/2026 Frontier AI HF Parquet shards...", flush=True)
    fs = HfFileSystem(skip_instance_cache=True)

    wikiart_all = _safe_glob(fs, "datasets/huggan/wikiart/data/train-*.parquet")
    pku_all = _safe_glob(fs, "datasets/creative-graphic-design/PKU-PosterLayout/data/train-*.parquet")
    movie_all = _safe_glob(fs, "datasets/skvarre/movie_posters-100k/data/train-*.parquet")
    supp_reddit_all = _safe_glob(fs, "datasets/ComplexDataLab/OpenFake/supplement/reddit/**/*.parquet")
    frontier_all = _safe_glob(fs, "datasets/Thermostatic/frontier-synthetic-images-2026/data/train-*.parquet")
    mmsvg_all = _safe_glob(fs, "datasets/OmniSVG/MMSVG-Illustration/data/train-*.parquet")
    val_frontier_idx = set(range(0, len(frontier_all), max(1, len(frontier_all) // 12))[:12])

    shard_map = {
        # Core v3/v4 streams
        "openfake_core_train": _safe_glob(fs, "datasets/ComplexDataLab/OpenFake/core/train-*.parquet"),
        "openfake_core_val": _safe_glob(fs, "datasets/ComplexDataLab/OpenFake/core/validation-*.parquet"),
        "openfake_reddit_test": _safe_glob(fs, "datasets/ComplexDataLab/OpenFake/reddit/test-*.parquet"),
        "openfake_reddit_real": [p for p in supp_reddit_all if p.endswith(REDDIT_PURE_REAL_SUFFIXES)] or supp_reddit_all,
        "openfake_reddit_fake": [p for p in supp_reddit_all if p.endswith(REDDIT_FAKE_RICH_SUFFIXES)] or supp_reddit_all,
        "openfake_supp_civitai": _safe_glob(fs, "datasets/ComplexDataLab/OpenFake/supplement/civitai/**/*.parquet"),
        "frontier_train": [p for i, p in enumerate(frontier_all) if i not in val_frontier_idx],
        "frontier_val": [p for i, p in enumerate(frontier_all) if i in val_frontier_idx],
        "wikiart_train": wikiart_all[:-2],
        "wikiart_val": wikiart_all[-2:],
        "mmsvg_train": mmsvg_all[:-1],
        "mmsvg_val": mmsvg_all[-1:],
        "pku_train": pku_all[:-1],
        "pku_val": pku_all[-1:],
        "movie_posters": movie_all[:-2],
        "movie_posters_val": movie_all[-2:],
        "rapidata_t2i": _safe_glob(fs, "datasets/Rapidata/text-to-image-human-feedback-benchmark/data/*.parquet"),
        "nano_banana": _safe_glob(fs, "datasets/bitmind/nano-banana/data/*.parquet"),
        "bl_prints": _safe_glob(fs, "datasets/biglam/british-library-book-images/covers/*.parquet")
        + _safe_glob(fs, "datasets/biglam/british-library-book-images/plates/*.parquet"),
        "adgaze_real": _safe_glob(fs, "datasets/creative-graphic-design/AdGaze-3500/data/*.parquet"),
        "textocr_real": _safe_glob(fs, "datasets/MiXaiLL76/TextOCR_OCR/data/*.parquet"),
        # NEW DeepSeek Flash High verified Pre-2021 REAL datasets (strictly permissive!)
        "coco2017_real": _safe_glob(fs, "datasets/finedet/coco2017/data/train-*.parquet"),
        "flickr30k_real": _safe_glob(fs, "datasets/ai-enthusiasm-community/Flickr30k/data/train-*.parquet"),
        "fairface_real": _safe_glob(fs, "datasets/HuggingFaceM4/FairFace/1.25/train-*.parquet"),
        "div2k_real": _safe_glob(fs, "datasets/yangtao9009/DIV2K@refs/convert/parquet/default/train/*.parquet"),
        "imagenet_a_real": _safe_glob(fs, "datasets/barkermrl/imagenet-a/data/train-*.parquet"),
        "cooper_hewitt_real": _safe_glob(fs, "datasets/biglam/cooper-hewitt-alt-text/data/train-*.parquet"),
        "loc_beyond_words_real": _safe_glob(fs, "datasets/biglam/loc_beyond_words/data/train-*.parquet"),
        "illustrated_ads_real": _safe_glob(fs, "datasets/biglam/illustrated_ads/data/train-*.parquet"),
        "openmoji_real": _safe_glob(fs, "datasets/creative-graphic-design/OpenMoji/data/train-*.parquet"),
        "publaynet_real": _safe_glob(fs, "datasets/creative-graphic-design/PubLayNet/data/train-*.parquet"),
        "clevr_real": _safe_glob(fs, "datasets/kb049/clevr_rel/data/train-*.parquet"),
        # NEW Phase-2 Pre-2021 Hard REAL (Hypersim 2020 photoreal CGI, RICO 2017 UI, Aus Historical Photos)
        "hypersim_cgi_real": _safe_glob(fs, "datasets/OSResight/hypersim-episodes-v3-parquet/data/shard-*.parquet"),
        "rico_ui_real": _safe_glob(fs, "datasets/bevaya/RICO-Screen2Words/data/train-*.parquet"),
        "aus_hist_photo_real": _safe_glob(fs, "datasets/Mediocreatmybest/Miscellany_of_Australian_Historical_Photography/*.parquet"),
        # NEW DeepSeek Flash High verified 2025/2026 Frontier AI datasets (CDLA-Permissive-2.0!)
        "rapidata_flux2": _safe_glob(fs, "datasets/Rapidata/Flux-2-pro_t2i_human_preference/data/train-*.parquet"),
        "rapidata_imagen4": _safe_glob(fs, "datasets/Rapidata/Imagen-4-ultra-24-7-25_t2i_human_preference/data/train-*.parquet"),
        "rapidata_recraft3": _safe_glob(fs, "datasets/Rapidata/Recraft-v3-24-7-25_t2i_human_preference/data/train-*.parquet"),
        "rapidata_seedream3": _safe_glob(fs, "datasets/Rapidata/Seedream-3_t2i_human_preference/data/train-*.parquet"),
        "rapidata_gpt4o": _safe_glob(fs, "datasets/Rapidata/OpenAI-4o_t2i_human_preference/data/train-*.parquet"),
        "rapidata_bananamark": _safe_glob(fs, "datasets/Rapidata/bananamark-dataset/data/train-*.parquet"),
        # NEW Phase-2 2025/2026 Frontier AI + Localized Inpainting streams (permissive!)
        "rapidata_aurora": _safe_glob(fs, "datasets/Rapidata/xAI_Aurora_t2i_human_preferences/data/train-*.parquet"),
        "rapidata_face2025": _safe_glob(fs, "datasets/Rapidata/Face_Generation_Benchmark/data/train-*.parquet"),
        "rapidata_hunyuan21": _safe_glob(fs, "datasets/Rapidata/HunyuanImage-2.1_t2i_human_preference/data/train-*.parquet"),
        "rapidata_hidream": _safe_glob(fs, "datasets/Rapidata/Hidream_t2i_human_preference/data/train-*.parquet"),
        "rapidata_ideogram2": _safe_glob(fs, "datasets/Rapidata/Ideogram-V2_t2i_human_preference/data/train-*.parquet"),
        "rapidata_halfmoon": _safe_glob(fs, "datasets/Rapidata/Reve-AI-Halfmoon_t2i_human_preference/data/train-*.parquet"),
        "rapidata_runway": _safe_glob(fs, "datasets/Rapidata/Runway_Frames_t2i_human_preferences/data/train-*.parquet"),
        "rapidata_lumina": _safe_glob(fs, "datasets/Rapidata/OpenGVLab_Lumina_t2i_human_preference/data/train-*.parquet"),
        "rapidata_2026_edits": _safe_glob(fs, "datasets/Rapidata/multi-step-image-edit-identity-drift-human-feedback-benchmark/data/train-*.parquet"),
        "magicbrush_edit": _safe_glob(fs, "datasets/osunlp/MagicBrush/data/train-*.parquet"),
        "ultraedit_region": _safe_glob(fs, "datasets/BleachNick/UltraEdit_Region_Based_100k/data/RegionBase-*.parquet"),
        "qwen_edit_mb": _safe_glob(fs, "datasets/manharg25/qwen-image-edit-magic-brush-results/data/train-*.parquet"),
    }
    print(f"[shards:v5] Resolved {len(shard_map)} streams: { {k: len(v) for k, v in shard_map.items()} } | RSS={rss_mb()}MB", flush=True)
    return shard_map


def load_local_train_pack(pack_tar_or_dir: str | Path = "/content/hillclimb_train_pack_v1.tar.gz") -> dict[str, list[Path]]:
    """Extracts and loads strictly-train curated Pre-2021 Real, Modern ISP/C2PA Real, Real Printed-AI, & Helium AI images."""
    out: dict[str, list[Path]] = {
        "pre2021_printed_real": [],
        "pre2021_digital_real": [],
        "modern_isp_real": [],
        "helium_ai": [],
        "printed_ai_real_world": [],
    }
    p = Path(pack_tar_or_dir)
    base_dir = Path("/content/train_pack_v2") if "v2" in p.name else Path("/content/train_pack_v1")
    if p.is_file() and str(p).endswith(".tar.gz"):
        with tarfile.open(p, "r:gz") as tf:
            top_names = [m.name.split("/")[0] for m in tf.getmembers() if m.name]
            if top_names:
                base_dir = Path("/content") / top_names[0]
            if not base_dir.exists() or not any((base_dir / k).exists() for k in out):
                tf.extractall("/content")
    elif p.is_dir():
        base_dir = p

    man_path = base_dir / "train_pack_manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text())
        for k in out:
            for item in man.get(k, []):
                rel = item if isinstance(item, str) else item["relPath"]
                fp = base_dir / rel
                if fp.exists():
                    out[k].append(fp)
    elif any((base_dir / k).is_dir() for k in out):
        for k in out:
            sub = base_dir / k
            if sub.is_dir():
                out[k] = sorted(
                    fp for fp in sub.iterdir()
                    if fp.is_file() and fp.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                )
    else:
        print(f"[train-pack] No local train pack at {p}; continuing with HF streams only.", flush=True)
        return out
    print(f"[train-pack] Loaded verified zero-leakage local train pack: { {k: len(v) for k, v in out.items()} }", flush=True)
    return out


_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")


def _has_pre2021_year(text: Any) -> bool:
    if not text:
        return False
    years = [int(m) for m in _YEAR_RE.findall(str(text))]
    return len(years) > 0 and max(years) < 2021


class ExactBalancedStreamingPoolV6:
    """
    Class-symmetric multi-domain streaming pool combining:
      - ALL v4 streams + 11 NEW pre-2021 REAL HF Parquet streams + 6 NEW 2025/2026
        Frontier AI HF Parquet streams + local zero-leakage curated Pre-2021 Real
        & Helium Nano Banana 3 train pack!
      - Configurable per-batch `(print_frac, social_frac, clean_frac)` for
        curriculum learning (e.g., DINOv2 digital->print curriculum!).
      - Returns `(x_in_u8, x_clean_u8, modes, y, is_hard_neg)` so legacy KD is
        NEVER applied to paintings, vectors, CGI, posters, or pre-2021 hard negs!
    """

    def __init__(
        self,
        seed: int,
        shard_map: dict[str, list[str]],
        cartoon_train_paths: list[Path],
        local_pack: dict[str, list[Path]] | None = None,
        *,
        local_pack_dir: str | Path | None = None,
        img_size: int = 384,
        resize_short: int = 440,
    ) -> None:
        self.stop_event = threading.Event()
        self.seed = seed
        self.shard_map = shard_map
        self.cartoon_train_paths = cartoon_train_paths
        self.local_pack_dir = Path(local_pack_dir) if local_pack_dir else None
        self.local_pack = local_pack or {
            "pre2021_printed_real": [],
            "pre2021_digital_real": [],
            "modern_isp_real": [],
            "helium_ai": [],
            "printed_ai_real_world": [],
        }
        self.img_size = img_size
        self.resize_short = resize_short
        self.scene_ring = RealSceneDonorRing(cap=28)
        self.real_donor_ring = RealSceneDonorRing(cap=20)
        self.fake_donor_ring = RealSceneDonorRing(cap=20)

        self.real_queues: dict[str, queue.Queue] = {
            "openfake_core": queue.Queue(maxsize=10),
            "openfake_reddit": queue.Queue(maxsize=8),
            "pre2021_photo_hq": queue.Queue(maxsize=8),
            "art_engravings": queue.Queue(maxsize=8),
            "vector_cartoon_cgi": queue.Queue(maxsize=8),
            "real_posters_ads": queue.Queue(maxsize=10),
            "real_street_prints": queue.Queue(maxsize=8),
            "curated_hard_real_dig": queue.Queue(maxsize=10),
        }
        self.fake_queues: dict[str, queue.Queue] = {
            "frontier_2026": queue.Queue(maxsize=8),
            "rapidata_frontier": queue.Queue(maxsize=12),
            "helium_nb3": queue.Queue(maxsize=8),
            "printed_ai_real": queue.Queue(maxsize=8),
            "openfake_core": queue.Queue(maxsize=10),
            "openfake_reddit": queue.Queue(maxsize=8),
            "openfake_civitai": queue.Queue(maxsize=8),
        }
        self.counts: dict[str, int] = {}
        self.errors: dict[str, int] = {}
        self._lock = threading.Lock()
        self._prep_pool = ThreadPoolExecutor(max_workers=4)
        self.threads: list[threading.Thread] = []

    def _inc(self, store: dict[str, int], key: str) -> None:
        with self._lock:
            store[key] = store.get(key, 0) + 1

    def start(self) -> None:
        # Lean 15-thread pool (safe on 12 GiB RAM / 2 vCPU Standard T4 VMs while streaming ALL 35 datasets!)
        specs = [
            # Core natural Real + Fake (4 threads)
            ("of_core_1", self._stream_openfake_dual, ("openfake_core_train", "openfake_core", 101)),
            ("reddit_real", self._stream_reddit_single, ("openfake_reddit_real", "real", 301)),
            ("reddit_fake", self._stream_reddit_single, ("openfake_reddit_fake", "fake", 401)),
            ("civitai", self._stream_openfake_fake_only, ("openfake_supp_civitai", "openfake_civitai", 501)),
            # NEW Pre-2021 HQ real photos: COCO2017, Flickr30k, FairFace, DIV2K, ImageNet-A (2 threads)
            # (Note: aus_hist_photo_real excluded because its single 1,840 MiB Parquet row group OOMs 12 GiB VMs!)
            ("pre21_photos_1", self._stream_multi_keys, (["coco2017_real", "flickr30k_real"], "image", self.real_queues["pre2021_photo_hq"], "real:coco_flickr", 601)),
            ("pre21_photos_2", self._stream_multi_keys, (["fairface_real", "div2k_real", "imagenet_a_real"], "image", self.real_queues["pre2021_photo_hq"], "real:fairface_div2k", 602)),
            # Pre-2021 Art / Paintings / Engravings / Cooper Hewitt (2 threads)
            ("art_wiki_bl", self._stream_multi_keys, (["wikiart_train", "bl_prints"], "image", self.real_queues["art_engravings"], "real:wikiart_bl", 701)),
            ("cooper_hewitt", self._stream_cooper_hewitt, (703,)),
            # Pre-2021 Vectors / Cartoons / OpenMoji / CLEVR & Hypersim Photoreal 3D CGI (2 threads)
            ("vec_svg_cgi", self._stream_vector_cgi_bundle, (801,)),
            ("cartoonset", self._stream_cartoonset, (802,)),
            # Pre-2021 Real Posters / Ads / Layouts / Menus / RICO UI Screenshots (2 threads)
            ("posters_pku_mov", self._stream_posters_bundle, (901,)),
            ("posters_adgaze_loc", self._stream_multi_keys, (["adgaze_real", "loc_beyond_words_real", "illustrated_ads_real", "publaynet_real", "rico_ui_real"], "image", self.real_queues["real_posters_ads"], "real:adgaze_loc_pub_rico", 904)),
            # Street signage / real photographed prints (Mode 0/1 only! 1 thread)
            ("textocr", self._stream_textocr, (1001,)),
            # Frontier 2025/2026 AI + Localized Inpainting streams (3 threads + local pack thread)
            ("frontier_1", self._stream_single_img, ("frontier_train", "image", self.fake_queues["frontier_2026"], "fake:frontier_2026", 1101, False, False)),
            ("rapidata_mix_1", self._stream_rapidata_bundle, (["rapidata_flux2", "rapidata_imagen4", "rapidata_recraft3", "rapidata_seedream3", "rapidata_gpt4o", "rapidata_bananamark", "rapidata_t2i", "nano_banana"], 1201)),
            ("rapidata_mix_2", self._stream_rapidata_bundle, (["rapidata_aurora", "rapidata_face2025", "rapidata_hunyuan21", "rapidata_hidream", "rapidata_ideogram2", "rapidata_halfmoon", "rapidata_2026_edits", "magicbrush_edit", "ultraedit_region", "qwen_edit_mb"], 1251)),
            # Curated zero-leakage local train pack (Pre-2021 Real + Modern ISP + Real Printed-AI + Helium NB3!)
            ("local_pack", self._stream_local_pack, (1301,)),
        ]
        for idx, (name, fn, args) in enumerate(specs):
            t = threading.Thread(target=self._staggered_start, args=(idx * 0.12, fn, args), name=f"stream6-{name}", daemon=True)
            t.start()
            self.threads.append(t)

    def _staggered_start(self, delay: float, fn: Any, args: tuple[Any, ...]) -> None:
        if delay > 0 and self.stop_event.wait(delay):
            return
        fn(*args)

    def stop(self) -> None:
        self.stop_event.set()
        self._prep_pool.shutdown(wait=False)

    def _put_pil(
        self,
        raw_img: Any,
        target_q: queue.Queue,
        tag: str,
        rng: random.Random,
        *,
        is_svg: bool = False,
        push_scene: bool = False,
        donor_ring: RealSceneDonorRing | None = None,
    ) -> Image.Image | None:
        im = to_rgb_pil(raw_img, draft_max_edge=800, randomize_alpha_bg=(rng if is_svg else None))
        if im is None:
            return None
        if is_svg:
            im = randomize_svg_white_bg(im, rng)
        if max(im.width, im.height) > 768:
            im = im.copy()
            im.thumbnail((768, 768), Image.Resampling.BILINEAR)
        if push_scene:
            self.scene_ring.push(im)
        if donor_ring is not None and rng.random() < 0.25:
            donor_ring.push(im)
        _put_with_stop(target_q, im, self.stop_event)
        self._inc(self.counts, tag)
        return im

    def _stream_single_img(
        self,
        shard_key: str,
        col: str,
        target_q: queue.Queue,
        tag: str,
        offset_seed: int,
        is_svg: bool,
        push_scene: bool,
    ) -> None:
        shards = self.shard_map.get(shard_key) or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        ring = self.real_donor_ring if tag.startswith("real:") else self.fake_donor_ring
        for row in iter_parquet_rows(shards, [col], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}")):
            self._put_pil(row.get(col), target_q, tag, rng, is_svg=is_svg, push_scene=push_scene, donor_ring=ring)

    def _stream_multi_keys(
        self,
        shard_keys: list[str],
        col: str,
        target_q: queue.Queue,
        tag: str,
        offset_seed: int,
    ) -> None:
        key_shards = [(k, self.shard_map.get(k) or []) for k in shard_keys]
        key_shards = [(k, s) for k, s in key_shards if s]
        if not key_shards:
            return
        rng = random.Random(self.seed + offset_seed)
        ring = self.real_donor_ring if tag.startswith("real:") else self.fake_donor_ring
        while not self.stop_event.is_set():
            k, shards = rng.choice(key_shards)
            s = rng.choice(shards)
            for row in iter_parquet_rows([s], [col], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"{k}:{type(e).__name__}")):
                self._put_pil(row.get(col), target_q, f"{tag}:{k}", rng, push_scene=(k == "coco2017_real"), donor_ring=ring)

    def _stream_rapidata_bundle(self, shard_keys: list[str], offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        key_shards = [(k, self.shard_map.get(k) or []) for k in shard_keys]
        key_shards = [(k, s) for k, s in key_shards if s]
        if not key_shards:
            return
        single_col_map = {
            "nano_banana": "image",
            "magicbrush_edit": "target_img",
            "ultraedit_region": "edited_image",
            "qwen_edit_mb": "generated_img",
        }
        while not self.stop_event.is_set():
            k, shards = rng.choice(key_shards)
            s = rng.choice(shards)
            scol = single_col_map.get(k)
            cols = [scol] if scol else ["image1", "image2"]
            for row in iter_parquet_rows([s], cols, rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"{k}:{type(e).__name__}")):
                if scol:
                    self._put_pil(row.get(scol), self.fake_queues["rapidata_frontier"], f"fake:{k}", rng, donor_ring=self.fake_donor_ring)
                else:
                    pick = row.get("image1") if rng.random() < 0.55 else row.get("image2")
                    self._put_pil(pick, self.fake_queues["rapidata_frontier"], f"fake:{k}", rng, donor_ring=self.fake_donor_ring)

    def _stream_vector_cgi_bundle(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        key_shards = [(k, self.shard_map.get(k) or []) for k in ("mmsvg_train", "openmoji_real", "clevr_real", "hypersim_cgi_real")]
        key_shards = [(k, s) for k, s in key_shards if s]
        if not key_shards:
            return
        while not self.stop_event.is_set():
            k, shards = rng.choice(key_shards)
            s = rng.choice(shards)
            if k == "mmsvg_train":
                for row in iter_parquet_rows([s], ["image"], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"mmsvg:{type(e).__name__}")):
                    self._put_pil(row.get("image"), self.real_queues["vector_cartoon_cgi"], "real:mmsvg", rng, is_svg=True)
            elif k == "openmoji_real":
                for row in iter_parquet_rows([s], ["image_color", "openmoji_date"], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"openmoji:{type(e).__name__}")):
                    dt = str(row.get("openmoji_date") or "").strip()
                    if len(dt) >= 4 and dt[:4].isdigit() and int(dt[:4]) < 2021:
                        self._put_pil(row.get("image_color"), self.real_queues["vector_cartoon_cgi"], "real:openmoji", rng, is_svg=True)
            elif k == "hypersim_cgi_real":
                for row in iter_parquet_rows([s], ["jpeg"], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"hypersim:{type(e).__name__}")):
                    self._put_pil(row.get("jpeg"), self.real_queues["vector_cartoon_cgi"], "real:hypersim_cgi", rng, donor_ring=self.real_donor_ring)
            else:
                for row in iter_parquet_rows([s], ["image"], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"clevr:{type(e).__name__}")):
                    self._put_pil(row.get("image"), self.real_queues["vector_cartoon_cgi"], "real:clevr", rng)

    def _stream_posters_bundle(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        key_shards = [(k, self.shard_map.get(k) or []) for k in ("pku_train", "movie_posters")]
        key_shards = [(k, s) for k, s in key_shards if s]
        if not key_shards:
            return
        while not self.stop_event.is_set():
            k, shards = rng.choice(key_shards)
            s = rng.choice(shards)
            if k == "pku_train":
                for row in iter_parquet_rows([s], ["original_poster"], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"pku:{type(e).__name__}")):
                    self._put_pil(row.get("original_poster"), self.real_queues["real_posters_ads"], "real:pku", rng, donor_ring=self.real_donor_ring)
            else:
                for row in iter_parquet_rows([s], ["image", "release_date"], rng, self.stop_event, infinite=False, max_rgs_per_shard=1, on_error=lambda e: self._inc(self.errors, f"movie:{type(e).__name__}")):
                    rdate = str(row.get("release_date") or "").strip()
                    if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
                        self._put_pil(row.get("image"), self.real_queues["real_posters_ads"], "real:movie_posters", rng, donor_ring=self.real_donor_ring)

    def _stream_cooper_hewitt(self, offset_seed: int) -> None:
        shards = self.shard_map.get("cooper_hewitt_real") or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(shards, ["image", "date"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"cooper:{type(e).__name__}")):
            if _has_pre2021_year(row.get("date")):
                self._put_pil(row.get("image"), self.real_queues["art_engravings"], "real:cooper_hewitt", rng, donor_ring=self.real_donor_ring)

    def _stream_openmoji(self, offset_seed: int) -> None:
        shards = self.shard_map.get("openmoji_real") or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(shards, ["image_color", "openmoji_date"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"openmoji:{type(e).__name__}")):
            dt = str(row.get("openmoji_date") or "").strip()
            if len(dt) >= 4 and dt[:4].isdigit() and int(dt[:4]) < 2021:
                self._put_pil(row.get("image_color"), self.real_queues["vector_cartoon_cgi"], "real:openmoji", rng, is_svg=True)

    def _stream_openfake_dual(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            lbl = str(row.get("label", "")).lower().strip()
            if lbl == "real" and not self.real_queues[queue_key].full():
                self._put_pil(row.get("image"), self.real_queues[queue_key], f"real:{queue_key}", rng, donor_ring=self.real_donor_ring)
            elif lbl == "fake" and not self.fake_queues[queue_key].full():
                self._put_pil(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng, donor_ring=self.fake_donor_ring)
            if self.real_queues[queue_key].full() and self.fake_queues[queue_key].full():
                self.stop_event.wait(0.05)

    def _stream_textocr(self, offset_seed: int) -> None:
        shards = self.shard_map.get("textocr_real") or []
        if not shards:
            return
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(shards, ["image"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"textocr:{type(e).__name__}")):
            im = to_rgb_pil(row.get("image"), draft_max_edge=768)
            if im is None:
                continue
            self.scene_ring.push(im)
            # Leave half of real_street_prints capacity open for curated pre2021_printed_real!
            if self.real_queues["real_street_prints"].qsize() < 4:
                if max(im.width, im.height) > 896:
                    im = im.copy()
                    im.thumbnail((896, 896), Image.Resampling.BILINEAR)
                _put_with_stop(self.real_queues["real_street_prints"], im, self.stop_event)
                self._inc(self.counts, "real:textocr")

    def _stream_reddit_single(self, shard_key: str, target_label: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        target_q = self.real_queues["openfake_reddit"] if target_label == "real" else self.fake_queues["openfake_reddit"]
        tag = f"{target_label}:openfake_reddit"
        ring = self.real_donor_ring if target_label == "real" else self.fake_donor_ring
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"{tag}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == target_label:
                self._put_pil(row.get("image"), target_q, tag, rng, donor_ring=ring)

    def _stream_openfake_fake_only(self, shard_key: str, queue_key: str, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map[shard_key], ["image", "label"], rng, self.stop_event, max_rgs_per_shard=3, on_error=lambda e: self._inc(self.errors, f"{queue_key}:{type(e).__name__}")):
            if str(row.get("label", "")).lower().strip() == "fake":
                self._put_pil(row.get("image"), self.fake_queues[queue_key], f"fake:{queue_key}", rng, donor_ring=self.fake_donor_ring)

    def _stream_cartoonset(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        paths = list(self.cartoon_train_paths)
        while not self.stop_event.is_set() and paths:
            rng.shuffle(paths)
            for p in paths:
                if self.stop_event.is_set():
                    return
                im = composite_cartoon_avatar(p, rng)
                if im is not None:
                    _put_with_stop(self.real_queues["vector_cartoon_cgi"], im, self.stop_event)
                    self._inc(self.counts, "real:cartoonset")

    def _stream_movie_posters(self, offset_seed: int) -> None:
        rng = random.Random(self.seed + offset_seed)
        for row in iter_parquet_rows(self.shard_map["movie_posters"], ["image", "release_date"], rng, self.stop_event, max_rgs_per_shard=2, on_error=lambda e: self._inc(self.errors, f"movie_posters:{type(e).__name__}")):
            rdate = str(row.get("release_date") or "").strip()
            if len(rdate) >= 4 and rdate[:4].isdigit() and int(rdate[:4]) < 2021:
                self._put_pil(row.get("image"), self.real_queues["real_posters_ads"], "real:movie_posters", rng, donor_ring=self.real_donor_ring)

    def _stream_local_pack(self, offset_seed: int) -> None:
        """Streams our strictly-train curated Pre-2021 Real, Modern ISP/C2PA Real, Real Printed-AI, & Helium Nano Banana 3 images."""
        rng = random.Random(self.seed + offset_seed)
        pr_real = list(self.local_pack.get("pre2021_printed_real") or [])
        dig_real = list(self.local_pack.get("pre2021_digital_real") or [])
        mod_real = list(self.local_pack.get("modern_isp_real") or [])
        hel_ai = list(self.local_pack.get("helium_ai") or [])
        pr_ai = list(self.local_pack.get("printed_ai_real_world") or [])

        def _open_local(fp: Path) -> Image.Image | None:
            try:
                with Image.open(fp) as raw:
                    im = ImageOps.exif_transpose(raw).convert("RGB")
                    if max(im.width, im.height) > 1024:
                        im.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
                    return im
            except Exception:
                return None

        last_scan = time.time()
        img_exts = {".jpg", ".jpeg", ".png", ".webp"}
        while not self.stop_event.is_set():
            if self.local_pack_dir is not None and self.local_pack_dir.is_dir() and (time.time() - last_scan) >= 25.0:
                last_scan = time.time()
                for b_key, lst in (("modern_isp_real", mod_real), ("printed_ai_real_world", pr_ai)):
                    sub = self.local_pack_dir / b_key
                    if sub.is_dir():
                        found = sorted(fp for fp in sub.iterdir() if fp.is_file() and fp.suffix.lower() in img_exts)
                        if len(found) > len(lst):
                            lst[:] = found
                            self.local_pack[b_key] = list(found)
                            print(f"[train-pack] Hot-loaded {len(found)} images into `{b_key}`!", flush=True)
            did_work = False
            if hel_ai and not self.fake_queues["helium_nb3"].full():
                im = _open_local(rng.choice(hel_ai))
                if im is not None:
                    _put_with_stop(self.fake_queues["helium_nb3"], im, self.stop_event)
                    self._inc(self.counts, "fake:helium_nb3_local")
                    did_work = True
            if pr_ai and not self.fake_queues["printed_ai_real"].full():
                im = _open_local(rng.choice(pr_ai))
                if im is not None:
                    _put_with_stop(self.fake_queues["printed_ai_real"], im, self.stop_event)
                    self._inc(self.counts, "fake:printed_ai_real_local")
                    did_work = True
            if pr_real and not self.real_queues["real_street_prints"].full():
                im = _open_local(rng.choice(pr_real))
                if im is not None:
                    _put_with_stop(self.real_queues["real_street_prints"], im, self.stop_event)
                    self._inc(self.counts, "real:pre2021_printed_local")
                    did_work = True
            # Dedicated 1:1 symmetric curated hard-real digital queue (65% Pre-2021 food/vector/art/CGI + 35% 2024-2026 modern ISP!)
            if (dig_real or mod_real) and not self.real_queues["curated_hard_real_dig"].full():
                use_mod = bool(mod_real) and ((not dig_real) or (rng.random() < 0.35))
                fp = rng.choice(mod_real if use_mod else dig_real)
                im = _open_local(fp)
                if im is not None:
                    _put_with_stop(self.real_queues["curated_hard_real_dig"], im, self.stop_event)
                    self._inc(self.counts, "real:modern_isp_local" if use_mod else "real:pre2021_digital_local")
                    did_work = True
            if not did_work:
                self.stop_event.wait(0.05)

    def next_exact_balanced_batch(
        self,
        batch_size: int,
        rng: random.Random,
        *,
        print_frac: float = 0.45,
        social_frac: float = 0.275,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns `(x_in_u8, x_clean_u8, modes, y, is_hard_neg)` with exact
        class-symmetric Mode 0/1/2 counts per batch.
        """
        assert batch_size % 32 == 0
        mult = batch_size // 32
        has_helium = len(self.local_pack.get("helium_ai") or []) > 0
        has_pr_ai = (
            (len(self.local_pack.get("printed_ai_real_world") or []) > 0)
            and (not self.fake_queues["printed_ai_real"].empty())
            and (rng.random() < 0.55)
        )
        has_curated_dig = (
            (len(self.local_pack.get("pre2021_digital_real") or []) + len(self.local_pack.get("modern_isp_real") or [])) > 0
            and (not self.real_queues["curated_hard_real_dig"].empty())
        )

        real_plan = [
            ("openfake_core", (2 if has_curated_dig else 3) * mult, False),
            ("openfake_reddit", 3 * mult, False),
            ("pre2021_photo_hq", 2 * mult, True),
            ("art_engravings", 2 * mult, True),
            ("vector_cartoon_cgi", 2 * mult, True),
            ("real_posters_ads", 3 * mult, True),
            ("real_street_prints", 1 * mult, True),
        ]
        if has_curated_dig:
            real_plan.append(("curated_hard_real_dig", 1 * mult, True))
        rapidata_slots = 5 - (1 if has_helium else 0) - (1 if has_pr_ai else 0)
        fake_plan = [
            ("frontier_2026", 3 * mult),
            ("rapidata_frontier", rapidata_slots * mult),
            ("openfake_core", 3 * mult),
            ("openfake_reddit", 3 * mult),
            ("openfake_civitai", 2 * mult),
        ]
        if has_helium:
            fake_plan.append(("helium_nb3", 1 * mult))
        if has_pr_ai:
            fake_plan.append(("printed_ai_real", 1 * mult))

        half = batch_size // 2
        n_print = max(2, min(half - 2, int(round(half * print_frac))))
        n_social = max(1, min(half - n_print - 1, int(round(half * social_frac))))
        n_clean = half - n_print - n_social

        real_modes = [2] * n_print + [1] * n_social + [0] * n_clean
        fake_modes = list(real_modes)
        rng.shuffle(real_modes)
        rng.shuffle(fake_modes)

        real_imgs: list[tuple[Image.Image, str, bool]] = []
        for k, cnt, is_hard in real_plan:
            for _ in range(cnt):
                real_imgs.append((self.real_queues[k].get(timeout=240.0), k, is_hard))

        fake_imgs: list[tuple[Image.Image, str]] = []
        for k, cnt in fake_plan:
            for _ in range(cnt):
                fake_imgs.append((self.fake_queues[k].get(timeout=240.0), k))

        # NEVER double-print already-photographed street/print photos (`real_street_prints` & `printed_ai_real`)!
        for i, (_, src_k, _) in enumerate(real_imgs):
            if src_k == "real_street_prints" and real_modes[i] == 2:
                for j, (_, other_k, _) in enumerate(real_imgs):
                    if other_k != "real_street_prints" and real_modes[j] != 2:
                        real_modes[i], real_modes[j] = real_modes[j], real_modes[i]
                        break
        for i, (_, src_k) in enumerate(fake_imgs):
            if src_k == "printed_ai_real" and fake_modes[i] == 2:
                for j, (_, other_k) in enumerate(fake_imgs):
                    if other_k != "printed_ai_real" and fake_modes[j] != 2:
                        fake_modes[i], fake_modes[j] = fake_modes[j], fake_modes[i]
                        break

        real_donors = [d for _ in range(4) if (d := self.real_donor_ring.sample(rng)) is not None]
        fake_donors = [d for _ in range(4) if (d := self.fake_donor_ring.sample(rng)) is not None]

        jobs: list[tuple[Image.Image, int, float, bool, list[Image.Image], int]] = []
        for (im, _, is_hard), m in zip(real_imgs, real_modes):
            jobs.append((im, m, 0.0, is_hard, real_donors, rng.randint(0, 2**31 - 1)))
        for (im, _), m in zip(fake_imgs, fake_modes):
            jobs.append((im, m, 1.0, False, fake_donors, rng.randint(0, 2**31 - 1)))
        rng.shuffle(jobs)

        def _run_job(item: tuple[Image.Image, int, float, bool, list[Image.Image], int]) -> tuple[np.ndarray, np.ndarray, int, float, bool]:
            im_i, m_i, y_i, hn_i, donors_i, s_i = item
            u8_in, u8_cl = prepare_sample_for_mode_v6(
                im_i,
                m_i,
                random.Random(s_i),
                img_size=self.img_size,
                resize_short=self.resize_short,
                scene_ring=self.scene_ring,
                same_class_donors=donors_i,
            )
            return u8_in, u8_cl, m_i, y_i, hn_i

        results = list(self._prep_pool.map(_run_job, jobs))
        return (
            torch.from_numpy(np.stack([r[0] for r in results], axis=0)),
            torch.from_numpy(np.stack([r[1] for r in results], axis=0)),
            torch.from_numpy(np.array([r[2] for r in results], dtype=np.int64)),
            torch.from_numpy(np.array([r[3] for r in results], dtype=np.float32)),
            torch.from_numpy(np.array([r[4] for r in results], dtype=np.bool_)),
        )
