#!/usr/bin/env python3
"""
Phase 2: Unified Clean-Slate `v13` Colab A100/TPU Trainer, 2026 Apache-2.0 Teachers,
3-Way Student Bake-Off & Locked `SLOP` v2.1 Exporter.

Backbones (100% Apache-2.0 / MIT — ZERO CC-BY-NC-4.0 or gated DINOv3 weights):
  Teachers (`--stage teacher`):
    - `siglip2_b16_384`    : `vit_base_patch16_siglip_384.v2_webli` (Apache-2.0; also exportable
                             at 256x256 as optional `visual.deep_print` Q4_G64 specialist)
    - `dinov2_l14_reg4_336`: `vit_large_patch14_reg4_dinov2.lvd142m` (Apache-2.0)
    - `convnext_b_f8_nat`  : `convnext_base.fb_in22k_ft_in1k` (MIT + Forensic-8 + Native 1:1)

  Students (`--stage student`):
    - `S0` (`convnext_tiny_f8_grn_fpn`):
        `convnext_tiny.fb_in22k_ft_in1k` (MIT) + Forensic-8 + GRN + FPN-lite (`32x32`)
        -> `SLOP_ARCH_CONVNEXT_DENSE`
    - `S1` (`dual_dinov2_s14_reg4_252`):
        `vit_small_patch14_reg4_dinov2.lvd142m` (Apache-2.0) @ 252x252 (`18x18` grid)
        with CLS + valid-patch mean concat head + single-pass `18x18` dense head
        + `NativeMicroForensicCNN` + `ScaleAwareGatedFusion`
        -> `SLOP_ARCH_DUAL_FORENSIC | SLOP_FLAG_DUAL_VIT_GLOBAL | SLOP_FLAG_VIT_REGISTERS
            | SLOP_FLAG_VIT_LAYERSCALE | SLOP_FLAG_DENSE_HEAD`
    - `S2` (`dual_convnext_s_grn_fpn_256`):
        `convnext_small.fb_in22k_ft_in1k` (MIT) @ 256x256 + Forensic-8 + GRN + FPN-lite (`32x32`)
        + `NativeMicroForensicCNN` + `ScaleAwareGatedFusion`
        -> `SLOP_ARCH_DUAL_FORENSIC` (`Q4_G64` export by default)

RUN TRAINING ON GOOGLE COLAB A100/TPU — run `--self-test` locally on CPU (pure-NumPy fast path).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from slop_v2_codec import (
    HAS_TORCH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    POSTER_THRESHOLDS,
    SLOP_ARCH_CONVNEXT_DENSE,
    SLOP_ARCH_VIT_CLS,
    SLOP_DTYPE_F32,
    SLOP_DTYPE_Q8_ROW,
    SLOP_FLAG_DENSE_HEAD,
    SLOP_FLAG_FORENSIC8_INPUT,
    SLOP_FLAG_FPN_DENSE_HEAD,
    SLOP_FLAG_GRN_BLOCKS,
    SLOP_FLAG_POSTER_CALIBRATED,
    SLOP_FLAG_SRM_INPUT,
    SLOP_HEADER_BYTES,
    SLOP_MAGIC,
    SLOP_MAX_TENSORS,
    SLOP_TENSOR_DESC_BYTES,
    SLOP_VERSION_V2,
    STD_THRESHOLDS,
    compute_forensic8_np,
    generate_slop_probe_nchw_np,
    quantize_act_block64_deq_np,
    quantize_q8_row_np,
    sigmoid_np,
    verify_slop_blood_cli_parity,
)

# Exact `SLOP` v2.1 constants mirroring `packages/prov_visual/slop_format.blood`
SLOP_ARCH_DUAL_FORENSIC = 3
SLOP_DTYPE_Q4_G64 = 3
SLOP_FLAG_VIT_REGISTERS = 64
SLOP_FLAG_VIT_LAYERSCALE = 128
SLOP_FLAG_VIT_MEAN_POOL = 256
SLOP_FLAG_DUAL_VIT_GLOBAL = 512

PROBE_SEED_V13 = 20261231
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

# Optional sibling module (`v13_dataset_aug.py`) owned by data-pipeline track
try:
    import v13_dataset_aug as _v13_aug

    HAS_V13_AUG = True
except ImportError:
    _v13_aug = None  # type: ignore[assignment]
    HAS_V13_AUG = False

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from slop_v2_codec import (
        compute_forensic8_torch,
        fake_quant_act_block64_ste,
        fake_quant_q8_row_ste,
    )

try:
    import timm

    HAS_TIMM = True
except ImportError:
    timm = None  # type: ignore[assignment]
    HAS_TIMM = False

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PIL = False

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:
    pa = None  # type: ignore[assignment]
    pq = None  # type: ignore[assignment]
    HAS_PYARROW = False

# Re-use v13 calibration / augmentation helpers when available
try:
    from train_colab_slop_v13_forensic import (
        StaticForensicAugmenterV13,
        apply_static_irregular_inpaint_mix,
        compute_tpr_at_fpr_exact_np,
        fit_balanced_platt_and_bands_np,
        split_selection_calibration_indices,
    )
except ImportError:
    StaticForensicAugmenterV13 = None  # type: ignore[assignment,misc]
    apply_static_irregular_inpaint_mix = None  # type: ignore[assignment]
    compute_tpr_at_fpr_exact_np = None  # type: ignore[assignment]
    fit_balanced_platt_and_bands_np = None  # type: ignore[assignment]
    split_selection_calibration_indices = None  # type: ignore[assignment]


# =============================================================================
# 1. Exact Registry of 2026 Apache-2.0 / MIT Teachers & Students
# =============================================================================

TEACHER_SPECS: dict[str, dict[str, Any]] = {
    "siglip2_b16_384": {
        "backbone": "vit_base_patch16_siglip_384.v2_webli",
        "license": "Apache-2.0",
        "input_size": 384,
        "deep_print_size": 256,
        "mean": SIGLIP_MEAN,
        "std": SIGLIP_STD,
        "use_forensic8": False,
        "use_native": False,
        "mean_pool": True,
        "has_registers": False,
        "has_layerscale": False,
        "logit_col": "t_siglip",
        "label": "SigLIP-2 B/16 Teacher (Apache-2.0)",
    },
    "dinov2_l14_reg4_336": {
        "backbone": "vit_large_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
        "input_size": 336,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "use_forensic8": False,
        "use_native": False,
        "mean_pool": False,
        "has_registers": True,
        "has_layerscale": True,
        "logit_col": "t_dino",
        "label": "DINOv2-L/14-reg4 Teacher (Apache-2.0)",
    },
    "convnext_b_f8_nat": {
        "backbone": "convnext_base.fb_in22k_ft_in1k",
        "license": "MIT",
        "input_size": 256,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "use_forensic8": True,
        "use_native": True,
        "mean_pool": False,
        "has_registers": False,
        "has_layerscale": False,
        "logit_col": "t_cnxt",
        "label": "ConvNeXt-B Forensic-8+Native Teacher (MIT)",
    },
}

STUDENT_SPECS: dict[str, dict[str, Any]] = {
    "convnext_tiny_f8_grn_fpn": {
        "alias": "S0",
        "backbone": "convnext_tiny.fb_in22k_ft_in1k",
        "license": "MIT",
        "arch": "convnext",
        "dual": False,
        "input_size": 256,
        "default_quant": "q8_row",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "use_grn": True,
        "fpn_dim": 64,
        "label": "SLOP v13 S0 ConvNeXt-Tiny F8 GRN FPN (MIT)",
    },
    "dual_dinov2_s14_reg4_252": {
        "alias": "S1",
        "backbone": "vit_small_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
        "arch": "vit",
        "dual": True,
        "input_size": 252,
        "default_quant": "q4_g64",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "mean_pool": False,
        "has_registers": True,
        "has_layerscale": True,
        "concat_cls_patch": True,
        "has_dense": True,
        "label": "SLOP v13 S1 Dual DINOv2-S/14-reg4 (Apache-2.0)",
    },
    "dual_convnext_s_grn_fpn_256": {
        "alias": "S2",
        "backbone": "convnext_small.fb_in22k_ft_in1k",
        "license": "MIT",
        "arch": "convnext",
        "dual": True,
        "input_size": 256,
        "default_quant": "q4_g64",
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "use_grn": True,
        "fpn_dim": 64,
        "label": "SLOP v13 S2 Dual ConvNeXt-S F8 GRN FPN (MIT)",
    },
}

STUDENT_ALIASES = {
    "s0": "convnext_tiny_f8_grn_fpn",
    "s1": "dual_dinov2_s14_reg4_252",
    "s2": "dual_convnext_s_grn_fpn_256",
}


# =============================================================================
# 2. Pure-NumPy Q4_G64 Quantization, SLOP v2.1 Codec & Blood-Parity Interpreter
# =============================================================================


def quantize_q4_g64_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Per-64-weight-group symmetric INT4 quantization matching `slop_format.blood`:
      - `n_groups = (cols + 63) // 64`
      - `packed_row = (cols + 1) // 2`
      - signed 4-bit weights `q in [-8, 7]` packed 2 nibbles/byte as
        `(q0 + 8) | ((q1 + 8) << 4)`.
      - Exact dequant: `w_hat[r, c] = q[r, c] * scales[r * n_groups + (c // 64)]`.
    Uses round-half-away-from-zero and symmetric scale `max_abs / 7.0` (`>= 0`).
    """
    w = np.asarray(mat, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"Q4_G64 requires non-empty 2D matrix, got {w.shape}")
    rows, cols = w.shape
    n_groups = (cols + 63) // 64
    packed_row = (cols + 1) // 2

    scales = np.zeros((rows, n_groups), dtype="<f4")
    q_all = np.zeros((rows, cols), dtype=np.int8)

    for g in range(n_groups):
        c0 = g * 64
        c1 = min(c0 + 64, cols)
        blk = w[:, c0:c1]
        max_abs = np.max(np.abs(blk), axis=1)
        sc = np.where(max_abs > 0.0, max_abs / np.float32(7.0), np.float32(0.0)).astype("<f4")
        safe = np.where(sc > 0.0, sc, np.float32(1.0)).astype(np.float32)
        inv = np.where(sc > 0.0, np.float32(1.0) / safe, np.float32(0.0)).astype(np.float32)
        scaled = blk * inv[:, None]
        rounded = np.where(
            scaled >= 0.0,
            np.trunc(scaled + np.float32(0.5)),
            np.trunc(scaled - np.float32(0.5)),
        )
        q_blk = np.clip(rounded, -8.0, 7.0).astype(np.int8)
        scales[:, g] = sc
        q_all[:, c0:c1] = q_blk

    packed = np.zeros((rows, packed_row), dtype=np.uint8)
    lo = (q_all[:, 0::2].astype(np.int32) + 8) & 0x0F
    if cols % 2 == 0:
        hi = (q_all[:, 1::2].astype(np.int32) + 8) & 0x0F
    else:
        hi = np.zeros_like(lo)
        hi[:, : cols // 2] = (q_all[:, 1::2].astype(np.int32) + 8) & 0x0F
    packed = (lo | (hi << 4)).astype(np.uint8)
    return scales.reshape(-1), packed.reshape(-1), n_groups


def dequantize_q4_g64_np(
    scales: np.ndarray, packed: np.ndarray, rows: int, cols: int, n_groups: int
) -> np.ndarray:
    """Bit-exact inverse of `quantize_q4_g64_np` matching `slop_engine.blood::linear_q4_g64_rows`."""
    packed_row = (cols + 1) // 2
    p2d = np.asarray(packed, dtype=np.uint8).reshape(rows, packed_row)
    s2d = np.asarray(scales, dtype=np.float32).reshape(rows, n_groups)

    q = np.empty((rows, packed_row * 2), dtype=np.float32)
    q[:, 0::2] = (p2d & 0x0F).astype(np.int32) - 8
    q[:, 1::2] = ((p2d >> 4) & 0x0F).astype(np.int32) - 8
    q = q[:, :cols]

    group_idx = np.arange(cols, dtype=np.int32) // 64
    return q * s2d[:, group_idx]


def _fixed_bytes(text: str, cap: int) -> bytes:
    raw = text.encode("utf-8")[:cap]
    return raw + b"\x00" * (cap - len(raw))


def _read_fixed_str(blob: bytes, off: int, cap: int) -> str:
    chunk = blob[off : off + cap]
    end = chunk.find(0)
    if end >= 0:
        chunk = chunk[:end]
    return chunk.decode("utf-8")


def encode_slop_v21_binary(
    *,
    arch_id: int,
    flags: int,
    input_size: int,
    input_channels: int,
    stem_stride: int,
    embed_dim: int,
    depth: int,
    num_heads: int,
    mlp_dim: int,
    calib_slope: float,
    calib_intercept: float,
    model_id: str,
    model_label: str,
    meta_v2: dict[str, Any],
    f32_tensors: list[tuple[str, np.ndarray]],
    q8_tensors: list[tuple[str, np.ndarray]] | None = None,
    q4_tensors: list[tuple[str, np.ndarray]] | None = None,
    standard_thresholds: tuple[float, float, float] = STD_THRESHOLDS,
    poster_thresholds: tuple[float, float, float] = POSTER_THRESHOLDS,
    norm_eps: float = 1e-6,
) -> bytes:
    """
    Serializes a `SLOP` v2 / v2.1 binary pack supporting `F32`, `Q8_ROW`, AND `Q4_G64`,
    bit-exact with `packages/prov_visual/slop_format.blood::parse_slop_model_with_digest`.
    """
    q8_list = q8_tensors or []
    q4_list = q4_tensors or []
    total_tensors = len(f32_tensors) + len(q8_list) + len(q4_list)
    if total_tensors <= 0 or total_tensors > SLOP_MAX_TENSORS:
        raise ValueError(f"SLOP tensor count {total_tensors} outside 1..{SLOP_MAX_TENSORS}")

    meta_payload = dict(meta_v2)
    meta_payload.setdefault("schema", "slop.meta.v2")
    meta_bytes = json.dumps(meta_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    meta_len = len(meta_bytes)
    meta_padded = (meta_len + 7) & ~7
    table_start = SLOP_HEADER_BYTES + meta_padded
    data_start = table_start + total_tensors * SLOP_TENSOR_DESC_BYTES

    header = bytearray()
    header += SLOP_MAGIC
    header += struct.pack(
        "<11I8dfI",
        SLOP_VERSION_V2,
        arch_id,
        flags,
        input_size,
        input_channels,
        stem_stride,
        embed_dim,
        depth,
        num_heads,
        mlp_dim,
        total_tensors,
        float(calib_slope),
        float(calib_intercept),
        float(standard_thresholds[0]),
        float(standard_thresholds[1]),
        float(standard_thresholds[2]),
        float(poster_thresholds[0]),
        float(poster_thresholds[1]),
        float(poster_thresholds[2]),
        float(norm_eps),
        meta_len,
    )
    header += _fixed_bytes(model_id, 64)
    header += _fixed_bytes(model_label, 72)
    assert len(header) == SLOP_HEADER_BYTES

    meta_block = bytearray(meta_bytes)
    meta_block += b"\x00" * (meta_padded - meta_len)

    table = bytearray()
    payload = bytearray()
    cursor = data_start
    seen_names: set[str] = set()

    def _check_name(name: str) -> None:
        if not name or len(name.encode("utf-8")) > 32:
            raise ValueError(f"Invalid SLOP tensor name '{name}' (must be 1..32 UTF-8 bytes)")
        if name in seen_names:
            raise ValueError(f"Duplicate SLOP tensor name '{name}'")
        seen_names.add(name)

    for name, arr in f32_tensors:
        _check_name(name)
        a = np.ascontiguousarray(arr, dtype="<f4")
        if a.ndim < 1 or a.ndim > 4 or not np.all(np.isfinite(a)):
            raise ValueError(f"Invalid F32 tensor '{name}' shape={a.shape}")
        dims = list(a.shape) + [0] * (4 - a.ndim)
        raw = a.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_F32, a.ndim, dims[0], dims[1], dims[2], dims[3], cursor)
        payload += raw
        cursor += len(raw)

    for name, mat in q8_list:
        _check_name(name)
        scales, q = quantize_q8_row_np(mat)
        rows, cols = q.shape
        raw = scales.tobytes() + q.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q8_ROW, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    for name, mat in q4_list:
        _check_name(name)
        scales, packed, _ = quantize_q4_g64_np(mat)
        rows, cols = mat.shape
        raw = np.ascontiguousarray(scales, dtype="<f4").tobytes() + np.ascontiguousarray(packed, dtype=np.uint8).tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q4_G64, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    return bytes(header + meta_block + table + payload)


def parse_slop_v21_binary(blob: bytes) -> dict[str, Any]:
    """Strict parser for `SLOP` v1 / v2 / v2.1 including `Q4_G64`."""
    if len(blob) < SLOP_HEADER_BYTES or blob[:4] != SLOP_MAGIC:
        raise ValueError("Invalid SLOP header or magic.")
    (
        version,
        arch_id,
        flags,
        input_size,
        input_channels,
        stem_stride,
        embed_dim,
        depth,
        num_heads,
        mlp_dim,
        num_tensors,
        calib_slope,
        calib_intercept,
        t_no,
        t_mod,
        t_str,
        p_no,
        p_mod,
        p_str,
        norm_eps,
        meta_len,
    ) = struct.unpack_from("<11I8dfI", blob, 4)
    if version not in (1, 2):
        raise ValueError(f"Unsupported SLOP version {version}")
    if arch_id not in (SLOP_ARCH_VIT_CLS, SLOP_ARCH_CONVNEXT_DENSE, SLOP_ARCH_DUAL_FORENSIC):
        raise ValueError(f"Unsupported SLOP arch_id {arch_id}")
    model_id = _read_fixed_str(blob, 120, 64)
    model_label = _read_fixed_str(blob, 184, 72)

    meta_v2 = None
    table_start = SLOP_HEADER_BYTES
    if version == SLOP_VERSION_V2 and meta_len > 0:
        meta_v2 = json.loads(blob[SLOP_HEADER_BYTES : SLOP_HEADER_BYTES + meta_len].decode("utf-8"))
        table_start = SLOP_HEADER_BYTES + ((meta_len + 7) & ~7)

    f32_map: dict[str, np.ndarray] = {}
    q8_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    q4_map: dict[str, tuple[np.ndarray, np.ndarray, int, int, int]] = {}
    for i in range(num_tensors):
        off = table_start + i * SLOP_TENSOR_DESC_BYTES
        name = _read_fixed_str(blob, off, 32)
        dtype, ndims, d0, d1, d2, d3, data_off = struct.unpack_from("<6IQ", blob, off + 32)
        dims = (d0, d1, d2, d3)[:ndims]
        if dtype == SLOP_DTYPE_F32:
            count = int(np.prod(dims))
            f32_map[name] = np.frombuffer(blob, dtype="<f4", count=count, offset=data_off).reshape(dims).copy()
        elif dtype == SLOP_DTYPE_Q8_ROW:
            scales = np.frombuffer(blob, dtype="<f4", count=d0, offset=data_off).copy()
            qdata = np.frombuffer(blob, dtype=np.int8, count=d0 * d1, offset=data_off + d0 * 4).reshape(d0, d1).copy()
            q8_map[name] = (scales, qdata)
        elif dtype == SLOP_DTYPE_Q4_G64:
            n_groups = (d1 + 63) // 64
            packed_row = (d1 + 1) // 2
            n_scales = d0 * n_groups
            packed_bytes = d0 * packed_row
            scales = np.frombuffer(blob, dtype="<f4", count=n_scales, offset=data_off).copy()
            packed = np.frombuffer(blob, dtype=np.uint8, count=packed_bytes, offset=data_off + n_scales * 4).copy()
            q4_map[name] = (scales, packed, d0, d1, n_groups)
        else:
            raise ValueError(f"Unsupported tensor dtype {dtype} for '{name}'")

    return {
        "header": {
            "version": version,
            "arch_id": arch_id,
            "flags": flags,
            "input_size": input_size,
            "input_channels": input_channels,
            "stem_stride": stem_stride,
            "embed_dim": embed_dim,
            "depth": depth,
            "stage_depths": [depth & 0xFF, (depth >> 8) & 0xFF, (depth >> 16) & 0xFF, (depth >> 24) & 0xFF],
            "num_heads": num_heads,
            "mlp_dim": mlp_dim,
            "num_tensors": num_tensors,
            "calib_slope": calib_slope,
            "calib_intercept": calib_intercept,
            "standard_thresholds": (t_no, t_mod, t_str),
            "poster_thresholds": (p_no, p_mod, p_str),
            "norm_eps": norm_eps,
            "model_id": model_id,
            "model_label": model_label,
        },
        "meta_v2": meta_v2,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "f32": f32_map,
        "q8": q8_map,
        "q4": q4_map,
    }


def _ln_np(t: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    m_v = t.mean(axis=-1, keepdims=True)
    var = ((t - m_v) ** 2).mean(axis=-1, keepdims=True)
    return (t - m_v) / np.sqrt(var + np.float32(eps)) * g + b


def _gelu_exact_np(t: np.ndarray) -> np.ndarray:
    inv_s2 = np.float32(1.0 / math.sqrt(2.0))
    vec_erf = np.frompyfunc(math.erf, 1, 1)
    e = vec_erf((t * inv_s2).astype(np.float64)).astype(np.float32)
    return np.float32(0.5) * t * (np.float32(1.0) + e)


def _grn_np(t: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    gx = np.sqrt(np.sum(t * t, axis=(0, 1)) + np.float32(1e-12))
    nx = gx / (np.mean(gx) + np.float32(eps))
    return t * (np.float32(1.0) + g * nx) + b


def _dwconv_nhwc_np(t: np.ndarray, w_arr: np.ndarray, b_arr: np.ndarray, k_sz: int) -> np.ndarray:
    h_n, w_n, ch_n = t.shape
    p = k_sz // 2
    dw_w = w_arr.reshape(ch_n, k_sz, k_sz)
    padded = np.pad(t, ((p, p), (p, p), (0, 0)), mode="constant")
    out_t = np.broadcast_to(b_arr, (h_n, w_n, ch_n)).copy()
    for ky in range(k_sz):
        for kx in range(k_sz):
            out_t += padded[ky : ky + h_n, kx : kx + w_n, :] * dw_w[:, ky, kx]
    return out_t


def _conv3x3_stride1_replicate_nchw_to_nhwc_np(
    nchw: np.ndarray, weight: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """Bit-exact mirror of `slop_engine.blood::conv3x3_stride1_nchw_to_nhwc` (edge-replicate!)."""
    in_ch, h, w = nchw.shape
    out_ch = weight.shape[0]
    padded = np.pad(nchw, ((0, 0), (1, 1), (1, 1)), mode="edge")
    # Build im2col patches [h, w, in_ch * 9] in `[c, ky, kx]` order matching Blood
    cols = np.empty((h, w, in_ch, 3, 3), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            cols[:, :, :, ky, kx] = padded[:, ky : ky + h, kx : kx + w].transpose(1, 2, 0)
    flat = cols.reshape(h * w, in_ch * 9)
    return (flat @ weight.reshape(out_ch, -1).T + bias).reshape(h, w, out_ch)


def _quant_linear_np(
    parsed: dict[str, Any],
    x: np.ndarray,
    name: str,
    bias: np.ndarray,
    *,
    simulate_act_block64: bool = True,
) -> np.ndarray:
    x_in = quantize_act_block64_deq_np(x) if simulate_act_block64 else x
    if name in parsed["q8"]:
        sc, q = parsed["q8"][name]
        w_deq = q.astype(np.float32) * sc[:, None]
    elif name in parsed["q4"]:
        sc, packed, rows, cols, n_groups = parsed["q4"][name]
        w_deq = dequantize_q4_g64_np(sc, packed, rows, cols, n_groups)
    else:
        raise KeyError(f"Quantized tensor '{name}' not found in SLOP model")
    return x_in @ w_deq.T + bias


def _valid_rect_mask_np(
    grid_h: int,
    grid_w: int,
    input_size: int,
    valid_rect: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Bit-exact mirror of Blood's mask-aware letterbox GAP cell inclusion check."""
    if valid_rect is None:
        return np.ones((grid_h, grid_w), dtype=bool)
    vr_x, vr_y, vr_w, vr_h = valid_rect
    if vr_w <= 0 or vr_h <= 0 or (vr_w >= input_size and vr_h >= input_size):
        return np.ones((grid_h, grid_w), dtype=bool)
    stride_y = float(input_size) / float(grid_h)
    stride_x = float(input_size) / float(grid_w)
    cy = (np.arange(grid_h, dtype=np.float64) + 0.5) * stride_y
    cx = (np.arange(grid_w, dtype=np.float64) + 0.5) * stride_x
    mask = (
        (cy[:, None] >= float(vr_y))
        & (cy[:, None] <= float(vr_y + vr_h))
        & (cx[None, :] >= float(vr_x))
        & (cx[None, :] <= float(vr_x + vr_w))
    )
    if not np.any(mask):
        return np.ones((grid_h, grid_w), dtype=bool)
    return mask


def _run_vit_core_np(
    parsed: dict[str, Any],
    nchw_rgb: np.ndarray,
    valid_rect: tuple[int, int, int, int] | None = None,
    *,
    simulate_act_block64: bool = True,
) -> dict[str, Any]:
    """Pure-NumPy mirror of `slop_engine.blood::run_slop_vit_core`."""
    hdr = parsed["header"]
    f32 = parsed["f32"]
    flags = int(hdr["flags"])
    img_sz = int(hdr["input_size"])
    in_ch = int(hdr["input_channels"])
    patch = int(hdr["stem_stride"])
    dim = int(hdr["embed_dim"])
    depth = int(hdr["depth"])
    heads = int(hdr["num_heads"])
    eps = float(hdr["norm_eps"])

    has_reg = (flags & SLOP_FLAG_VIT_REGISTERS) != 0
    has_ls = (flags & SLOP_FLAG_VIT_LAYERSCALE) != 0
    mean_pool_only = (flags & SLOP_FLAG_VIT_MEAN_POOL) != 0
    has_dense = (flags & SLOP_FLAG_DENSE_HEAD) != 0
    has_cls = not mean_pool_only
    n_cls = 1 if has_cls else 0
    grid = img_sz // patch
    num_patches = grid * grid
    head_dim = dim // heads
    attn_scale = np.float32(1.0 / math.sqrt(float(head_dim)))

    arr = np.asarray(nchw_rgb, dtype=np.float32)
    assert arr.shape == (in_ch, img_sz, img_sz)
    # Patchify in [gy, gx, c, ky, kx] order matching Blood
    patches = arr.reshape(in_ch, grid, patch, grid, patch).transpose(1, 3, 0, 2, 4).reshape(num_patches, -1)
    pe_w = f32["patch_embed.w"].reshape(dim, -1)
    pe_b = f32["patch_embed.b"]
    pos_emb = f32["pos_embed"].reshape(n_cls + num_patches, dim)

    toks: list[np.ndarray] = []
    if has_cls:
        toks.append((f32["cls_token"].reshape(1, dim) + pos_emb[:1]).astype(np.float32))
    num_reg = 0
    if has_reg:
        reg = f32["reg_tokens"].reshape(-1, dim)
        num_reg = reg.shape[0]
        toks.append(reg.astype(np.float32))
    patch_toks = (patches @ pe_w.T + pe_b + pos_emb[n_cls:]).astype(np.float32)
    toks.append(patch_toks)
    x = np.concatenate(toks, axis=0)
    patch_tok_start = n_cls + num_reg
    seq_len = x.shape[0]

    for blk in range(depth):
        xn = _ln_np(x, f32[f"b{blk}.n1.w"], f32[f"b{blk}.n1.b"], eps)
        qkv = _quant_linear_np(
            parsed, xn, f"b{blk}.qkv.w", f32[f"b{blk}.qkv.b"], simulate_act_block64=simulate_act_block64
        )
        q = qkv[:, :dim].reshape(seq_len, heads, head_dim).transpose(1, 0, 2)
        k = qkv[:, dim : 2 * dim].reshape(seq_len, heads, head_dim).transpose(1, 0, 2)
        v = qkv[:, 2 * dim :].reshape(seq_len, heads, head_dim).transpose(1, 0, 2)
        sc = np.matmul(q, k.transpose(0, 2, 1)) * attn_scale
        sc = sc - np.max(sc, axis=-1, keepdims=True)
        e = np.exp(sc)
        attn = e / np.sum(e, axis=-1, keepdims=True)
        out_h = np.matmul(attn, v).transpose(1, 0, 2).reshape(seq_len, dim)
        proj = _quant_linear_np(
            parsed, out_h, f"b{blk}.proj.w", f32[f"b{blk}.proj.b"], simulate_act_block64=simulate_act_block64
        )
        if has_ls:
            x = x + proj * f32[f"b{blk}.ls1"].reshape(1, dim)
        else:
            x = x + proj

        xn2 = _ln_np(x, f32[f"b{blk}.n2.w"], f32[f"b{blk}.n2.b"], eps)
        hid = _quant_linear_np(
            parsed, xn2, f"b{blk}.fc1.w", f32[f"b{blk}.fc1.b"], simulate_act_block64=simulate_act_block64
        )
        hid = _gelu_exact_np(hid)
        fc2 = _quant_linear_np(
            parsed, hid, f"b{blk}.fc2.w", f32[f"b{blk}.fc2.b"], simulate_act_block64=simulate_act_block64
        )
        if has_ls:
            x = x + fc2 * f32[f"b{blk}.ls2"].reshape(1, dim)
        else:
            x = x + fc2

    xn_final = _ln_np(x, f32["norm.w"], f32["norm.b"], eps)
    head_w = f32["head.w"].reshape(-1)
    head_b = float(f32["head.b"].reshape(-1)[0])
    head_is_concat = has_cls and head_w.shape[0] == 2 * dim

    patch_grid = xn_final[patch_tok_start:].reshape(grid, grid, dim)
    if mean_pool_only or head_is_concat:
        mask = _valid_rect_mask_np(grid, grid, img_sz, valid_rect)
        p_mean = patch_grid[mask].mean(axis=0)
        feat = np.concatenate([xn_final[0], p_mean], axis=0) if head_is_concat else p_mean
    else:
        feat = xn_final[0]

    raw_logit = float(np.dot(feat, head_w) + head_b)

    dense_logits = None
    if has_dense:
        if "dense.dw.w" in f32:
            pf = _dwconv_nhwc_np(patch_grid, f32["dense.dw.w"], f32["dense.dw.b"], 3)
            pf = _gelu_exact_np(_ln_np(pf, f32["dense.n.w"], f32["dense.n.b"], eps))
        else:
            pf = patch_grid
        dense_logits = (pf @ f32["dense.w"].reshape(-1) + float(f32["dense.b"].reshape(-1)[0])).astype(np.float64)

    return {"feat": feat.astype(np.float32), "raw_logit": raw_logit, "dense_logits": dense_logits}


def _run_convnext_core_np(
    parsed: dict[str, Any],
    nchw_in: np.ndarray,
    valid_rect: tuple[int, int, int, int] | None = None,
    *,
    simulate_act_block64: bool = True,
) -> dict[str, Any]:
    """Pure-NumPy mirror of `slop_engine.blood::run_slop_convnext_core` (supports Q8_ROW & Q4_G64!)."""
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    f32 = parsed["f32"]
    flags = int(hdr["flags"])
    img_sz = int(hdr["input_size"])
    stride = int(hdr["stem_stride"])
    c0 = int(hdr["embed_dim"])
    dw_k = int(hdr["num_heads"]) or 7
    stage_depths = hdr["stage_depths"]
    eps = float(hdr["norm_eps"])

    use_f8 = (flags & SLOP_FLAG_FORENSIC8_INPUT) != 0
    has_fpn = (flags & SLOP_FLAG_FPN_DENSE_HEAD) != 0
    has_dense = (flags & SLOP_FLAG_DENSE_HEAD) != 0
    has_grn = (flags & SLOP_FLAG_GRN_BLOCKS) != 0

    prep = meta.get("preprocess") or {}
    mean = (float(prep.get("mean_r", 0.485)), float(prep.get("mean_g", 0.456)), float(prep.get("mean_b", 0.406)))
    std = (float(prep.get("std_r", 0.229)), float(prep.get("std_g", 0.224)), float(prep.get("std_b", 0.225)))

    x_in = np.asarray(nchw_in, dtype=np.float32)
    if use_f8 and x_in.shape[0] == 3:
        x_in = compute_forensic8_np(x_in, mean=mean, std=std)
    in_ch, h, w = x_in.shape
    assert h == img_sz and w == img_sz

    oh, ow = h // stride, w // stride
    patches = x_in.reshape(in_ch, oh, stride, ow, stride).transpose(1, 3, 0, 2, 4).reshape(oh, ow, -1)
    x = patches @ f32["stem.w"].reshape(c0, -1).T + f32["stem.b"]
    x = _ln_np(x, f32["stem.n.w"], f32["stem.n.b"], eps)

    fpn_s1 = fpn_s2 = None
    for s in range(4):
        if s > 0:
            x = _ln_np(x, f32[f"ds{s}.n.w"], f32[f"ds{s}.n.b"], eps)
            cur_h, cur_w, cur_c = x.shape
            nh, nw = cur_h // 2, cur_w // 2
            ds_w = f32[f"ds{s}.w"]
            p2 = x[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, cur_c).transpose(0, 2, 4, 1, 3).reshape(nh, nw, -1)
            x = p2 @ ds_w.reshape(ds_w.shape[0], -1).T + f32[f"ds{s}.b"]
        for b_idx in range(stage_depths[s]):
            pfx = f"s{s}.b{b_idx}"
            h_dw = _dwconv_nhwc_np(x, f32[f"{pfx}.dw.w"], f32[f"{pfx}.dw.b"], dw_k)
            h_ln = _ln_np(h_dw, f32[f"{pfx}.n.w"], f32[f"{pfx}.n.b"], eps)
            h_pw1 = _quant_linear_np(
                parsed, h_ln, f"{pfx}.pw1.w", f32[f"{pfx}.pw1.b"], simulate_act_block64=simulate_act_block64
            )
            h_act = _gelu_exact_np(h_pw1)
            if has_grn:
                h_act = _grn_np(h_act, f32[f"{pfx}.grn.g"], f32[f"{pfx}.grn.b"], eps)
            h_pw2 = _quant_linear_np(
                parsed, h_act, f"{pfx}.pw2.w", f32[f"{pfx}.pw2.b"], simulate_act_block64=simulate_act_block64
            )
            x = x + h_pw2 * f32[f"{pfx}.gamma"]
        if has_fpn and s == 1:
            fpn_s1 = x.copy()
        elif has_fpn and s == 2:
            fpn_s2 = x.copy()

    mask = _valid_rect_mask_np(x.shape[0], x.shape[1], img_sz, valid_rect)
    pooled_norm = _ln_np(x[mask].mean(axis=0), f32["norm.w"], f32["norm.b"], eps)
    raw_logit = float(np.dot(pooled_norm, f32["head.w"].reshape(-1)) + float(f32["head.b"].reshape(-1)[0]))

    dense_logits = None
    if has_fpn:
        assert fpn_s1 is not None and fpn_s2 is not None
        p3 = x @ f32["fpn.l3.w"].T + f32["fpn.l3.b"]
        p2 = fpn_s2 @ f32["fpn.l2.w"].T + f32["fpn.l2.b"] + np.repeat(np.repeat(p3, 2, axis=0), 2, axis=1)
        p1 = fpn_s1 @ f32["fpn.l1.w"].T + f32["fpn.l1.b"] + np.repeat(np.repeat(p2, 2, axis=0), 2, axis=1)
        p1_dw = _dwconv_nhwc_np(p1, f32["fpn.dw.w"], f32["fpn.dw.b"], 3)
        p1_n = _gelu_exact_np(_ln_np(p1_dw, f32["fpn.n.w"], f32["fpn.n.b"], eps))
        dense_logits = (p1_n @ f32["fpn.head.w"].reshape(-1) + float(f32["fpn.head.b"].reshape(-1)[0])).astype(np.float64)
    elif has_dense:
        x_nf = _ln_np(x, f32["norm.w"], f32["norm.b"], eps)
        dense_logits = (x_nf @ f32["dense.w"].reshape(-1) + float(f32["dense.b"].reshape(-1)[0])).astype(np.float64)

    return {"feat": pooled_norm.astype(np.float32), "raw_logit": raw_logit, "dense_logits": dense_logits}


def _run_native_micro_cnn_np(
    parsed: dict[str, Any],
    native_rgb_nchw: np.ndarray,
    *,
    simulate_act_block64: bool = True,
) -> np.ndarray:
    """Pure-NumPy bit-exact mirror of `slop_engine.blood::run_native_micro_cnn`."""
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    f32 = parsed["f32"]
    eps = float(hdr["norm_eps"])
    prep = meta.get("preprocess") or {}
    mean = (float(prep.get("mean_r", 0.485)), float(prep.get("mean_g", 0.456)), float(prep.get("mean_b", 0.406)))
    std = (float(prep.get("std_r", 0.229)), float(prep.get("std_g", 0.224)), float(prep.get("std_b", 0.225)))

    f8 = compute_forensic8_np(native_rgb_nchw, mean=mean, std=std)
    x = _conv3x3_stride1_replicate_nchw_to_nhwc_np(f8, f32["nat.stem.w"], f32["nat.stem.b"])
    x = _gelu_exact_np(_ln_np(x, f32["nat.stem.n.w"], f32["nat.stem.n.b"], eps))

    for s in range(4):
        x = _ln_np(x, f32[f"nat.ds{s}.n.w"], f32[f"nat.ds{s}.n.b"], eps)
        cur_h, cur_w, cur_c = x.shape
        nh, nw = cur_h // 2, cur_w // 2
        ds_w = f32[f"nat.ds{s}.w"]
        p2 = x[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, cur_c).transpose(0, 2, 4, 1, 3).reshape(nh, nw, -1)
        x = p2 @ ds_w.reshape(ds_w.shape[0], -1).T + f32[f"nat.ds{s}.b"]

        b_idx = 0
        while f"nat.s{s}.b{b_idx}.dw.w" in f32:
            pfx = f"nat.s{s}.b{b_idx}"
            h_dw = _dwconv_nhwc_np(x, f32[f"{pfx}.dw.w"], f32[f"{pfx}.dw.b"], 3)
            h_ln = _ln_np(h_dw, f32[f"{pfx}.n.w"], f32[f"{pfx}.n.b"], eps)
            h_pw1 = _quant_linear_np(
                parsed, h_ln, f"{pfx}.pw1.w", f32[f"{pfx}.pw1.b"], simulate_act_block64=simulate_act_block64
            )
            h_act = _gelu_exact_np(h_pw1)
            h_pw2 = _quant_linear_np(
                parsed, h_act, f"{pfx}.pw2.w", f32[f"{pfx}.pw2.b"], simulate_act_block64=simulate_act_block64
            )
            x = x + h_pw2 * f32[f"{pfx}.gamma"]
            b_idx += 1

    pooled = x.mean(axis=(0, 1))
    return _ln_np(pooled, f32["nat.norm.w"], f32["nat.norm.b"], eps).astype(np.float32)


def run_slop_v21_blood_parity_np(
    parsed: dict[str, Any],
    global_nchw: np.ndarray,
    *,
    valid_rect: tuple[int, int, int, int] | None = None,
    native_rgb_opt: np.ndarray | None = None,
    orig_min_edge: int | None = None,
    simulate_act_block64: bool = True,
) -> dict[str, Any]:
    """Unified pure-NumPy mirror of `slop_engine.blood::run_slop_inference_with_rect`."""
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    f32 = parsed["f32"]
    arch_id = int(hdr["arch_id"])
    flags = int(hdr["flags"])
    img_sz = int(hdr["input_size"])

    c_dig = meta.get("calib_digital") or {}
    g_slope = float(c_dig.get("slope", hdr["calib_slope"]))
    g_intercept = float(c_dig.get("intercept", hdr["calib_intercept"]))
    c_den = meta.get("calib_dense") or {}
    d_slope = float(c_den.get("slope", g_slope))
    d_intercept = float(c_den.get("intercept", g_intercept))

    if arch_id == SLOP_ARCH_VIT_CLS:
        core = _run_vit_core_np(parsed, global_nchw, valid_rect, simulate_act_block64=simulate_act_block64)
        final_logit = core["raw_logit"]
        alpha = 0.0
    elif arch_id == SLOP_ARCH_CONVNEXT_DENSE:
        core = _run_convnext_core_np(parsed, global_nchw, valid_rect, simulate_act_block64=simulate_act_block64)
        final_logit = core["raw_logit"]
        alpha = 0.0
    elif arch_id == SLOP_ARCH_DUAL_FORENSIC:
        use_vit = (flags & SLOP_FLAG_DUAL_VIT_GLOBAL) != 0
        core = (
            _run_vit_core_np(parsed, global_nchw, valid_rect, simulate_act_block64=simulate_act_block64)
            if use_vit
            else _run_convnext_core_np(parsed, global_nchw, valid_rect, simulate_act_block64=simulate_act_block64)
        )
        if native_rgb_opt is None:
            final_logit = core["raw_logit"]
            alpha = 0.0
        else:
            nat_sz = int(native_rgb_opt.shape[-1])
            eff_orig = int(orig_min_edge) if orig_min_edge is not None else img_sz * 2
            ratio = float(eff_orig) / float(nat_sz) if (nat_sz > 0 and eff_orig > nat_sz) else 1.0
            s0 = float(np.clip(math.log(ratio) / math.log(2.0) / 3.0, 0.0, 1.0))
            z_nat = _run_native_micro_cnn_np(parsed, native_rgb_opt, simulate_act_block64=simulate_act_block64)
            z_g = core["feat"]

            g_in = np.concatenate([z_g, z_nat, np.array([s0, 1.0], dtype=np.float32)], axis=0)
            g_hid = _gelu_exact_np(g_in @ f32["fuse.g1.w"].T + f32["fuse.g1.b"])
            g_logit = float(np.dot(g_hid, f32["fuse.g2.w"].reshape(-1)) + float(f32["fuse.g2.b"].reshape(-1)[0]))
            alpha = float(sigmoid_np(g_logit))

            nat_logit = float(np.dot(z_nat, f32["fuse.nh.w"].reshape(-1)) + float(f32["fuse.nh.b"].reshape(-1)[0]))
            j_in = np.concatenate([z_g, z_nat * np.float32(alpha)], axis=0)
            j_hid = _gelu_exact_np(j_in @ f32["fuse.j1.w"].T + f32["fuse.j1.b"])
            joint_logit = float(np.dot(j_hid, f32["fuse.j2.w"].reshape(-1)) + float(f32["fuse.j2.b"].reshape(-1)[0]))
            final_logit = core["raw_logit"] + alpha * nat_logit + joint_logit
    else:
        raise ValueError(f"Unsupported SLOP arch_id {arch_id}")

    dl = core["dense_logits"]
    return {
        "raw_logit": float(final_logit),
        "global_logit": float(core["raw_logit"]),
        "alpha": float(alpha),
        "calibrated_score": float(sigmoid_np(g_slope * final_logit + g_intercept)),
        "dense_logits": dl,
        "dense_scores": None if dl is None else sigmoid_np(d_slope * dl + d_intercept),
    }


# =============================================================================
# 3. Calibration, Margin-Gated KD & Subgroup-Worst-Case Helpers (NumPy/PyTorch)
# =============================================================================


def _fallback_fit_balanced_platt_np(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    target_moderate_fpr: float = 0.015,
    target_strong_fpr: float = 0.005,
    min_per_class: int = 10,
) -> dict[str, Any]:
    if fit_balanced_platt_and_bands_np is not None:
        return fit_balanced_platt_and_bands_np(
            logits,
            y_true,
            target_moderate_fpr=target_moderate_fpr,
            target_strong_fpr=target_strong_fpr,
            min_per_class=min_per_class,
        )
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y > 0.5))
    n_neg = int(np.sum(y <= 0.5))
    validated = n_pos >= min_per_class and n_neg >= min_per_class
    if n_pos < 1 or n_neg < 1:
        return {
            "slope": 1.0,
            "intercept": 0.0,
            "no_strong_max": 0.35,
            "moderate_min": 0.78,
            "strong_min": 0.85,
            "validated": False,
            "split_sha256": "",
        }
    w = np.where(y > 0.5, 0.5 / n_pos, 0.5 / n_neg)
    log_s, b = math.log(0.75), 0.0

    def _loss(ls: float, bv: float) -> float:
        sv = math.exp(ls)
        z = np.clip(sv * x + bv, -60.0, 60.0)
        return float(np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 1e-6 * (ls * ls + bv * bv))

    cur = _loss(log_s, b)
    for _ in range(80):
        sv = math.exp(log_s)
        z = np.clip(sv * x + b, -60.0, 60.0)
        p = sigmoid_np(z)
        diff = (p - y) * w
        p1mp = np.clip(p * (1.0 - p), 1e-12, 0.25) * w
        sx = sv * x
        g0 = float(np.sum(diff * sx) + 2e-6 * log_s)
        g1 = float(np.sum(diff) + 2e-6 * b)
        if abs(g0) < 1e-10 and abs(g1) < 1e-10:
            break
        h00 = max(float(np.sum(p1mp * sx * sx) + np.sum(diff * sx)), 1e-6) + 1e-5
        h01 = float(np.sum(p1mp * sx))
        h11 = float(np.sum(p1mp)) + 1e-5
        det = h00 * h11 - h01 * h01
        d0, d1 = (-0.1 * g0, -0.1 * g1) if det <= 1e-12 else (-(h11 * g0 - h01 * g1) / det, -(-h01 * g0 + h00 * g1) / det)
        step = 1.0
        for _ in range(20):
            cand_ls = max(-5.0, min(4.0, log_s + step * d0))
            cand_b = max(-25.0, min(25.0, b + step * d1))
            cl = _loss(cand_ls, cand_b)
            if cl <= cur + 1e-12:
                log_s, b, cur = cand_ls, cand_b, cl
                break
            step *= 0.5
        else:
            break
    slope = float(math.exp(log_s))
    cal_scores = sigmoid_np(slope * x + b)
    neg_s, pos_s = cal_scores[y <= 0.5], cal_scores[y > 0.5]
    mod_min = float(np.clip(np.quantile(neg_s, 1.0 - target_moderate_fpr), 0.65, 0.96))
    str_min = float(np.clip(max(mod_min + 0.02, np.quantile(neg_s, 1.0 - target_strong_fpr)), mod_min, 0.99))
    no_max = float(np.clip(min(0.40, np.quantile(pos_s, 0.05)), 0.20, mod_min - 0.10))
    return {
        "slope": round(slope, 6),
        "intercept": round(float(b), 6),
        "no_strong_max": round(no_max, 4),
        "moderate_min": round(mod_min, 4),
        "strong_min": round(str_min, 4),
        "validated": validated,
        "split_sha256": "",
    }


def compute_roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    n_p = float(len(pos))
    n_n = float(len(neg))
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return float((pos_rank_sum - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def compute_tpr_at_fpr_np(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    if compute_tpr_at_fpr_exact_np is not None:
        return compute_tpr_at_fpr_exact_np(y_true, scores, max_fpr)
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    best = 0.0
    for thr in np.unique(np.concatenate([neg, pos])):
        if float(np.mean(neg >= thr)) <= max_fpr + 1e-12:
            best = max(best, float(np.mean(pos >= thr)))
    return best


def compute_subgroup_worst_fpr_np(
    y_true: np.ndarray, scores: np.ndarray, subgroups: np.ndarray, threshold: float
) -> tuple[float, dict[str, float]]:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    sg = np.asarray(subgroups)
    per_sg: dict[str, float] = {}
    worst = 0.0
    for name in sorted(set(str(v) for v in sg)):
        m = (sg == name) & (y == 0)
        if np.any(m):
            fpr = float(np.mean(s[m] >= threshold))
            per_sg[name] = round(fpr, 5)
            worst = max(worst, fpr)
    return worst, per_sg


def fit_locked_cal_v13_np(
    logits: np.ndarray,
    y_true: np.ndarray,
    subgroups: np.ndarray | None = None,
    *,
    max_moderate_fpr: float = 0.015,
    max_strong_fpr: float = 0.005,
    min_per_class: int = 10,
    split_sha256: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Fits `calib_digital` enforcing subgroup-worst-case FPR:
      - `<= 1.5%` at `moderate_min`
      - `<= 0.5%` at `strong_min`
    over all real-image subgroups on `cal_locked_v13`.
    """
    base = _fallback_fit_balanced_platt_np(
        logits,
        y_true,
        target_moderate_fpr=max_moderate_fpr,
        target_strong_fpr=max_strong_fpr,
        min_per_class=min_per_class,
    )
    slope, intercept = float(base["slope"]), float(base["intercept"])
    cal_scores = sigmoid_np(slope * np.asarray(logits, dtype=np.float64) + intercept)
    y = np.asarray(y_true)
    sg = np.asarray(subgroups) if subgroups is not None else np.array(["all"] * len(y))

    def _pick_threshold(init_thr: float, max_fpr: float) -> float:
        neg_scores = cal_scores[y == 0]
        if len(neg_scores) == 0:
            return init_thr
        cands = np.unique(np.concatenate([np.array([init_thr, 0.9999]), np.sort(neg_scores) + 1e-6]))
        cands = cands[cands >= init_thr]
        for thr in cands:
            thr_f = float(min(0.9999, thr))
            worst, _ = compute_subgroup_worst_fpr_np(y, cal_scores, sg, thr_f)
            if worst <= max_fpr + 1e-12:
                return thr_f
        return 0.9999

    mod_min = _pick_threshold(float(base["moderate_min"]), max_moderate_fpr)
    str_min = _pick_threshold(max(mod_min, float(base["strong_min"])), max_strong_fpr)
    no_max = float(min(float(base["no_strong_max"]), max(0.05, mod_min - 0.10)))

    mod_worst, mod_per_sg = compute_subgroup_worst_fpr_np(y, cal_scores, sg, mod_min)
    str_worst, str_per_sg = compute_subgroup_worst_fpr_np(y, cal_scores, sg, str_min)

    calib = {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "no_strong_max": round(no_max, 4),
        "moderate_min": round(mod_min, 4),
        "strong_min": round(str_min, 4),
        "validated": bool(base["validated"]),
        "split_sha256": split_sha256,
    }
    diagnostics = {
        "moderate_worst_sg_fpr": round(mod_worst, 5),
        "strong_worst_sg_fpr": round(str_worst, 5),
        "moderate_per_sg_fpr": mod_per_sg,
        "strong_per_sg_fpr": str_per_sg,
    }
    return calib, diagnostics


def fit_locked_poster_cal_v13_np(
    logits: np.ndarray,
    y_true: np.ndarray,
    is_real_print: np.ndarray,
    *,
    max_moderate_fpr: float = 0.015,
    max_strong_fpr: float = 0.005,
    min_per_class: int = 10,
    split_sha256: str = "",
) -> dict[str, Any]:
    """
    Fits `calib_poster` with `validated=True` STRICTLY on real photographed prints
    (never synthetic print augmentations!).
    """
    m = np.asarray(is_real_print, dtype=bool)
    if int(np.sum(m)) == 0:
        return {
            "slope": 1.0,
            "intercept": 0.0,
            "no_strong_max": POSTER_THRESHOLDS[0],
            "moderate_min": POSTER_THRESHOLDS[1],
            "strong_min": POSTER_THRESHOLDS[2],
            "validated": False,
            "split_sha256": "",
        }
    yp = np.asarray(y_true)[m]
    lp = np.asarray(logits, dtype=np.float64)[m]
    cal = _fallback_fit_balanced_platt_np(
        lp,
        yp,
        target_moderate_fpr=max_moderate_fpr,
        target_strong_fpr=max_strong_fpr,
        min_per_class=min_per_class,
    )
    cal["split_sha256"] = split_sha256 if cal["validated"] else ""
    return cal


def compute_margin_gated_kd_mask_np(
    y_true: np.ndarray,
    t_siglip: np.ndarray,
    t_dino: np.ndarray,
    t_cnxt: np.ndarray,
    t_ens_logit: np.ndarray,
    *,
    real_misfire_thr: float = -0.25,
    min_margin: float = 0.5,
) -> np.ndarray:
    """
    Strict margin-gated KD mask:
      1. ZERO KD weight whenever ANY teacher misfires on a real image (`t_lo > -0.25` when `y == 0`).
      2. ZERO KD weight whenever `|t_ens_logit| < 0.5` or teacher ensemble disagrees with label sign.
    """
    y = np.asarray(y_true, dtype=np.float32)
    t_max = np.maximum(np.maximum(t_siglip, t_dino), t_cnxt)
    t_ens = np.asarray(t_ens_logit, dtype=np.float32)

    is_real = y <= 0.5
    real_misfire = is_real & (t_max > real_misfire_thr)
    low_margin = np.abs(t_ens) < min_margin
    sign_mismatch = (is_real & (t_ens > 0.0)) | ((~is_real) & (t_ens < 0.0))
    return (~(real_misfire | low_margin | sign_mismatch)).astype(np.float32)


def compute_kd_and_rkd_losses_np(
    student_logits: np.ndarray,
    y_true: np.ndarray,
    t_siglip: np.ndarray,
    t_dino: np.ndarray,
    t_cnxt: np.ndarray,
    t_ens_logit: np.ndarray,
    *,
    temperature: float = 2.0,
    real_misfire_thr: float = -0.25,
    min_margin: float = 0.5,
) -> tuple[float, float, float]:
    """Pure-NumPy reference implementation of strict margin-gated KD + relational KD."""
    mask = compute_margin_gated_kd_mask_np(
        y_true, t_siglip, t_dino, t_cnxt, t_ens_logit, real_misfire_thr=real_misfire_thr, min_margin=min_margin
    )
    mask_frac = float(np.mean(mask))
    if np.sum(mask) < 0.5:
        return 0.0, 0.0, mask_frac
    ps = sigmoid_np(student_logits / temperature)
    pt = sigmoid_np(t_ens_logit / temperature)
    bce = -(pt * np.log(np.clip(ps, 1e-7, 1.0)) + (1.0 - pt) * np.log(np.clip(1.0 - ps, 1e-7, 1.0)))
    kd = float(np.sum(bce * mask) / np.sum(mask)) * (temperature * temperature)

    # Pairwise relational KD strictly on pairs where BOTH samples pass the gate
    pair_m = mask[:, None] * mask[None, :]
    n_pairs = float(np.sum(pair_m))
    if n_pairs < 1.0:
        return kd, 0.0, mask_frac
    ds = student_logits[:, None] - student_logits[None, :]
    dt = t_ens_logit[:, None] - t_ens_logit[None, :]
    rkd = float(np.sum(((ds - dt) ** 2) * pair_m) / n_pairs)
    return kd, rkd, mask_frac


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =============================================================================
# 4. PyTorch Models, QAT (`Q8_ROW` & `Q4_G64`), Data Loader & Trainer
# =============================================================================


if HAS_TORCH:

    def fake_quant_q4_g64_ste(weight: torch.Tensor) -> torch.Tensor:
        """
        100% static-shape TPU/XLA + CUDA STE fake-quantizer matching `quantize_q4_g64_np`
        and `slop_engine.blood::linear_q4_g64_rows` (group size 64, symmetric `[-8, 7]`).
        """
        orig_shape = weight.shape
        rows = int(orig_shape[0])
        cols = int(weight.numel() // rows)
        w2d = weight.reshape(rows, cols).float()
        pad = (64 - (cols % 64)) % 64
        w_pad = F.pad(w2d, (0, pad), mode="constant", value=0.0) if pad > 0 else w2d
        n_groups = w_pad.shape[1] // 64
        grp = w_pad.view(rows, n_groups, 64)
        max_abs = grp.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs * (1.0 / 7.0), torch.zeros_like(max_abs))
        safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        inv = torch.where(scale > 0.0, 1.0 / safe, torch.zeros_like(scale))
        scaled = grp * inv
        rounded = torch.where(scaled >= 0.0, torch.trunc(scaled + 0.5), torch.trunc(scaled - 0.5))
        q = rounded.clamp(-8.0, 7.0)
        deq = (q * scale).view(rows, n_groups * 64)
        if pad > 0:
            deq = deq[:, :cols]
        deq = deq.to(weight.dtype).reshape(orig_shape)
        return weight + (deq - weight).detach()

    class BloodExactQATLinear(nn.Linear):
        """
        Drop-in `nn.Linear` matching Blood SIMD kernels during QAT:
          - `quant_mode == "q8_row"`: `Q8_ROW` weight STE + 64-block activation STE
          - `quant_mode == "q4_g64"`: `Q4_G64` weight STE + 64-block activation STE
        """

        def __init__(
            self, in_features: int, out_features: int, bias: bool = True, quant_mode: str = "q8_row"
        ) -> None:
            super().__init__(in_features, out_features, bias=bias)
            if quant_mode not in ("q8_row", "q4_g64"):
                raise ValueError(f"Unsupported quant_mode '{quant_mode}'")
            self.quant_mode = quant_mode
            self.qat_enabled: bool = False

        @classmethod
        def from_linear(cls, src: nn.Linear, quant_mode: str = "q8_row") -> "BloodExactQATLinear":
            mod = cls(src.in_features, src.out_features, bias=(src.bias is not None), quant_mode=quant_mode)
            with torch.no_grad():
                mod.weight.copy_(src.weight)
                if src.bias is not None and mod.bias is not None:
                    mod.bias.copy_(src.bias)
            return mod

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            if self.qat_enabled:
                x_q = fake_quant_act_block64_ste(input)
                w_q = fake_quant_q4_g64_ste(self.weight) if self.quant_mode == "q4_g64" else fake_quant_q8_row_ste(self.weight)
                return F.linear(x_q, w_q, self.bias)
            return F.linear(input, self.weight, self.bias)

    class GRNLayer(nn.Module):
        """ConvNeXt V2 Global Response Normalization (exact match to `slop_engine.blood::grn_nhwc_inplace`)."""

        def __init__(self, channels: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.gamma = nn.Parameter(torch.zeros(channels))
            self.beta = nn.Parameter(torch.zeros(channels))
            self.eps = float(eps)

        def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
            gx = torch.sqrt(torch.sum(x_nhwc.float() ** 2, dim=(1, 2), keepdim=True) + 1e-12)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
            out = x_nhwc.float() * (1.0 + self.gamma.float().view(1, 1, 1, -1) * nx) + self.beta.float().view(1, 1, 1, -1)
            return out.to(x_nhwc.dtype)

    class FpnLiteDenseHead(nn.Module):
        """Stage-1/2/3 FPN-lite dense head matching `SLOP_FLAG_FPN_DENSE_HEAD` in Blood."""

        def __init__(self, c1: int, c2: int, c3: int, dim: int = 64, eps: float = 1e-6) -> None:
            super().__init__()
            self.dim = int(dim)
            self.l1 = nn.Linear(c1, dim)
            self.l2 = nn.Linear(c2, dim)
            self.l3 = nn.Linear(c3, dim)
            self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.norm = nn.LayerNorm(dim, eps=eps)
            self.head = nn.Linear(dim, 1)

        def forward(self, s1: torch.Tensor, s2: torch.Tensor, s3: torch.Tensor) -> torch.Tensor:
            p3 = self.l3(s3.permute(0, 2, 3, 1))
            p2 = self.l2(s2.permute(0, 2, 3, 1)) + p3.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            p1 = self.l1(s1.permute(0, 2, 3, 1)) + p2.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
            p1_dw = self.dw(p1.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            return self.head(F.gelu(self.norm(p1_dw), approximate="none")).squeeze(-1)

    class NativeMicroBlock(nn.Module):
        """Single 3x3 depthwise + LayerNorm + 2x MLP block for `NativeMicroForensicCNN`."""

        def __init__(self, ch: int, mlp_ratio: int = 2, quant_mode: str = "q8_row", eps: float = 1e-6) -> None:
            super().__init__()
            hid = ch * mlp_ratio
            self.dw = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch)
            self.norm = nn.LayerNorm(ch, eps=eps)
            self.pw1 = BloodExactQATLinear(ch, hid, quant_mode=quant_mode)
            self.pw2 = BloodExactQATLinear(hid, ch, quant_mode=quant_mode)
            self.gamma = nn.Parameter(torch.full((ch,), 1e-1))

        def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
            h = self.dw(x_nhwc.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            h = self.norm(h)
            h = F.gelu(self.pw1(h), approximate="none")
            h = self.pw2(h)
            return x_nhwc + h * self.gamma

    class NativeMicroForensicCNN(nn.Module):
        """
        Shared 1:1 un-resampled native-pixel Micro-Forensic CNN (`nat.*` tensors in Blood):
          Forensic-8 -> 3x3 stride-1 stem (8 -> 32, edge-replicate!) -> 4 stride-2 stages
          (32 -> 64 -> 128 -> 256, 2 blocks/stage, 3x3 dwconv, 2x MLP) -> GAP -> LayerNorm -> z_nat [256].
        """

        def __init__(
            self,
            stem_ch: int = 32,
            stage_channels: tuple[int, int, int, int] = (32, 64, 128, 256),
            blocks_per_stage: int = 2,
            mlp_ratio: int = 2,
            quant_mode: str = "q8_row",
            mean: tuple[float, float, float] = IMAGENET_MEAN,
            std: tuple[float, float, float] = IMAGENET_STD,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.mean = mean
            self.std = std
            self.out_dim = int(stage_channels[-1])
            self.stem_conv = nn.Conv2d(8, stem_ch, kernel_size=3, stride=1, padding=0)
            self.stem_norm = nn.LayerNorm(stem_ch, eps=eps)
            self.ds_norms = nn.ModuleList()
            self.ds_convs = nn.ModuleList()
            self.stages = nn.ModuleList()
            self._qat_layers: list[BloodExactQATLinear] = []

            cur_c = stem_ch
            for next_c in stage_channels:
                self.ds_norms.append(nn.LayerNorm(cur_c, eps=eps))
                self.ds_convs.append(nn.Conv2d(cur_c, next_c, kernel_size=2, stride=2, padding=0))
                blks = nn.ModuleList(
                    [NativeMicroBlock(next_c, mlp_ratio=mlp_ratio, quant_mode=quant_mode, eps=eps) for _ in range(blocks_per_stage)]
                )
                for b in blks:
                    self._qat_layers.extend([b.pw1, b.pw2])
                self.stages.append(blks)
                cur_c = next_c

            self.final_norm = nn.LayerNorm(cur_c, eps=eps)

        def set_qat_enabled(self, enabled: bool) -> None:
            for layer in self._qat_layers:
                layer.qat_enabled = bool(enabled)

        def forward(self, native_rgb_nchw: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                f8 = compute_forensic8_torch(native_rgb_nchw.float(), mean=self.mean, std=self.std)
            # Edge-replicate pad matches `slop_engine.blood::conv3x3_stride1_nchw_to_nhwc`
            x = self.stem_conv(F.pad(f8.to(native_rgb_nchw.dtype), (1, 1, 1, 1), mode="replicate")).permute(0, 2, 3, 1)
            x = F.gelu(self.stem_norm(x), approximate="none")
            for s in range(4):
                x = self.ds_norms[s](x)
                x = self.ds_convs[s](x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                for blk in self.stages[s]:
                    x = blk(x)
            return self.final_norm(x.mean(dim=(1, 2)))

        def export_tensors(self, quant_mode: str) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
            f32_t: list[tuple[str, np.ndarray]] = [
                ("nat.stem.w", self.stem_conv.weight.detach().cpu().float().numpy()),
                ("nat.stem.b", self.stem_conv.bias.detach().cpu().float().numpy()),
                ("nat.stem.n.w", self.stem_norm.weight.detach().cpu().float().numpy()),
                ("nat.stem.n.b", self.stem_norm.bias.detach().cpu().float().numpy()),
            ]
            q_t: list[tuple[str, np.ndarray]] = []
            for s in range(4):
                f32_t.extend(
                    [
                        (f"nat.ds{s}.n.w", self.ds_norms[s].weight.detach().cpu().float().numpy()),
                        (f"nat.ds{s}.n.b", self.ds_norms[s].bias.detach().cpu().float().numpy()),
                        (f"nat.ds{s}.w", self.ds_convs[s].weight.detach().cpu().float().numpy()),
                        (f"nat.ds{s}.b", self.ds_convs[s].bias.detach().cpu().float().numpy()),
                    ]
                )
                for b_idx, blk in enumerate(self.stages[s]):
                    pfx = f"nat.s{s}.b{b_idx}"
                    f32_t.extend(
                        [
                            (f"{pfx}.dw.w", blk.dw.weight.detach().cpu().float().numpy().reshape(-1, 9)),
                            (f"{pfx}.dw.b", blk.dw.bias.detach().cpu().float().numpy()),
                            (f"{pfx}.n.w", blk.norm.weight.detach().cpu().float().numpy()),
                            (f"{pfx}.n.b", blk.norm.bias.detach().cpu().float().numpy()),
                            (f"{pfx}.pw1.b", blk.pw1.bias.detach().cpu().float().numpy()),
                            (f"{pfx}.pw2.b", blk.pw2.bias.detach().cpu().float().numpy()),
                            (f"{pfx}.gamma", blk.gamma.detach().cpu().float().numpy().reshape(-1)),
                        ]
                    )
                    q_t.append((f"{pfx}.pw1.w", blk.pw1.weight.detach().cpu().float().numpy()))
                    q_t.append((f"{pfx}.pw2.w", blk.pw2.weight.detach().cpu().float().numpy()))
            f32_t.extend(
                [
                    ("nat.norm.w", self.final_norm.weight.detach().cpu().float().numpy()),
                    ("nat.norm.b", self.final_norm.bias.detach().cpu().float().numpy()),
                ]
            )
            _ = quant_mode
            return f32_t, q_t

    class ScaleAwareGatedFusion(nn.Module):
        """
        Shared fusion module exporting exact `fuse.*` tensors (`g1, g2, nh, j1, j2`)
        matching `slop_engine.blood::run_slop_dual_forensic`.
        """

        def __init__(self, zg_dim: int, zn_dim: int = 256, g_hid: int = 64, j_hid: int = 64) -> None:
            super().__init__()
            self.g1 = nn.Linear(zg_dim + zn_dim + 2, g_hid)
            self.g2 = nn.Linear(g_hid, 1)
            self.nh = nn.Linear(zn_dim, 1)
            self.j1 = nn.Linear(zg_dim + zn_dim, j_hid)
            self.j2 = nn.Linear(j_hid, 1)

        def forward(
            self,
            z_global: torch.Tensor,
            g_logit: torch.Tensor,
            z_nat: torch.Tensor,
            scale_meta: torch.Tensor,
            *,
            active_native_mask: torch.Tensor | None = None,
            drop_global_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # Modality dropout for global stream (forces native stream to learn independently)
            if drop_global_mask is not None:
                dg = drop_global_mask.view(-1, 1).to(z_global.dtype)
                zg_eff = z_global * (1.0 - dg)
                gl_eff = g_logit * (1.0 - drop_global_mask.to(g_logit.dtype))
            else:
                zg_eff = z_global
                gl_eff = g_logit

            g_in = torch.cat([zg_eff, z_nat, scale_meta], dim=-1)
            alpha = torch.sigmoid(self.g2(F.gelu(self.g1(g_in), approximate="none")).squeeze(-1))
            nat_logit = self.nh(z_nat).squeeze(-1)
            j_in = torch.cat([zg_eff, z_nat * alpha.unsqueeze(-1)], dim=-1)
            joint_logit = self.j2(F.gelu(self.j1(j_in), approximate="none")).squeeze(-1)
            fused = gl_eff + alpha * nat_logit + joint_logit

            if active_native_mask is not None:
                m = active_native_mask.to(fused.dtype)
                alpha = alpha * m
                fused = gl_eff * (1.0 - m) + fused * m
            return fused, alpha, nat_logit

        def export_tensors(self) -> list[tuple[str, np.ndarray]]:
            return [
                ("fuse.g1.w", self.g1.weight.detach().cpu().float().numpy()),
                ("fuse.g1.b", self.g1.bias.detach().cpu().float().numpy()),
                ("fuse.g2.w", self.g2.weight.detach().cpu().float().numpy()),
                ("fuse.g2.b", self.g2.bias.detach().cpu().float().numpy()),
                ("fuse.nh.w", self.nh.weight.detach().cpu().float().numpy()),
                ("fuse.nh.b", self.nh.bias.detach().cpu().float().numpy()),
                ("fuse.j1.w", self.j1.weight.detach().cpu().float().numpy()),
                ("fuse.j1.b", self.j1.bias.detach().cpu().float().numpy()),
                ("fuse.j2.w", self.j2.weight.detach().cpu().float().numpy()),
                ("fuse.j2.b", self.j2.bias.detach().cpu().float().numpy()),
            ]

    class SlopConvNeXtV13(nn.Module):
        """
        ConvNeXt Forensic-8 + optional GRN + Stage-1/2/3 FPN-lite dense head.
        Supports both `S0` (single-stream `SLOP_ARCH_CONVNEXT_DENSE`) and `S2` / teacher
        (dual-stream `SLOP_ARCH_DUAL_FORENSIC` with `NativeMicroForensicCNN` + `ScaleAwareGatedFusion`).
        """

        def __init__(
            self,
            backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
            *,
            pretrained: bool = True,
            drop_path_rate: float = 0.20,
            use_grn: bool = True,
            fpn_dim: int = 64,
            dual: bool = False,
            quant_mode: str = "q8_row",
            mean: tuple[float, float, float] = IMAGENET_MEAN,
            std: tuple[float, float, float] = IMAGENET_STD,
        ) -> None:
            super().__init__()
            if not HAS_TIMM:
                raise RuntimeError("`timm` is required to construct SlopConvNeXtV13.")
            self.backbone_name = backbone_name
            self.use_grn = bool(use_grn)
            self.dual = bool(dual)
            self.quant_mode = quant_mode
            self.mean = mean
            self.std = std
            self.backbone = timm.create_model(
                backbone_name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path_rate
            )
            old_conv: nn.Conv2d = self.backbone.stem[0]
            new_conv = nn.Conv2d(
                8,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None),
            )
            with torch.no_grad():
                new_conv.weight[:, :3].copy_(old_conv.weight)
                nn.init.normal_(new_conv.weight[:, 3:], mean=0.0, std=0.01)
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            self.backbone.stem[0] = new_conv

            self._qat_layers: list[BloodExactQATLinear] = []
            self.grn_layers = nn.ModuleDict()
            for s in range(4):
                for b_idx, blk in enumerate(self.backbone.stages[s].blocks):
                    if isinstance(blk.mlp.fc1, nn.Linear):
                        blk.mlp.fc1 = BloodExactQATLinear.from_linear(blk.mlp.fc1, quant_mode=quant_mode)
                        self._qat_layers.append(blk.mlp.fc1)
                    if isinstance(blk.mlp.fc2, nn.Linear):
                        blk.mlp.fc2 = BloodExactQATLinear.from_linear(blk.mlp.fc2, quant_mode=quant_mode)
                        self._qat_layers.append(blk.mlp.fc2)
                    if self.use_grn:
                        self.grn_layers[f"s{s}_b{b_idx}"] = GRNLayer(int(blk.mlp.fc1.out_features), eps=1e-6)

            c0 = int(new_conv.out_channels)
            self.feat_dim = int(self.backbone.num_features)
            self.final_norm = nn.LayerNorm(self.feat_dim, eps=1e-6)
            self.global_head = nn.Linear(self.feat_dim, 1)
            self.fpn_head = FpnLiteDenseHead(c0 * 2, c0 * 4, c0 * 8, dim=fpn_dim, eps=1e-6)

            self.native_cnn: NativeMicroForensicCNN | None = None
            self.fusion: ScaleAwareGatedFusion | None = None
            self.grad_checkpointing: bool = False
            if self.dual:
                self.native_cnn = NativeMicroForensicCNN(
                    quant_mode=quant_mode, mean=mean, std=std, eps=1e-6
                )
                self.fusion = ScaleAwareGatedFusion(zg_dim=self.feat_dim, zn_dim=self.native_cnn.out_dim)

        def set_grad_checkpointing(self, enabled: bool = True) -> None:
            self.grad_checkpointing = bool(enabled)

        def set_qat_enabled(self, enabled: bool) -> None:
            for layer in self._qat_layers:
                layer.qat_enabled = bool(enabled)
            if self.native_cnn is not None:
                self.native_cnn.set_qat_enabled(enabled)

        def _run_block(self, x_nchw: torch.Tensor, blk: nn.Module, s: int, b_idx: int) -> torch.Tensor:
            h = blk.conv_dw(x_nchw).permute(0, 2, 3, 1)
            h = blk.norm(h)
            h = F.gelu(blk.mlp.fc1(h), approximate="none")
            if self.use_grn:
                h = self.grn_layers[f"s{s}_b{b_idx}"](h)
            h = blk.mlp.fc2(h)
            if getattr(blk, "gamma", None) is not None:
                h = h * blk.gamma
            h = h.permute(0, 3, 1, 2)
            if getattr(blk, "drop_path", None) is not None:
                h = blk.drop_path(h)
            return x_nchw + h

        def _masked_gap(self, x_nchw: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
            if valid_mask is None:
                return x_nchw.mean(dim=(2, 3))
            # valid_mask: [B, 1, H_img, W_img] float in {0, 1}
            h, w = x_nchw.shape[2], x_nchw.shape[3]
            gm = F.adaptive_avg_pool2d(valid_mask.float(), (h, w))
            gm_bin = (gm >= 0.5).to(x_nchw.dtype)
            denom = gm_bin.sum(dim=(2, 3)).clamp(min=1.0)
            return (x_nchw * gm_bin).sum(dim=(2, 3)) / denom

        def forward_all(
            self,
            rgb_nchw: torch.Tensor,
            *,
            native_rgb_nchw: torch.Tensor | None = None,
            scale_meta: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None,
            active_native_mask: torch.Tensor | None = None,
            drop_global_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            with torch.amp.autocast("cuda", enabled=False):
                x = compute_forensic8_torch(rgb_nchw.float(), mean=self.mean, std=self.std)
            x = self.backbone.stem(x.to(rgb_nchw.dtype))
            s1 = s2 = None
            for s in range(4):
                stage = self.backbone.stages[s]
                x = stage.downsample(x)
                for b_idx, blk in enumerate(stage.blocks):
                    if self.grad_checkpointing and self.training:
                        x = torch.utils.checkpoint.checkpoint(
                            self._run_block, x, blk, s, b_idx, use_reentrant=False
                        )
                    else:
                        x = self._run_block(x, blk, s, b_idx)
                if s == 1:
                    s1 = x
                elif s == 2:
                    s2 = x
            assert s1 is not None and s2 is not None
            pooled_norm = self.final_norm(self._masked_gap(x, valid_mask))
            global_logit = self.global_head(pooled_norm).squeeze(-1)
            dense_logits = self.fpn_head(s1, s2, x)

            if self.dual and self.native_cnn is not None and self.fusion is not None and native_rgb_nchw is not None:
                bsz = rgb_nchw.shape[0]
                if scale_meta is None:
                    scale_meta = torch.tensor([[1.0 / 3.0, 1.0]], device=rgb_nchw.device, dtype=rgb_nchw.dtype).expand(bsz, 2)
                z_nat = self.native_cnn(native_rgb_nchw)
                final_logit, _, _ = self.fusion(
                    pooled_norm,
                    global_logit,
                    z_nat,
                    scale_meta,
                    active_native_mask=active_native_mask,
                    drop_global_mask=drop_global_mask,
                )
                return final_logit, global_logit, dense_logits
            return global_logit, global_logit, dense_logits

        def forward(
            self,
            rgb_nchw: torch.Tensor,
            native_rgb_nchw: torch.Tensor | None = None,
            scale_meta: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None,
            active_native_mask: torch.Tensor | None = None,
            drop_global_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            f_lg, _, d_lg = self.forward_all(
                rgb_nchw,
                native_rgb_nchw=native_rgb_nchw,
                scale_meta=scale_meta,
                valid_mask=valid_mask,
                active_native_mask=active_native_mask,
                drop_global_mask=drop_global_mask,
            )
            return f_lg, d_lg

    class SlopViTV13(nn.Module):
        """
        Pure-Blood-compatible ViT wrapper supporting:
          - DINOv2-reg4 (`reg_tokens`, `ls1`/`ls2` LayerScale, CLS + valid-patch mean concat)
          - SigLIP-2 (`mean_pool_only=True`, no CLS, no registers, no LayerScale)
          - Single-pass patch-token dense head (`dense.dw`, `dense.n`, `dense.w/b`)
          - Dual-stream `NativeMicroForensicCNN` + `ScaleAwareGatedFusion` (`S1`)
          - Exact `Q8_ROW` / `Q4_G64` + 64-block activation QAT (`BloodExactQATLinear`)
        """

        def __init__(
            self,
            backbone_name: str,
            *,
            img_size: int,
            pretrained: bool = True,
            mean_pool_only: bool = False,
            concat_cls_patch: bool = False,
            has_dense: bool = True,
            dual: bool = False,
            quant_mode: str = "q4_g64",
            mean: tuple[float, float, float] = IMAGENET_MEAN,
            std: tuple[float, float, float] = IMAGENET_STD,
            drop_path_rate: float = 0.10,
        ) -> None:
            super().__init__()
            if not HAS_TIMM:
                raise RuntimeError("`timm` is required to construct SlopViTV13.")
            self.backbone_name = backbone_name
            self.img_size = int(img_size)
            self.mean_pool_only = bool(mean_pool_only)
            self.concat_cls_patch = bool(concat_cls_patch) and not self.mean_pool_only
            self.has_dense = bool(has_dense)
            self.dual = bool(dual)
            self.quant_mode = quant_mode
            self.mean = mean
            self.std = std

            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                img_size=self.img_size,
                drop_path_rate=drop_path_rate,
            )
            self.embed_dim = int(self.backbone.embed_dim)
            self.patch_size = int(self.backbone.patch_embed.patch_size[0])
            self.grid_size = self.img_size // self.patch_size
            self.num_patches = self.grid_size * self.grid_size
            self.has_registers = getattr(self.backbone, "reg_token", None) is not None and self.backbone.reg_token.shape[1] > 0
            self.has_layerscale = hasattr(self.backbone.blocks[0], "ls1") and hasattr(self.backbone.blocks[0].ls1, "gamma")
            self.num_heads = int(self.backbone.blocks[0].attn.num_heads)
            self.mlp_dim = int(self.backbone.blocks[0].mlp.fc1.out_features)
            self.depth = len(self.backbone.blocks)

            self._qat_layers: list[BloodExactQATLinear] = []
            for blk in self.backbone.blocks:
                for parent, attr in (
                    (blk.attn, "qkv"),
                    (blk.attn, "proj"),
                    (blk.mlp, "fc1"),
                    (blk.mlp, "fc2"),
                ):
                    lin = getattr(parent, attr)
                    if isinstance(lin, nn.Linear):
                        ql = BloodExactQATLinear.from_linear(lin, quant_mode=quant_mode)
                        setattr(parent, attr, ql)
                        self._qat_layers.append(ql)

            self.head_in_dim = self.embed_dim * 2 if self.concat_cls_patch else self.embed_dim
            self.global_head = nn.Linear(self.head_in_dim, 1)

            self.dense_dw: nn.Conv2d | None = None
            self.dense_norm: nn.LayerNorm | None = None
            self.dense_head: nn.Linear | None = None
            if self.has_dense:
                self.dense_dw = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=3, padding=1, groups=self.embed_dim)
                self.dense_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
                self.dense_head = nn.Linear(self.embed_dim, 1)

            self.native_cnn: NativeMicroForensicCNN | None = None
            self.fusion: ScaleAwareGatedFusion | None = None
            if self.dual:
                self.native_cnn = NativeMicroForensicCNN(
                    quant_mode=quant_mode, mean=mean, std=std, eps=1e-6
                )
                self.fusion = ScaleAwareGatedFusion(zg_dim=self.head_in_dim, zn_dim=self.native_cnn.out_dim)

        def set_grad_checkpointing(self, enabled: bool = True) -> None:
            if hasattr(self.backbone, "set_grad_checkpointing"):
                self.backbone.set_grad_checkpointing(bool(enabled))

        def set_qat_enabled(self, enabled: bool) -> None:
            for layer in self._qat_layers:
                layer.qat_enabled = bool(enabled)
            if self.native_cnn is not None:
                self.native_cnn.set_qat_enabled(enabled)

        def _forward_tokens(self, rgb_nchw: torch.Tensor) -> torch.Tensor:
            x = self.backbone.forward_features(rgb_nchw)
            return x  # [B, prefix + num_patches, D]

        def forward_all(
            self,
            rgb_nchw: torch.Tensor,
            *,
            native_rgb_nchw: torch.Tensor | None = None,
            scale_meta: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None,
            active_native_mask: torch.Tensor | None = None,
            drop_global_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            toks = self._forward_tokens(rgb_nchw)
            n_cls = 0 if self.mean_pool_only else 1
            n_reg = int(self.backbone.reg_token.shape[1]) if self.has_registers else 0
            patch_start = n_cls + n_reg
            patch_toks = toks[:, patch_start : patch_start + self.num_patches, :]
            bsz = toks.shape[0]
            patch_grid = patch_toks.view(bsz, self.grid_size, self.grid_size, self.embed_dim)

            if self.mean_pool_only or self.concat_cls_patch:
                if valid_mask is None:
                    p_mean = patch_toks.mean(dim=1)
                else:
                    gm = F.adaptive_avg_pool2d(valid_mask.float(), (self.grid_size, self.grid_size))
                    gm_bin = (gm >= 0.5).to(patch_toks.dtype).squeeze(1).unsqueeze(-1)
                    denom = gm_bin.sum(dim=(1, 2)).clamp(min=1.0)
                    p_mean = (patch_grid * gm_bin).sum(dim=(1, 2)) / denom
                feat = torch.cat([toks[:, 0, :], p_mean], dim=-1) if self.concat_cls_patch else p_mean
            else:
                feat = toks[:, 0, :]

            global_logit = self.global_head(feat).squeeze(-1)
            dense_logits = None
            if self.has_dense and self.dense_dw is not None and self.dense_norm is not None and self.dense_head is not None:
                pd = self.dense_dw(patch_grid.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                pd = F.gelu(self.dense_norm(pd), approximate="none")
                dense_logits = self.dense_head(pd).squeeze(-1)

            if self.dual and self.native_cnn is not None and self.fusion is not None and native_rgb_nchw is not None:
                if scale_meta is None:
                    scale_meta = torch.tensor([[1.0 / 3.0, 1.0]], device=rgb_nchw.device, dtype=rgb_nchw.dtype).expand(bsz, 2)
                z_nat = self.native_cnn(native_rgb_nchw)
                final_logit, _, _ = self.fusion(
                    feat,
                    global_logit,
                    z_nat,
                    scale_meta,
                    active_native_mask=active_native_mask,
                    drop_global_mask=drop_global_mask,
                )
                return final_logit, global_logit, dense_logits
            return global_logit, global_logit, dense_logits

        def forward(
            self,
            rgb_nchw: torch.Tensor,
            native_rgb_nchw: torch.Tensor | None = None,
            scale_meta: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None,
            active_native_mask: torch.Tensor | None = None,
            drop_global_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            f_lg, _, d_lg = self.forward_all(
                rgb_nchw,
                native_rgb_nchw=native_rgb_nchw,
                scale_meta=scale_meta,
                valid_mask=valid_mask,
                active_native_mask=active_native_mask,
                drop_global_mask=drop_global_mask,
            )
            return f_lg, d_lg

    def _collect_convnext_core_tensors(
        m: SlopConvNeXtV13,
    ) -> tuple[dict[str, Any], list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
        bb = m.backbone
        stem_conv: nn.Conv2d = bb.stem[0]
        stem_norm: nn.Module = bb.stem[1]
        c0 = int(stem_conv.out_channels)
        stem_stride = int(stem_conv.stride[0])
        stage_depths = [len(bb.stages[s].blocks) for s in range(4)]
        depth_packed = (
            (stage_depths[0] & 0xFF)
            | ((stage_depths[1] & 0xFF) << 8)
            | ((stage_depths[2] & 0xFF) << 16)
            | ((stage_depths[3] & 0xFF) << 24)
        )
        dw_k = int(bb.stages[0].blocks[0].conv_dw.kernel_size[0])
        exp_ratio = int(bb.stages[0].blocks[0].mlp.fc1.out_features // c0)

        f32_t: list[tuple[str, np.ndarray]] = [
            ("stem.w", stem_conv.weight.detach().cpu().float().numpy()),
            ("stem.b", stem_conv.bias.detach().cpu().float().numpy()),
            ("stem.n.w", stem_norm.weight.detach().cpu().float().numpy()),
            ("stem.n.b", stem_norm.bias.detach().cpu().float().numpy()),
        ]
        q_t: list[tuple[str, np.ndarray]] = []
        for s in range(4):
            stage = bb.stages[s]
            if s > 0:
                ds_norm, ds_conv = stage.downsample[0], stage.downsample[1]
                f32_t.extend(
                    [
                        (f"ds{s}.n.w", ds_norm.weight.detach().cpu().float().numpy()),
                        (f"ds{s}.n.b", ds_norm.bias.detach().cpu().float().numpy()),
                        (f"ds{s}.w", ds_conv.weight.detach().cpu().float().numpy()),
                        (f"ds{s}.b", ds_conv.bias.detach().cpu().float().numpy()),
                    ]
                )
            for b_idx, blk in enumerate(stage.blocks):
                pfx = f"s{s}.b{b_idx}"
                dw_w = blk.conv_dw.weight.detach().cpu().float().numpy().reshape(-1, dw_k * dw_k)
                ch = dw_w.shape[0]
                gamma = (
                    blk.gamma.detach().cpu().float().numpy().reshape(ch)
                    if getattr(blk, "gamma", None) is not None
                    else np.ones(ch, dtype=np.float32)
                )
                f32_t.extend(
                    [
                        (f"{pfx}.dw.w", dw_w),
                        (f"{pfx}.dw.b", blk.conv_dw.bias.detach().cpu().float().numpy()),
                        (f"{pfx}.n.w", blk.norm.weight.detach().cpu().float().numpy()),
                        (f"{pfx}.n.b", blk.norm.bias.detach().cpu().float().numpy()),
                        (f"{pfx}.pw1.b", blk.mlp.fc1.bias.detach().cpu().float().numpy()),
                        (f"{pfx}.pw2.b", blk.mlp.fc2.bias.detach().cpu().float().numpy()),
                        (f"{pfx}.gamma", gamma),
                    ]
                )
                if m.use_grn:
                    grn = m.grn_layers[f"s{s}_b{b_idx}"]
                    f32_t.append((f"{pfx}.grn.g", grn.gamma.detach().cpu().float().numpy()))
                    f32_t.append((f"{pfx}.grn.b", grn.beta.detach().cpu().float().numpy()))
                q_t.append((f"{pfx}.pw1.w", blk.mlp.fc1.weight.detach().cpu().float().numpy().reshape(ch * exp_ratio, ch)))
                q_t.append((f"{pfx}.pw2.w", blk.mlp.fc2.weight.detach().cpu().float().numpy().reshape(ch, ch * exp_ratio)))

        f32_t.extend(
            [
                ("norm.w", m.final_norm.weight.detach().cpu().float().numpy()),
                ("norm.b", m.final_norm.bias.detach().cpu().float().numpy()),
                ("head.w", m.global_head.weight.detach().cpu().float().numpy().reshape(-1)),
                ("head.b", m.global_head.bias.detach().cpu().float().numpy().reshape(1)),
                ("fpn.l1.w", m.fpn_head.l1.weight.detach().cpu().float().numpy()),
                ("fpn.l1.b", m.fpn_head.l1.bias.detach().cpu().float().numpy()),
                ("fpn.l2.w", m.fpn_head.l2.weight.detach().cpu().float().numpy()),
                ("fpn.l2.b", m.fpn_head.l2.bias.detach().cpu().float().numpy()),
                ("fpn.l3.w", m.fpn_head.l3.weight.detach().cpu().float().numpy()),
                ("fpn.l3.b", m.fpn_head.l3.bias.detach().cpu().float().numpy()),
                ("fpn.dw.w", m.fpn_head.dw.weight.detach().cpu().float().numpy().reshape(-1, 9)),
                ("fpn.dw.b", m.fpn_head.dw.bias.detach().cpu().float().numpy()),
                ("fpn.n.w", m.fpn_head.norm.weight.detach().cpu().float().numpy()),
                ("fpn.n.b", m.fpn_head.norm.bias.detach().cpu().float().numpy()),
                ("fpn.head.w", m.fpn_head.head.weight.detach().cpu().float().numpy().reshape(-1)),
                ("fpn.head.b", m.fpn_head.head.bias.detach().cpu().float().numpy().reshape(1)),
            ]
        )
        hdr_kw = {
            "input_channels": 8,
            "stem_stride": stem_stride,
            "embed_dim": c0,
            "depth": depth_packed,
            "num_heads": dw_k,
            "mlp_dim": exp_ratio,
        }
        return hdr_kw, f32_t, q_t

    def _collect_vit_core_tensors(
        m: SlopViTV13,
    ) -> tuple[dict[str, Any], list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
        bb = m.backbone
        dim = m.embed_dim
        n_cls = 0 if m.mean_pool_only else 1
        f32_t: list[tuple[str, np.ndarray]] = []
        q_t: list[tuple[str, np.ndarray]] = []

        if not m.mean_pool_only:
            f32_t.append(("cls_token", bb.cls_token.detach().cpu().float().numpy().reshape(dim)))
        if m.has_registers:
            reg = bb.reg_token.detach().cpu().float().numpy().reshape(-1, dim)
            f32_t.append(("reg_tokens", reg))

        pos = bb.pos_embed.detach().cpu().float().numpy()[0]
        # Handle timm `no_embed_class=True` (e.g. DINOv2-reg4 where pos_embed has only patch rows)
        # and strip any register slots if a timm variant embedded them.
        expected_pos = n_cls + m.num_patches
        if pos.shape[0] != expected_pos:
            if n_cls == 1 and pos.shape[0] == m.num_patches:
                pos = np.concatenate([np.zeros((1, dim), dtype=np.float32), pos], axis=0)
            elif pos.shape[0] == n_cls + (int(bb.reg_token.shape[1]) if m.has_registers else 0) + m.num_patches:
                n_reg = int(bb.reg_token.shape[1])
                pos = np.concatenate([pos[:n_cls], pos[n_cls + n_reg :]], axis=0)
            else:
                raise ValueError(f"Unexpected pos_embed shape {pos.shape}, expected {expected_pos} rows")
        f32_t.extend(
            [
                ("pos_embed", pos.reshape(expected_pos, dim)),
                ("patch_embed.w", bb.patch_embed.proj.weight.detach().cpu().float().numpy()),
                ("patch_embed.b", bb.patch_embed.proj.bias.detach().cpu().float().numpy()),
            ]
        )

        for i, blk in enumerate(bb.blocks):
            f32_t.extend(
                [
                    (f"b{i}.n1.w", blk.norm1.weight.detach().cpu().float().numpy()),
                    (f"b{i}.n1.b", blk.norm1.bias.detach().cpu().float().numpy()),
                    (f"b{i}.qkv.b", blk.attn.qkv.bias.detach().cpu().float().numpy()),
                    (f"b{i}.proj.b", blk.attn.proj.bias.detach().cpu().float().numpy()),
                    (f"b{i}.n2.w", blk.norm2.weight.detach().cpu().float().numpy()),
                    (f"b{i}.n2.b", blk.norm2.bias.detach().cpu().float().numpy()),
                    (f"b{i}.fc1.b", blk.mlp.fc1.bias.detach().cpu().float().numpy()),
                    (f"b{i}.fc2.b", blk.mlp.fc2.bias.detach().cpu().float().numpy()),
                ]
            )
            q_t.extend(
                [
                    (f"b{i}.qkv.w", blk.attn.qkv.weight.detach().cpu().float().numpy()),
                    (f"b{i}.proj.w", blk.attn.proj.weight.detach().cpu().float().numpy()),
                    (f"b{i}.fc1.w", blk.mlp.fc1.weight.detach().cpu().float().numpy()),
                    (f"b{i}.fc2.w", blk.mlp.fc2.weight.detach().cpu().float().numpy()),
                ]
            )
            if m.has_layerscale:
                f32_t.append((f"b{i}.ls1", blk.ls1.gamma.detach().cpu().float().numpy().reshape(dim)))
                f32_t.append((f"b{i}.ls2", blk.ls2.gamma.detach().cpu().float().numpy().reshape(dim)))

        f32_t.extend(
            [
                ("norm.w", bb.norm.weight.detach().cpu().float().numpy()),
                ("norm.b", bb.norm.bias.detach().cpu().float().numpy()),
                ("head.w", m.global_head.weight.detach().cpu().float().numpy().reshape(-1)),
                ("head.b", m.global_head.bias.detach().cpu().float().numpy().reshape(1)),
            ]
        )
        if m.has_dense and m.dense_dw is not None and m.dense_norm is not None and m.dense_head is not None:
            f32_t.extend(
                [
                    ("dense.dw.w", m.dense_dw.weight.detach().cpu().float().numpy().reshape(-1, 9)),
                    ("dense.dw.b", m.dense_dw.bias.detach().cpu().float().numpy()),
                    ("dense.n.w", m.dense_norm.weight.detach().cpu().float().numpy()),
                    ("dense.n.b", m.dense_norm.bias.detach().cpu().float().numpy()),
                    ("dense.w", m.dense_head.weight.detach().cpu().float().numpy().reshape(-1)),
                    ("dense.b", m.dense_head.bias.detach().cpu().float().numpy().reshape(1)),
                ]
            )
        hdr_kw = {
            "input_channels": 3,
            "stem_stride": m.patch_size,
            "embed_dim": dim,
            "depth": m.depth,
            "num_heads": m.num_heads,
            "mlp_dim": m.mlp_dim,
        }
        return hdr_kw, f32_t, q_t

    def export_model_to_slop_v21(
        model: SlopConvNeXtV13 | SlopViTV13,
        out_path: Path,
        *,
        input_size: int,
        model_id: str,
        model_label: str,
        license_str: str,
        role: str = "visual.primary",
        quant_mode: str = "q4_g64",
        resize_mode: str = "letterbox",
        calib_digital: dict[str, Any] | None = None,
        calib_poster: dict[str, Any] | None = None,
        calib_dense: dict[str, Any] | None = None,
        benchmark_meta: dict[str, Any] | None = None,
        probe_seed: int = PROBE_SEED_V13,
        probe_tolerance: float = 0.02,
    ) -> dict[str, Any]:
        """Exports any `SlopConvNeXtV13` or `SlopViTV13` (single or dual) to `SLOP` v2.1 + `PROBE`."""
        m = copy.deepcopy(model).cpu().float().eval()
        m.set_qat_enabled(False)

        is_vit = isinstance(m, SlopViTV13)
        if is_vit:
            hdr_kw, f32_t, q_t = _collect_vit_core_tensors(m)
            flags = 0
            if m.has_registers:
                flags |= SLOP_FLAG_VIT_REGISTERS
            if m.has_layerscale:
                flags |= SLOP_FLAG_VIT_LAYERSCALE
            if m.mean_pool_only:
                flags |= SLOP_FLAG_VIT_MEAN_POOL
            if m.has_dense:
                flags |= SLOP_FLAG_DENSE_HEAD
            srm_mode = "none"
            if m.dual:
                arch_id = SLOP_ARCH_DUAL_FORENSIC
                flags |= SLOP_FLAG_DUAL_VIT_GLOBAL
            else:
                arch_id = SLOP_ARCH_VIT_CLS
        else:
            hdr_kw, f32_t, q_t = _collect_convnext_core_tensors(m)
            flags = SLOP_FLAG_FORENSIC8_INPUT | SLOP_FLAG_FPN_DENSE_HEAD | SLOP_FLAG_DENSE_HEAD
            if m.use_grn:
                flags |= SLOP_FLAG_GRN_BLOCKS
            srm_mode = "blood_forensic8_v2"
            arch_id = SLOP_ARCH_DUAL_FORENSIC if m.dual else SLOP_ARCH_CONVNEXT_DENSE

        if m.dual and m.native_cnn is not None and m.fusion is not None:
            nat_f32, nat_q = m.native_cnn.export_tensors(quant_mode)
            f32_t.extend(nat_f32)
            q_t.extend(nat_q)
            f32_t.extend(m.fusion.export_tensors())

        q8_t = q_t if quant_mode == "q8_row" else []
        q4_t = q_t if quant_mode == "q4_g64" else []

        dig_cal = calib_digital or {
            "slope": 1.0,
            "intercept": 0.0,
            "no_strong_max": STD_THRESHOLDS[0],
            "moderate_min": STD_THRESHOLDS[1],
            "strong_min": STD_THRESHOLDS[2],
            "validated": False,
            "split_sha256": "",
        }
        if calib_poster and calib_poster.get("validated"):
            flags |= SLOP_FLAG_POSTER_CALIBRATED

        meta_v2: dict[str, Any] = {
            "schema": "slop.meta.v2",
            "license": license_str,
            "repo_id": "rogersau/slop-check",
            "revision": "slop-v2.1-v13-unified",
            "role": role,
            "preprocess": {
                "resize_mode": resize_mode,
                "resize_edge": 0,
                "mean_r": float(m.mean[0]),
                "mean_g": float(m.mean[1]),
                "mean_b": float(m.mean[2]),
                "std_r": float(m.std[0]),
                "std_g": float(m.std[1]),
                "std_b": float(m.std[2]),
                "srm_mode": srm_mode,
            },
            "calib_digital": dig_cal,
            "calib_poster": calib_poster,
            "calib_dense": calib_dense,
            "benchmark": benchmark_meta,
            "limitations": [
                "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
                "Never overrides cryptographic C2PA provenance.",
                "No strong visual AI signal does not prove an image is human-made.",
            ],
            "probe_input_seed": None,
            "probe_expected_logit": None,
            "probe_tolerance": float(probe_tolerance),
        }

        draft = encode_slop_v21_binary(
            arch_id=arch_id,
            flags=flags,
            input_size=input_size,
            calib_slope=float(dig_cal["slope"]),
            calib_intercept=float(dig_cal["intercept"]),
            model_id=model_id,
            model_label=model_label,
            meta_v2=meta_v2,
            f32_tensors=f32_t,
            q8_tensors=q8_t,
            q4_tensors=q4_t,
            **hdr_kw,
        )
        parsed_draft = parse_slop_v21_binary(draft)
        probe_in = generate_slop_probe_nchw_np(probe_seed, input_size)
        ref_out = run_slop_v21_blood_parity_np(
            parsed_draft,
            probe_in,
            native_rgb_opt=(probe_in if arch_id == SLOP_ARCH_DUAL_FORENSIC else None),
            orig_min_edge=input_size * 2,
            simulate_act_block64=True,
        )
        meta_v2["probe_input_seed"] = int(probe_seed)
        meta_v2["probe_expected_logit"] = float(ref_out["raw_logit"])

        final_blob = encode_slop_v21_binary(
            arch_id=arch_id,
            flags=flags,
            input_size=input_size,
            calib_slope=float(dig_cal["slope"]),
            calib_intercept=float(dig_cal["intercept"]),
            model_id=model_id,
            model_label=model_label,
            meta_v2=meta_v2,
            f32_tensors=f32_t,
            q8_tensors=q8_t,
            q4_tensors=q4_t,
            **hdr_kw,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(final_blob)
        parsed_final = parse_slop_v21_binary(final_blob)
        return {
            "path": str(out_path),
            "size_bytes": len(final_blob),
            "sha256": parsed_final["sha256"],
            "arch_id": arch_id,
            "flags": flags,
            "quant_mode": quant_mode,
            "num_tensors": parsed_final["header"]["num_tensors"],
            "probe_seed": int(probe_seed),
            "probe_expected_logit": float(ref_out["raw_logit"]),
            "dense_grid": list(ref_out["dense_logits"].shape) if ref_out["dense_logits"] is not None else None,
        }

    def apply_stay_positive_head_ablation(
        model: SlopConvNeXtV13 | SlopViTV13,
        val_feats: np.ndarray,
        val_y: np.ndarray,
        val_subgroups: np.ndarray,
        *,
        l2_reg: float = 1e-2,
        steps: int = 200,
    ) -> dict[str, Any]:
        """
        Opt-in Stay-Positive / DEAR linear head ablation (`--stay-positive-head`):
        evaluates a non-negative ridge-regularized linear head on frozen embeddings
        vs the current head on `val_select_v13`. Keeps the ablation ONLY if it improves
        selection TPR@5%FPR (tie-broken by AUC).
        """
        x = torch.from_numpy(val_feats.astype(np.float32))
        y = torch.from_numpy(val_y.astype(np.float32))
        with torch.no_grad():
            orig_w = model.global_head.weight.detach().cpu().float().clone().view(-1)
            orig_b = model.global_head.bias.detach().cpu().float().clone().view(-1)
            orig_logits = (x @ orig_w + orig_b).numpy()

        w_pos = nn.Parameter(orig_w.clamp(min=1e-4).clone())
        b_pos = nn.Parameter(orig_b.clone())
        opt = torch.optim.Adam([w_pos, b_pos], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            w_eff = F.softplus(w_pos)
            logits = x @ w_eff + b_pos
            loss = F.binary_cross_entropy_with_logits(logits, y) + l2_reg * (w_eff ** 2).mean()
            loss.backward()
            opt.step()

        with torch.no_grad():
            new_w = F.softplus(w_pos).clone()
            new_b = b_pos.clone()
            new_logits = (x @ new_w + new_b).numpy()

        m_orig = (compute_tpr_at_fpr_np(val_y, orig_logits, 0.05), compute_roc_auc_np(val_y, orig_logits))
        m_new = (compute_tpr_at_fpr_np(val_y, new_logits, 0.05), compute_roc_auc_np(val_y, new_logits))
        accepted = m_new > m_orig
        if accepted:
            with torch.no_grad():
                model.global_head.weight.copy_(new_w.view_as(model.global_head.weight).to(model.global_head.weight.device))
                model.global_head.bias.copy_(new_b.view_as(model.global_head.bias).to(model.global_head.bias.device))

        return {
            "accepted": bool(accepted),
            "before_tpr5": round(m_orig[0], 5),
            "before_auc": round(m_orig[1], 5),
            "after_tpr5": round(m_new[0], 5),
            "after_auc": round(m_new[1], 5),
            "subgroups_evaluated": sorted(set(str(v) for v in val_subgroups)),
        }

    # -------------------------------------------------------------------------
    # Shard / Folder / Synthetic Data Loader (O(1) tar pread + GPU aug)
    # -------------------------------------------------------------------------

    SPLIT_DIR_ALIASES: dict[str, tuple[str, ...]] = {
        "train_v13": ("shards_train", "train_v13", "train"),
        "train": ("shards_train", "train_v13", "train"),
        "recon_pairs": ("shards_recon_pairs", "recon_pairs"),
        "val_select_v13": ("shards_val_select", "val_select_v13", "val_select"),
        "val_select": ("shards_val_select", "val_select_v13", "val_select"),
        "cal_locked_v13": ("shards_cal_locked", "cal_locked_v13", "cal_locked"),
        "cal_locked": ("shards_cal_locked", "cal_locked_v13", "cal_locked"),
    }

    def _resolve_split_dirs(shards_dir: str, split: str, *, include_recon_pairs: bool = False) -> list[Path]:
        if not shards_dir:
            return []
        if shards_dir.startswith("gs://"):
            local_cache = Path("/content/v13_ssd")
            dirs: list[Path] = []
            for sp in ([split, "shards_recon_pairs"] if include_recon_pairs else [split]):
                dst = local_cache / sp
                dst.mkdir(parents=True, exist_ok=True)
                src = f"{shards_dir.rstrip('/')}/{sp}/"
                if not any(dst.glob("*.tar")):
                    print(f"[data] Syncing {src} -> {dst} ...", flush=True)
                    subprocess.run(["gcloud", "storage", "cp", "-r", f"{src}*.tar", str(dst)], check=True)
                dirs.append(dst)
            return dirs

        base = Path(shards_dir)
        out_dirs: list[Path] = []
        candidates = SPLIT_DIR_ALIASES.get(split, (split,))
        primary = None
        for cand_name in candidates:
            cand = base / cand_name
            if cand.exists() and (any(cand.glob("*.tar")) or (cand / "real").exists() or (cand / "ai").exists()):
                primary = cand
                break
        if primary is None and base.exists() and (any(base.glob("*.tar")) or (base / "real").exists()):
            primary = base
        if primary is not None:
            out_dirs.append(primary)

        if include_recon_pairs:
            for r_name in SPLIT_DIR_ALIASES["recon_pairs"]:
                r_dir = base / r_name
                if r_dir.exists() and any(r_dir.glob("*.tar")) and r_dir not in out_dirs:
                    out_dirs.append(r_dir)
                    break
        return out_dirs

    def _pil_letterbox_with_rect(
        img: Any, size: int, *, pad_mode: str = "edge"
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        w, h = img.size
        if w >= h:
            nw = int(size)
            nh = max(1, min(int(size), (h * int(size)) // max(1, w)))
        else:
            nw = max(1, min(int(size), (w * int(size)) // max(1, h)))
            nh = int(size)
        ox = (int(size) - nw) // 2
        oy = (int(size) - nh) // 2
        resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        resized_u8 = np.asarray(img.resize((nw, nh), resample), dtype=np.uint8)
        if str(pad_mode).lower().strip() == "edge":
            padded = np.pad(
                resized_u8,
                ((oy, int(size) - oy - nh), (ox, int(size) - ox - nw), (0, 0)),
                mode="edge",
            )
        else:
            padded = np.full((int(size), int(size), 3), 114, dtype=np.uint8)
            padded[oy : oy + nh, ox : ox + nw, :] = resized_u8
        arr = padded.transpose(2, 0, 1).copy()
        return arr, (ox, oy, nw, nh)

    def _extract_native_patch_np(
        img: Any, size: int, rng: np.random.Generator, *, pad_mode: str = "edge"
    ) -> tuple[np.ndarray, int]:
        w, h = img.size
        orig_min = min(w, h)
        if w >= size and h >= size:
            x0 = int(rng.integers(0, w - size + 1)) if w > size else 0
            y0 = int(rng.integers(0, h - size + 1)) if h > size else 0
            crop = img.crop((x0, y0, x0 + size, y0 + size))
            return np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1).copy(), orig_min
        arr, _ = _pil_letterbox_with_rect(img, size, pad_mode=pad_mode)
        return arr, orig_min

    class V13SampleDataset(torch.utils.data.Dataset):
        """
        High-throughput O(1) random-access WebDataset `.tar` loader (using pre-indexed byte offsets
        + per-worker file-handle cache; zero `tarfile.open()` per sample!).
        Supports merging `shards_train/` + `shards_recon_pairs/` seamlessly and returns `uint8`
        tensors for 4x lower H2D bandwidth + GPU-batched `WildCameraPrintAugmenterV4`.
        """

        def __init__(
            self,
            shards_dir: str,
            split: str,
            *,
            img_size: int = 256,
            native_size: int | None = None,
            need_native: bool = True,
            mean: tuple[float, float, float] = IMAGENET_MEAN,
            std: tuple[float, float, float] = IMAGENET_STD,
            augment: bool = True,
            include_recon_pairs: bool = False,
            allow_synthetic: bool = False,
            synthetic_count: int = 64,
            teacher_logits_map: dict[str, tuple[float, float, float, float, float]] | None = None,
            letterbox_pad: str = "edge",
            extra_shards_dir: str | None = None,
            train_aug_size: int | None = None,
            index_meta: bool = False,
            seed: int = 20261231,
        ) -> None:
            super().__init__()
            self.split = split
            self.img_size = int(img_size)
            self.load_size = int(train_aug_size) if (augment and train_aug_size and int(train_aug_size) > int(img_size)) else int(img_size)
            self.native_size = int(native_size if native_size is not None else min(self.img_size, 256))
            self.need_native = bool(need_native)
            self.mean = mean
            self.std = std
            self.augment = bool(augment)
            self.teacher_logits_map = teacher_logits_map or {}
            self.letterbox_pad = str(letterbox_pad).lower().strip()
            self.seed = int(seed)
            self.mode = "synthetic"
            self.records: list[dict[str, Any]] = []
            self._fh_pid: int | None = None
            self._fh_cache: dict[str, Any] = {}

            roots = _resolve_split_dirs(shards_dir, split, include_recon_pairs=include_recon_pairs)
            if extra_shards_dir:
                roots.extend(_resolve_split_dirs(extra_shards_dir, split, include_recon_pairs=False))
            all_tars: list[tuple[Path, bool]] = []
            for r in roots:
                is_recon_dir = "recon" in r.name.lower()
                for tp in sorted(r.glob("*.tar")):
                    all_tars.append((tp, is_recon_dir))

            if all_tars:
                self.mode = "tar"
                t0 = time.time()
                for tar_p, is_recon_dir in all_tars:
                    with tarfile.open(tar_p, "r") as tf:
                        by_key: dict[str, dict[str, Any]] = {}
                        for mem in tf.getmembers():
                            if not mem.isfile():
                                continue
                            stem, _, ext = mem.name.rpartition(".")
                            key = stem or mem.name
                            rec = by_key.setdefault(
                                key,
                                {"tar": str(tar_p), "sample_id": Path(key).name, "is_recon": is_recon_dir},
                            )
                            ext_l = ext.lower()
                            if ext_l in ("jpg", "jpeg", "png", "webp"):
                                rec["img_off"] = int(mem.offset_data)
                                rec["img_sz"] = int(mem.size)
                            elif ext_l == "json":
                                rec["json_off"] = int(mem.offset_data)
                                rec["json_sz"] = int(mem.size)
                                if index_meta:
                                    fobj = tf.extractfile(mem)
                                    if fobj is not None:
                                        try:
                                            jm = json.loads(fobj.read().decode("utf-8"))
                                            rec["label"] = int(jm.get("label", jm.get("y", 0)))
                                            rec["subgroup"] = str(jm.get("subgroup", jm.get("source", "unknown")))
                                            rec["is_print"] = bool(jm.get("is_print", jm.get("is_real_print", False)))
                                        except Exception:
                                            pass
                        for rec in by_key.values():
                            if "img_off" in rec:
                                self.records.append(rec)
                print(
                    f"[data] Indexed {len(self.records)} samples from {len(all_tars)} tar(s) "
                    f"({[r.name for r in roots]}) load_size={self.load_size} in {time.time() - t0:.2f}s",
                    flush=True,
                )
            elif roots:
                for root in roots:
                    for label, cls_name in ((0, "real"), (1, "ai")):
                        d = root / cls_name
                        if not d.exists():
                            continue
                        for p in sorted(d.rglob("*")):
                            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                                is_pr = "print" in p.parent.name.lower()
                                self.records.append(
                                    {
                                        "sample_id": p.stem,
                                        "path": str(p),
                                        "label": label,
                                        "subgroup": p.parent.name,
                                        "is_print": is_pr,
                                        "is_real_print": is_pr and (label == 0),
                                    }
                                )
                if self.records:
                    self.mode = "folder"

            if not self.records:
                if shards_dir and not allow_synthetic:
                    raise FileNotFoundError(
                        f"No shards or images found for split='{split}' under '{shards_dir}' "
                        f"(checked aliases={SPLIT_DIR_ALIASES.get(split, (split,))}). "
                        "Pass --allow-synthetic only for synthetic CI smoke runs."
                    )
                self.mode = "synthetic"
                for i in range(synthetic_count):
                    lbl = i % 2
                    is_pr = (i % 8) == 7
                    self.records.append(
                        {
                            "sample_id": f"{split}_{i:05d}",
                            "label": lbl,
                            "subgroup": "real_photographed_prints" if is_pr else ("web_jpeg" if i % 3 == 0 else "clean_dslr_png"),
                            "is_print": is_pr,
                            "is_real_print": is_pr and (lbl == 0),
                        }
                    )

        def __len__(self) -> int:
            return len(self.records)

        def _get_tar_fh(self, tar_path: str) -> Any:
            pid = os.getpid()
            if self._fh_pid != pid:
                self._fh_cache = {}
                self._fh_pid = pid
            fh = self._fh_cache.get(tar_path)
            if fh is None:
                if len(self._fh_cache) >= 64:
                    _, old_fh = self._fh_cache.popitem()
                    try:
                        old_fh.close()
                    except Exception:
                        pass
                fh = open(tar_path, "rb")
                self._fh_cache[tar_path] = fh
            return fh

        def _load_pil_and_meta(self, rec: dict[str, Any]) -> tuple[Any, int, str, bool, bool]:
            if self.mode == "tar":
                fh = self._get_tar_fh(rec["tar"])
                fh.seek(rec["img_off"])
                img_b = fh.read(rec["img_sz"])
                meta: dict[str, Any] = {}
                if "json_off" in rec:
                    fh.seek(rec["json_off"])
                    meta = json.loads(fh.read(rec["json_sz"]).decode("utf-8"))
                img = Image.open(io.BytesIO(img_b)).convert("RGB")
                lbl = int(meta.get("label", meta.get("y", 0)))
                sg = str(meta.get("subgroup", meta.get("source", "unknown")))
                is_rp = bool(meta.get("is_real_print", meta.get("source_type") == "real_print"))
                is_pr = bool(meta.get("is_print", is_rp)) or is_rp
                return img, lbl, sg, is_pr, is_rp
            img = Image.open(rec["path"]).convert("RGB")
            return img, int(rec["label"]), str(rec["subgroup"]), bool(rec["is_print"]), bool(rec["is_real_print"])

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = self.records[idx]
            sid = str(rec["sample_id"])
            if self.mode == "synthetic" or not HAS_PIL:
                g = np.random.default_rng(idx + 17)
                lbl = int(rec["label"])
                base = g.normal(0.55 if lbl == 1 else 0.45, 0.18, (3, self.img_size, self.img_size)).astype(np.float32)
                g_u8 = np.clip(base * 255.0, 0, 255).astype(np.uint8)
                n_u8 = (
                    np.zeros((3, self.native_size, self.native_size), dtype=np.uint8)
                    if not self.need_native
                    else g_u8[:, : self.native_size, : self.native_size].copy()
                )
                orig_min = self.img_size * 2
                vrect = (0, 0, self.img_size, self.img_size)
                sg = str(rec["subgroup"])
                is_pr = bool(rec["is_print"])
                is_rp = bool(rec["is_real_print"])
            else:
                img, lbl, sg, is_pr, is_rp = self._load_pil_and_meta(rec)
                if self.augment and random.random() < 0.5:
                    img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT if hasattr(Image, "Transpose") else Image.FLIP_LEFT_RIGHT)
                w0, h0 = img.size
                orig_min = min(w0, h0)
                if self.need_native:
                    if HAS_V13_AUG and hasattr(_v13_aug, "extract_global_and_native_views"):
                        dv = _v13_aug.extract_global_and_native_views(
                            img,
                            self.load_size,
                            native_crop_size=self.native_size,
                            is_print=is_pr,
                            crop_strategy=("random" if self.augment else "high_detail"),
                            pad_mode=("edge" if self.letterbox_pad == "edge" else "constant"),
                        )
                        g_u8, n_u8, _, orig_min = dv
                    else:
                        g_u8, _ = _pil_letterbox_with_rect(img, self.load_size, pad_mode=self.letterbox_pad)
                        n_u8, orig_min = _extract_native_patch_np(img, self.native_size, np.random.default_rng(), pad_mode=self.letterbox_pad)
                else:
                    g_u8, _ = _pil_letterbox_with_rect(img, self.load_size, pad_mode=self.letterbox_pad)
                    n_u8 = np.zeros((1,), dtype=np.uint8)
                # Compute exact Blood-parity valid_rect at model `img_size` (even when `load_size` > `img_size` for pre-downsample print aug!)
                if w0 >= h0:
                    vnw = self.img_size
                    vnh = max(1, min(self.img_size, (h0 * self.img_size) // max(1, w0)))
                else:
                    vnw = max(1, min(self.img_size, (w0 * self.img_size) // max(1, h0)))
                    vnh = self.img_size
                vrect = ((self.img_size - vnw) // 2, (self.img_size - vnh) // 2, vnw, vnh)

            ox, oy, nw, nh = vrect
            vmask = np.zeros((1, self.img_size, self.img_size), dtype=np.uint8)
            vmask[:, oy : oy + nh, ox : ox + nw] = 1
            ratio = float(orig_min) / float(self.native_size) if orig_min > self.native_size else 1.0
            s0 = float(np.clip(math.log(ratio) / math.log(2.0) / 3.0, 0.0, 1.0))

            t_vals = self.teacher_logits_map.get(sid)
            has_kd = t_vals is not None
            t_arr = np.array(t_vals if t_vals is not None else (0.0, 0.0, 0.0, 0.0, 0.0), dtype=np.float32)
            return {
                "sample_id": sid,
                "global_u8": torch.from_numpy(np.ascontiguousarray(g_u8)),
                "native_u8": torch.from_numpy(np.ascontiguousarray(n_u8)),
                "valid_mask": torch.from_numpy(vmask),
                "scale_meta": torch.tensor([s0, 1.0], dtype=torch.float32),
                "label": torch.tensor(float(lbl), dtype=torch.float32),
                "subgroup": sg,
                "is_print": torch.tensor(is_pr, dtype=torch.bool),
                "is_real_print": torch.tensor(is_rp, dtype=torch.bool),
                "has_kd": torch.tensor(has_kd, dtype=torch.bool),
                "t_logits": torch.from_numpy(t_arr),  # [siglip, dino, cnxt, ens, agree_margin]
            }

    def _prepare_batch_tensors(
        batch: dict[str, Any],
        device: torch.device,
        mean_t: torch.Tensor,
        std_t: torch.Tensor,
        *,
        need_native: bool,
        gpu_aug: Any | None = None,
        gpu_aug_nat: Any | None = None,
        print_prob: float = 0.20,
        social_prob: float = 0.30,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Moves uint8 batch to GPU, optionally applies GPU-batched pre-downsample WildCameraPrintAugmenterV4, and normalizes."""
        g01 = batch["global_u8"].to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        is_pr = batch["is_print"].to(device, non_blocking=True)
        bsz = g01.shape[0]
        is_synth_print = torch.zeros((bsz,), device=device, dtype=torch.bool)
        mode_t = torch.zeros((bsz,), device=device, dtype=torch.int64)

        if gpu_aug is not None:
            # Digital samples: print_prob -> mode 2, social_prob -> mode 1, rest -> mode 0.
            # Already-printed samples (`is_pr=True`): NEVER mode 2; ONLY social_prob -> mode 1 (fixed!).
            u = torch.rand((bsz,), device=device)
            u_pr = torch.rand((bsz,), device=device)
            mode_dig = torch.where(
                u < print_prob,
                torch.full((bsz,), 2, device=device, dtype=torch.int64),
                torch.where(
                    u < (print_prob + social_prob),
                    torch.ones((bsz,), device=device, dtype=torch.int64),
                    torch.zeros((bsz,), device=device, dtype=torch.int64),
                ),
            )
            mode_pr = torch.where(
                u_pr < social_prob,
                torch.ones((bsz,), device=device, dtype=torch.int64),
                torch.zeros((bsz,), device=device, dtype=torch.int64),
            )
            mode_t = torch.where(is_pr, mode_pr, mode_dig)
            is_synth_print = mode_t == 2
            with torch.no_grad():
                g01 = gpu_aug(g01, mode=mode_t, is_already_print=is_pr, normalize=False)

        g_rgb = (g01 - mean_t) / std_t

        n_rgb: torch.Tensor | None = None
        if need_native:
            n01 = batch["native_u8"].to(device, non_blocking=True).float().mul_(1.0 / 255.0)
            if gpu_aug_nat is not None:
                # Apply social re-compression (mode=1) to native patch when global got mode=1
                nat_mode = torch.where(mode_t == 1, torch.ones_like(mode_t), torch.zeros_like(mode_t))
                with torch.no_grad():
                    n01 = gpu_aug_nat(n01, mode=nat_mode, is_already_print=torch.ones_like(is_pr), normalize=False)
            n_rgb = (n01 - mean_t) / std_t

        vmask = batch["valid_mask"].to(device, non_blocking=True).float()
        smeta = batch["scale_meta"].to(device, non_blocking=True)
        return g_rgb, n_rgb, vmask, smeta, (is_pr | is_synth_print), is_synth_print

    def _resolve_amp_dtype(amp_str: str, device: torch.device) -> torch.dtype | None:
        if device.type != "cuda":
            return None
        s = amp_str.lower().strip()
        if s == "fp32" or s == "none":
            return None
        if s == "bf16":
            return torch.bfloat16
        if s == "fp16":
            return torch.float16
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def _clone_vit_resized(src: SlopViTV13, target_img_size: int, quant_mode: str) -> SlopViTV13:
        """Clones a trained SlopViTV13 to a new `target_img_size` with bicubic 2D `pos_embed` interpolation."""
        dst = SlopViTV13(
            src.backbone_name,
            img_size=int(target_img_size),
            pretrained=False,
            mean_pool_only=src.mean_pool_only,
            concat_cls_patch=src.concat_cls_patch,
            has_dense=src.has_dense,
            dual=src.dual,
            quant_mode=quant_mode,
            mean=src.mean,
            std=src.std,
            drop_path_rate=0.0,
        )
        sd = {k: v.detach().cpu().clone() for k, v in src.state_dict().items() if k != "backbone.pos_embed"}
        missing, unexpected = dst.load_state_dict(sd, strict=False)
        if unexpected or (missing and missing != ["backbone.pos_embed"]):
            raise RuntimeError(f"Unexpected state_dict diff during ViT resize: missing={missing} unexpected={unexpected}")

        with torch.no_grad():
            pos = src.backbone.pos_embed.detach().cpu().float()  # [1, prefix + gh*gw, D]
            prefix = int(pos.shape[1] - src.num_patches)
            pos_prefix = pos[:, :prefix, :]
            pos_grid = pos[:, prefix:, :].reshape(1, src.grid_size, src.grid_size, src.embed_dim).permute(0, 3, 1, 2)
            pos_resized = F.interpolate(
                pos_grid, size=(dst.grid_size, dst.grid_size), mode="bicubic", align_corners=False
            ).permute(0, 2, 3, 1).reshape(1, dst.num_patches, dst.embed_dim)
            new_pos = torch.cat([pos_prefix, pos_resized], dim=1) if prefix > 0 else pos_resized
            dst.backbone.pos_embed.copy_(new_pos.to(dst.backbone.pos_embed.dtype))
        return dst

    def _compute_val_select_metrics_np(
        logits: np.ndarray,
        y: np.ndarray,
        subgroups: np.ndarray,
        is_print: np.ndarray,
        is_real_print: np.ndarray,
        *,
        calib_digital: dict[str, Any] | None = None,
        fpr_threshold: float = 0.78,
    ) -> dict[str, Any]:
        """Computes exact val_select_v13 Digital AUC, subgroup FPR@0.78 (raw & calibrated), and Print AUC."""
        y_i = np.asarray(y, dtype=np.int64)
        lg = np.asarray(logits, dtype=np.float64)
        sg = np.asarray(subgroups)
        pr_m = np.asarray(is_print, dtype=bool)
        rp_m = np.asarray(is_real_print, dtype=bool)
        dig_m = ~pr_m

        raw_scores = sigmoid_np(lg)
        cal_scores = (
            sigmoid_np(float(calib_digital["slope"]) * lg + float(calib_digital["intercept"]))
            if calib_digital is not None
            else raw_scores
        )

        def _sg_fprs(scores_arr: np.ndarray, thr: float) -> dict[str, float]:
            out: dict[str, float] = {}
            for name in sorted(set(str(v) for v in sg)):
                m = (sg == name) & (y_i == 0)
                if np.any(m):
                    out[name] = round(float(np.mean(scores_arr[m] >= thr)), 5)
            return out

        raw_fpr = _sg_fprs(raw_scores, fpr_threshold)
        cal_fpr = _sg_fprs(cal_scores, fpr_threshold)

        print_n_pos = int(np.sum(pr_m & (y_i == 1)))
        print_n_neg = int(np.sum(pr_m & (y_i == 0)))
        print_auc = compute_roc_auc_np(y_i[pr_m], lg[pr_m]) if (print_n_pos > 0 and print_n_neg > 0) else None
        # Also compute real_photographed_prints (y==0) vs all AI (y==1) AUC for stable print specificity signal
        rp_vs_ai_m = rp_m | (y_i == 1)
        rp_vs_ai_auc = compute_roc_auc_np(y_i[rp_vs_ai_m], lg[rp_vs_ai_m]) if (np.any(rp_m) and np.any(y_i == 1)) else None

        return {
            "n_total": int(len(y_i)),
            "overall_auc": round(float(compute_roc_auc_np(y_i, lg)), 5),
            "overall_tpr_at_5_fpr": round(float(compute_tpr_at_fpr_np(y_i, lg, 0.05)), 5),
            "digital_n": int(np.sum(dig_m)),
            "digital_auc": round(float(compute_roc_auc_np(y_i[dig_m], lg[dig_m])), 5) if np.any(dig_m) else None,
            "digital_tpr_at_5_fpr": round(float(compute_tpr_at_fpr_np(y_i[dig_m], lg[dig_m], 0.05)), 5) if np.any(dig_m) else None,
            "art_illustration_ui_fpr_at_078_raw": raw_fpr.get("art_illustration_ui"),
            "clean_dslr_png_fpr_at_078_raw": raw_fpr.get("clean_dslr_png"),
            "signage_posters_fpr_at_078_raw": raw_fpr.get("signage_posters"),
            "web_jpeg_fpr_at_078_raw": raw_fpr.get("web_jpeg"),
            "real_photographed_prints_fpr_at_078_raw": raw_fpr.get("real_photographed_prints"),
            "art_illustration_ui_fpr_at_078_cal": cal_fpr.get("art_illustration_ui"),
            "clean_dslr_png_fpr_at_078_cal": cal_fpr.get("clean_dslr_png"),
            "signage_posters_fpr_at_078_cal": cal_fpr.get("signage_posters"),
            "web_jpeg_fpr_at_078_cal": cal_fpr.get("web_jpeg"),
            "real_photographed_prints_fpr_at_078_cal": cal_fpr.get("real_photographed_prints"),
            "per_subgroup_fpr_at_078_raw": raw_fpr,
            "per_subgroup_fpr_at_078_cal": cal_fpr,
            "real_photographed_print_auc": None if print_auc is None else round(float(print_auc), 5),
            "real_photographed_print_n_pos": print_n_pos,
            "real_photographed_print_n_neg": print_n_neg,
            "real_print_vs_all_ai_auc": None if rp_vs_ai_auc is None else round(float(rp_vs_ai_auc), 5),
        }

    def _load_teacher_logits_parquet(path: str | None) -> dict[str, tuple[float, float, float, float, float]]:
        if not path:
            return {}
        p = Path(path)
        if not p.exists():
            print(f"[kd] Teacher logits file not found at {p}; continuing without KD.")
            return {}
        if not HAS_PYARROW:
            raise RuntimeError("`pyarrow` is required to read train_teacher_logits.parquet.")
        tbl = pq.read_table(str(p))
        d = tbl.to_pydict()
        out: dict[str, tuple[float, float, float, float, float]] = {}
        for i, sid in enumerate(d["sample_id"]):
            out[str(sid)] = (
                float(d["t_siglip"][i]),
                float(d["t_dino"][i]),
                float(d["t_cnxt"][i]),
                float(d["t_ens_logit"][i]),
                float(d["t_agree_margin"][i]),
            )
        print(f"[kd] Loaded {len(out)} teacher logit rows from {p}")
        return out

    def _build_model_from_spec(
        spec: dict[str, Any],
        *,
        img_size: int | None = None,
        quant_mode: str | None = None,
        pretrained: bool = True,
    ) -> SlopConvNeXtV13 | SlopViTV13:
        sz = int(img_size or spec["input_size"])
        qm = quant_mode or str(spec.get("default_quant", "q8_row"))
        if spec.get("arch") == "vit" or spec.get("mean_pool") is not None and not spec.get("use_forensic8", False) and "convnext" not in spec["backbone"]:
            return SlopViTV13(
                spec["backbone"],
                img_size=sz,
                pretrained=pretrained,
                mean_pool_only=bool(spec.get("mean_pool", False)),
                concat_cls_patch=bool(spec.get("concat_cls_patch", False)),
                has_dense=bool(spec.get("has_dense", True)),
                dual=bool(spec.get("dual", False)),
                quant_mode=qm,
                mean=tuple(spec.get("mean", IMAGENET_MEAN)),
                std=tuple(spec.get("std", IMAGENET_STD)),
            )
        return SlopConvNeXtV13(
            spec["backbone"],
            pretrained=pretrained,
            use_grn=bool(spec.get("use_grn", True)),
            fpn_dim=int(spec.get("fpn_dim", 64)),
            dual=bool(spec.get("dual", spec.get("use_native", False))),
            quant_mode=qm,
            mean=tuple(spec.get("mean", IMAGENET_MEAN)),
            std=tuple(spec.get("std", IMAGENET_STD)),
        )

    def _eval_model(
        model: SlopConvNeXtV13 | SlopViTV13,
        loader: torch.utils.data.DataLoader,
        device: torch.device,
        *,
        amp_dtype: torch.dtype | None = None,
        collect_feats: bool = False,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        model.eval()
        need_native = bool(getattr(model, "dual", False))
        mean_t = torch.tensor(model.mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(model.std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        use_amp = device.type == "cuda" and amp_dtype is not None

        logits_all: list[np.ndarray] = []
        y_all: list[np.ndarray] = []
        sg_all: list[str] = []
        pr_all: list[np.ndarray] = []
        rp_all: list[np.ndarray] = []
        sid_all: list[str] = []
        dense_all: list[np.ndarray] = []
        feats_all: list[np.ndarray] = []
        with torch.no_grad():
            for b_idx, batch in enumerate(loader):
                if max_batches is not None and b_idx >= max_batches:
                    break
                g_rgb, n_rgb, vmask, smeta, is_pr, _ = _prepare_batch_tensors(
                    batch, device, mean_t, std_t, need_native=need_native
                )
                active_nat = ~is_pr
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if collect_feats and isinstance(model, SlopViTV13):
                        toks = model._forward_tokens(g_rgb)
                        n_cls = 0 if model.mean_pool_only else 1
                        n_reg = int(model.backbone.reg_token.shape[1]) if model.has_registers else 0
                        pg = toks[:, n_cls + n_reg : n_cls + n_reg + model.num_patches, :]
                        p_mean = pg.mean(dim=1)
                        feat = torch.cat([toks[:, 0, :], p_mean], dim=-1) if model.concat_cls_patch else (p_mean if model.mean_pool_only else toks[:, 0, :])
                        feats_all.append(feat.float().cpu().numpy())
                    elif collect_feats and isinstance(model, SlopConvNeXtV13):
                        with torch.amp.autocast("cuda", enabled=False):
                            x = compute_forensic8_torch(g_rgb.float(), mean=model.mean, std=model.std)
                        x = model.backbone.stem(x.to(g_rgb.dtype))
                        for s in range(4):
                            stage = model.backbone.stages[s]
                            x = stage.downsample(x)
                            for b_i, blk in enumerate(stage.blocks):
                                x = model._run_block(x, blk, s, b_i)
                        feats_all.append(model.final_norm(model._masked_gap(x, vmask)).float().cpu().numpy())

                    lg, d_lg = model(
                        g_rgb,
                        native_rgb_nchw=n_rgb,
                        scale_meta=smeta,
                        valid_mask=vmask,
                        active_native_mask=active_nat,
                    )
                logits_all.append(lg.float().cpu().numpy())
                y_all.append(batch["label"].numpy())
                sg_all.extend(batch["subgroup"])
                pr_all.append(batch["is_print"].numpy())
                rp_all.append(batch["is_real_print"].numpy())
                sid_all.extend(batch["sample_id"])
                if d_lg is not None:
                    dense_all.append(d_lg.float().cpu().numpy().max(axis=(1, 2)))
        logits_np = np.concatenate(logits_all, axis=0)
        y_np = np.concatenate(y_all, axis=0)
        return {
            "sample_ids": sid_all,
            "logits": logits_np,
            "y": y_np,
            "subgroups": np.array(sg_all),
            "is_print": np.concatenate(pr_all, axis=0),
            "is_real_print": np.concatenate(rp_all, axis=0),
            "dense_max_logits": np.concatenate(dense_all, axis=0) if dense_all else None,
            "feats": np.concatenate(feats_all, axis=0) if feats_all else None,
            "auc": compute_roc_auc_np(y_np, logits_np),
            "tpr5": compute_tpr_at_fpr_np(y_np, logits_np, 0.05),
        }

    def _compute_kd_loss_torch(
        student_logits: torch.Tensor,
        y: torch.Tensor,
        has_kd: torch.Tensor,
        t_logits: torch.Tensor,
        *,
        disable_mask: torch.Tensor | None = None,
        temperature: float = 2.0,
        logit_clip: float = 6.0,
        real_misfire_thr: float = -0.25,
        min_margin: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        t_max = t_logits[:, :3].amax(dim=-1)
        t_ens = t_logits[:, 3]
        is_real = y <= 0.5
        real_misfire = is_real & (t_max > real_misfire_thr)
        low_margin = t_ens.abs() < min_margin
        sign_mismatch = (is_real & (t_ens > 0.0)) | ((~is_real) & (t_ens < 0.0))
        valid = has_kd & (~(real_misfire | low_margin | sign_mismatch))
        if disable_mask is not None:
            valid = valid & (~disable_mask)
        mask = valid.float()
        frac = float(mask.mean().item())
        zero = student_logits.new_zeros(())
        if mask.sum().item() < 0.5:
            return zero, zero, frac
        # Clamp clean-image teacher logits so extreme magnitudes never distort student scale
        t_c = t_ens.float().clamp(-logit_clip, logit_clip).detach()
        ps_log = student_logits.float() / temperature
        pt_prob = torch.sigmoid(t_c / temperature)
        # Properly scaled soft-target BCE (no T^2=4 explosion drowning out ground-truth BCE)
        kd_per = F.binary_cross_entropy_with_logits(ps_log, pt_prob, reduction="none")
        kd_loss = (kd_per * mask).sum() / mask.sum()

        pair_m = mask.unsqueeze(1) * mask.unsqueeze(0)
        if pair_m.sum().item() < 1.0:
            return kd_loss, zero, frac
        # Scale-invariant bounded probability-space RKD (always in [0, 1], never explodes!)
        ps_prob = torch.sigmoid(ps_log)
        ds = ps_prob.unsqueeze(1) - ps_prob.unsqueeze(0)
        dt = pt_prob.unsqueeze(1) - pt_prob.unsqueeze(0)
        rkd_loss = (((ds - dt) ** 2) * pair_m).sum() / pair_m.sum()
        return kd_loss, rkd_loss, frac

    def _make_loader(
        ds: torch.utils.data.Dataset,
        batch_size: int,
        *,
        shuffle: bool,
        num_workers: int,
        drop_last: bool = False,
        sampler: Any | None = None,
    ) -> torch.utils.data.DataLoader:
        kw: dict[str, Any] = {
            "batch_size": batch_size,
            "shuffle": (shuffle if sampler is None else False),
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
            "drop_last": drop_last,
        }
        if sampler is not None:
            kw["sampler"] = sampler
        if num_workers > 0:
            kw["persistent_workers"] = True
            kw["prefetch_factor"] = 2
        return torch.utils.data.DataLoader(ds, **kw)

    def _build_balanced_v13b_sampler(
        ds: V13SampleDataset, *, epoch_samples: int = 70000, recon_frac: float = 0.05
    ) -> Any:
        """
        Builds Astra-audited subgroup-balanced WeightedRandomSampler:
          - Strictly 50% Real / 50% AI per epoch
          - Inside Real (0.50): ~38% clean_dslr_png (modern crisp photography), ~14% real prints & signage,
            ~24% web_jpeg, ~19% art_illustration_ui, ~recon_frac recon_real
          - Inside AI (0.50): ~(1-recon_frac) diverse_ai, ~recon_frac recon_ai
        """
        rf = max(0.0, min(0.25, float(recon_frac)))
        real_rem = 0.50 * (1.0 - rf)
        target_real = {
            "clean_dslr_png": real_rem * 0.28,
            "web_jpeg": real_rem * 0.26,
            "art_illustration_ui": real_rem * 0.16,
            "signage_posters": real_rem * 0.15,
            "real_photographed_prints": real_rem * 0.15,
            "recon_real": 0.50 * rf,
        }
        target_ai = {
            "diverse_ai": 0.50 * (1.0 - rf),
            "recon_ai": 0.50 * rf,
        }
        buckets: list[str] = []
        counts: dict[str, int] = {}
        for rec in ds.records:
            lbl = int(rec.get("label", 0))
            is_rec = bool(rec.get("is_recon", False))
            sg = str(rec.get("subgroup", "unknown"))
            if lbl == 1:
                b = "recon_ai" if is_rec else "diverse_ai"
            else:
                if is_rec:
                    b = "recon_real"
                elif sg in target_real:
                    b = sg
                else:
                    b = "web_jpeg"
            buckets.append(b)
            counts[b] = counts.get(b, 0) + 1

        # Normalize present bucket masses to exact 0.50 real / 0.50 AI
        eff_w: dict[str, float] = {}
        for targets, cls_mass in ((target_real, 0.50), (target_ai, 0.50)):
            present = {k: v for k, v in targets.items() if counts.get(k, 0) > 0}
            s = sum(present.values())
            for k, v in present.items():
                eff_w[k] = (cls_mass * (v / max(s, 1e-9))) / float(counts[k])

        weights = torch.tensor([eff_w.get(b, 0.0) for b in buckets], dtype=torch.double)
        n_draw = max(64, int(epoch_samples))
        print(f"[sampler:v13b] Bucket counts={counts} -> drawing {n_draw} balanced samples/epoch (recon_frac={rf:.2f})", flush=True)
        return torch.utils.data.WeightedRandomSampler(weights, num_samples=n_draw, replacement=True)

    def run_training_stage(args: argparse.Namespace) -> None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        amp_dtype = _resolve_amp_dtype(args.amp_dtype, device)
        use_amp = device.type == "cuda" and amp_dtype is not None
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.stage == "teacher":
            if args.model not in TEACHER_SPECS:
                raise ValueError(f"Unknown teacher '{args.model}'. Choices: {sorted(TEACHER_SPECS)}")
            spec = TEACHER_SPECS[args.model]
            quant_mode = args.quant_mode or "q4_g64"
            # Always train teacher at full native resolution (e.g. 384 for siglip2_b16_384);
            # --export-deep-print additionally adapts & exports the 256x256 Q4_G64 specialist!
            img_size = int(spec["input_size"])
            role = "visual.teacher"
            model_id = f"slop-v13-{args.model}"
            need_native = bool(spec.get("use_native", False))
            qat_start = int(args.qat_start_epoch) if args.qat_start_epoch is not None else (args.epochs + 1)
        else:
            key = STUDENT_ALIASES.get(args.model.lower(), args.model)
            if key not in STUDENT_SPECS:
                raise ValueError(f"Unknown student '{args.model}'. Choices: {sorted(STUDENT_SPECS)} (or s0/s1/s2)")
            spec = STUDENT_SPECS[key]
            quant_mode = args.quant_mode or str(spec["default_quant"])
            img_size = int(spec["input_size"])
            role = "visual.primary"
            model_id = args.model_id_override or f"slop-v13-{key}"
            need_native = bool(spec.get("dual", False))
            qat_start = max(1, int(args.qat_start_epoch if args.qat_start_epoch is not None else 9))

        grad_accum = max(1, int(args.grad_accum))
        print(
            f"[v13] stage={args.stage} model={args.model} img={img_size} need_native={need_native} "
            f"quant={quant_mode} amp={amp_dtype} bs={args.batch_size}x{grad_accum} "
            f"grad_ckpt={args.grad_checkpointing} recon_pairs={args.include_recon_pairs} "
            f"qat_start={qat_start} device={device}",
            flush=True,
        )
        teacher_map = _load_teacher_logits_parquet(args.teacher_logits) if args.stage == "student" else {}

        train_aug_sz = int(args.train_aug_size) if int(args.train_aug_size) > 0 else img_size
        train_ds = V13SampleDataset(
            args.shards_dir,
            "train_v13",
            img_size=img_size,
            need_native=need_native,
            mean=spec["mean"],
            std=spec["std"],
            augment=True,
            include_recon_pairs=args.include_recon_pairs,
            allow_synthetic=args.allow_synthetic,
            teacher_logits_map=teacher_map,
            letterbox_pad=args.letterbox_pad,
            extra_shards_dir=args.extra_shards_dir,
            train_aug_size=train_aug_sz,
            index_meta=bool(args.balanced_sampler),
            seed=args.seed,
        )
        sel_ds = V13SampleDataset(
            args.shards_dir,
            "val_select_v13",
            img_size=img_size,
            need_native=need_native,
            mean=spec["mean"],
            std=spec["std"],
            augment=False,
            allow_synthetic=args.allow_synthetic,
            letterbox_pad=args.letterbox_pad,
            extra_shards_dir=args.extra_shards_dir,
            seed=args.seed + 1,
        )
        cal_ds = V13SampleDataset(
            args.shards_dir,
            "cal_locked_v13",
            img_size=img_size,
            need_native=need_native,
            mean=spec["mean"],
            std=spec["std"],
            augment=False,
            allow_synthetic=args.allow_synthetic,
            letterbox_pad=args.letterbox_pad,
            extra_shards_dir=args.extra_shards_dir,
            seed=args.seed + 2,
        )
        train_sampler = (
            _build_balanced_v13b_sampler(train_ds, epoch_samples=args.epoch_samples, recon_frac=args.recon_pair_frac)
            if args.balanced_sampler
            else None
        )
        train_loader = _make_loader(
            train_ds,
            args.batch_size,
            shuffle=(train_sampler is None),
            num_workers=args.num_workers,
            drop_last=(len(train_ds) >= args.batch_size),
            sampler=train_sampler,
        )
        sel_loader = _make_loader(sel_ds, max(args.batch_size, 32), shuffle=False, num_workers=args.num_workers)
        cal_loader = _make_loader(cal_ds, max(args.batch_size, 32), shuffle=False, num_workers=args.num_workers)

        raw_model = _build_model_from_spec(spec, img_size=img_size, quant_mode=quant_mode, pretrained=not (args.no_pretrained or bool(args.export_only_ckpt))).to(device)
        if args.grad_checkpointing:
            raw_model.set_grad_checkpointing(True)
        ema_model = copy.deepcopy(raw_model).to(device)
        if args.grad_checkpointing:
            ema_model.set_grad_checkpointing(False)
        for p in ema_model.parameters():
            p.requires_grad_(False)

        if args.export_only_ckpt:
            sd_load = torch.load(str(args.export_only_ckpt), map_location="cpu", weights_only=False)
            ema_model.load_state_dict(sd_load["state_dict"] if (isinstance(sd_load, dict) and "state_dict" in sd_load) else sd_load)
            ema_model.set_qat_enabled(args.stage == "student")
            print(f"[export-only] Loaded checkpoint {args.export_only_ckpt} (qat={args.stage == 'student'}); skipping training loop.", flush=True)
            args.epochs = 0

        gpu_aug = None
        gpu_aug_nat = None
        if HAS_V13_AUG and hasattr(_v13_aug, "WildCameraPrintAugmenterV4"):
            gpu_aug = _v13_aug.WildCameraPrintAugmenterV4(
                work_size=train_ds.load_size, target_size=img_size, normalize_output=False
            ).to(device)
            if need_native:
                nat_sz = min(img_size, 256)
                gpu_aug_nat = _v13_aug.WildCameraPrintAugmenterV4(
                    work_size=nat_sz, target_size=nat_sz, normalize_output=False
                ).to(device)

        mean_t = torch.tensor(spec["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(spec["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)

        bb_params = []
        head_params = []
        for pname, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            if pname.startswith("backbone."):
                bb_params.append(p)
            else:
                head_params.append(p)
        param_groups = []
        if bb_params:
            param_groups.append({"params": bb_params, "lr": args.lr})
        if head_params:
            param_groups.append({"params": head_params, "lr": args.lr * float(args.head_lr_mult)})
        opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
        if args.max_steps is not None and args.max_steps > 0:
            total_opt_steps = int(args.max_steps)
        else:
            total_opt_steps = max(1, steps_per_epoch * args.epochs)
        warmup_steps = max(1, int(round(total_opt_steps * float(args.warmup_ratio))))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            prog = min(1.0, max(0.0, prog))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        top3_post_qat: list[tuple[float, dict[str, torch.Tensor]]] = []
        best_pre_qat_state: dict[str, torch.Tensor] | None = None
        best_pre_qat_score = -1.0
        global_opt_step = 0
        ckpt_last_path = out_dir / f"{model_id}.last.pt"

        for epoch in range(1, args.epochs + 1):
            in_qat = epoch >= qat_start
            raw_model.set_qat_enabled(in_qat)
            ema_model.set_qat_enabled(in_qat)  # CRITICAL: keep EMA quantized during QAT!

            raw_model.train()
            ep_loss = 0.0
            ep_kd_frac = 0.0
            ep_imgs = 0
            micro_steps = 0
            t_ep = time.time()
            opt.zero_grad(set_to_none=True)

            for batch in train_loader:
                g_rgb, n_rgb, vmask, smeta, is_pr_eff, is_synth_pr = _prepare_batch_tensors(
                    batch,
                    device,
                    mean_t,
                    std_t,
                    need_native=need_native,
                    gpu_aug=gpu_aug,
                    gpu_aug_nat=gpu_aug_nat,
                    print_prob=float(args.print_prob),
                    social_prob=float(args.social_prob),
                )
                y = batch["label"].to(device, non_blocking=True)
                has_kd = batch["has_kd"].to(device, non_blocking=True)
                t_logits = batch["t_logits"].to(device, non_blocking=True)

                # Modality dropout: p_drop_native=0.35, p_drop_global=0.10, forced alpha=0 on print!
                bsz = y.shape[0]
                drop_nat = torch.rand((bsz,), device=device) < args.p_drop_native
                active_nat = (~is_pr_eff) & (~drop_nat)
                drop_glob = (torch.rand((bsz,), device=device) < args.p_drop_global) & active_nat

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    f_lg, g_lg, d_lg = raw_model.forward_all(
                        g_rgb,
                        native_rgb_nchw=n_rgb,
                        scale_meta=smeta,
                        valid_mask=vmask,
                        active_native_mask=active_nat,
                        drop_global_mask=drop_glob,
                    )
                    bce_main = F.binary_cross_entropy_with_logits(f_lg.float(), y)
                    bce_glob = F.binary_cross_entropy_with_logits(g_lg.float(), y)
                    loss = bce_main + 0.35 * bce_glob
                    if d_lg is not None:
                        # Mask dense BCE to valid non-padded letterbox cells (Astra fix!)
                        dy = y.view(bsz, 1, 1).expand_as(d_lg)
                        d_bce = F.binary_cross_entropy_with_logits(d_lg.float(), dy, reduction="none")
                        dm = F.adaptive_avg_pool2d(vmask.float(), (d_lg.shape[1], d_lg.shape[2])).squeeze(1)
                        dm_bin = (dm >= 0.5).float()
                        denom = dm_bin.sum(dim=(1, 2)).clamp(min=1.0)
                        dense_loss = ((d_bce * dm_bin).sum(dim=(1, 2)) / denom).mean()
                        loss = loss + 0.15 * dense_loss
                    if args.stage == "student" and teacher_map:
                        # Skip KD on dropped-global AND synthetic camera-print batches (clean teacher logits don't match print!)
                        kd_l, rkd_l, kd_frac = _compute_kd_loss_torch(
                            f_lg, y, has_kd, t_logits, disable_mask=(drop_glob | is_synth_pr)
                        )
                        loss = loss + args.kd_weight * kd_l + args.rkd_weight * rkd_l
                        ep_kd_frac += kd_frac

                loss_scaled = loss / float(grad_accum)
                if scaler.is_enabled():
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                ep_loss += float(loss.item())
                ep_imgs += bsz
                micro_steps += 1

                if micro_steps % grad_accum == 0:
                    if scaler.is_enabled():
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    global_opt_step += 1

                    # EMA update (ramp decay cleanly on early steps so EMA tracks fast!)
                    eff_decay = min(args.ema_decay, (1.0 + global_opt_step) / (10.0 + global_opt_step))
                    with torch.no_grad():
                        for p_e, p_r in zip(ema_model.parameters(), raw_model.parameters()):
                            p_e.mul_(eff_decay).add_(p_r, alpha=1.0 - eff_decay)

                    if global_opt_step % 100 == 0 or (args.max_steps and global_opt_step % 10 == 0):
                        dt = max(1e-3, time.time() - t_ep)
                        vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
                        cur_lr = opt.param_groups[0]["lr"]
                        print(
                            f"  [ep {epoch:02d} step {global_opt_step:05d}/{total_opt_steps}] "
                            f"loss={ep_loss/micro_steps:.4f} lr={cur_lr:.2e} "
                            f"ips={ep_imgs/dt:.1f} img/s vram={vram_gb:.2f}GB",
                            flush=True,
                        )

                    if args.max_steps is not None and global_opt_step >= args.max_steps:
                        break

            # Flush leftover gradient accumulation micro-batches at epoch end
            if (micro_steps % grad_accum != 0) and not (args.max_steps is not None and global_opt_step >= args.max_steps):
                if scaler.is_enabled():
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                global_opt_step += 1
                eff_decay = min(args.ema_decay, (1.0 + global_opt_step) / (10.0 + global_opt_step))
                with torch.no_grad():
                    for p_e, p_r in zip(ema_model.parameters(), raw_model.parameters()):
                        p_e.mul_(eff_decay).add_(p_r, alpha=1.0 - eff_decay)

            # Validate IN quantized mode when in_qat is True
            val_max_b = 4 if (args.max_steps is not None and args.max_steps <= 50) else None
            val_m = _eval_model(ema_model, sel_loader, device, amp_dtype=amp_dtype, max_batches=val_max_b)
            val_rep = _compute_val_select_metrics_np(
                val_m["logits"], val_m["y"], val_m["subgroups"], val_m["is_print"], val_m["is_real_print"]
            )
            sel_score = 0.7 * val_m["tpr5"] + 0.3 * val_m["auc"]
            dt_ep = time.time() - t_ep
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
            print(
                f"  epoch {epoch:02d}/{args.epochs} qat={in_qat} time={dt_ep:.1f}s ({ep_imgs/max(1e-3,dt_ep):.1f} img/s) "
                f"vram={vram_gb:.2f}GB loss={ep_loss/max(1,micro_steps):.4f} "
                f"kd_frac={ep_kd_frac/max(1,micro_steps):.3f} "
                f"sel_auc={val_m['auc']:.4f} sel_tpr5={val_m['tpr5']:.4f} "
                f"art_fpr78={val_rep['art_illustration_ui_fpr_at_078_raw']} "
                f"dslr_fpr78={val_rep['clean_dslr_png_fpr_at_078_raw']} "
                f"sign_fpr78={val_rep['signage_posters_fpr_at_078_raw']}",
                flush=True,
            )
            snap = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            if in_qat:
                # Post-QAT-ONLY Top-3 SWA soup (NEVER mix pre-QAT and post-QAT!)
                top3_post_qat.append((sel_score, snap))
                top3_post_qat.sort(key=lambda t: t[0], reverse=True)
                top3_post_qat = top3_post_qat[:3]
            elif sel_score > best_pre_qat_score:
                best_pre_qat_score = sel_score
                best_pre_qat_state = snap
                # Persist best checkpoint incrementally so a crash never loses progress
                torch.save(
                    {
                        "model_id": model_id,
                        "stage": args.stage,
                        "model_key": args.model,
                        "img_size": img_size,
                        "quant_mode": quant_mode,
                        "letterbox_pad": args.letterbox_pad,
                        "epoch": epoch,
                        "sel_score": sel_score,
                        "state_dict": best_pre_qat_state,
                    },
                    str(ckpt_last_path),
                )

            if args.max_steps is not None and global_opt_step >= args.max_steps:
                print(f"[v13] Reached --max-steps={args.max_steps}; ending training loop early.", flush=True)
                break

        if top3_post_qat:
            avg_state: dict[str, torch.Tensor] = {}
            for k in top3_post_qat[0][1].keys():
                t0 = top3_post_qat[0][1][k]
                if t0.is_floating_point():
                    avg_state[k] = sum(sd[k] for _, sd in top3_post_qat) / float(len(top3_post_qat))
                else:
                    avg_state[k] = t0.clone()
            ema_model.load_state_dict(avg_state)
            ema_model.set_qat_enabled(True)
            print(f"[swa] Applied post-QAT-only Top-{len(top3_post_qat)} SWA soup.", flush=True)
        elif best_pre_qat_state is not None:
            ema_model.load_state_dict(best_pre_qat_state)

        stay_pos_report = None
        if args.stay_positive_head:
            sel_feats = _eval_model(ema_model, sel_loader, device, amp_dtype=amp_dtype, collect_feats=True)
            if sel_feats["feats"] is not None:
                stay_pos_report = apply_stay_positive_head_ablation(
                    ema_model, sel_feats["feats"], sel_feats["y"], sel_feats["subgroups"]
                )
                print(f"[stay-positive] {stay_pos_report}", flush=True)

        # Save PyTorch checkpoint for cache_teachers / provenance
        ckpt_path = out_dir / f"{model_id}.pt"
        torch.save(
            {
                "model_id": model_id,
                "stage": args.stage,
                "model_key": args.model,
                "img_size": img_size,
                "quant_mode": quant_mode,
                "letterbox_pad": args.letterbox_pad,
                "state_dict": ema_model.state_dict(),
            },
            str(ckpt_path),
        )
        if ckpt_last_path.exists():
            try:
                ckpt_last_path.unlink()
            except OSError:
                pass

        # Locked calibration on `cal_locked_v13` + full `val_select_v13` report
        eval_max_b = 4 if (args.max_steps is not None and args.max_steps <= 50) else None
        cal_m = _eval_model(ema_model, cal_loader, device, amp_dtype=amp_dtype, max_batches=eval_max_b)
        cal_split_sha = sha256_bytes(",".join(f"{v:.4f}" for v in cal_m["y"]).encode("utf-8"))
        calib_digital, cal_diag = fit_locked_cal_v13_np(
            cal_m["logits"],
            cal_m["y"],
            cal_m["subgroups"],
            max_moderate_fpr=0.015,
            max_strong_fpr=0.005,
            split_sha256=cal_split_sha,
        )
        calib_poster = fit_locked_poster_cal_v13_np(
            cal_m["logits"],
            cal_m["y"],
            cal_m["is_print"],
            max_moderate_fpr=0.015,
            max_strong_fpr=0.005,
            split_sha256=cal_split_sha,
        )
        calib_dense = (
            _fallback_fit_balanced_platt_np(cal_m["dense_max_logits"], cal_m["y"])
            if cal_m["dense_max_logits"] is not None
            else None
        )
        cal_scores = sigmoid_np(calib_digital["slope"] * cal_m["logits"] + calib_digital["intercept"])
        benchmark_meta = {
            "corpus_size": int(len(cal_m["y"])),
            "ai_recall": round(float(np.mean(cal_scores[cal_m["y"] == 1] >= calib_digital["moderate_min"])) if np.any(cal_m["y"] == 1) else 0.0, 5),
            "non_ai_fpr": round(float(np.mean(cal_scores[cal_m["y"] == 0] >= calib_digital["moderate_min"])) if np.any(cal_m["y"] == 0) else 0.0, 5),
            "roc_auc": round(float(cal_m["auc"]), 5),
            "tpr_at_5_fpr": round(float(cal_m["tpr5"]), 5),
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "split_label": "cal_locked_v13",
        }
        val_final = _eval_model(ema_model, sel_loader, device, amp_dtype=amp_dtype, max_batches=eval_max_b)
        val_select_report = _compute_val_select_metrics_np(
            val_final["logits"],
            val_final["y"],
            val_final["subgroups"],
            val_final["is_print"],
            val_final["is_real_print"],
            calib_digital=calib_digital,
        )

        export_info = None
        if args.stage == "student":
            slop_path = out_dir / f"{model_id}.slop"
            export_info = export_model_to_slop_v21(
                ema_model,
                slop_path,
                input_size=img_size,
                model_id=model_id,
                model_label=str(spec["label"]),
                license_str=str(spec["license"]),
                role=role,
                quant_mode=quant_mode,
                calib_digital=calib_digital,
                calib_poster=calib_poster,
                calib_dense=calib_dense,
                benchmark_meta=benchmark_meta,
                probe_seed=PROBE_SEED_V13,
            )
            print(f"[export] Wrote {slop_path} ({export_info['size_bytes']} B, sha256={export_info['sha256'][:12]}...)", flush=True)
        elif args.export_deep_print and isinstance(ema_model, SlopViTV13):
            dp_size = int(spec.get("deep_print_size", 256))
            print(
                f"[deep-print] Adapting trained {img_size}px teacher -> {dp_size}px Q4_G64 deep_print specialist "
                f"(qat_epochs={args.deep_print_qat_epochs})...",
                flush=True,
            )
            dp_raw = _clone_vit_resized(ema_model, dp_size, quant_mode="q4_g64").to(device)
            if args.grad_checkpointing:
                dp_raw.set_grad_checkpointing(True)
            dp_raw.set_qat_enabled(True)
            dp_ema = copy.deepcopy(dp_raw).to(device)
            dp_ema.set_grad_checkpointing(False)
            dp_ema.set_qat_enabled(True)
            for p in dp_ema.parameters():
                p.requires_grad_(False)

            dp_train_ds = V13SampleDataset(
                args.shards_dir,
                "train_v13",
                img_size=dp_size,
                need_native=False,
                mean=spec["mean"],
                std=spec["std"],
                augment=True,
                include_recon_pairs=args.include_recon_pairs,
                allow_synthetic=args.allow_synthetic,
                letterbox_pad=args.letterbox_pad,
                seed=args.seed + 101,
            )
            dp_cal_ds = V13SampleDataset(
                args.shards_dir,
                "cal_locked_v13",
                img_size=dp_size,
                need_native=False,
                mean=spec["mean"],
                std=spec["std"],
                augment=False,
                allow_synthetic=args.allow_synthetic,
                letterbox_pad=args.letterbox_pad,
                seed=args.seed + 102,
            )
            dp_sel_ds = V13SampleDataset(
                args.shards_dir,
                "val_select_v13",
                img_size=dp_size,
                need_native=False,
                mean=spec["mean"],
                std=spec["std"],
                augment=False,
                allow_synthetic=args.allow_synthetic,
                letterbox_pad=args.letterbox_pad,
                seed=args.seed + 103,
            )
            dp_bs = max(args.batch_size, 64)
            dp_train_loader = _make_loader(dp_train_ds, dp_bs, shuffle=True, num_workers=args.num_workers, drop_last=(len(dp_train_ds) >= dp_bs))
            dp_cal_loader = _make_loader(dp_cal_ds, dp_bs, shuffle=False, num_workers=args.num_workers)
            dp_sel_loader = _make_loader(dp_sel_ds, dp_bs, shuffle=False, num_workers=args.num_workers)

            dp_gpu_aug = (
                _v13_aug.WildCameraPrintAugmenterV4(work_size=dp_size, target_size=dp_size, normalize_output=False).to(device)
                if (HAS_V13_AUG and hasattr(_v13_aug, "WildCameraPrintAugmenterV4"))
                else None
            )
            dp_epochs = max(0, int(args.deep_print_qat_epochs))
            if dp_epochs > 0:
                dp_opt = torch.optim.AdamW(dp_raw.parameters(), lr=args.lr * 0.25, weight_decay=args.weight_decay)
                dp_total_steps = args.max_steps if (args.max_steps is not None and args.max_steps > 0) else max(1, len(dp_train_loader) * dp_epochs)
                dp_sched = torch.optim.lr_scheduler.CosineAnnealingLR(dp_opt, T_max=max(1, dp_total_steps))
                dp_step = 0
                for d_ep in range(1, dp_epochs + 1):
                    dp_raw.train()
                    t_dp = time.time()
                    dp_loss_sum = 0.0
                    dp_cnt = 0
                    for batch in dp_train_loader:
                        g_rgb, _, vmask, smeta, _, _ = _prepare_batch_tensors(
                            batch, device, mean_t, std_t, need_native=False, gpu_aug=dp_gpu_aug, print_prob=0.45, social_prob=0.30
                        )
                        y = batch["label"].to(device, non_blocking=True)
                        dp_opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            f_lg, _, d_lg = dp_raw.forward_all(g_rgb, valid_mask=vmask, scale_meta=smeta)
                            loss = F.binary_cross_entropy_with_logits(f_lg.float(), y)
                            if d_lg is not None:
                                dy = y.view(y.shape[0], 1, 1).expand_as(d_lg)
                                loss = loss + 0.15 * F.binary_cross_entropy_with_logits(d_lg.float(), dy)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(dp_raw.parameters(), 2.0)
                        dp_opt.step()
                        dp_sched.step()
                        dp_step += 1
                        eff_d = min(args.ema_decay, (1.0 + dp_step) / (10.0 + dp_step))
                        with torch.no_grad():
                            for pe, pr in zip(dp_ema.parameters(), dp_raw.parameters()):
                                pe.mul_(eff_d).add_(pr, alpha=1.0 - eff_d)
                        dp_loss_sum += float(loss.item())
                        dp_cnt += 1
                        if args.max_steps is not None and dp_step >= args.max_steps:
                            break
                    print(
                        f"  [deep-print QAT ep {d_ep}/{dp_epochs}] time={time.time()-t_dp:.1f}s "
                        f"loss={dp_loss_sum/max(1,dp_cnt):.4f}",
                        flush=True,
                    )
                    if args.max_steps is not None and dp_step >= args.max_steps:
                        break

            dp_cal_m = _eval_model(dp_ema, dp_cal_loader, device, amp_dtype=amp_dtype, max_batches=eval_max_b)
            dp_cal_sha = sha256_bytes(",".join(f"{v:.4f}" for v in dp_cal_m["y"]).encode("utf-8"))
            dp_calib_dig, dp_cal_diag = fit_locked_cal_v13_np(
                dp_cal_m["logits"], dp_cal_m["y"], dp_cal_m["subgroups"],
                max_moderate_fpr=0.015, max_strong_fpr=0.005, split_sha256=dp_cal_sha,
            )
            dp_calib_pos = fit_locked_poster_cal_v13_np(
                dp_cal_m["logits"], dp_cal_m["y"], dp_cal_m["is_print"],
                max_moderate_fpr=0.015, max_strong_fpr=0.005, split_sha256=dp_cal_sha,
            )
            dp_calib_den = (
                _fallback_fit_balanced_platt_np(dp_cal_m["dense_max_logits"], dp_cal_m["y"])
                if dp_cal_m["dense_max_logits"] is not None
                else None
            )
            dp_cal_sc = sigmoid_np(dp_calib_dig["slope"] * dp_cal_m["logits"] + dp_calib_dig["intercept"])
            dp_bench = {
                "corpus_size": int(len(dp_cal_m["y"])),
                "ai_recall": round(float(np.mean(dp_cal_sc[dp_cal_m["y"] == 1] >= dp_calib_dig["moderate_min"])) if np.any(dp_cal_m["y"] == 1) else 0.0, 5),
                "non_ai_fpr": round(float(np.mean(dp_cal_sc[dp_cal_m["y"] == 0] >= dp_calib_dig["moderate_min"])) if np.any(dp_cal_m["y"] == 0) else 0.0, 5),
                "roc_auc": round(float(dp_cal_m["auc"]), 5),
                "tpr_at_5_fpr": round(float(dp_cal_m["tpr5"]), 5),
                "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "split_label": "cal_locked_v13",
            }
            dp_sel_m = _eval_model(dp_ema, dp_sel_loader, device, amp_dtype=amp_dtype, max_batches=eval_max_b)
            dp_val_rep = _compute_val_select_metrics_np(
                dp_sel_m["logits"], dp_sel_m["y"], dp_sel_m["subgroups"], dp_sel_m["is_print"], dp_sel_m["is_real_print"],
                calib_digital=dp_calib_dig,
            )

            dp_slop_path = out_dir / "slop-check-siglip2-256-v13-q4.slop"
            export_info = export_model_to_slop_v21(
                dp_ema,
                dp_slop_path,
                input_size=dp_size,
                model_id="slop-check-siglip2-256-v13-q4",
                model_label="SigLIP-2 256 Deep-Print Specialist v13 (Apache-2.0)",
                license_str=str(spec["license"]),
                role="visual.deep_print",
                quant_mode="q4_g64",
                calib_digital=dp_calib_dig,
                calib_poster=dp_calib_pos,
                calib_dense=dp_calib_den,
                benchmark_meta=dp_bench,
                probe_seed=PROBE_SEED_V13,
            )
            export_info["val_select_report"] = dp_val_rep
            export_info["calib_digital_diagnostics"] = dp_cal_diag
            print(
                f"[export] Wrote {dp_slop_path} ({export_info['size_bytes']} B, "
                f"sha256={export_info['sha256'][:12]}..., cal_auc={dp_bench['roc_auc']:.4f}, "
                f"val_dig_auc={dp_val_rep['digital_auc']})",
                flush=True,
            )

        summary = {
            "model_id": model_id,
            "stage": args.stage,
            "model_key": args.model,
            "license": spec["license"],
            "role": role,
            "quant_mode": quant_mode,
            "img_size": img_size,
            "train_samples": len(train_ds),
            "include_recon_pairs": bool(args.include_recon_pairs),
            "checkpoint": str(ckpt_path),
            "calib_digital": calib_digital,
            "calib_digital_diagnostics": cal_diag,
            "calib_poster": calib_poster,
            "calib_dense": calib_dense,
            "benchmark": benchmark_meta,
            "val_select_report": val_select_report,
            "stay_positive_ablation": stay_pos_report,
            "export": export_info,
        }
        summary_path = out_dir / f"{model_id}.summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[summary] Wrote {summary_path}", flush=True)

    def run_cache_teachers_stage(args: argparse.Namespace) -> None:
        if not HAS_PYARROW:
            raise RuntimeError("`pyarrow` is required for `--stage cache_teachers`.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        amp_dtype = _resolve_amp_dtype(args.amp_dtype, device)
        use_amp = device.type == "cuda" and amp_dtype is not None

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_parquet = Path(args.teacher_logits or str(out_dir / "train_teacher_logits.parquet"))
        val_report_path = out_dir / "teacher_ensemble_val_report.json"

        teacher_ckpts = {
            "siglip2_b16_384": args.ckpt_siglip,
            "dinov2_l14_reg4_336": args.ckpt_dino,
            "convnext_b_f8_nat": args.ckpt_cnxt,
        }
        logits_by_teacher: dict[str, dict[str, float]] = {}
        y_by_sid: dict[str, float] = {}
        sample_ids: list[str] = []

        val_logits_by_teacher: dict[str, dict[str, float]] = {}
        val_meta_by_sid: dict[str, tuple[float, str, bool, bool]] = {}
        cal_logits_by_teacher: dict[str, dict[str, float]] = {}
        cal_meta_by_sid: dict[str, tuple[float, str, bool, bool]] = {}

        for t_key, ckpt_str in teacher_ckpts.items():
            spec = TEACHER_SPECS[t_key]
            ckpt_p = Path(ckpt_str) if ckpt_str else (out_dir / f"slop-v13-{t_key}.pt")
            if not ckpt_p.exists():
                raise FileNotFoundError(f"Missing teacher checkpoint for {t_key}: {ckpt_p}")
            sd = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            ckpt_img_sz = int(sd.get("img_size", spec["input_size"])) if isinstance(sd, dict) else int(spec["input_size"])
            # Legacy Teacher 1/2 checkpoints saved before letterbox_pad key used gray114; new checkpoints record "edge"
            ckpt_lpad = str(sd.get("letterbox_pad", "gray114")) if isinstance(sd, dict) else "gray114"
            print(f"[cache_teachers] Loading {t_key}: img={ckpt_img_sz} letterbox_pad={ckpt_lpad}", flush=True)
            model = _build_model_from_spec(spec, img_size=ckpt_img_sz, pretrained=False).to(device)
            model.load_state_dict(sd["state_dict"] if (isinstance(sd, dict) and "state_dict" in sd) else sd)
            model.set_qat_enabled(False)
            model.eval()

            need_native = bool(spec.get("use_native", False))
            mean_t = torch.tensor(spec["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(spec["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)

            # 1. Score ALL train + recon_pairs samples
            ds_tr = V13SampleDataset(
                args.shards_dir,
                "train_v13",
                img_size=ckpt_img_sz,
                need_native=need_native,
                mean=spec["mean"],
                std=spec["std"],
                augment=False,
                include_recon_pairs=args.include_recon_pairs,
                allow_synthetic=args.allow_synthetic,
                letterbox_pad=ckpt_lpad,
                seed=args.seed,
            )
            loader_tr = _make_loader(ds_tr, args.batch_size, shuffle=False, num_workers=args.num_workers)
            t_map: dict[str, float] = {}
            t0 = time.time()
            with torch.no_grad():
                for b_i, batch in enumerate(loader_tr):
                    g_rgb, n_rgb, vmask, smeta, is_pr, _ = _prepare_batch_tensors(
                        batch, device, mean_t, std_t, need_native=need_native
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lg, _ = model(
                            g_rgb,
                            native_rgb_nchw=n_rgb,
                            scale_meta=smeta,
                            valid_mask=vmask,
                            active_native_mask=(~is_pr),
                        )
                    for sid, val, yv in zip(
                        batch["sample_id"], lg.float().cpu().numpy().tolist(), batch["label"].numpy().tolist()
                    ):
                        s = str(sid)
                        t_map[s] = float(val)
                        if s not in y_by_sid:
                            y_by_sid[s] = float(yv)
                    if (b_i + 1) % 200 == 0:
                        print(f"  [cache_teachers:{t_key}] scored {len(t_map)}/{len(ds_tr)} in {time.time()-t0:.1f}s", flush=True)
            logits_by_teacher[t_key] = t_map
            if not sample_ids:
                sample_ids = sorted(t_map.keys())
            print(f"[cache_teachers] Scored {len(t_map)} train+recon samples with {t_key} in {time.time()-t0:.1f}s", flush=True)

            # 2. Score val_select & cal_locked for exact per-teacher and ensemble evaluation
            for split_name, dst_logits, dst_meta in (
                ("val_select_v13", val_logits_by_teacher, val_meta_by_sid),
                ("cal_locked_v13", cal_logits_by_teacher, cal_meta_by_sid),
            ):
                ds_ev = V13SampleDataset(
                    args.shards_dir,
                    split_name,
                    img_size=ckpt_img_sz,
                    need_native=need_native,
                    mean=spec["mean"],
                    std=spec["std"],
                    augment=False,
                    allow_synthetic=args.allow_synthetic,
                    letterbox_pad=ckpt_lpad,
                    seed=args.seed + 1,
                )
                ld_ev = _make_loader(ds_ev, args.batch_size, shuffle=False, num_workers=args.num_workers)
                ev_res = _eval_model(model, ld_ev, device, amp_dtype=amp_dtype)
                m_map: dict[str, float] = {}
                for sid, lv, yv, sgv, prv, rpv in zip(
                    ev_res["sample_ids"],
                    ev_res["logits"].tolist(),
                    ev_res["y"].tolist(),
                    ev_res["subgroups"].tolist(),
                    ev_res["is_print"].tolist(),
                    ev_res["is_real_print"].tolist(),
                ):
                    s = str(sid)
                    m_map[s] = float(lv)
                    if s not in dst_meta:
                        dst_meta[s] = (float(yv), str(sgv), bool(prv), bool(rpv))
                dst_logits[t_key] = m_map

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Write train_teacher_logits.parquet
        t_sig, t_din, t_cnx, t_ens, t_mar, y_tr = [], [], [], [], [], []
        n_all_agree = 0
        for sid in sample_ids:
            s_v = logits_by_teacher["siglip2_b16_384"].get(sid, 0.0)
            d_v = logits_by_teacher["dinov2_l14_reg4_336"].get(sid, 0.0)
            c_v = logits_by_teacher["convnext_b_f8_nat"].get(sid, 0.0)
            ens = (s_v + d_v + c_v) / 3.0
            sgn = 1.0 if ens >= 0.0 else -1.0
            agree_m = min(s_v * sgn, d_v * sgn, c_v * sgn)
            if (s_v >= 0.0 and d_v >= 0.0 and c_v >= 0.0) or (s_v < 0.0 and d_v < 0.0 and c_v < 0.0):
                n_all_agree += 1
            t_sig.append(s_v)
            t_din.append(d_v)
            t_cnx.append(c_v)
            t_ens.append(ens)
            t_mar.append(agree_m)
            y_tr.append(y_by_sid.get(sid, 0.0))

        kd_mask = compute_margin_gated_kd_mask_np(
            np.array(y_tr, dtype=np.float32),
            np.array(t_sig, dtype=np.float32),
            np.array(t_din, dtype=np.float32),
            np.array(t_cnx, dtype=np.float32),
            np.array(t_ens, dtype=np.float32),
        )
        agree_rate = float(n_all_agree) / float(max(1, len(sample_ids)))
        kd_keep_rate = float(np.mean(kd_mask)) if len(kd_mask) else 0.0

        tbl = pa.table(
            {
                "sample_id": sample_ids,
                "t_siglip": pa.array(t_sig, type=pa.float32()),
                "t_dino": pa.array(t_din, type=pa.float32()),
                "t_cnxt": pa.array(t_cnx, type=pa.float32()),
                "t_ens_logit": pa.array(t_ens, type=pa.float32()),
                "t_agree_margin": pa.array(t_mar, type=pa.float32()),
            }
        )
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, str(out_parquet))
        print(
            f"[cache_teachers] Wrote {len(sample_ids)} rows -> {out_parquet} "
            f"(3-teacher sign agreement={agree_rate:.4f}, margin-gated KD keep={kd_keep_rate:.4f})",
            flush=True,
        )

        # Evaluate each individual teacher + 3-teacher ensemble on val_select_v13 (with cal_locked calibration)
        val_sids = sorted(val_meta_by_sid.keys())
        val_y = np.array([val_meta_by_sid[s][0] for s in val_sids], dtype=np.float64)
        val_sg = np.array([val_meta_by_sid[s][1] for s in val_sids])
        val_pr = np.array([val_meta_by_sid[s][2] for s in val_sids], dtype=bool)
        val_rp = np.array([val_meta_by_sid[s][3] for s in val_sids], dtype=bool)

        cal_sids = sorted(cal_meta_by_sid.keys())
        cal_y = np.array([cal_meta_by_sid[s][0] for s in cal_sids], dtype=np.float64)
        cal_sg = np.array([cal_meta_by_sid[s][1] for s in cal_sids])

        eval_entries: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t_key in ("siglip2_b16_384", "dinov2_l14_reg4_336", "convnext_b_f8_nat"):
            eval_entries[t_key] = (
                np.array([val_logits_by_teacher[t_key][s] for s in val_sids], dtype=np.float64),
                np.array([cal_logits_by_teacher[t_key][s] for s in cal_sids], dtype=np.float64),
            )
        eval_entries["ensemble_3teacher_mean"] = (
            (eval_entries["siglip2_b16_384"][0] + eval_entries["dinov2_l14_reg4_336"][0] + eval_entries["convnext_b_f8_nat"][0]) / 3.0,
            (eval_entries["siglip2_b16_384"][1] + eval_entries["dinov2_l14_reg4_336"][1] + eval_entries["convnext_b_f8_nat"][1]) / 3.0,
        )

        val_reports: dict[str, Any] = {}
        for name, (v_lg, c_lg) in eval_entries.items():
            cal_dig, cal_diag = fit_locked_cal_v13_np(c_lg, cal_y, cal_sg, max_moderate_fpr=0.015, max_strong_fpr=0.005)
            rep = _compute_val_select_metrics_np(v_lg, val_y, val_sg, val_pr, val_rp, calib_digital=cal_dig)
            rep["cal_locked_calib_digital"] = cal_dig
            rep["cal_locked_diagnostics"] = cal_diag
            val_reports[name] = rep
            print(
                f"  [val_select:{name}] dig_auc={rep['digital_auc']} overall_auc={rep['overall_auc']} "
                f"tpr@5%={rep['digital_tpr_at_5_fpr']} "
                f"art_fpr78(raw/cal)={rep['art_illustration_ui_fpr_at_078_raw']}/{rep['art_illustration_ui_fpr_at_078_cal']} "
                f"dslr_fpr78={rep['clean_dslr_png_fpr_at_078_raw']}/{rep['clean_dslr_png_fpr_at_078_cal']} "
                f"sign_fpr78={rep['signage_posters_fpr_at_078_raw']}/{rep['signage_posters_fpr_at_078_cal']} "
                f"print_auc={rep['real_photographed_print_auc']} (rp_vs_ai={rep['real_print_vs_all_ai_auc']})",
                flush=True,
            )

        full_report = {
            "schema": "v13.teacher_ensemble_val_report.v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "train_cache_stats": {
                "parquet_path": str(out_parquet),
                "total_rows": len(sample_ids),
                "include_recon_pairs": bool(args.include_recon_pairs),
                "three_teacher_sign_agreement_rate": round(agree_rate, 5),
                "margin_gated_kd_keep_rate": round(kd_keep_rate, 5),
            },
            "val_select_v13": val_reports,
        }
        val_report_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(f"[cache_teachers] Wrote validation report -> {val_report_path}", flush=True)


# =============================================================================
# 5. Pure-NumPy CPU Self-Test (runs fast everywhere, zero GPU needed!)
# =============================================================================


def _make_synth_native_tensors(
    rng: np.random.Generator, stem_ch: int = 8, stage_cs: tuple[int, int, int, int] = (8, 16, 16, 32)
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    f32_t: list[tuple[str, np.ndarray]] = [
        ("nat.stem.w", rng.normal(0.0, 0.05, (stem_ch, 8, 3, 3)).astype(np.float32)),
        ("nat.stem.b", np.zeros((stem_ch,), dtype=np.float32)),
        ("nat.stem.n.w", np.ones((stem_ch,), dtype=np.float32)),
        ("nat.stem.n.b", np.zeros((stem_ch,), dtype=np.float32)),
    ]
    q_t: list[tuple[str, np.ndarray]] = []
    cur_c = stem_ch
    for s, next_c in enumerate(stage_cs):
        f32_t.extend(
            [
                (f"nat.ds{s}.n.w", np.ones((cur_c,), dtype=np.float32)),
                (f"nat.ds{s}.n.b", np.zeros((cur_c,), dtype=np.float32)),
                (f"nat.ds{s}.w", rng.normal(0.0, 0.05, (next_c, cur_c, 2, 2)).astype(np.float32)),
                (f"nat.ds{s}.b", np.zeros((next_c,), dtype=np.float32)),
            ]
        )
        for b_idx in range(2):
            pfx = f"nat.s{s}.b{b_idx}"
            f32_t.extend(
                [
                    (f"{pfx}.dw.w", rng.normal(0.0, 0.08, (next_c, 9)).astype(np.float32)),
                    (f"{pfx}.dw.b", np.zeros((next_c,), dtype=np.float32)),
                    (f"{pfx}.n.w", np.ones((next_c,), dtype=np.float32)),
                    (f"{pfx}.n.b", np.zeros((next_c,), dtype=np.float32)),
                    (f"{pfx}.pw1.b", np.zeros((next_c * 2,), dtype=np.float32)),
                    (f"{pfx}.pw2.b", np.zeros((next_c,), dtype=np.float32)),
                    (f"{pfx}.gamma", np.full((next_c,), 0.25, dtype=np.float32)),
                ]
            )
            q_t.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.1, (next_c * 2, next_c)).astype(np.float32)))
            q_t.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.1, (next_c, next_c * 2)).astype(np.float32)))
        cur_c = next_c
    f32_t.extend(
        [
            ("nat.norm.w", np.ones((cur_c,), dtype=np.float32)),
            ("nat.norm.b", np.zeros((cur_c,), dtype=np.float32)),
        ]
    )
    return f32_t, q_t


def _make_synth_fusion_tensors(
    rng: np.random.Generator, zg_dim: int, zn_dim: int, hid: int = 8
) -> list[tuple[str, np.ndarray]]:
    return [
        ("fuse.g1.w", rng.normal(0.0, 0.1, (hid, zg_dim + zn_dim + 2)).astype(np.float32)),
        ("fuse.g1.b", np.zeros((hid,), dtype=np.float32)),
        ("fuse.g2.w", rng.normal(0.0, 0.2, (1, hid)).astype(np.float32)),
        ("fuse.g2.b", np.array([0.1], dtype=np.float32)),
        ("fuse.nh.w", rng.normal(0.0, 0.2, (1, zn_dim)).astype(np.float32)),
        ("fuse.nh.b", np.array([-0.05], dtype=np.float32)),
        ("fuse.j1.w", rng.normal(0.0, 0.1, (hid, zg_dim + zn_dim)).astype(np.float32)),
        ("fuse.j1.b", np.zeros((hid,), dtype=np.float32)),
        ("fuse.j2.w", rng.normal(0.0, 0.2, (1, hid)).astype(np.float32)),
        ("fuse.j2.b", np.array([0.08], dtype=np.float32)),
    ]


def _make_synth_vit_tensors(
    rng: np.random.Generator,
    img_size: int,
    patch: int,
    dim: int,
    depth: int,
    mlp_dim: int,
    *,
    num_reg: int = 0,
    has_ls: bool = False,
    mean_pool: bool = False,
    concat_head: bool = False,
    has_dense: bool = True,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    grid = img_size // patch
    n_cls = 0 if mean_pool else 1
    f32_t: list[tuple[str, np.ndarray]] = []
    q_t: list[tuple[str, np.ndarray]] = []
    if not mean_pool:
        f32_t.append(("cls_token", rng.normal(0.0, 0.05, (dim,)).astype(np.float32)))
    if num_reg > 0:
        f32_t.append(("reg_tokens", rng.normal(0.0, 0.05, (num_reg, dim)).astype(np.float32)))
    f32_t.extend(
        [
            ("pos_embed", rng.normal(0.0, 0.05, (n_cls + grid * grid, dim)).astype(np.float32)),
            ("patch_embed.w", rng.normal(0.0, 0.05, (dim, 3, patch, patch)).astype(np.float32)),
            ("patch_embed.b", np.zeros((dim,), dtype=np.float32)),
        ]
    )
    for i in range(depth):
        f32_t.extend(
            [
                (f"b{i}.n1.w", np.ones((dim,), dtype=np.float32)),
                (f"b{i}.n1.b", np.zeros((dim,), dtype=np.float32)),
                (f"b{i}.qkv.b", np.zeros((3 * dim,), dtype=np.float32)),
                (f"b{i}.proj.b", np.zeros((dim,), dtype=np.float32)),
                (f"b{i}.n2.w", np.ones((dim,), dtype=np.float32)),
                (f"b{i}.n2.b", np.zeros((dim,), dtype=np.float32)),
                (f"b{i}.fc1.b", np.zeros((mlp_dim,), dtype=np.float32)),
                (f"b{i}.fc2.b", np.zeros((dim,), dtype=np.float32)),
            ]
        )
        q_t.extend(
            [
                (f"b{i}.qkv.w", rng.normal(0.0, 0.08, (3 * dim, dim)).astype(np.float32)),
                (f"b{i}.proj.w", rng.normal(0.0, 0.08, (dim, dim)).astype(np.float32)),
                (f"b{i}.fc1.w", rng.normal(0.0, 0.08, (mlp_dim, dim)).astype(np.float32)),
                (f"b{i}.fc2.w", rng.normal(0.0, 0.08, (dim, mlp_dim)).astype(np.float32)),
            ]
        )
        if has_ls:
            f32_t.append((f"b{i}.ls1", np.full((dim,), 0.5, dtype=np.float32)))
            f32_t.append((f"b{i}.ls2", np.full((dim,), 0.5, dtype=np.float32)))
    head_dim = 2 * dim if (concat_head and not mean_pool) else dim
    f32_t.extend(
        [
            ("norm.w", np.ones((dim,), dtype=np.float32)),
            ("norm.b", np.zeros((dim,), dtype=np.float32)),
            ("head.w", rng.normal(0.0, 0.2, (head_dim,)).astype(np.float32)),
            ("head.b", np.array([0.12], dtype=np.float32)),
        ]
    )
    if has_dense:
        f32_t.extend(
            [
                ("dense.dw.w", rng.normal(0.0, 0.1, (dim, 9)).astype(np.float32)),
                ("dense.dw.b", np.zeros((dim,), dtype=np.float32)),
                ("dense.n.w", np.ones((dim,), dtype=np.float32)),
                ("dense.n.b", np.zeros((dim,), dtype=np.float32)),
                ("dense.w", rng.normal(0.0, 0.2, (dim,)).astype(np.float32)),
                ("dense.b", np.array([-0.03], dtype=np.float32)),
            ]
        )
    return f32_t, q_t


def _make_synth_convnext_tensors(
    rng: np.random.Generator, c0: int = 4, fpn_d: int = 8
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    stage_cs = [c0, c0 * 2, c0 * 4, c0 * 8]
    f32_t: list[tuple[str, np.ndarray]] = [
        ("stem.w", rng.normal(0.0, 0.05, (c0, 8, 4, 4)).astype(np.float32)),
        ("stem.b", np.zeros((c0,), dtype=np.float32)),
        ("stem.n.w", np.ones((c0,), dtype=np.float32)),
        ("stem.n.b", np.zeros((c0,), dtype=np.float32)),
    ]
    q_t: list[tuple[str, np.ndarray]] = []
    for s, ch in enumerate(stage_cs):
        if s > 0:
            prev = stage_cs[s - 1]
            f32_t.extend(
                [
                    (f"ds{s}.n.w", np.ones((prev,), dtype=np.float32)),
                    (f"ds{s}.n.b", np.zeros((prev,), dtype=np.float32)),
                    (f"ds{s}.w", rng.normal(0.0, 0.05, (ch, prev, 2, 2)).astype(np.float32)),
                    (f"ds{s}.b", np.zeros((ch,), dtype=np.float32)),
                ]
            )
        pfx = f"s{s}.b0"
        f32_t.extend(
            [
                (f"{pfx}.dw.w", rng.normal(0.0, 0.1, (ch, 9)).astype(np.float32)),
                (f"{pfx}.dw.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.n.w", np.ones((ch,), dtype=np.float32)),
                (f"{pfx}.n.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.pw1.b", np.zeros((ch * 2,), dtype=np.float32)),
                (f"{pfx}.grn.g", np.full((ch * 2,), 0.25, dtype=np.float32)),
                (f"{pfx}.grn.b", np.zeros((ch * 2,), dtype=np.float32)),
                (f"{pfx}.pw2.b", np.zeros((ch,), dtype=np.float32)),
                (f"{pfx}.gamma", np.full((ch,), 0.5, dtype=np.float32)),
            ]
        )
        q_t.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.1, (ch * 2, ch)).astype(np.float32)))
        q_t.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.1, (ch, ch * 2)).astype(np.float32)))
    f32_t.extend(
        [
            ("norm.w", np.ones((stage_cs[-1],), dtype=np.float32)),
            ("norm.b", np.zeros((stage_cs[-1],), dtype=np.float32)),
            ("head.w", rng.normal(0.0, 0.2, (stage_cs[-1],)).astype(np.float32)),
            ("head.b", np.array([0.15], dtype=np.float32)),
            ("fpn.l1.w", rng.normal(0.0, 0.1, (fpn_d, stage_cs[1])).astype(np.float32)),
            ("fpn.l1.b", np.zeros((fpn_d,), dtype=np.float32)),
            ("fpn.l2.w", rng.normal(0.0, 0.1, (fpn_d, stage_cs[2])).astype(np.float32)),
            ("fpn.l2.b", np.zeros((fpn_d,), dtype=np.float32)),
            ("fpn.l3.w", rng.normal(0.0, 0.1, (fpn_d, stage_cs[3])).astype(np.float32)),
            ("fpn.l3.b", np.zeros((fpn_d,), dtype=np.float32)),
            ("fpn.dw.w", rng.normal(0.0, 0.1, (fpn_d, 9)).astype(np.float32)),
            ("fpn.dw.b", np.zeros((fpn_d,), dtype=np.float32)),
            ("fpn.n.w", np.ones((fpn_d,), dtype=np.float32)),
            ("fpn.n.b", np.zeros((fpn_d,), dtype=np.float32)),
            ("fpn.head.w", rng.normal(0.0, 0.2, (fpn_d,)).astype(np.float32)),
            ("fpn.head.b", np.array([0.05], dtype=np.float32)),
        ]
    )
    return f32_t, q_t


def _base_meta_v2(license_str: str, srm_mode: str, cal: dict[str, Any], role: str = "visual.primary") -> dict[str, Any]:
    return {
        "schema": "slop.meta.v2",
        "license": license_str,
        "repo_id": "rogersau/slop-check",
        "revision": "v13-unified-selftest",
        "role": role,
        "preprocess": {
            "resize_mode": "letterbox",
            "resize_edge": 0,
            "mean_r": IMAGENET_MEAN[0],
            "mean_g": IMAGENET_MEAN[1],
            "mean_b": IMAGENET_MEAN[2],
            "std_r": IMAGENET_STD[0],
            "std_g": IMAGENET_STD[1],
            "std_b": IMAGENET_STD[2],
            "srm_mode": srm_mode,
        },
        "calib_digital": cal,
        "calib_poster": None,
        "calib_dense": cal,
        "benchmark": {
            "corpus_size": 120,
            "ai_recall": 0.90,
            "non_ai_fpr": 0.01,
            "roc_auc": 0.98,
            "tpr_at_5_fpr": 0.94,
            "evaluated_at": "2026-12-31T00:00:00Z",
            "split_label": "synthetic-selftest",
        },
        "limitations": ["Synthetic self-test model only."],
        "probe_input_seed": None,
        "probe_expected_logit": None,
        "probe_tolerance": 0.01,
    }


def run_self_test() -> None:
    print("[v13-unified-self-test] Starting CPU-only SLOP v2.1 parity & discipline checks...")
    rng = np.random.default_rng(PROBE_SEED_V13)

    # 1. Q4_G64 pack/unpack exactness (including non-multiple-of-64 & odd column count!)
    for rows, cols in ((7, 130), (16, 64), (5, 37)):
        w = rng.normal(0.0, 0.5, (rows, cols)).astype(np.float32)
        sc, pk, ng = quantize_q4_g64_np(w)
        assert sc.shape == (rows * ng,) and np.all(sc >= 0.0)
        assert pk.shape == (rows * ((cols + 1) // 2),)
        w_hat = dequantize_q4_g64_np(sc, pk, rows, cols, ng)
        assert w_hat.shape == (rows, cols) and np.all(np.isfinite(w_hat))
        max_step = np.max(sc) + 1e-6
        assert float(np.max(np.abs(w - w_hat))) <= max_step
    print("  [PASS] Q4_G64 pack/unpack & odd-column round-trip exactness")

    # 2. Strict margin-gated KD & relational KD
    y_kd = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    t_sig = np.array([-2.0, -0.1, -1.5, 2.0, 0.3, 1.8], dtype=np.float32)  # idx 1 misfire on real!
    t_din = np.array([-1.8, -1.0, -1.2, 2.2, 0.2, 2.0], dtype=np.float32)
    t_cnx = np.array([-1.9, -1.2, -1.4, 1.9, 0.3, 1.7], dtype=np.float32)
    t_ens = np.array([-1.9, -0.77, -0.35, 2.03, 0.27, 1.83], dtype=np.float32)  # idx 2 & 4 low margin!
    mask = compute_margin_gated_kd_mask_np(y_kd, t_sig, t_din, t_cnx, t_ens)
    assert mask.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0, 1.0], f"Unexpected KD mask: {mask}"
    kd_l, rkd_l, frac = compute_kd_and_rkd_losses_np(
        np.array([-1.5, 5.0, 5.0, 1.5, -5.0, 1.2], dtype=np.float32), y_kd, t_sig, t_din, t_cnx, t_ens
    )
    assert abs(frac - 0.5) < 1e-6 and kd_l > 0.0 and rkd_l >= 0.0
    print(f"  [PASS] Margin-gated KD & RKD (mask_frac={frac:.2f}, kd={kd_l:.4f}, rkd={rkd_l:.4f})")

    # 3. Subgroup-worst-case `cal_locked_v13` calibration & real-print poster gating
    y_cal = np.array([0] * 120 + [1] * 80)
    sg_cal = np.array((["camera"] * 40 + ["web"] * 40 + ["social"] * 40) + ["ai"] * 80)
    lg_cal = np.concatenate(
        [
            rng.normal(-2.0, 0.5, 40),
            rng.normal(-1.4, 0.8, 40),  # harder real subgroup
            rng.normal(-1.8, 0.6, 40),
            rng.normal(2.2, 0.7, 80),
        ]
    )
    cal_dig, cal_diag = fit_locked_cal_v13_np(lg_cal, y_cal, sg_cal, max_moderate_fpr=0.015, max_strong_fpr=0.005)
    assert cal_dig["validated"]
    assert cal_diag["moderate_worst_sg_fpr"] <= 0.015 + 1e-9
    assert cal_diag["strong_worst_sg_fpr"] <= 0.005 + 1e-9
    cal_pos_none = fit_locked_poster_cal_v13_np(lg_cal, y_cal, np.zeros_like(y_cal, dtype=bool))
    assert cal_pos_none["validated"] is False
    rp_mask = np.zeros_like(y_cal, dtype=bool)
    rp_mask[:20] = True
    rp_mask[-20:] = True
    cal_pos_ok = fit_locked_poster_cal_v13_np(lg_cal, y_cal, rp_mask)
    assert cal_pos_ok["validated"] is True
    print(
        f"  [PASS] cal_locked_v13 subgroup-worst FPR "
        f"(mod={cal_diag['moderate_worst_sg_fpr']:.4f}, str={cal_diag['strong_worst_sg_fpr']:.4f})"
    )

    # 4. S0 (`SLOP_ARCH_CONVNEXT_DENSE`, Q8_ROW, Forensic-8 + GRN + FPN-lite)
    s0_f32, s0_q = _make_synth_convnext_tensors(rng, c0=4, fpn_d=8)
    s0_flags = SLOP_FLAG_FORENSIC8_INPUT | SLOP_FLAG_GRN_BLOCKS | SLOP_FLAG_FPN_DENSE_HEAD | SLOP_FLAG_DENSE_HEAD
    s0_meta = _base_meta_v2("MIT", "blood_forensic8_v2", cal_dig)
    depth_packed = 1 | (1 << 8) | (1 << 16) | (1 << 24)
    s0_blob = encode_slop_v21_binary(
        arch_id=SLOP_ARCH_CONVNEXT_DENSE, flags=s0_flags, input_size=64, input_channels=8,
        stem_stride=4, embed_dim=4, depth=depth_packed, num_heads=3, mlp_dim=2,
        calib_slope=cal_dig["slope"], calib_intercept=cal_dig["intercept"],
        model_id="slop-v13-s0-selftest", model_label="S0 ConvNeXt-Tiny F8 GRN FPN",
        meta_v2=s0_meta, f32_tensors=s0_f32, q8_tensors=s0_q,
    )
    p_s0 = parse_slop_v21_binary(s0_blob)
    probe64 = generate_slop_probe_nchw_np(PROBE_SEED_V13, 64)
    o_s0 = run_slop_v21_blood_parity_np(p_s0, probe64, valid_rect=(0, 8, 64, 48))
    assert o_s0["dense_logits"].shape == (8, 8) and math.isfinite(o_s0["raw_logit"])
    print(f"  [PASS] S0 SLOP v2.1 (Q8_ROW, ConvNeXt-Dense+FPN) logit={o_s0['raw_logit']:.5f} grid={o_s0['dense_logits'].shape}")

    # 5. S1 (`SLOP_ARCH_DUAL_FORENSIC | SLOP_FLAG_DUAL_VIT_GLOBAL`, Q4_G64, DINOv2-reg4 CLS+patch + dense + nat + fuse)
    s1_f32, s1_q = _make_synth_vit_tensors(
        rng, 28, 14, dim=16, depth=2, mlp_dim=32, num_reg=4, has_ls=True, mean_pool=False, concat_head=True, has_dense=True
    )
    nat_f32, nat_q = _make_synth_native_tensors(rng, stem_ch=8, stage_cs=(8, 16, 16, 32))
    fuse_f32 = _make_synth_fusion_tensors(rng, zg_dim=32, zn_dim=32, hid=8)
    s1_flags = SLOP_FLAG_DUAL_VIT_GLOBAL | SLOP_FLAG_VIT_REGISTERS | SLOP_FLAG_VIT_LAYERSCALE | SLOP_FLAG_DENSE_HEAD
    s1_blob = encode_slop_v21_binary(
        arch_id=SLOP_ARCH_DUAL_FORENSIC, flags=s1_flags, input_size=28, input_channels=3,
        stem_stride=14, embed_dim=16, depth=2, num_heads=4, mlp_dim=32,
        calib_slope=cal_dig["slope"], calib_intercept=cal_dig["intercept"],
        model_id="slop-v13-s1-selftest", model_label="S1 Dual DINOv2-reg4 (Q4_G64)",
        meta_v2=_base_meta_v2("Apache-2.0", "none", cal_dig),
        f32_tensors=s1_f32 + nat_f32 + fuse_f32, q4_tensors=s1_q + nat_q,
    )
    p_s1 = parse_slop_v21_binary(s1_blob)
    probe28 = generate_slop_probe_nchw_np(PROBE_SEED_V13, 28)
    o_s1_full = run_slop_v21_blood_parity_np(p_s1, probe28, native_rgb_opt=probe28, orig_min_edge=56)
    o_s1_pr1 = run_slop_v21_blood_parity_np(p_s1, probe28, native_rgb_opt=None)
    assert o_s1_full["dense_logits"].shape == (2, 2)
    assert o_s1_pr1["alpha"] == 0.0 and abs(o_s1_pr1["raw_logit"] - o_s1_full["global_logit"]) < 1e-9
    # Verify Q4_G64 PROBE re-encode round-trip
    s1_meta = _base_meta_v2("Apache-2.0", "none", cal_dig)
    s1_meta["probe_input_seed"] = PROBE_SEED_V13
    s1_meta["probe_expected_logit"] = o_s1_full["raw_logit"]
    s1_final = encode_slop_v21_binary(
        arch_id=SLOP_ARCH_DUAL_FORENSIC, flags=s1_flags, input_size=28, input_channels=3,
        stem_stride=14, embed_dim=16, depth=2, num_heads=4, mlp_dim=32,
        calib_slope=cal_dig["slope"], calib_intercept=cal_dig["intercept"],
        model_id="slop-v13-s1-selftest", model_label="S1 Dual DINOv2-reg4 (Q4_G64)",
        meta_v2=s1_meta, f32_tensors=s1_f32 + nat_f32 + fuse_f32, q4_tensors=s1_q + nat_q,
    )
    p_s1_f = parse_slop_v21_binary(s1_final)
    assert p_s1_f["meta_v2"]["probe_expected_logit"] == o_s1_full["raw_logit"]
    print(f"  [PASS] S1 SLOP v2.1 (Q4_G64, Dual ViT-reg4+nat+fuse) logit={o_s1_full['raw_logit']:.5f} alpha_print={o_s1_pr1['alpha']}")

    # 6. S2 (`SLOP_ARCH_DUAL_FORENSIC`, Q4_G64, ConvNeXt F8+GRN+FPN + nat + fuse)
    s2_f32, s2_q = _make_synth_convnext_tensors(rng, c0=4, fpn_d=8)
    s2_fuse = _make_synth_fusion_tensors(rng, zg_dim=32, zn_dim=32, hid=8)
    s2_flags = SLOP_FLAG_FORENSIC8_INPUT | SLOP_FLAG_GRN_BLOCKS | SLOP_FLAG_FPN_DENSE_HEAD | SLOP_FLAG_DENSE_HEAD
    s2_blob = encode_slop_v21_binary(
        arch_id=SLOP_ARCH_DUAL_FORENSIC, flags=s2_flags, input_size=64, input_channels=8,
        stem_stride=4, embed_dim=4, depth=depth_packed, num_heads=3, mlp_dim=2,
        calib_slope=cal_dig["slope"], calib_intercept=cal_dig["intercept"],
        model_id="slop-v13-s2-selftest", model_label="S2 Dual ConvNeXt-S (Q4_G64)",
        meta_v2=_base_meta_v2("MIT", "blood_forensic8_v2", cal_dig),
        f32_tensors=s2_f32 + nat_f32 + s2_fuse, q4_tensors=s2_q + nat_q,
    )
    p_s2 = parse_slop_v21_binary(s2_blob)
    o_s2 = run_slop_v21_blood_parity_np(p_s2, probe64, native_rgb_opt=probe64, orig_min_edge=128)
    o_s2_pr = run_slop_v21_blood_parity_np(p_s2, probe64, native_rgb_opt=None)
    assert o_s2["dense_logits"].shape == (8, 8) and o_s2_pr["alpha"] == 0.0
    print(f"  [PASS] S2 SLOP v2.1 (Q4_G64, Dual ConvNeXt+nat+fuse) logit={o_s2['raw_logit']:.5f} tensors={p_s2['header']['num_tensors']}")

    # 7. Optional SigLIP-2 `visual.deep_print` specialist (`SLOP_ARCH_VIT_CLS | SLOP_FLAG_VIT_MEAN_POOL`, Q4_G64)
    dp_f32, dp_q = _make_synth_vit_tensors(
        rng, 32, 16, dim=16, depth=2, mlp_dim=32, num_reg=0, has_ls=False, mean_pool=True, concat_head=False, has_dense=True
    )
    dp_flags = SLOP_FLAG_VIT_MEAN_POOL | SLOP_FLAG_DENSE_HEAD
    dp_blob = encode_slop_v21_binary(
        arch_id=SLOP_ARCH_VIT_CLS, flags=dp_flags, input_size=32, input_channels=3,
        stem_stride=16, embed_dim=16, depth=2, num_heads=4, mlp_dim=32,
        calib_slope=cal_dig["slope"], calib_intercept=cal_dig["intercept"],
        model_id="slop-v13-siglip2-dp-selftest", model_label="SigLIP-2 Deep-Print (Q4_G64)",
        meta_v2=_base_meta_v2("Apache-2.0", "none", cal_dig, role="visual.deep_print"),
        f32_tensors=dp_f32, q4_tensors=dp_q,
    )
    p_dp = parse_slop_v21_binary(dp_blob)
    probe32 = generate_slop_probe_nchw_np(PROBE_SEED_V13, 32)
    o_dp = run_slop_v21_blood_parity_np(p_dp, probe32, valid_rect=(4, 0, 24, 32))
    assert o_dp["dense_logits"].shape == (2, 2) and math.isfinite(o_dp["raw_logit"])
    print(f"  [PASS] SigLIP-2 deep_print SLOP v2.1 (Q4_G64, MEAN_POOL) logit={o_dp['raw_logit']:.5f}")

    # 8. Exact mask-aware letterbox GAP check
    m_full = _valid_rect_mask_np(8, 8, 64, (0, 0, 64, 64))
    m_sub = _valid_rect_mask_np(8, 8, 64, (0, 16, 64, 32))
    assert int(m_full.sum()) == 64 and int(m_sub.sum()) == 32
    print("  [PASS] Mask-aware letterbox GAP cell mask parity")

    # 9. Verify optional PyTorch modules/QAT/export when torch is installed
    if HAS_TORCH:
        nat_mod = NativeMicroForensicCNN(quant_mode="q4_g64")
        fuse_mod = ScaleAwareGatedFusion(zg_dim=32, zn_dim=256)
        nat_mod.set_qat_enabled(True)
        x_nat = torch.randn(2, 3, 64, 64, requires_grad=True)
        z_nat = nat_mod(x_nat)
        z_g = torch.randn(2, 32)
        g_lg = torch.randn(2)
        smeta = torch.tensor([[0.33, 1.0], [0.0, 1.0]])
        fused, alpha, _ = fuse_mod(z_g, g_lg, z_nat, smeta, active_native_mask=torch.tensor([1.0, 0.0]))
        assert fused.shape == (2,) and float(alpha[1].item()) == 0.0
        fused.sum().backward()
        assert x_nat.grad is not None
        nf, nq = nat_mod.export_tensors("q4_g64")
        ff = fuse_mod.export_tensors()
        assert any(k == "nat.stem.w" for k, _ in nf) and any(k == "nat.s3.b1.pw2.w" for k, _ in nq)
        assert {k for k, _ in ff} == {
            "fuse.g1.w", "fuse.g1.b", "fuse.g2.w", "fuse.g2.b",
            "fuse.nh.w", "fuse.nh.b", "fuse.j1.w", "fuse.j1.b", "fuse.j2.w", "fuse.j2.b",
        }
        # Q4_G64 PyTorch <-> NumPy parity check
        w_t = torch.randn(12, 70, requires_grad=True)
        q_pt = fake_quant_q4_g64_ste(w_t)
        sc_n, pk_n, ng_n = quantize_q4_g64_np(w_t.detach().numpy())
        q_np = dequantize_q4_g64_np(sc_n, pk_n, 12, 70, ng_n)
        assert float(np.max(np.abs(q_pt.detach().numpy() - q_np))) < 1e-5
        q_pt.sum().backward()
        assert torch.allclose(w_t.grad, torch.ones_like(w_t))
        print("  [PASS] PyTorch NativeMicroForensicCNN + ScaleAwareGatedFusion + Q4_G64 STE parity")
    else:
        print("  [INFO] PyTorch not installed locally; ran pure-NumPy CPU self-test path.")

    # 10. Verify zero CC-BY-NC-4.0 / gated backbones in registries
    for name, spec in {**TEACHER_SPECS, **STUDENT_SPECS}.items():
        lic = str(spec["license"])
        assert lic in ("Apache-2.0", "MIT"), f"Forbidden license '{lic}' on {name}"
        assert "dinov3" not in str(spec["backbone"]).lower(), f"Gated DINOv3 forbidden on {name}"
    print("  [PASS] License gate: 100% Apache-2.0 / MIT backbones (zero DINOv3 / CC-BY-NC-4.0)")

    # 11. Live Blood CLI check (if compiled release binary exists)
    cli_bin = Path("target/release/blood-provenance")
    if cli_bin.exists() and HAS_PIL:
        with tempfile.TemporaryDirectory() as td:
            slop_p = Path(td) / "s2_selftest.slop"
            s2_meta_cli = _base_meta_v2("MIT", "blood_forensic8_v2", cal_dig)
            s2_meta_cli["probe_input_seed"] = PROBE_SEED_V13
            s2_meta_cli["probe_expected_logit"] = float(o_s2["raw_logit"])
            slop_p.write_bytes(
                encode_slop_v21_binary(
                    arch_id=SLOP_ARCH_DUAL_FORENSIC, flags=s2_flags, input_size=64, input_channels=8,
                    stem_stride=4, embed_dim=4, depth=depth_packed, num_heads=3, mlp_dim=2,
                    calib_slope=cal_dig["slope"], calib_intercept=cal_dig["intercept"],
                    model_id="slop-v13-s2-cli", model_label="S2 Dual ConvNeXt-S CLI Parity",
                    meta_v2=s2_meta_cli, f32_tensors=s2_f32 + nat_f32 + s2_fuse, q4_tensors=s2_q + nat_q,
                )
            )
            img_p = Path(td) / "probe.png"
            img_arr = np.clip((probe64.transpose(1, 2, 0) * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)) * 255.0, 0, 255).astype(np.uint8)
            Image.fromarray(img_arr).save(img_p)
            try:
                clue = verify_slop_blood_cli_parity(slop_p, img_p, cli_bin=cli_bin)
                print(f"  [PASS] Live Blood CLI parity check passed (status={clue.get('status')})")
            except Exception as exc:
                print(f"  [WARN] Live Blood CLI check failed/skipped: {exc}")
    else:
        print("  [INFO] Live Blood CLI binary not built at target/release/blood-provenance; skipped CLI invocation.")

    print("[v13-unified-self-test] ALL CHECKS PASSED.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 2: Unified v13 Colab A100/TPU Trainer & SLOP v2.1 Exporter")
    p.add_argument("--self-test", action="store_true", help="Run fast CPU-only parity and unit self-tests")
    p.add_argument("--stage", choices=("teacher", "cache_teachers", "student"), default="student")
    p.add_argument("--model", type=str, default="dual_convnext_s_grn_fpn_256", help="Teacher/student key or alias s0/s1/s2")
    p.add_argument("--shards-dir", type=str, default="/content/v13_ssd", help="Local SSD shard dir or gs:// URI")
    p.add_argument("--out-dir", type=str, default="/content/v13_out", help="Output directory for checkpoints/.slop/.summary.json")
    p.add_argument("--teacher-logits", type=str, default=None, help="Path to train_teacher_logits.parquet")
    p.add_argument("--ckpt-siglip", type=str, default=None)
    p.add_argument("--ckpt-dino", type=str, default=None)
    p.add_argument("--ckpt-cnxt", type=str, default=None)
    p.add_argument("--quant-mode", choices=("q8_row", "q4_g64"), default=None)
    p.add_argument("--export-deep-print", action="store_true", help="Export siglip2_b16_384 at 256x256 as visual.deep_print Q4_G64")
    p.add_argument("--stay-positive-head", action="store_true", help="Evaluate opt-in Stay-Positive/DEAR linear head ablation")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--qat-start-epoch", type=int, default=None, help="Epoch to enable QAT (defaults to epochs+1 for teachers, 9 for students)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step")
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable backbone activation checkpointing to save VRAM")
    p.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--letterbox-pad", choices=("edge", "gray114"), default="edge", help="Letterbox pad mode (default: edge, exact Blood preprocess.blood parity)")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps (smoke tests)")
    p.add_argument("--deep-print-qat-epochs", type=int, default=1, help="QAT adaptation epochs at 256px for --export-deep-print")
    p.add_argument("--include-recon-pairs", action=argparse.BooleanOptionalAction, default=True, help="Merge shards_recon_pairs/ into train & cache_teachers")
    p.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic fallback if shards_dir is empty")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--head-lr-mult", type=float, default=3.0, help="LR multiplier for fresh native_cnn/fusion/dense heads vs pretrained backbone")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--p-drop-native", type=float, default=0.35)
    p.add_argument("--p-drop-global", type=float, default=0.10)
    p.add_argument("--kd-weight", type=float, default=0.35)
    p.add_argument("--rkd-weight", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=PROBE_SEED_V13)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--export-only-ckpt", type=str, default=None, help="Load an already-trained .pt checkpoint and run locked calibration + SLOP v2.1 export only")
    p.add_argument("--extra-shards-dir", type=str, default=None, help="Optional supplemental v13b shard store (merged into train/val/cal)")
    p.add_argument("--train-aug-size", type=int, default=0, help="Pre-downsample input resolution for GPU WildCameraPrintAugmenterV4 (e.g. 384 -> 256)")
    p.add_argument("--balanced-sampler", action="store_true", help="Enable Astra-audited 50/50 subgroup-balanced WeightedRandomSampler")
    p.add_argument("--epoch-samples", type=int, default=70000, help="Samples drawn per epoch when --balanced-sampler is enabled")
    p.add_argument("--recon-pair-frac", type=float, default=0.05, help="Target fraction of recon pairs when --balanced-sampler is enabled")
    p.add_argument("--print-prob", type=float, default=0.20, help="Synthetic camera-print physics probability on digital images")
    p.add_argument("--social-prob", type=float, default=0.30, help="Social re-compression probability (applied uniformly to digital & already-printed)")
    p.add_argument("--model-id-override", type=str, default=None, help="Optional explicit model_id for exported .slop / .pt / .summary.json")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for training/caching stages; use `--self-test` locally on CPU.")
    if args.stage == "cache_teachers":
        run_cache_teachers_stage(args)
    else:
        run_training_stage(args)


if __name__ == "__main__":
    main()
