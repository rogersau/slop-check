#!/usr/bin/env python3
"""
Shared `SLOP` v1 / v2.1 Codec, Forensic-8 Residual Bank, Blood-Exact Activation+Weight QAT
(`Q8_ROW` & `Q4_G64`), Pure-NumPy Blood-Parity Reference Interpreters (ViT, ConvNeXt,
Dual-Forensic), and Cross-Runtime (Python <-> Blood CLI) Parity Verification Library.

Bit-exact mirror of:
  - `packages/prov_visual/slop_format.blood` (`SLOP` v1 & v2.1 header, `SlopV2Meta` JSON,
    `Q8_ROW`, and `Q4_G64`)
  - `packages/prov_visual/slop_engine.blood` (`compute_forensic8_channels_nchw`,
    `compute_srm3_channels_nchw`, `quantize_row_i8_blocks`, `grn_nhwc_inplace`,
    ViT v2 reg4/LayerScale/mean-pool/dense, ConvNeXt FPN-lite/Q4, Dual-Forensic
    native 1:1 micro-CNN + scale-aware gated fusion, and deterministic
    `generate_slop_probe_nchw`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Any
import zlib

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

SLOP_MAGIC = b"SLOP"
SLOP_VERSION_V1 = 1
SLOP_VERSION_V2 = 2
SLOP_HEADER_BYTES = 256
SLOP_TENSOR_DESC_BYTES = 64
SLOP_MAX_TENSORS = 1024

SLOP_ARCH_VIT_CLS = 1
SLOP_ARCH_CONVNEXT_DENSE = 2
SLOP_ARCH_DUAL_FORENSIC = 3

SLOP_FLAG_SRM_INPUT = 1
SLOP_FLAG_DENSE_HEAD = 2
SLOP_FLAG_POSTER_CALIBRATED = 4
SLOP_FLAG_FORENSIC8_INPUT = 8
SLOP_FLAG_FPN_DENSE_HEAD = 16
SLOP_FLAG_GRN_BLOCKS = 32
SLOP_FLAG_VIT_REGISTERS = 64
SLOP_FLAG_VIT_LAYERSCALE = 128
SLOP_FLAG_VIT_MEAN_POOL = 256
SLOP_FLAG_DUAL_VIT_GLOBAL = 512

SLOP_DTYPE_F32 = 0
SLOP_DTYPE_Q8_ROW = 2
SLOP_DTYPE_Q4_G64 = 3

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
STD_THRESHOLDS = (0.35, 0.78, 0.85)
POSTER_THRESHOLDS = (0.35, 0.88, 0.94)


def sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    c = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return np.where(c >= 0.0, 1.0 / (1.0 + np.exp(-c)), np.exp(c) / (1.0 + np.exp(c)))


def generate_slop_probe_nchw_np(seed: int, size: int) -> np.ndarray:
    """
    Bit-exact mirror of `packages/prov_visual/slop_engine.blood::generate_slop_probe_nchw`.
    Deterministic 3-channel `[3, size, size]` float32 probe tensor using u32 LCG.
    """
    total = 3 * int(size) * int(size)
    out = np.empty(total, dtype=np.float32)
    state = int(seed) & 0xFFFFFFFF
    for i in range(total):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        bucket = np.float32((state >> 16) & 0xFFFF) / np.float32(32767.5) - np.float32(1.0)
        out[i] = bucket * np.float32(1.25)
    return out.reshape(3, int(size), int(size))


def compute_srm3_np(nchw_rgb: np.ndarray) -> np.ndarray:
    """
    Bit-exact mirror of `packages/prov_visual/slop_engine.blood::compute_srm3_channels_nchw`.
    Computes 3 high-pass SRM residual channels `[3, H, W]` from normalized RGB `[3, H, W]`.
    """
    arr = np.asarray(nchw_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise ValueError(f"SRM3 expects [3, H, W], got {arr.shape}")
    _, h, w = arr.shape
    luma = (
        np.float32(0.299) * arr[0]
        + np.float32(0.587) * arr[1]
        + np.float32(0.114) * arr[2]
    )
    out = np.zeros((3, h, w), dtype=np.float32)
    if h >= 3 and w >= 3:
        c = luma[1:-1, 1:-1]
        n = luma[:-2, 1:-1]
        s = luma[2:, 1:-1]
        l = luma[1:-1, :-2]
        r = luma[1:-1, 2:]
        nw = luma[:-2, :-2]
        ne = luma[:-2, 2:]
        sw = luma[2:, :-2]
        se = luma[2:, 2:]
        f0 = (np.float32(-4.0) * c + n + s + l + r) * np.float32(0.25)
        f1 = (np.float32(-4.0) * c + np.float32(2.0) * (n + s + l + r) - (nw + ne + sw + se)) * np.float32(0.25)
        f2 = (np.float32(-4.0) * c + nw + ne + sw + se) * np.float32(0.25)
        out[0, 1:-1, 1:-1] = np.clip(f0, np.float32(-3.0), np.float32(3.0))
        out[1, 1:-1, 1:-1] = np.clip(f1, np.float32(-3.0), np.float32(3.0))
        out[2, 1:-1, 1:-1] = np.clip(f2, np.float32(-3.0), np.float32(3.0))
    return out


def compute_forensic8_np(
    nchw_norm_rgb: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """
    Bit-exact mirror of `packages/prov_visual/slop_engine.blood::compute_forensic8_channels_nchw`.
    Computes 8 channels `[8, H, W]` from normalized RGB `[3, H, W]` (or `[B, 3, H, W]`):
      - Ch 0..2: normalized R, G, B
      - Ch 3..5: raw [0,1] BT.601 luma 3x3 SRM residuals (Laplacian, KV, Diagonal)
      - Ch 6..7: raw [0,1] BT.601 Cb & Cr high-pass residuals (`(C - mean3x3(C)) * 4.0`)
    Uses edge-replicate border padding (zero artificial 1px zero-ring) and clamps to `[-3, 3]`.
    """
    arr = np.asarray(nchw_norm_rgb, dtype=np.float32)
    squeeze = arr.ndim == 3
    if squeeze:
        arr = arr[None, ...]
    m = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
    raw = np.clip(arr * s + m, np.float32(0.0), np.float32(1.0))
    r, g, b = raw[:, 0:1], raw[:, 1:2], raw[:, 2:3]

    y = np.float32(0.299) * r + np.float32(0.587) * g + np.float32(0.114) * b
    cb = np.float32(-0.168736) * r - np.float32(0.331264) * g + np.float32(0.5) * b
    cr = np.float32(0.5) * r - np.float32(0.418688) * g - np.float32(0.081312) * b

    yp = np.pad(y, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    cbp = np.pad(cb, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    crp = np.pad(cr, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")

    c = yp[:, :, 1:-1, 1:-1]
    n = yp[:, :, :-2, 1:-1]
    s_n = yp[:, :, 2:, 1:-1]
    l = yp[:, :, 1:-1, :-2]
    r_n = yp[:, :, 1:-1, 2:]
    nw = yp[:, :, :-2, :-2]
    ne = yp[:, :, :-2, 2:]
    sw = yp[:, :, 2:, :-2]
    se = yp[:, :, 2:, 2:]

    f0 = np.clip(np.float32(-4.0) * c + n + s_n + l + r_n, np.float32(-3.0), np.float32(3.0))
    f1 = np.clip(
        np.float32(-4.0) * c + np.float32(2.0) * (n + s_n + l + r_n) - (nw + ne + sw + se),
        np.float32(-3.0),
        np.float32(3.0),
    )
    f2 = np.clip(np.float32(-4.0) * c + nw + ne + sw + se, np.float32(-3.0), np.float32(3.0))

    inv9 = np.float32(1.0 / 9.0)
    cb_sum = (
        cbp[:, :, :-2, :-2] + cbp[:, :, :-2, 1:-1] + cbp[:, :, :-2, 2:]
        + cbp[:, :, 1:-1, :-2] + cbp[:, :, 1:-1, 1:-1] + cbp[:, :, 1:-1, 2:]
        + cbp[:, :, 2:, :-2] + cbp[:, :, 2:, 1:-1] + cbp[:, :, 2:, 2:]
    )
    cr_sum = (
        crp[:, :, :-2, :-2] + crp[:, :, :-2, 1:-1] + crp[:, :, :-2, 2:]
        + crp[:, :, 1:-1, :-2] + crp[:, :, 1:-1, 1:-1] + crp[:, :, 1:-1, 2:]
        + crp[:, :, 2:, :-2] + crp[:, :, 2:, 1:-1] + crp[:, :, 2:, 2:]
    )
    cb_hp = np.clip((cb - cb_sum * inv9) * np.float32(4.0), np.float32(-3.0), np.float32(3.0))
    cr_hp = np.clip((cr - cr_sum * inv9) * np.float32(4.0), np.float32(-3.0), np.float32(3.0))

    out = np.concatenate([arr, f0, f1, f2, cb_hp, cr_hp], axis=1).astype(np.float32)
    return out[0] if squeeze else out


def quantize_q8_row_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-row symmetric INT8 weight quantization matching `slop_format.blood`."""
    w = np.asarray(mat, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"Q8_ROW requires non-empty 2D matrix, got {w.shape}")
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / np.float32(127.0), np.float32(0.0)).astype("<f4")
    safe_scales = np.where(scales > 0.0, scales, np.float32(1.0)).astype(np.float32)
    inv = np.where(scales > 0.0, np.float32(1.0) / safe_scales, np.float32(0.0)).astype(np.float32)
    q = np.floor((w * inv[:, None]).astype(np.float64) + 0.5).astype(np.int32)
    return scales, np.clip(q, -127, 127).astype(np.int8)


def quantize_q4_g64_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Bit-exact mirror of `packages/prov_visual/slop_format.blood::quantize_matrix_q4_g64`.
    Per-64-weight-group symmetric INT4 (`[-7, 7]`) stored 2 nibbles/byte as `(q0+8) | ((q1+8)<<4)`.
    Returns `(scales [rows, n_groups] <f4, packed [rows, (cols+1)//2] uint8)`.
    """
    w = np.asarray(mat, dtype=np.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValueError(f"Q4_G64 requires non-empty 2D matrix, got {w.shape}")
    rows, cols = w.shape
    n_groups = (cols + 63) // 64
    packed_row = (cols + 1) // 2
    scales = np.empty((rows, n_groups), dtype="<f4")
    q_full = np.zeros((rows, packed_row * 2), dtype=np.int32)

    for g in range(n_groups):
        g_start = g * 64
        g_end = min(g_start + 64, cols)
        blk = w[:, g_start:g_end]
        max_abs = np.max(np.abs(blk), axis=1)
        sc = np.where(max_abs > 0.0, max_abs / np.float32(7.0), np.float32(0.0)).astype(np.float32)
        scales[:, g] = sc
        safe_sc = np.where(sc > 0.0, sc, np.float32(1.0)).astype(np.float32)
        inv = np.where(sc > 0.0, np.float32(1.0) / safe_sc, np.float32(0.0)).astype(np.float32)
        r_vals = np.floor((blk * inv[:, None]).astype(np.float64) + 0.5).astype(np.int32)
        q_full[:, g_start:g_end] = np.clip(r_vals, -7, 7)

    lo = (q_full[:, 0::2] + 8).astype(np.uint8) & np.uint8(0x0F)
    hi = ((q_full[:, 1::2] + 8).astype(np.uint8) & np.uint8(0x0F)) << np.uint8(4)
    packed = (lo | hi).astype(np.uint8)
    return scales, packed


def dequantize_q4_g64_np(scales: np.ndarray, packed: np.ndarray, cols: int) -> np.ndarray:
    """Dequantizes `(scales [rows, n_groups], packed [rows, (cols+1)//2])` into `[rows, cols]` f32."""
    rows = packed.shape[0]
    lo = (packed & np.uint8(0x0F)).astype(np.int32) - 8
    hi = (packed >> np.uint8(4)).astype(np.int32) - 8
    q = np.empty((rows, packed.shape[1] * 2), dtype=np.float32)
    q[:, 0::2] = lo.astype(np.float32)
    q[:, 1::2] = hi.astype(np.float32)
    q = q[:, :cols]
    group_idx = np.arange(cols, dtype=np.int64) // 64
    return (q * scales[:, group_idx].astype(np.float32)).astype(np.float32)


def quantize_act_block64_deq_np(x_rows: np.ndarray) -> np.ndarray:
    """
    Bit-exact mirror of `packages/prov_visual/slop_engine.blood::quantize_row_i8_blocks`.
    Dynamically quantizes each row of `[..., in_dim]` in 64-element blocks (`[-127, 127]`)
    with round-half-away-from-zero (`x >= 0 ? int(x+0.5) : int(x-0.5)`) and dequantizes.
    """
    orig_shape = x_rows.shape
    in_dim = orig_shape[-1]
    x2d = np.asarray(x_rows, dtype=np.float32).reshape(-1, in_dim)
    out = np.empty_like(x2d, dtype=np.float32)
    for pos in range(0, in_dim, 64):
        end = min(pos + 64, in_dim)
        blk = x2d[:, pos:end]
        max_abs = np.max(np.abs(blk), axis=1, keepdims=True)
        scale = np.where(max_abs > 0.0, max_abs / np.float32(127.0), np.float32(0.0))
        safe_max = np.where(max_abs > 0.0, max_abs, np.float32(1.0))
        inv = np.where(max_abs > 0.0, np.float32(127.0) / safe_max, np.float32(0.0))
        scaled = blk * inv
        rounded = np.where(scaled >= 0.0, np.trunc(scaled + np.float32(0.5)), np.trunc(scaled - np.float32(0.5)))
        q = np.clip(rounded, -127.0, 127.0).astype(np.int8)
        out[:, pos:end] = q.astype(np.float32) * scale
    return out.reshape(orig_shape)


def _fixed_bytes(text: str, cap: int) -> bytes:
    raw = text.encode("utf-8")[:cap]
    return raw + b"\x00" * (cap - len(raw))


def _read_fixed_str(blob: bytes, off: int, cap: int) -> str:
    chunk = blob[off : off + cap]
    end = chunk.find(0)
    if end >= 0:
        chunk = chunk[:end]
    return chunk.decode("utf-8")


def encode_slop_v2_binary(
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
    q8_tensors: list[tuple[str, np.ndarray]],
    q4_tensors: list[tuple[str, np.ndarray]] | None = None,
    standard_thresholds: tuple[float, float, float] = STD_THRESHOLDS,
    poster_thresholds: tuple[float, float, float] = POSTER_THRESHOLDS,
    norm_eps: float = 1e-6,
) -> bytes:
    """
    Serializes a self-describing `SLOP` v2.1 binary pack matching
    `packages/prov_visual/slop_format.blood::encode_slop_v2_model_with_q4` byte-for-byte.
    """
    q4_list = list(q4_tensors) if q4_tensors is not None else []
    total_tensors = len(f32_tensors) + len(q8_tensors) + len(q4_list)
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
    for name, arr in f32_tensors:
        a = np.ascontiguousarray(arr, dtype="<f4")
        if a.ndim < 1 or a.ndim > 4 or not np.all(np.isfinite(a)):
            raise ValueError(f"Invalid F32 tensor '{name}' shape={a.shape}")
        dims = list(a.shape) + [0] * (4 - a.ndim)
        raw = a.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_F32, a.ndim, dims[0], dims[1], dims[2], dims[3], cursor)
        payload += raw
        cursor += len(raw)

    for name, mat in q8_tensors:
        scales, q = quantize_q8_row_np(mat)
        rows, cols = q.shape
        raw = scales.tobytes() + q.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q8_ROW, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    for name, mat in q4_list:
        scales, packed = quantize_q4_g64_np(mat)
        rows, cols = np.asarray(mat).shape
        raw = np.ascontiguousarray(scales, dtype="<f4").tobytes() + np.ascontiguousarray(packed, dtype=np.uint8).tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q4_G64, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    return bytes(header + meta_block + table + payload)


def parse_slop_binary(blob: bytes) -> dict[str, Any]:
    """
    Parses `SLOP` v1 and `SLOP` v2.1 binary packs strictly.
    Returns dict with keys: `header`, `meta_v2`, `sha256`, `f32`, `q8`, `q4`.
      - `q8[name]` = `(scales [rows] f32, qdata [rows, cols] i8)`
      - `q4[name]` = `(scales [rows, n_groups] f32, packed [rows, (cols+1)//2] u8, cols)`
    """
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
    if version not in (SLOP_VERSION_V1, SLOP_VERSION_V2):
        raise ValueError(f"Unsupported SLOP version {version}")
    model_id = _read_fixed_str(blob, 120, 64)
    model_label = _read_fixed_str(blob, 184, 72)

    meta_v2 = None
    table_start = SLOP_HEADER_BYTES
    if version == SLOP_VERSION_V2 and meta_len > 0:
        meta_v2 = json.loads(blob[SLOP_HEADER_BYTES : SLOP_HEADER_BYTES + meta_len].decode("utf-8"))
        table_start = SLOP_HEADER_BYTES + ((meta_len + 7) & ~7)

    f32_map: dict[str, np.ndarray] = {}
    q8_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    q4_map: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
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
            if ndims != 2 or d0 == 0 or d1 == 0:
                raise ValueError(f"Q4_G64 tensor '{name}' requires 2D positive shape, got {dims}")
            n_groups = (d1 + 63) // 64
            packed_row = (d1 + 1) // 2
            n_scales = d0 * n_groups
            scales = np.frombuffer(blob, dtype="<f4", count=n_scales, offset=data_off).reshape(d0, n_groups).copy()
            packed = (
                np.frombuffer(blob, dtype=np.uint8, count=d0 * packed_row, offset=data_off + n_scales * 4)
                .reshape(d0, packed_row)
                .copy()
            )
            q4_map[name] = (scales, packed, int(d1))
        else:
            raise ValueError(f"Unsupported dtype {dtype}")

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


def _ln_np(t: np.ndarray, g: np.ndarray, b: np.ndarray, eps: np.float32) -> np.ndarray:
    m_v = t.mean(axis=-1, keepdims=True)
    var = ((t - m_v) ** 2).mean(axis=-1, keepdims=True)
    return ((t - m_v) / np.sqrt(var + eps) * g + b).astype(np.float32)


def _gelu_np(t: np.ndarray) -> np.ndarray:
    """Exact GELU matching `slop_engine.blood::gelu_exact_inplace` (A&S 7.1.28 max err < 9e-7)."""
    x = np.asarray(t, dtype=np.float32)
    ax = np.abs(x)
    u = ax * np.float32(0.7071067811865475)
    d = np.float32(1.0) + u * (
        np.float32(0.0705230784)
        + u * (
            np.float32(0.0422820123)
            + u * (
                np.float32(0.0092705272)
                + u * (
                    np.float32(0.0001520143)
                    + u * (np.float32(0.0002765672) + u * np.float32(0.0000430638))
                )
            )
        )
    )
    d2 = d * d
    d4 = d2 * d2
    d8 = d4 * d4
    d16 = d8 * d8
    erf_abs = np.float32(1.0) - np.float32(1.0) / d16
    return (np.float32(0.5) * (x + ax * erf_abs)).astype(np.float32)


def _dwconv_nhwc_np(t: np.ndarray, w_arr: np.ndarray, b_arr: np.ndarray, k_sz: int) -> np.ndarray:
    ch_n = t.shape[-1]
    h_n, w_n = t.shape[0], t.shape[1]
    p = k_sz // 2
    dw_w = w_arr.reshape(ch_n, k_sz, k_sz)
    padded = np.pad(t, ((p, p), (p, p), (0, 0)), mode="constant")
    out_t = np.broadcast_to(b_arr, (h_n, w_n, ch_n)).astype(np.float32).copy()
    for ky in range(k_sz):
        for kx in range(k_sz):
            out_t += padded[ky : ky + h_n, kx : kx + w_n, :] * dw_w[:, ky, kx]
    return out_t.astype(np.float32)


def _linear_quant_np(
    t: np.ndarray,
    name: str,
    bias: np.ndarray,
    q8: dict[str, tuple[np.ndarray, np.ndarray]],
    q4: dict[str, tuple[np.ndarray, np.ndarray, int]],
    *,
    simulate_act_block64: bool,
) -> np.ndarray:
    t_in = quantize_act_block64_deq_np(t) if simulate_act_block64 else np.asarray(t, dtype=np.float32)
    if name in q8:
        sc, q = q8[name]
        w_deq = q.astype(np.float32) * sc[:, None]
    elif name in q4:
        sc, packed, cols = q4[name]
        w_deq = dequantize_q4_g64_np(sc, packed, cols)
    else:
        raise KeyError(f"Missing quantized tensor '{name}' in both q8 and q4 tables.")
    return (t_in @ w_deq.T + bias).astype(np.float32)


def _calib_params(parsed: dict[str, Any]) -> tuple[float, float, float, float]:
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    c_dig = meta.get("calib_digital") or {}
    g_slope = float(c_dig.get("slope", hdr["calib_slope"]))
    g_intercept = float(c_dig.get("intercept", hdr["calib_intercept"]))
    c_den = meta.get("calib_dense") or {}
    d_slope = float(c_den.get("slope", g_slope))
    d_intercept = float(c_den.get("intercept", g_intercept))
    return g_slope, g_intercept, d_slope, d_intercept


def run_slop_vit_blood_parity_np(
    parsed: dict[str, Any],
    rgb_nchw: np.ndarray,
    *,
    simulate_act_block64: bool = True,
    valid_rect: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Pure-NumPy Blood-parity reference interpreter for `SLOP_ARCH_VIT_CLS` (v1 & v2.1):
      - Standard ViT-CLS (`cls_token` + `pos_embed`)
      - Register tokens (`SLOP_FLAG_VIT_REGISTERS`, zero pos_embed)
      - Per-channel LayerScale (`SLOP_FLAG_VIT_LAYERSCALE`, `b{i}.ls1` / `b{i}.ls2`)
      - CLS-less mean-pool (`SLOP_FLAG_VIT_MEAN_POOL`)
      - Automatic CLS + valid-patch-mean concat head when `head.w.size == 2 * dim`
      - Single-pass patch-token dense heatmap (`SLOP_FLAG_DENSE_HEAD`, optional `dense.dw/n`)
      - Mixed `Q8_ROW` / `Q4_G64` weights + 64-element block-quantized activations
    """
    hdr = parsed["header"]
    f32 = parsed["f32"]
    q8 = parsed["q8"]
    q4 = parsed.get("q4") or {}
    flags = int(hdr["flags"])
    img_sz = int(hdr["input_size"])
    in_ch = int(hdr["input_channels"])
    patch = int(hdr["stem_stride"])
    dim = int(hdr["embed_dim"])
    depth = int(hdr["depth"])
    heads = int(hdr["num_heads"])
    head_dim = dim // heads
    eps = np.float32(hdr["norm_eps"])

    has_reg = (flags & SLOP_FLAG_VIT_REGISTERS) != 0
    has_ls = (flags & SLOP_FLAG_VIT_LAYERSCALE) != 0
    mean_pool_only = (flags & SLOP_FLAG_VIT_MEAN_POOL) != 0
    has_dense = (flags & SLOP_FLAG_DENSE_HEAD) != 0

    x_in = np.asarray(rgb_nchw, dtype=np.float32)
    assert x_in.shape == (in_ch, img_sz, img_sz), f"Expected {(in_ch, img_sz, img_sz)}, got {x_in.shape}"

    grid = img_sz // patch
    num_patches = grid * grid
    has_cls = not mean_pool_only
    n_cls = 1 if has_cls else 0
    reg_toks = f32["reg_tokens"].reshape(-1, dim) if has_reg else np.zeros((0, dim), dtype=np.float32)
    num_reg = reg_toks.shape[0]
    patch_tok_start = n_cls + num_reg
    seq_len = patch_tok_start + num_patches

    pos_emb = f32["pos_embed"].reshape(n_cls + num_patches, dim)
    pe_w = f32["patch_embed.w"].reshape(dim, -1)
    pe_b = f32["patch_embed.b"].reshape(dim)

    patches = (
        x_in.reshape(in_ch, grid, patch, grid, patch)
        .transpose(1, 3, 0, 2, 4)
        .reshape(num_patches, -1)
    )
    patch_emb = (patches @ pe_w.T + pe_b + pos_emb[n_cls:]).astype(np.float32)

    tokens = []
    if has_cls:
        cls_tok = (f32["cls_token"].reshape(1, dim) + pos_emb[0:1]).astype(np.float32)
        tokens.append(cls_tok)
    if num_reg > 0:
        tokens.append(reg_toks.astype(np.float32))
    tokens.append(patch_emb)
    x = np.concatenate(tokens, axis=0).astype(np.float32)
    assert x.shape == (seq_len, dim)

    attn_scale = np.float32(1.0 / math.sqrt(float(head_dim)))

    for blk in range(depth):
        xn = _ln_np(x, f32[f"b{blk}.n1.w"], f32[f"b{blk}.n1.b"], eps)
        qkv = _linear_quant_np(xn, f"b{blk}.qkv.w", f32[f"b{blk}.qkv.b"], q8, q4, simulate_act_block64=simulate_act_block64)
        q_t = qkv[:, 0:dim].reshape(seq_len, heads, head_dim).transpose(1, 0, 2)
        k_t = qkv[:, dim : 2 * dim].reshape(seq_len, heads, head_dim).transpose(1, 0, 2)
        v_t = qkv[:, 2 * dim : 3 * dim].reshape(seq_len, heads, head_dim).transpose(1, 0, 2)

        scores = (q_t @ k_t.transpose(0, 2, 1)) * attn_scale
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores - scores_max).astype(np.float32)
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        attn_out = (probs @ v_t).transpose(1, 0, 2).reshape(seq_len, dim).astype(np.float32)

        proj_out = _linear_quant_np(
            attn_out, f"b{blk}.proj.w", f32[f"b{blk}.proj.b"], q8, q4, simulate_act_block64=simulate_act_block64
        )
        if has_ls:
            x = (x + proj_out * f32[f"b{blk}.ls1"].reshape(1, dim)).astype(np.float32)
        else:
            x = (x + proj_out).astype(np.float32)

        xn = _ln_np(x, f32[f"b{blk}.n2.w"], f32[f"b{blk}.n2.b"], eps)
        mlp_h = _linear_quant_np(xn, f"b{blk}.fc1.w", f32[f"b{blk}.fc1.b"], q8, q4, simulate_act_block64=simulate_act_block64)
        mlp_h = _gelu_np(mlp_h)
        mlp_out = _linear_quant_np(mlp_h, f"b{blk}.fc2.w", f32[f"b{blk}.fc2.b"], q8, q4, simulate_act_block64=simulate_act_block64)
        if has_ls:
            x = (x + mlp_out * f32[f"b{blk}.ls2"].reshape(1, dim)).astype(np.float32)
        else:
            x = (x + mlp_out).astype(np.float32)

    x_norm = _ln_np(x, f32["norm.w"], f32["norm.b"], eps)
    head_w = f32["head.w"].reshape(-1)
    head_b = f32["head.b"].reshape(-1)
    head_is_concat = has_cls and head_w.size == 2 * dim

    vr_x, vr_y, vr_w, vr_h = valid_rect if valid_rect is not None else (0, 0, img_sz, img_sz)
    is_subrect = vr_w > 0 and vr_h > 0 and (vr_w < img_sz or vr_h < img_sz)

    if mean_pool_only or head_is_concat:
        patch_grid = x_norm[patch_tok_start : patch_tok_start + num_patches].reshape(grid, grid, dim)
        if is_subrect:
            gy = (np.arange(grid, dtype=np.float64) + 0.5) * float(patch)
            gx = (np.arange(grid, dtype=np.float64) + 0.5) * float(patch)
            mask_y = (gy >= float(vr_y)) & (gy <= float(vr_y + vr_h))
            mask_x = (gx >= float(vr_x)) & (gx <= float(vr_x + vr_w))
            mask = mask_y[:, None] & mask_x[None, :]
            if np.any(mask):
                p_mean = patch_grid[mask].mean(axis=0).astype(np.float32)
            else:
                p_mean = patch_grid.reshape(-1, dim).mean(axis=0).astype(np.float32)
        else:
            p_mean = patch_grid.reshape(-1, dim).mean(axis=0).astype(np.float32)
        if head_is_concat:
            feat = np.concatenate([x_norm[0], p_mean], axis=0).astype(np.float32)
        else:
            feat = p_mean
    else:
        feat = x_norm[0].astype(np.float32)

    raw_logit = float(np.float32(np.dot(feat, head_w) + head_b[0]))
    g_slope, g_intercept, d_slope, d_intercept = _calib_params(parsed)

    dense_logits = None
    if has_dense:
        patch_grid = x_norm[patch_tok_start : patch_tok_start + num_patches].reshape(grid, grid, dim)
        if "dense.dw.w" in f32:
            dw_out = _dwconv_nhwc_np(patch_grid, f32["dense.dw.w"], f32["dense.dw.b"], 3)
            patch_feats = _gelu_np(_ln_np(dw_out, f32["dense.n.w"], f32["dense.n.b"], eps))
        else:
            patch_feats = patch_grid
        dense_logits = (patch_feats @ f32["dense.w"].reshape(dim) + f32["dense.b"].reshape(-1)[0]).astype(np.float64)

    return {
        "raw_logit": raw_logit,
        "calibrated_score": float(sigmoid_np(g_slope * raw_logit + g_intercept)),
        "dense_logits": dense_logits,
        "dense_scores": None if dense_logits is None else sigmoid_np(d_slope * dense_logits + d_intercept),
        "pooled_feat": feat,
    }


def run_slop_convnext_blood_parity_np(
    parsed: dict[str, Any],
    rgb_nchw: np.ndarray,
    *,
    simulate_act_block64: bool = True,
    valid_rect: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Pure-NumPy Blood-parity reference interpreter supporting `SLOP` v1 & v2.1:
      - Blood-SRM3 (`SLOP_FLAG_SRM_INPUT`) & Forensic-8 (`SLOP_FLAG_FORENSIC8_INPUT`)
      - ConvNeXt V2 GRN (`SLOP_FLAG_GRN_BLOCKS`)
      - Multi-scale Stage-1/2/3 FPN-lite dense head (`SLOP_FLAG_FPN_DENSE_HEAD`)
      - Mixed `Q8_ROW` / `Q4_G64` weights + 64-element block-quantized activations
      - Letterbox `valid_rect` mask-aware GAP
    """
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    f32 = parsed["f32"]
    q8 = parsed["q8"]
    q4 = parsed.get("q4") or {}
    flags = int(hdr["flags"])
    img_sz = int(hdr["input_size"])
    stride = int(hdr["stem_stride"])
    c0 = int(hdr["embed_dim"])
    dw_k = int(hdr["num_heads"]) or 7
    stage_depths = hdr["stage_depths"]
    eps = np.float32(hdr["norm_eps"])

    use_srm = (flags & SLOP_FLAG_SRM_INPUT) != 0
    use_forensic8 = (flags & SLOP_FLAG_FORENSIC8_INPUT) != 0
    has_fpn = (flags & SLOP_FLAG_FPN_DENSE_HEAD) != 0
    has_dense = (flags & SLOP_FLAG_DENSE_HEAD) != 0
    has_grn = (flags & SLOP_FLAG_GRN_BLOCKS) != 0

    prep = meta.get("preprocess") or {}
    mean = (float(prep.get("mean_r", 0.485)), float(prep.get("mean_g", 0.456)), float(prep.get("mean_b", 0.406)))
    std = (float(prep.get("std_r", 0.229)), float(prep.get("std_g", 0.224)), float(prep.get("std_b", 0.225)))

    x_in = np.asarray(rgb_nchw, dtype=np.float32)
    if use_forensic8 and x_in.shape[0] == 3:
        x_in = compute_forensic8_np(x_in, mean=mean, std=std)
    elif use_srm and x_in.shape[0] == 3:
        x_in = np.concatenate([x_in, compute_srm3_np(x_in)], axis=0).astype(np.float32)
    in_ch, h, w = x_in.shape
    assert h == img_sz and w == img_sz

    def _grn(t: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        gx = np.sqrt(np.sum(t * t, axis=(0, 1)) + np.float32(1e-12))
        nx = gx / (np.mean(gx) + eps)
        return (t * (np.float32(1.0) + g * nx) + b).astype(np.float32)

    oh, ow = h // stride, w // stride
    patches = x_in.reshape(in_ch, oh, stride, ow, stride).transpose(1, 3, 0, 2, 4).reshape(oh, ow, -1)
    x = (patches @ f32["stem.w"].reshape(c0, -1).T + f32["stem.b"]).astype(np.float32)
    x = _ln_np(x, f32["stem.n.w"], f32["stem.n.b"], eps)

    fpn_s1 = fpn_s2 = None
    for s in range(4):
        if s > 0:
            x = _ln_np(x, f32[f"ds{s}.n.w"], f32[f"ds{s}.n.b"], eps)
            cur_h, cur_w, cur_c = x.shape
            nh, nw = cur_h // 2, cur_w // 2
            ds_w = f32[f"ds{s}.w"]
            p2 = x.reshape(nh, 2, nw, 2, cur_c).transpose(0, 2, 4, 1, 3).reshape(nh, nw, -1)
            x = (p2 @ ds_w.reshape(ds_w.shape[0], -1).T + f32[f"ds{s}.b"]).astype(np.float32)
        for b_idx in range(stage_depths[s]):
            pfx = f"s{s}.b{b_idx}"
            h_dw = _dwconv_nhwc_np(x, f32[f"{pfx}.dw.w"], f32[f"{pfx}.dw.b"], dw_k)
            h_ln = _ln_np(h_dw, f32[f"{pfx}.n.w"], f32[f"{pfx}.n.b"], eps)
            h_pw1 = _linear_quant_np(h_ln, f"{pfx}.pw1.w", f32[f"{pfx}.pw1.b"], q8, q4, simulate_act_block64=simulate_act_block64)
            h_act = _gelu_np(h_pw1)
            if has_grn:
                h_act = _grn(h_act, f32[f"{pfx}.grn.g"], f32[f"{pfx}.grn.b"])
            h_pw2 = _linear_quant_np(h_act, f"{pfx}.pw2.w", f32[f"{pfx}.pw2.b"], q8, q4, simulate_act_block64=simulate_act_block64)
            x = (x + h_pw2 * f32[f"{pfx}.gamma"]).astype(np.float32)
        if has_fpn and s == 1:
            fpn_s1 = x.copy()
        elif has_fpn and s == 2:
            fpn_s2 = x.copy()

    cur_h, cur_w, cur_c = x.shape
    vr_x, vr_y, vr_w, vr_h = valid_rect if valid_rect is not None else (0, 0, img_sz, img_sz)
    is_subrect = vr_w > 0 and vr_h > 0 and (vr_w < img_sz or vr_h < img_sz)
    if is_subrect:
        stride_y = float(img_sz) / float(cur_h)
        stride_x = float(img_sz) / float(cur_w)
        cy = (np.arange(cur_h, dtype=np.float64) + 0.5) * stride_y
        cx = (np.arange(cur_w, dtype=np.float64) + 0.5) * stride_x
        mask = ((cy >= float(vr_y)) & (cy <= float(vr_y + vr_h)))[:, None] & (
            (cx >= float(vr_x)) & (cx <= float(vr_x + vr_w))
        )[None, :]
        gap = x[mask].mean(axis=0).astype(np.float32) if np.any(mask) else x.mean(axis=(0, 1)).astype(np.float32)
    else:
        gap = x.mean(axis=(0, 1)).astype(np.float32)

    pooled = _ln_np(gap, f32["norm.w"], f32["norm.b"], eps)
    raw_logit = float(np.float32(np.dot(pooled, f32["head.w"]) + f32["head.b"][0]))

    g_slope, g_intercept, d_slope, d_intercept = _calib_params(parsed)

    dense_logits = None
    if has_fpn:
        assert fpn_s1 is not None and fpn_s2 is not None
        p3 = (x @ f32["fpn.l3.w"].T + f32["fpn.l3.b"]).astype(np.float32)
        p2 = (fpn_s2 @ f32["fpn.l2.w"].T + f32["fpn.l2.b"] + np.repeat(np.repeat(p3, 2, axis=0), 2, axis=1)).astype(np.float32)
        p1 = (fpn_s1 @ f32["fpn.l1.w"].T + f32["fpn.l1.b"] + np.repeat(np.repeat(p2, 2, axis=0), 2, axis=1)).astype(np.float32)
        p1_dw = _dwconv_nhwc_np(p1, f32["fpn.dw.w"], f32["fpn.dw.b"], 3)
        p1_n = _gelu_np(_ln_np(p1_dw, f32["fpn.n.w"], f32["fpn.n.b"], eps))
        dense_logits = (p1_n @ f32["fpn.head.w"] + f32["fpn.head.b"][0]).astype(np.float64)
    elif has_dense:
        x_nf = _ln_np(x, f32["norm.w"], f32["norm.b"], eps)
        dense_logits = (x_nf @ f32["dense.w"] + f32["dense.b"][0]).astype(np.float64)

    return {
        "raw_logit": raw_logit,
        "calibrated_score": float(sigmoid_np(g_slope * raw_logit + g_intercept)),
        "dense_logits": dense_logits,
        "dense_scores": None if dense_logits is None else sigmoid_np(d_slope * dense_logits + d_intercept),
        "pooled_feat": pooled,
    }


def _conv3x3_stride1_edge_nchw_to_nhwc_np(
    nchw: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
) -> np.ndarray:
    """Bit-exact mirror of `slop_engine.blood::conv3x3_stride1_nchw_to_nhwc` (edge-replicate pad)."""
    in_ch, h, w = nchw.shape
    out_ch = weight.shape[0]
    padded = np.pad(nchw, ((0, 0), (1, 1), (1, 1)), mode="edge")
    # Build [H, W, in_ch, 3, 3] patches
    patches = np.empty((h, w, in_ch, 3, 3), dtype=np.float32)
    for ky in range(3):
        for kx in range(3):
            patches[:, :, :, ky, kx] = padded[:, ky : ky + h, kx : kx + w].transpose(1, 2, 0)
    w_flat = weight.reshape(out_ch, in_ch * 9)
    return (patches.reshape(h, w, in_ch * 9) @ w_flat.T + bias.reshape(out_ch)).astype(np.float32)


def run_slop_dual_forensic_blood_parity_np(
    parsed: dict[str, Any],
    global_nchw: np.ndarray,
    *,
    native_rgb_nchw: np.ndarray | None = None,
    nat_sz: int | None = None,
    orig_min_edge: int | None = None,
    simulate_act_block64: bool = True,
    valid_rect: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """
    Pure-NumPy Blood-parity reference interpreter for `SLOP_ARCH_DUAL_FORENSIC`:
      - Global semantic stream: ViT (`SLOP_FLAG_DUAL_VIT_GLOBAL`) or ConvNeXt
      - Dedicated 1:1 native-pixel micro-forensic CNN (`nat.*` tensors) when `native_rgb_nchw` is provided
      - Scale-aware gated fusion (`fuse.*` tensors, `alpha = 0` when `native_rgb_nchw is None`)
    """
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    f32 = parsed["f32"]
    q8 = parsed["q8"]
    q4 = parsed.get("q4") or {}
    flags = int(hdr["flags"])
    eps = np.float32(hdr["norm_eps"])

    use_vit_global = (flags & SLOP_FLAG_DUAL_VIT_GLOBAL) != 0
    if use_vit_global:
        g = run_slop_vit_blood_parity_np(
            parsed, global_nchw, simulate_act_block64=simulate_act_block64, valid_rect=valid_rect
        )
    else:
        g = run_slop_convnext_blood_parity_np(
            parsed, global_nchw, simulate_act_block64=simulate_act_block64, valid_rect=valid_rect
        )

    g_slope, g_intercept, _, _ = _calib_params(parsed)
    g_feat = g["pooled_feat"]
    g_logit = float(g["raw_logit"])

    if native_rgb_nchw is None:
        return {
            "raw_logit": g_logit,
            "calibrated_score": float(sigmoid_np(g_slope * g_logit + g_intercept)),
            "global_logit": g_logit,
            "alpha": 0.0,
            "nat_logit": None,
            "joint_logit": None,
            "dense_logits": g["dense_logits"],
            "dense_scores": g["dense_scores"],
        }

    nat_arr = np.asarray(native_rgb_nchw, dtype=np.float32)
    assert nat_arr.ndim == 3 and nat_arr.shape[0] == 3 and nat_arr.shape[1] == nat_arr.shape[2]
    eff_nat_sz = int(nat_sz) if nat_sz is not None else int(nat_arr.shape[1])
    eff_orig_min = int(orig_min_edge) if orig_min_edge is not None else eff_nat_sz

    prep = meta.get("preprocess") or {}
    mean = (float(prep.get("mean_r", 0.485)), float(prep.get("mean_g", 0.456)), float(prep.get("mean_b", 0.406)))
    std = (float(prep.get("std_r", 0.229)), float(prep.get("std_g", 0.224)), float(prep.get("std_b", 0.225)))

    f8 = compute_forensic8_np(nat_arr, mean=mean, std=std)
    x = _conv3x3_stride1_edge_nchw_to_nhwc_np(f8, f32["nat.stem.w"], f32["nat.stem.b"])
    x = _gelu_np(_ln_np(x, f32["nat.stem.n.w"], f32["nat.stem.n.b"], eps))

    for s in range(4):
        x = _ln_np(x, f32[f"nat.ds{s}.n.w"], f32[f"nat.ds{s}.n.b"], eps)
        cur_h, cur_w, cur_c = x.shape
        nh, nw = cur_h // 2, cur_w // 2
        ds_w = f32[f"nat.ds{s}.w"]
        p2 = x.reshape(nh, 2, nw, 2, cur_c).transpose(0, 2, 4, 1, 3).reshape(nh, nw, -1)
        x = (p2 @ ds_w.reshape(ds_w.shape[0], -1).T + f32[f"nat.ds{s}.b"]).astype(np.float32)

        b_idx = 0
        while f"nat.s{s}.b{b_idx}.dw.w" in f32:
            pfx = f"nat.s{s}.b{b_idx}"
            h_dw = _dwconv_nhwc_np(x, f32[f"{pfx}.dw.w"], f32[f"{pfx}.dw.b"], 3)
            h_ln = _ln_np(h_dw, f32[f"{pfx}.n.w"], f32[f"{pfx}.n.b"], eps)
            h_pw1 = _gelu_np(
                _linear_quant_np(h_ln, f"{pfx}.pw1.w", f32[f"{pfx}.pw1.b"], q8, q4, simulate_act_block64=simulate_act_block64)
            )
            h_pw2 = _linear_quant_np(
                h_pw1, f"{pfx}.pw2.w", f32[f"{pfx}.pw2.b"], q8, q4, simulate_act_block64=simulate_act_block64
            )
            x = (x + h_pw2 * f32[f"{pfx}.gamma"]).astype(np.float32)
            b_idx += 1

    z_nat = _ln_np(x.mean(axis=(0, 1)).astype(np.float32), f32["nat.norm.w"], f32["nat.norm.b"], eps)

    ratio = float(eff_orig_min) / float(eff_nat_sz) if (eff_nat_sz > 0 and eff_orig_min > eff_nat_sz) else 1.0
    s0 = np.float32(max(0.0, min(1.0, math.log(ratio) / math.log(2.0) / 3.0)))

    g_in = np.concatenate([g_feat, z_nat, np.array([s0, np.float32(1.0)], dtype=np.float32)], axis=0)
    g1 = _gelu_np((g_in @ f32["fuse.g1.w"].T + f32["fuse.g1.b"]).astype(np.float32))
    g_gate_logit = float(np.float32(np.dot(g1, f32["fuse.g2.w"].reshape(-1)) + f32["fuse.g2.b"].reshape(-1)[0]))
    alpha = float(sigmoid_np(g_gate_logit))
    alpha_f = np.float32(alpha)

    nat_logit = float(np.float32(np.dot(z_nat, f32["fuse.nh.w"].reshape(-1)) + f32["fuse.nh.b"].reshape(-1)[0]))

    j_in = np.concatenate([g_feat, (z_nat * alpha_f).astype(np.float32)], axis=0)
    j1 = _gelu_np((j_in @ f32["fuse.j1.w"].T + f32["fuse.j1.b"]).astype(np.float32))
    joint_logit = float(np.float32(np.dot(j1, f32["fuse.j2.w"].reshape(-1)) + f32["fuse.j2.b"].reshape(-1)[0]))

    final_logit = g_logit + alpha * nat_logit + joint_logit
    return {
        "raw_logit": final_logit,
        "calibrated_score": float(sigmoid_np(g_slope * final_logit + g_intercept)),
        "global_logit": g_logit,
        "alpha": alpha,
        "nat_logit": nat_logit,
        "joint_logit": joint_logit,
        "dense_logits": g["dense_logits"],
        "dense_scores": g["dense_scores"],
    }


def verify_slop_blood_cli_parity(
    slop_path: Path,
    image_path: Path,
    *,
    cli_bin: Path = Path("target/release/blood-provenance"),
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Runs the real compiled `blood-provenance inspect --json --visual-ai --slop-model ...`
    binary on `image_path` and returns the parsed Layer 4 visual report for release gating.
    """
    if not cli_bin.exists():
        raise FileNotFoundError(f"Blood CLI binary not found at {cli_bin}")
    cmd = [
        str(cli_bin),
        "inspect",
        str(image_path),
        "--json",
        "--visual-ai",
        "--slop-model",
        str(slop_path),
    ]
    if expected_sha256:
        cmd.extend(["--slop-sha256", expected_sha256])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    clue = payload.get("layer4_visual_clue")
    if not clue or clue.get("status") != "Computed":
        raise RuntimeError(f"Blood CLI Layer 4 visual check failed: {clue}")
    return clue


if HAS_TORCH:

    def compute_forensic8_torch(
        rgb_norm: torch.Tensor,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> torch.Tensor:
        """
        100% static-shape TPU/XLA + CUDA bit-exact PyTorch mirror of
        `packages/prov_visual/slop_engine.blood::compute_forensic8_channels_nchw`.
        """
        m = rgb_norm.new_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        s = rgb_norm.new_tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        raw = (rgb_norm.float() * s + m).clamp(0.0, 1.0)
        r, g, b = raw[:, 0:1], raw[:, 1:2], raw[:, 2:3]

        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b

        yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
        cbp = F.pad(cb, (1, 1, 1, 1), mode="replicate")
        crp = F.pad(cr, (1, 1, 1, 1), mode="replicate")

        c = yp[:, :, 1:-1, 1:-1]
        n = yp[:, :, :-2, 1:-1]
        s_n = yp[:, :, 2:, 1:-1]
        l = yp[:, :, 1:-1, :-2]
        r_n = yp[:, :, 1:-1, 2:]
        nw = yp[:, :, :-2, :-2]
        ne = yp[:, :, :-2, 2:]
        sw = yp[:, :, 2:, :-2]
        se = yp[:, :, 2:, 2:]

        f0 = (-4.0 * c + n + s_n + l + r_n).clamp(-3.0, 3.0)
        f1 = (-4.0 * c + 2.0 * (n + s_n + l + r_n) - (nw + ne + sw + se)).clamp(-3.0, 3.0)
        f2 = (-4.0 * c + nw + ne + sw + se).clamp(-3.0, 3.0)

        cb_mean = F.avg_pool2d(cbp, kernel_size=3, stride=1)
        cr_mean = F.avg_pool2d(crp, kernel_size=3, stride=1)
        cb_hp = ((cb - cb_mean) * 4.0).clamp(-3.0, 3.0)
        cr_hp = ((cr - cr_mean) * 4.0).clamp(-3.0, 3.0)

        return torch.cat([rgb_norm.float(), f0, f1, f2, cb_hp, cr_hp], dim=1).to(rgb_norm.dtype)

    def fake_quant_q8_row_ste(weight: torch.Tensor) -> torch.Tensor:
        orig_shape = weight.shape
        w_2d = weight.reshape(orig_shape[0], -1).float()
        max_abs = w_2d.abs().amax(dim=1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs * (1.0 / 127.0), torch.zeros_like(max_abs))
        safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        inv = torch.where(scale > 0.0, 1.0 / safe, torch.zeros_like(scale))
        q = torch.floor(w_2d * inv + 0.5).clamp(-127.0, 127.0)
        w_deq = (q * scale).to(weight.dtype).reshape(orig_shape)
        return weight + (w_deq - weight).detach()

    def fake_quant_q4_g64_ste(weight: torch.Tensor) -> torch.Tensor:
        """
        100% static-shape TPU/XLA + CUDA STE fake-quantizer matching
        `packages/prov_visual/slop_format.blood::quantize_matrix_q4_g64`
        (per-64-weight-group symmetric INT4 in `[-7, 7]`).
        """
        orig_shape = weight.shape
        rows = int(orig_shape[0])
        w_2d = weight.reshape(rows, -1).float()
        cols = int(w_2d.shape[1])
        pad = (64 - (cols % 64)) % 64
        w_pad = F.pad(w_2d, (0, pad), mode="constant", value=0.0) if pad > 0 else w_2d
        n_groups = w_pad.shape[1] // 64
        blk = w_pad.view(rows, n_groups, 64)
        max_abs = blk.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs * (1.0 / 7.0), torch.zeros_like(max_abs))
        safe = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        inv = torch.where(scale > 0.0, 1.0 / safe, torch.zeros_like(scale))
        q = torch.floor(blk * inv + 0.5).clamp(-7.0, 7.0)
        deq = (q * scale).view(rows, n_groups * 64)
        if pad > 0:
            deq = deq[:, :cols]
        w_deq = deq.to(weight.dtype).reshape(orig_shape)
        return weight + (w_deq - weight).detach()

    def fake_quant_act_block64_ste(x: torch.Tensor) -> torch.Tensor:
        """
        100% static-shape TPU/XLA + CUDA STE fake-quantizer matching
        `packages/prov_visual/slop_engine.blood::quantize_row_i8_blocks` (64-element blocks,
        round-half-away-from-zero, symmetric `[-127, 127]`).
        """
        orig_shape = x.shape
        in_dim = int(orig_shape[-1])
        x_f = x.float().reshape(-1, in_dim)
        pad = (64 - (in_dim % 64)) % 64
        if pad > 0:
            x_pad = F.pad(x_f, (0, pad), mode="constant", value=0.0)
        else:
            x_pad = x_f
        n_blk = x_pad.shape[1] // 64
        blk = x_pad.view(-1, n_blk, 64)
        max_abs = blk.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(max_abs > 0.0, max_abs * (1.0 / 127.0), torch.zeros_like(max_abs))
        safe = torch.where(max_abs > 0.0, max_abs, torch.ones_like(max_abs))
        inv = torch.where(max_abs > 0.0, 127.0 / safe, torch.zeros_like(max_abs))
        scaled = blk * inv
        rounded = torch.where(scaled >= 0.0, torch.trunc(scaled + 0.5), torch.trunc(scaled - 0.5))
        q = rounded.clamp(-127.0, 127.0)
        deq = (q * scale).view(-1, n_blk * 64)
        if pad > 0:
            deq = deq[:, :in_dim]
        deq = deq.to(x.dtype).reshape(orig_shape)
        return x + (deq - x).detach()

    class BloodExactQ8QATLinear(nn.Linear):
        """
        Drop-in `nn.Linear` matching `slop_engine.blood::linear_q8_rows` during QAT:
        applies BOTH `Q8_ROW` weight STE AND 64-element block activation STE!
        """

        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__(in_features, out_features, bias=bias)
            self.qat_enabled: bool = False

        @classmethod
        def from_linear(cls, src: nn.Linear) -> "BloodExactQ8QATLinear":
            mod = cls(src.in_features, src.out_features, bias=(src.bias is not None))
            with torch.no_grad():
                mod.weight.copy_(src.weight)
                if src.bias is not None and mod.bias is not None:
                    mod.bias.copy_(src.bias)
            return mod

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            if self.qat_enabled:
                x_q = fake_quant_act_block64_ste(input)
                w_q = fake_quant_q8_row_ste(self.weight)
                return F.linear(x_q, w_q, self.bias)
            return F.linear(input, self.weight, self.bias)

    class BloodExactQ4QATLinear(nn.Linear):
        """
        Drop-in `nn.Linear` matching `slop_engine.blood::linear_q4_g64_rows` during QAT:
        applies BOTH `Q4_G64` per-64-group INT4 weight STE AND 64-element block activation STE!
        """

        def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
            super().__init__(in_features, out_features, bias=bias)
            self.qat_enabled: bool = False

        @classmethod
        def from_linear(cls, src: nn.Linear) -> "BloodExactQ4QATLinear":
            mod = cls(src.in_features, src.out_features, bias=(src.bias is not None))
            with torch.no_grad():
                mod.weight.copy_(src.weight)
                if src.bias is not None and mod.bias is not None:
                    mod.bias.copy_(src.bias)
            return mod

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            if self.qat_enabled:
                x_q = fake_quant_act_block64_ste(input)
                w_q = fake_quant_q4_g64_ste(self.weight)
                return F.linear(x_q, w_q, self.bias)
            return F.linear(input, self.weight, self.bias)


# -------------------------------------------------------------------------
# Self-Test & Cross-Runtime Parity Verification (`--self-test`)
# -------------------------------------------------------------------------


def _write_rgb_png(path: Path, rgb_u8: np.ndarray) -> None:
    """Writes an uncompressed-filter RGB8 PNG `[H, W, 3]` using only Python stdlib."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 3
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # Filter type 0 (None)
        raw += arr[y].tobytes()

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _rgb_u8_to_nchw_norm(
    rgb_u8: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    arr = rgb_u8.astype(np.float64) * (1.0 / 255.0)
    out = np.empty((3, arr.shape[0], arr.shape[1]), dtype=np.float32)
    for c in range(3):
        out[c] = ((arr[:, :, c] - mean[c]) / std[c]).astype(np.float32)
    return out


def _make_synthetic_rgb(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def _build_vit_reg4_ls_dense_tensors(
    rng: np.random.Generator,
    *,
    input_size: int = 32,
    patch: int = 8,
    dim: int = 64,
    depth: int = 1,
    heads: int = 4,
    mlp_dim: int = 128,
    num_reg: int = 4,
    concat_head: bool = True,
    with_dense_dw: bool = True,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    grid = input_size // patch
    num_patches = grid * grid
    f32: list[tuple[str, np.ndarray]] = [
        ("cls_token", rng.normal(0.0, 0.2, size=(dim,)).astype(np.float32)),
        ("reg_tokens", rng.normal(0.0, 0.2, size=(num_reg, dim)).astype(np.float32)),
        ("pos_embed", rng.normal(0.0, 0.1, size=(1 + num_patches, dim)).astype(np.float32)),
        ("patch_embed.w", rng.normal(0.0, 0.08, size=(dim, 3 * patch * patch)).astype(np.float32)),
        ("patch_embed.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
    ]
    q8: list[tuple[str, np.ndarray]] = []
    q4: list[tuple[str, np.ndarray]] = []
    for blk in range(depth):
        f32.extend([
            (f"b{blk}.n1.w", rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32)),
            (f"b{blk}.n1.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
            (f"b{blk}.qkv.b", rng.normal(0.0, 0.05, size=(3 * dim,)).astype(np.float32)),
            (f"b{blk}.proj.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
            (f"b{blk}.ls1", rng.uniform(0.3, 0.9, size=(dim,)).astype(np.float32)),
            (f"b{blk}.n2.w", rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32)),
            (f"b{blk}.n2.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
            (f"b{blk}.fc1.b", rng.normal(0.0, 0.05, size=(mlp_dim,)).astype(np.float32)),
            (f"b{blk}.fc2.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
            (f"b{blk}.ls2", rng.uniform(0.3, 0.9, size=(dim,)).astype(np.float32)),
        ])
        # Mix Q4_G64 and Q8_ROW to exercise mixed quantized dispatch
        q4.append((f"b{blk}.qkv.w", rng.normal(0.0, 0.12, size=(3 * dim, dim)).astype(np.float32)))
        q8.append((f"b{blk}.proj.w", rng.normal(0.0, 0.12, size=(dim, dim)).astype(np.float32)))
        q4.append((f"b{blk}.fc1.w", rng.normal(0.0, 0.12, size=(mlp_dim, dim)).astype(np.float32)))
        q4.append((f"b{blk}.fc2.w", rng.normal(0.0, 0.12, size=(dim, mlp_dim)).astype(np.float32)))
    head_dim = 2 * dim if concat_head else dim
    f32.extend([
        ("norm.w", rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32)),
        ("norm.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
        ("head.w", rng.normal(0.0, 0.2, size=(head_dim,)).astype(np.float32)),
        ("head.b", np.array([0.17], dtype=np.float32)),
        ("dense.w", rng.normal(0.0, 0.2, size=(dim,)).astype(np.float32)),
        ("dense.b", np.array([-0.11], dtype=np.float32)),
    ])
    if with_dense_dw:
        f32.extend([
            ("dense.dw.w", rng.normal(0.0, 0.15, size=(dim, 9)).astype(np.float32)),
            ("dense.dw.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
            ("dense.n.w", rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32)),
            ("dense.n.b", rng.normal(0.0, 0.05, size=(dim,)).astype(np.float32)),
        ])
    return f32, q8, q4


def _build_convnext_q4_tensors(
    rng: np.random.Generator,
    *,
    c0: int = 8,
    exp: int = 2,
    dw_k: int = 3,
    fpn_d: int = 8,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    f32: list[tuple[str, np.ndarray]] = [
        ("stem.w", rng.normal(0.0, 0.08, size=(c0, 8, 4, 4)).astype(np.float32)),
        ("stem.b", rng.normal(0.0, 0.05, size=(c0,)).astype(np.float32)),
        ("stem.n.w", rng.uniform(0.8, 1.2, size=(c0,)).astype(np.float32)),
        ("stem.n.b", rng.normal(0.0, 0.05, size=(c0,)).astype(np.float32)),
    ]
    q8: list[tuple[str, np.ndarray]] = []
    q4: list[tuple[str, np.ndarray]] = []
    stage_cs = [c0, c0 * 2, c0 * 4, c0 * 8]
    for s, ch in enumerate(stage_cs):
        if s > 0:
            prev = stage_cs[s - 1]
            f32.extend([
                (f"ds{s}.n.w", rng.uniform(0.8, 1.2, size=(prev,)).astype(np.float32)),
                (f"ds{s}.n.b", rng.normal(0.0, 0.05, size=(prev,)).astype(np.float32)),
                (f"ds{s}.w", rng.normal(0.0, 0.08, size=(ch, prev, 2, 2)).astype(np.float32)),
                (f"ds{s}.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            ])
        pfx = f"s{s}.b0"
        hid = ch * exp
        f32.extend([
            (f"{pfx}.dw.w", rng.normal(0.0, 0.12, size=(ch, dw_k * dw_k)).astype(np.float32)),
            (f"{pfx}.dw.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            (f"{pfx}.n.w", rng.uniform(0.8, 1.2, size=(ch,)).astype(np.float32)),
            (f"{pfx}.n.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            (f"{pfx}.pw1.b", rng.normal(0.0, 0.05, size=(hid,)).astype(np.float32)),
            (f"{pfx}.grn.g", rng.uniform(0.1, 0.5, size=(hid,)).astype(np.float32)),
            (f"{pfx}.grn.b", rng.normal(0.0, 0.05, size=(hid,)).astype(np.float32)),
            (f"{pfx}.pw2.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            (f"{pfx}.gamma", rng.uniform(0.3, 0.8, size=(ch,)).astype(np.float32)),
        ])
        q4.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.12, size=(hid, ch)).astype(np.float32)))
        q4.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.12, size=(ch, hid)).astype(np.float32)))
    last_c = stage_cs[-1]
    f32.extend([
        ("norm.w", rng.uniform(0.8, 1.2, size=(last_c,)).astype(np.float32)),
        ("norm.b", rng.normal(0.0, 0.05, size=(last_c,)).astype(np.float32)),
        ("head.w", rng.normal(0.0, 0.15, size=(last_c,)).astype(np.float32)),
        ("head.b", np.array([-0.09], dtype=np.float32)),
        ("fpn.l1.w", rng.normal(0.0, 0.1, size=(fpn_d, stage_cs[1])).astype(np.float32)),
        ("fpn.l1.b", rng.normal(0.0, 0.05, size=(fpn_d,)).astype(np.float32)),
        ("fpn.l2.w", rng.normal(0.0, 0.1, size=(fpn_d, stage_cs[2])).astype(np.float32)),
        ("fpn.l2.b", rng.normal(0.0, 0.05, size=(fpn_d,)).astype(np.float32)),
        ("fpn.l3.w", rng.normal(0.0, 0.1, size=(fpn_d, stage_cs[3])).astype(np.float32)),
        ("fpn.l3.b", rng.normal(0.0, 0.05, size=(fpn_d,)).astype(np.float32)),
        ("fpn.dw.w", rng.normal(0.0, 0.12, size=(fpn_d, 9)).astype(np.float32)),
        ("fpn.dw.b", rng.normal(0.0, 0.05, size=(fpn_d,)).astype(np.float32)),
        ("fpn.n.w", rng.uniform(0.8, 1.2, size=(fpn_d,)).astype(np.float32)),
        ("fpn.n.b", rng.normal(0.0, 0.05, size=(fpn_d,)).astype(np.float32)),
        ("fpn.head.w", rng.normal(0.0, 0.15, size=(fpn_d,)).astype(np.float32)),
        ("fpn.head.b", np.array([0.04], dtype=np.float32)),
    ])
    return f32, q8, q4


def _add_dual_nat_fuse_tensors(
    rng: np.random.Generator,
    f32: list[tuple[str, np.ndarray]],
    q8: list[tuple[str, np.ndarray]],
    q4: list[tuple[str, np.ndarray]],
    *,
    zg_dim: int,
    nat_c0: int = 4,
    g_hid: int = 8,
    j_hid: int = 8,
) -> None:
    f32.extend([
        ("nat.stem.w", rng.normal(0.0, 0.08, size=(nat_c0, 8, 3, 3)).astype(np.float32)),
        ("nat.stem.b", rng.normal(0.0, 0.05, size=(nat_c0,)).astype(np.float32)),
        ("nat.stem.n.w", rng.uniform(0.8, 1.2, size=(nat_c0,)).astype(np.float32)),
        ("nat.stem.n.b", rng.normal(0.0, 0.05, size=(nat_c0,)).astype(np.float32)),
    ])
    stage_cs = [nat_c0, nat_c0 * 2, nat_c0 * 4, nat_c0 * 8]
    prev = nat_c0
    for s, ch in enumerate(stage_cs):
        f32.extend([
            (f"nat.ds{s}.n.w", rng.uniform(0.8, 1.2, size=(prev,)).astype(np.float32)),
            (f"nat.ds{s}.n.b", rng.normal(0.0, 0.05, size=(prev,)).astype(np.float32)),
            (f"nat.ds{s}.w", rng.normal(0.0, 0.08, size=(ch, prev, 2, 2)).astype(np.float32)),
            (f"nat.ds{s}.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
        ])
        pfx = f"nat.s{s}.b0"
        hid = ch * 2
        f32.extend([
            (f"{pfx}.dw.w", rng.normal(0.0, 0.12, size=(ch, 9)).astype(np.float32)),
            (f"{pfx}.dw.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            (f"{pfx}.n.w", rng.uniform(0.8, 1.2, size=(ch,)).astype(np.float32)),
            (f"{pfx}.n.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            (f"{pfx}.pw1.b", rng.normal(0.0, 0.05, size=(hid,)).astype(np.float32)),
            (f"{pfx}.pw2.b", rng.normal(0.0, 0.05, size=(ch,)).astype(np.float32)),
            (f"{pfx}.gamma", rng.uniform(0.3, 0.8, size=(ch,)).astype(np.float32)),
        ])
        if s % 2 == 0:
            q4.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.12, size=(hid, ch)).astype(np.float32)))
            q4.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.12, size=(ch, hid)).astype(np.float32)))
        else:
            q8.append((f"{pfx}.pw1.w", rng.normal(0.0, 0.12, size=(hid, ch)).astype(np.float32)))
            q8.append((f"{pfx}.pw2.w", rng.normal(0.0, 0.12, size=(ch, hid)).astype(np.float32)))
        prev = ch

    zn_dim = stage_cs[-1]
    f32.extend([
        ("nat.norm.w", rng.uniform(0.8, 1.2, size=(zn_dim,)).astype(np.float32)),
        ("nat.norm.b", rng.normal(0.0, 0.05, size=(zn_dim,)).astype(np.float32)),
        ("fuse.g1.w", rng.normal(0.0, 0.15, size=(g_hid, zg_dim + zn_dim + 2)).astype(np.float32)),
        ("fuse.g1.b", rng.normal(0.0, 0.05, size=(g_hid,)).astype(np.float32)),
        ("fuse.g2.w", rng.normal(0.0, 0.2, size=(g_hid,)).astype(np.float32)),
        ("fuse.g2.b", np.array([0.35], dtype=np.float32)),
        ("fuse.nh.w", rng.normal(0.0, 0.25, size=(zn_dim,)).astype(np.float32)),
        ("fuse.nh.b", np.array([0.22], dtype=np.float32)),
        ("fuse.j1.w", rng.normal(0.0, 0.15, size=(j_hid, zg_dim + zn_dim)).astype(np.float32)),
        ("fuse.j1.b", rng.normal(0.0, 0.05, size=(j_hid,)).astype(np.float32)),
        ("fuse.j2.w", rng.normal(0.0, 0.2, size=(j_hid,)).astype(np.float32)),
        ("fuse.j2.b", np.array([-0.14], dtype=np.float32)),
    ])


def run_self_test(cli_bin: Path = Path("target/release/blood-provenance"), tol: float = 0.005) -> None:
    print(f"[slop_v2_codec self-test] cli_bin={cli_bin}, parity_tol={tol}")
    rng = np.random.default_rng(20261231)

    # 1. Q4_G64 quantize / dequantize / pack / parse round-trip (even, multi-group, and odd cols)
    for rows, cols in [(7, 16), (11, 64), (9, 65), (13, 128), (5, 131)]:
        mat = rng.normal(0.0, 0.5, size=(rows, cols)).astype(np.float32)
        scales, packed = quantize_q4_g64_np(mat)
        assert scales.shape == (rows, (cols + 63) // 64)
        assert packed.shape == (rows, (cols + 1) // 2)
        deq = dequantize_q4_g64_np(scales, packed, cols)
        # Every quantized element must be within 0.5 * group_scale + eps of original
        grp_scales = scales[:, np.arange(cols) // 64]
        max_err = float(np.max(np.abs(mat - deq) - (0.5 * grp_scales + 1e-5)))
        assert max_err <= 0.0, f"Q4_G64 element error exceeded half-step for {(rows, cols)}: {max_err}"

        # Verify dot-product correlation & PyTorch STE parity if available
        if HAS_TORCH:
            wt = torch.tensor(mat, dtype=torch.float32, requires_grad=True)
            wt_q = fake_quant_q4_g64_ste(wt)
            diff_torch = float(np.max(np.abs(wt_q.detach().numpy() - deq)))
            assert diff_torch < 1e-6, f"PyTorch fake_quant_q4_g64_ste diverged from NumPy: {diff_torch}"
            wt_q.sum().backward()
            assert wt.grad is not None and torch.all(wt.grad == 1.0)

    if HAS_TORCH:
        lin = nn.Linear(128, 32)
        qat_lin = BloodExactQ4QATLinear.from_linear(lin)
        qat_lin.qat_enabled = True
        x_t = torch.randn(4, 128, requires_grad=True)
        y_t = qat_lin(x_t)
        y_t.sum().backward()
        assert x_t.grad is not None and qat_lin.weight.grad is not None
        scales, packed = quantize_q4_g64_np(lin.weight.detach().numpy())
        w_deq = dequantize_q4_g64_np(scales, packed, 128)
        x_deq = quantize_act_block64_deq_np(x_t.detach().numpy())
        y_np = x_deq @ w_deq.T + lin.bias.detach().numpy()
        qat_delta = float(np.max(np.abs(y_t.detach().numpy() - y_np)))
        assert qat_delta < 1e-5, f"BloodExactQ4QATLinear diverged from NumPy: {qat_delta}"
    print(f"  [PASS] Q4_G64 quantize/dequantize round-trip (HAS_TORCH={HAS_TORCH})")

    base_meta = {
        "schema": "slop.meta.v2",
        "license": "MIT",
        "repo_id": "rogersau/slop-check",
        "revision": "v2.1-selftest",
        "role": "visual.primary",
        "preprocess": {
            "resize_mode": "letterbox",
            "resize_edge": 0,
            "mean_r": IMAGENET_MEAN[0],
            "mean_g": IMAGENET_MEAN[1],
            "mean_b": IMAGENET_MEAN[2],
            "std_r": IMAGENET_STD[0],
            "std_g": IMAGENET_STD[1],
            "std_b": IMAGENET_STD[2],
            "srm_mode": "none",
        },
        "calib_digital": {
            "slope": 1.35,
            "intercept": -0.15,
            "no_strong_max": 0.35,
            "moderate_min": 0.78,
            "strong_min": 0.85,
            "validated": True,
            "split_sha256": "selftest",
        },
    }

    with tempfile.TemporaryDirectory(prefix="slop_v21_parity_") as td:
        tmp = Path(td)

        # 2. ViT reg4 + LayerScale + DENSE_HEAD (with dense.dw/n) + Q4_G64/Q8 mixed + CLS+patch concat
        vit_sz = 32
        vit_f32, vit_q8, vit_q4 = _build_vit_reg4_ls_dense_tensors(
            rng, input_size=vit_sz, patch=8, dim=64, depth=1, heads=4, mlp_dim=128, num_reg=4
        )
        vit_flags = SLOP_FLAG_VIT_REGISTERS | SLOP_FLAG_VIT_LAYERSCALE | SLOP_FLAG_DENSE_HEAD
        vit_meta = json.loads(json.dumps(base_meta))
        vit_blob0 = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_VIT_CLS,
            flags=vit_flags,
            input_size=vit_sz,
            input_channels=3,
            stem_stride=8,
            embed_dim=64,
            depth=1,
            num_heads=4,
            mlp_dim=128,
            calib_slope=1.35,
            calib_intercept=-0.15,
            model_id="selftest-vit-reg4-ls-dense-q4",
            model_label="SelfTest ViT reg4+LS+Dense+Q4 (MIT)",
            meta_v2=vit_meta,
            f32_tensors=vit_f32,
            q8_tensors=vit_q8,
            q4_tensors=vit_q4,
        )
        vit_parsed0 = parse_slop_binary(vit_blob0)
        assert len(vit_parsed0["q4"]) == 3 and len(vit_parsed0["q8"]) == 1
        vit_probe = generate_slop_probe_nchw_np(101, vit_sz)
        vit_probe_res = run_slop_vit_blood_parity_np(vit_parsed0, vit_probe)
        assert vit_probe_res["dense_logits"] is not None and vit_probe_res["dense_logits"].shape == (4, 4)

        vit_meta["probe_input_seed"] = 101
        vit_meta["probe_expected_logit"] = vit_probe_res["raw_logit"]
        vit_meta["probe_tolerance"] = tol
        vit_blob = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_VIT_CLS,
            flags=vit_flags,
            input_size=vit_sz,
            input_channels=3,
            stem_stride=8,
            embed_dim=64,
            depth=1,
            num_heads=4,
            mlp_dim=128,
            calib_slope=1.35,
            calib_intercept=-0.15,
            model_id="selftest-vit-reg4-ls-dense-q4",
            model_label="SelfTest ViT reg4+LS+Dense+Q4 (MIT)",
            meta_v2=vit_meta,
            f32_tensors=vit_f32,
            q8_tensors=vit_q8,
            q4_tensors=vit_q4,
        )
        vit_slop = tmp / "vit_reg4_dense_q4.slop"
        vit_slop.write_bytes(vit_blob)
        vit_img_rgb = _make_synthetic_rgb(vit_sz, 201)
        vit_img_path = tmp / "vit_32.png"
        _write_rgb_png(vit_img_path, vit_img_rgb)
        vit_py = run_slop_vit_blood_parity_np(parse_slop_binary(vit_blob), _rgb_u8_to_nchw_norm(vit_img_rgb))
        vit_cli = verify_slop_blood_cli_parity(vit_slop, vit_img_path, cli_bin=cli_bin)
        vit_blood_logit = float(vit_cli["models"][0]["raw_logit"])
        vit_delta = abs(vit_blood_logit - vit_py["raw_logit"])
        assert vit_delta < tol, f"ViT reg4+LS+dense+Q4 parity failed: delta={vit_delta} (py={vit_py['raw_logit']}, blood={vit_blood_logit})"
        print(f"  [PASS] ViT reg4+LS+dense+Q4 parity: py={vit_py['raw_logit']:.6f} blood={vit_blood_logit:.6f} delta={vit_delta:.2e}")

        # 3. ConvNeXt + Forensic-8 + GRN + FPN + Q4_G64
        cn_sz = 64
        cn_f32, cn_q8, cn_q4 = _build_convnext_q4_tensors(rng, c0=8, exp=2, dw_k=3, fpn_d=8)
        cn_flags = SLOP_FLAG_FORENSIC8_INPUT | SLOP_FLAG_FPN_DENSE_HEAD | SLOP_FLAG_GRN_BLOCKS
        cn_depth = 1 | (1 << 8) | (1 << 16) | (1 << 24)
        cn_meta = json.loads(json.dumps(base_meta))
        cn_meta["preprocess"]["srm_mode"] = "blood_forensic8_v2"
        cn_blob0 = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_CONVNEXT_DENSE,
            flags=cn_flags,
            input_size=cn_sz,
            input_channels=8,
            stem_stride=4,
            embed_dim=8,
            depth=cn_depth,
            num_heads=3,
            mlp_dim=2,
            calib_slope=1.35,
            calib_intercept=-0.15,
            model_id="selftest-convnext-q4-fpn",
            model_label="SelfTest ConvNeXt+Q4+F8+GRN+FPN (MIT)",
            meta_v2=cn_meta,
            f32_tensors=cn_f32,
            q8_tensors=cn_q8,
            q4_tensors=cn_q4,
        )
        cn_parsed0 = parse_slop_binary(cn_blob0)
        assert len(cn_parsed0["q4"]) == 8
        cn_probe = generate_slop_probe_nchw_np(102, cn_sz)
        cn_probe_res = run_slop_convnext_blood_parity_np(cn_parsed0, cn_probe)
        assert cn_probe_res["dense_logits"] is not None and cn_probe_res["dense_logits"].shape == (8, 8)

        cn_meta["probe_input_seed"] = 102
        cn_meta["probe_expected_logit"] = cn_probe_res["raw_logit"]
        cn_meta["probe_tolerance"] = tol
        cn_blob = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_CONVNEXT_DENSE,
            flags=cn_flags,
            input_size=cn_sz,
            input_channels=8,
            stem_stride=4,
            embed_dim=8,
            depth=cn_depth,
            num_heads=3,
            mlp_dim=2,
            calib_slope=1.35,
            calib_intercept=-0.15,
            model_id="selftest-convnext-q4-fpn",
            model_label="SelfTest ConvNeXt+Q4+F8+GRN+FPN (MIT)",
            meta_v2=cn_meta,
            f32_tensors=cn_f32,
            q8_tensors=cn_q8,
            q4_tensors=cn_q4,
        )
        cn_slop = tmp / "convnext_q4.slop"
        cn_slop.write_bytes(cn_blob)
        cn_img_rgb = _make_synthetic_rgb(cn_sz, 202)
        cn_img_path = tmp / "convnext_64.png"
        _write_rgb_png(cn_img_path, cn_img_rgb)
        cn_py = run_slop_convnext_blood_parity_np(parse_slop_binary(cn_blob), _rgb_u8_to_nchw_norm(cn_img_rgb))
        cn_cli = verify_slop_blood_cli_parity(cn_slop, cn_img_path, cli_bin=cli_bin)
        cn_blood_logit = float(cn_cli["models"][0]["raw_logit"])
        cn_delta = abs(cn_blood_logit - cn_py["raw_logit"])
        assert cn_delta < tol, f"ConvNeXt+Q4 parity failed: delta={cn_delta} (py={cn_py['raw_logit']}, blood={cn_blood_logit})"
        print(f"  [PASS] ConvNeXt+Q4+F8+GRN+FPN parity: py={cn_py['raw_logit']:.6f} blood={cn_blood_logit:.6f} delta={cn_delta:.2e}")

        # 4. Dual-Forensic (ViT-global reg4+LS+dense+Q4 + 1:1 native micro-CNN + gated fusion)
        # Use 256x256 (patch=32 -> 8x8 grid) so BOTH global and 256x256 1:1 native streams
        # receive exact zero-resampled pixels from a 256x256 PNG!
        dual_sz = 256
        dual_dim = 16
        dual_f32, dual_q8, dual_q4 = _build_vit_reg4_ls_dense_tensors(
            rng, input_size=dual_sz, patch=32, dim=dual_dim, depth=1, heads=2, mlp_dim=32, num_reg=4, concat_head=True
        )
        _add_dual_nat_fuse_tensors(rng, dual_f32, dual_q8, dual_q4, zg_dim=2 * dual_dim, nat_c0=4, g_hid=8, j_hid=8)
        dual_flags = (
            SLOP_FLAG_DUAL_VIT_GLOBAL
            | SLOP_FLAG_VIT_REGISTERS
            | SLOP_FLAG_VIT_LAYERSCALE
            | SLOP_FLAG_DENSE_HEAD
        )
        dual_meta = json.loads(json.dumps(base_meta))
        dual_blob0 = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_DUAL_FORENSIC,
            flags=dual_flags,
            input_size=dual_sz,
            input_channels=3,
            stem_stride=32,
            embed_dim=dual_dim,
            depth=1,
            num_heads=2,
            mlp_dim=32,
            calib_slope=1.35,
            calib_intercept=-0.15,
            model_id="selftest-dual-forensic-vit-nat",
            model_label="SelfTest Dual-Forensic ViT+Nat+Q4 (MIT)",
            meta_v2=dual_meta,
            f32_tensors=dual_f32,
            q8_tensors=dual_q8,
            q4_tensors=dual_q4,
        )
        dual_parsed0 = parse_slop_binary(dual_blob0)
        dual_probe = generate_slop_probe_nchw_np(103, dual_sz)
        # Blood's run_slop_inference passes orig_min_edge = sz * 2 for single-tensor PROBE path
        dual_probe_res = run_slop_dual_forensic_blood_parity_np(
            dual_parsed0, dual_probe, native_rgb_nchw=dual_probe, nat_sz=dual_sz, orig_min_edge=dual_sz * 2
        )
        dual_meta["probe_input_seed"] = 103
        dual_meta["probe_expected_logit"] = dual_probe_res["raw_logit"]
        dual_meta["probe_tolerance"] = tol
        dual_blob = encode_slop_v2_binary(
            arch_id=SLOP_ARCH_DUAL_FORENSIC,
            flags=dual_flags,
            input_size=dual_sz,
            input_channels=3,
            stem_stride=32,
            embed_dim=dual_dim,
            depth=1,
            num_heads=2,
            mlp_dim=32,
            calib_slope=1.35,
            calib_intercept=-0.15,
            model_id="selftest-dual-forensic-vit-nat",
            model_label="SelfTest Dual-Forensic ViT+Nat+Q4 (MIT)",
            meta_v2=dual_meta,
            f32_tensors=dual_f32,
            q8_tensors=dual_q8,
            q4_tensors=dual_q4,
        )
        dual_slop = tmp / "dual_forensic.slop"
        dual_slop.write_bytes(dual_blob)
        dual_parsed = parse_slop_binary(dual_blob)

        # Standard 256x256 image: exercises BOTH global ViT and 1:1 native micro-CNN + gated fusion!
        dual_img_rgb = _make_synthetic_rgb(dual_sz, 203)
        dual_img_path = tmp / "dual_256.png"
        _write_rgb_png(dual_img_path, dual_img_rgb)
        dual_nchw = _rgb_u8_to_nchw_norm(dual_img_rgb)
        dual_py = run_slop_dual_forensic_blood_parity_np(
            dual_parsed, dual_nchw, native_rgb_nchw=dual_nchw, nat_sz=256, orig_min_edge=256
        )
        dual_py_global_only = run_slop_dual_forensic_blood_parity_np(dual_parsed, dual_nchw, native_rgb_nchw=None)
        assert abs(dual_py["raw_logit"] - dual_py_global_only["raw_logit"]) > 1e-4, "Native stream had zero effect!"
        dual_cli = verify_slop_blood_cli_parity(dual_slop, dual_img_path, cli_bin=cli_bin)
        dual_blood_logit = float(dual_cli["models"][0]["raw_logit"])
        dual_delta = abs(dual_blood_logit - dual_py["raw_logit"])
        assert dual_delta < tol, (
            f"Dual-Forensic (Standard 256px) parity failed: delta={dual_delta} "
            f"(py={dual_py['raw_logit']}, blood={dual_blood_logit})"
        )
        print(
            f"  [PASS] Dual-Forensic (Standard 256px + PROBE) parity: "
            f"py={dual_py['raw_logit']:.6f} blood={dual_blood_logit:.6f} delta={dual_delta:.2e} "
            f"(alpha={dual_py['alpha']:.4f})"
        )

        # Uniform 128x128 image (<256px triggers alpha=0 global-only path; uniform color is bicubic-invariant!)
        small_rgb = np.full((128, 128, 3), [73, 142, 201], dtype=np.uint8)
        small_path = tmp / "dual_128_uniform.png"
        _write_rgb_png(small_path, small_rgb)
        small_nchw_256 = _rgb_u8_to_nchw_norm(np.full((dual_sz, dual_sz, 3), [73, 142, 201], dtype=np.uint8))
        small_py = run_slop_dual_forensic_blood_parity_np(dual_parsed, small_nchw_256, native_rgb_nchw=None)
        small_cli = verify_slop_blood_cli_parity(dual_slop, small_path, cli_bin=cli_bin)
        small_blood_logit = float(small_cli["models"][0]["raw_logit"])
        small_delta = abs(small_blood_logit - small_py["raw_logit"])
        assert small_delta < tol, (
            f"Dual-Forensic (<256px alpha=0) parity failed: delta={small_delta} "
            f"(py={small_py['raw_logit']}, blood={small_blood_logit})"
        )
        print(
            f"  [PASS] Dual-Forensic (<256px alpha=0) parity: "
            f"py={small_py['raw_logit']:.6f} blood={small_blood_logit:.6f} delta={small_delta:.2e}"
        )

    print("[slop_v2_codec self-test] ALL CHECKS PASSED.")


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SLOP v2.1 codec & cross-runtime parity self-test.")
    parser.add_argument("--self-test", action="store_true", help="Run Q4_G64, ViT, ConvNeXt, and Dual-Forensic parity tests.")
    parser.add_argument(
        "--cli-bin",
        type=Path,
        default=Path("target/release/blood-provenance"),
        help="Path to compiled Blood CLI binary.",
    )
    parser.add_argument("--tol", type=float, default=0.005, help="Max allowed logit parity delta.")
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test(cli_bin=args.cli_bin, tol=args.tol)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
