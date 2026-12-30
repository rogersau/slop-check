#!/usr/bin/env python3
"""
Shared `SLOP` v1 / v2 Codec, Forensic-8 Residual Bank, Blood-Exact Activation+Weight QAT,
and Cross-Runtime (Python <-> Blood CLI) Parity Verification Library.

Bit-exact mirror of:
  - `packages/prov_visual/slop_format.blood` (`SLOP` v1 & v2 header + `SlopV2Meta` JSON)
  - `packages/prov_visual/slop_engine.blood` (`compute_forensic8_channels_nchw`,
    `quantize_row_i8_blocks`, `grn_nhwc_inplace`, Stage-1/2/3 FPN-lite dense head,
    and deterministic `generate_slop_probe_nchw`)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
from typing import Any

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

SLOP_FLAG_SRM_INPUT = 1
SLOP_FLAG_DENSE_HEAD = 2
SLOP_FLAG_POSTER_CALIBRATED = 4
SLOP_FLAG_FORENSIC8_INPUT = 8
SLOP_FLAG_FPN_DENSE_HEAD = 16
SLOP_FLAG_GRN_BLOCKS = 32

SLOP_DTYPE_F32 = 0
SLOP_DTYPE_Q8_ROW = 2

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
    standard_thresholds: tuple[float, float, float] = STD_THRESHOLDS,
    poster_thresholds: tuple[float, float, float] = POSTER_THRESHOLDS,
    norm_eps: float = 1e-6,
) -> bytes:
    """
    Serializes a self-describing `SLOP` v2 binary pack matching
    `packages/prov_visual/slop_format.blood::encode_slop_v2_model` byte-for-byte.
    """
    total_tensors = len(f32_tensors) + len(q8_tensors)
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

    return bytes(header + meta_block + table + payload)


def parse_slop_binary(blob: bytes) -> dict[str, Any]:
    """Parses both `SLOP` v1 and `SLOP` v2 binary packs strictly."""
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
    }


def run_slop_convnext_blood_parity_np(
    parsed: dict[str, Any],
    rgb_nchw: np.ndarray,
    *,
    simulate_act_block64: bool = True,
) -> dict[str, Any]:
    """
    Pure-NumPy Blood-parity reference interpreter supporting BOTH `SLOP` v1 and `SLOP` v2:
      - Forensic-8 raw-RGB+CbCr input (`SLOP_FLAG_FORENSIC8_INPUT`)
      - ConvNeXt V2 GRN (`SLOP_FLAG_GRN_BLOCKS`)
      - Multi-scale Stage-1/2/3 FPN-lite dense head (`SLOP_FLAG_FPN_DENSE_HEAD`)
      - Exact 64-element block-quantized activations (`simulate_act_block64=True`) matching
        `slop_engine.blood::quantize_row_i8_blocks`!
    """
    hdr = parsed["header"]
    meta = parsed.get("meta_v2") or {}
    f32 = parsed["f32"]
    q8 = parsed["q8"]
    flags = int(hdr["flags"])
    img_sz = int(hdr["input_size"])
    stride = int(hdr["stem_stride"])
    c0 = int(hdr["embed_dim"])
    dw_k = int(hdr["num_heads"]) or 7
    stage_depths = hdr["stage_depths"]
    eps = np.float32(hdr["norm_eps"])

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
    in_ch, h, w = x_in.shape
    assert h == img_sz and w == img_sz

    def _ln(t: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        m_v = t.mean(axis=-1, keepdims=True)
        var = ((t - m_v) ** 2).mean(axis=-1, keepdims=True)
        return (t - m_v) / np.sqrt(var + eps) * g + b

    def _gelu(t: np.ndarray) -> np.ndarray:
        inv_s2 = np.float32(1.0 / math.sqrt(2.0))
        erf_vec = np.vectorize(math.erf, otypes=[np.float32])
        return np.float32(0.5) * t * (np.float32(1.0) + erf_vec(t * inv_s2))

    def _grn(t: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        gx = np.sqrt(np.sum(t * t, axis=(0, 1)) + np.float32(1e-12))
        nx = gx / (np.mean(gx) + eps)
        return t * (np.float32(1.0) + g * nx) + b

    def _q8_linear(t: np.ndarray, name: str, bias: np.ndarray) -> np.ndarray:
        t_in = quantize_act_block64_deq_np(t) if simulate_act_block64 else t
        sc, q = q8[name]
        w_deq = q.astype(np.float32) * sc[:, None]
        return t_in @ w_deq.T + bias

    def _dwconv(t: np.ndarray, w_arr: np.ndarray, b_arr: np.ndarray, k_sz: int) -> np.ndarray:
        ch_n = t.shape[-1]
        h_n, w_n = t.shape[0], t.shape[1]
        p = k_sz // 2
        dw_w = w_arr.reshape(ch_n, k_sz, k_sz)
        padded = np.pad(t, ((p, p), (p, p), (0, 0)), mode="constant")
        out_t = np.broadcast_to(b_arr, (h_n, w_n, ch_n)).copy()
        for ky in range(k_sz):
            for kx in range(k_sz):
                out_t += padded[ky : ky + h_n, kx : kx + w_n, :] * dw_w[:, ky, kx]
        return out_t

    oh, ow = h // stride, w // stride
    patches = x_in.reshape(in_ch, oh, stride, ow, stride).transpose(1, 3, 0, 2, 4).reshape(oh, ow, -1)
    x = patches @ f32["stem.w"].reshape(c0, -1).T + f32["stem.b"]
    x = _ln(x, f32["stem.n.w"], f32["stem.n.b"])

    fpn_s1 = fpn_s2 = None
    for s in range(4):
        if s > 0:
            x = _ln(x, f32[f"ds{s}.n.w"], f32[f"ds{s}.n.b"])
            cur_h, cur_w, cur_c = x.shape
            nh, nw = cur_h // 2, cur_w // 2
            ds_w = f32[f"ds{s}.w"]
            p2 = x.reshape(nh, 2, nw, 2, cur_c).transpose(0, 2, 4, 1, 3).reshape(nh, nw, -1)
            x = p2 @ ds_w.reshape(ds_w.shape[0], -1).T + f32[f"ds{s}.b"]
        for b_idx in range(stage_depths[s]):
            pfx = f"s{s}.b{b_idx}"
            h_dw = _dwconv(x, f32[f"{pfx}.dw.w"], f32[f"{pfx}.dw.b"], dw_k)
            h_ln = _ln(h_dw, f32[f"{pfx}.n.w"], f32[f"{pfx}.n.b"])
            h_pw1 = _q8_linear(h_ln, f"{pfx}.pw1.w", f32[f"{pfx}.pw1.b"])
            h_act = _gelu(h_pw1)
            if has_grn:
                h_act = _grn(h_act, f32[f"{pfx}.grn.g"], f32[f"{pfx}.grn.b"])
            h_pw2 = _q8_linear(h_act, f"{pfx}.pw2.w", f32[f"{pfx}.pw2.b"])
            x = x + h_pw2 * f32[f"{pfx}.gamma"]
        if has_fpn and s == 1:
            fpn_s1 = x.copy()
        elif has_fpn and s == 2:
            fpn_s2 = x.copy()

    pooled = _ln(x.mean(axis=(0, 1)), f32["norm.w"], f32["norm.b"])
    raw_logit = float(np.dot(pooled, f32["head.w"]) + f32["head.b"][0])

    c_dig = meta.get("calib_digital") or {}
    g_slope = float(c_dig.get("slope", hdr["calib_slope"]))
    g_intercept = float(c_dig.get("intercept", hdr["calib_intercept"]))
    c_den = meta.get("calib_dense") or {}
    d_slope = float(c_den.get("slope", g_slope))
    d_intercept = float(c_den.get("intercept", g_intercept))

    dense_logits = None
    if has_fpn:
        assert fpn_s1 is not None and fpn_s2 is not None
        p3 = x @ f32["fpn.l3.w"].T + f32["fpn.l3.b"]
        p2 = fpn_s2 @ f32["fpn.l2.w"].T + f32["fpn.l2.b"] + np.repeat(np.repeat(p3, 2, axis=0), 2, axis=1)
        p1 = fpn_s1 @ f32["fpn.l1.w"].T + f32["fpn.l1.b"] + np.repeat(np.repeat(p2, 2, axis=0), 2, axis=1)
        p1_dw = _dwconv(p1, f32["fpn.dw.w"], f32["fpn.dw.b"], 3)
        p1_n = _gelu(_ln(p1_dw, f32["fpn.n.w"], f32["fpn.n.b"]))
        dense_logits = (p1_n @ f32["fpn.head.w"] + f32["fpn.head.b"][0]).astype(np.float64)
    elif has_dense:
        x_nf = _ln(x, f32["norm.w"], f32["norm.b"])
        dense_logits = (x_nf @ f32["dense.w"] + f32["dense.b"][0]).astype(np.float64)

    return {
        "raw_logit": raw_logit,
        "calibrated_score": float(sigmoid_np(g_slope * raw_logit + g_intercept)),
        "dense_logits": dense_logits,
        "dense_scores": None if dense_logits is None else sigmoid_np(d_slope * dense_logits + d_intercept),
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
