#!/usr/bin/env python3
"""
Convert a ViT-CLS ONNX model (sharded or single-file, FP16 or FP32) into a
single-file pure-Blood `SLOP` v1 Q8_ROW binary (`SLOP_ARCH_VIT_CLS = 1`).

Zero PyTorch and zero ONNX Runtime required — uses Python stdlib + NumPy only
(implements a minimal protobuf wire parser for ONNX `GraphProto.initializer`).

Example (reproduces `public/models/slop-check-vit384-v10-q8.slop`):
  python3 experiments/visual-clues/convert_vit_onnx_to_slop.py \\
    --onnx-dir public/models/slop-check-vit384-v10-fp16 \\
    --out public/models/slop-check-vit384-v10-q8.slop

Model weight license note:
  This script does not contain or distribute model weights. Converted `.slop`
  files retain the license of the source checkpoint (e.g. CC-BY-NC-4.0 for
  ViT-384 v10) and are gitignored under `public/models/`.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
from typing import Any

import numpy as np

SLOP_MAGIC = b"SLOP"
SLOP_VERSION = 1
SLOP_ARCH_VIT_CLS = 1
SLOP_DTYPE_F32 = 0
SLOP_DTYPE_Q8_ROW = 2
SLOP_HEADER_BYTES = 256
SLOP_TENSOR_DESC_BYTES = 64

# Default ViT-384 v10 calibration & thresholds matching `packages/prov_visual/specs.blood`.
DEFAULT_CALIB_SLOPE = 2.362236
DEFAULT_CALIB_INTERCEPT = -0.8886
DEFAULT_STD_THRESHOLDS = (0.35, 0.78, 0.85)
DEFAULT_POSTER_THRESHOLDS = (0.35, 0.88, 0.94)
SLOP_FLAG_POSTER_CALIBRATED = 4


# ---------------------------------------------------------------------------
# Minimal protobuf wire parser for ONNX `ModelProto -> GraphProto -> TensorProto`
# ---------------------------------------------------------------------------
def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def _skip_field(buf: memoryview, pos: int, wire: int) -> int:
    if wire == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire == 1:
        return pos + 8
    if wire == 2:
        n, pos = _read_varint(buf, pos)
        return pos + n
    if wire == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type {wire}")


def _parse_tensor_proto(buf: memoryview) -> tuple[str, np.ndarray]:
    pos = 0
    end = len(buf)
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data: bytes | None = None
    float_data: list[float] = []
    int32_data: list[int] = []

    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field = tag >> 3
        wire = tag & 7
        if field == 1:  # dims
            if wire == 2:
                n, pos = _read_varint(buf, pos)
                sub_end = pos + n
                while pos < sub_end:
                    d, pos = _read_varint(buf, pos)
                    dims.append(d)
            else:
                d, pos = _read_varint(buf, pos)
                dims.append(d)
        elif field == 2:  # data_type
            data_type, pos = _read_varint(buf, pos)
        elif field == 4:  # float_data
            if wire == 2:
                n, pos = _read_varint(buf, pos)
                arr = np.frombuffer(buf[pos : pos + n], dtype="<f4")
                float_data.extend(arr.tolist())
                pos += n
            else:
                val = struct.unpack_from("<f", buf, pos)[0]
                float_data.append(val)
                pos += 4
        elif field == 5:  # int32_data (used for fp16 uint16 payloads in some ONNX exporters)
            if wire == 2:
                n, pos = _read_varint(buf, pos)
                sub_end = pos + n
                while pos < sub_end:
                    v, pos = _read_varint(buf, pos)
                    int32_data.append(v)
            else:
                v, pos = _read_varint(buf, pos)
                int32_data.append(v)
        elif field == 8:  # name
            n, pos = _read_varint(buf, pos)
            name = bytes(buf[pos : pos + n]).decode("utf-8")
            pos += n
        elif field == 9:  # raw_data
            n, pos = _read_varint(buf, pos)
            raw_data = bytes(buf[pos : pos + n])
            pos += n
        else:
            pos = _skip_field(buf, pos, wire)

    shape = tuple(dims)
    if raw_data is not None:
        if data_type == 1:  # FLOAT
            arr = np.frombuffer(raw_data, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
        elif data_type == 10:  # FLOAT16
            arr = np.frombuffer(raw_data, dtype="<f2").reshape(shape).astype(np.float32)
        elif data_type == 11:  # DOUBLE
            arr = np.frombuffer(raw_data, dtype="<f8").reshape(shape).astype(np.float32)
        elif data_type == 7:  # INT64
            arr = np.frombuffer(raw_data, dtype="<i8").reshape(shape).copy()
        else:
            arr = np.frombuffer(raw_data, dtype=np.uint8)
        return name, arr

    if data_type == 1 and float_data:
        return name, np.asarray(float_data, dtype=np.float32).reshape(shape)
    if data_type == 10 and int32_data:
        u16 = np.asarray(int32_data, dtype="<u2")
        return name, u16.view("<f2").reshape(shape).astype(np.float32)
    return name, np.zeros(shape, dtype=np.float32)


def load_onnx_initializers(onnx_bytes: bytes) -> dict[str, np.ndarray]:
    """Extracts all `GraphProto.initializer` tensors from raw ONNX ModelProto bytes."""
    mv = memoryview(onnx_bytes)
    pos = 0
    end = len(mv)
    graph_view: memoryview | None = None
    while pos < end:
        tag, pos = _read_varint(mv, pos)
        field = tag >> 3
        wire = tag & 7
        if field == 7 and wire == 2:  # ModelProto.graph
            n, pos = _read_varint(mv, pos)
            graph_view = mv[pos : pos + n]
            pos += n
        else:
            pos = _skip_field(mv, pos, wire)
    if graph_view is None:
        raise ValueError("ONNX file does not contain a GraphProto (field 7).")

    tensors: dict[str, np.ndarray] = {}
    gpos = 0
    gend = len(graph_view)
    while gpos < gend:
        tag, gpos = _read_varint(graph_view, gpos)
        field = tag >> 3
        wire = tag & 7
        if field == 5 and wire == 2:  # GraphProto.initializer
            n, gpos = _read_varint(graph_view, gpos)
            name, arr = _parse_tensor_proto(graph_view[gpos : gpos + n])
            if name:
                tensors[name] = arr
            gpos += n
        else:
            gpos = _skip_field(graph_view, gpos, wire)
    return tensors


# ---------------------------------------------------------------------------
# SLOP v1 Encoder (bit-identical to `packages/prov_visual/slop_format.blood`)
# ---------------------------------------------------------------------------
def quantize_q8_row(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization (`w_hat[r, c] = q[r, c] * scale[r]`)."""
    w = np.asarray(mat, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Q8_ROW requires 2D matrix, got {w.shape}")
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype("<f4")
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)
    scaled = w * inv[:, None]
    q = np.floor(scaled.astype(np.float64) + 0.5).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    return scales, q


def _fixed_bytes(text: str, cap: int) -> bytes:
    raw = text.encode("utf-8")[:cap]
    return raw + b"\x00" * (cap - len(raw))


def encode_slop_v1(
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
    std_thresholds: tuple[float, float, float],
    poster_thresholds: tuple[float, float, float],
    norm_eps: float,
    model_id: str,
    model_label: str,
    f32_tensors: list[tuple[str, np.ndarray]],
    q8_tensors: list[tuple[str, np.ndarray]],
) -> bytes:
    total_tensors = len(f32_tensors) + len(q8_tensors)
    data_start = SLOP_HEADER_BYTES + total_tensors * SLOP_TENSOR_DESC_BYTES

    header = bytearray()
    header += SLOP_MAGIC
    header += struct.pack(
        "<11I8dfI",
        SLOP_VERSION,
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
        calib_slope,
        calib_intercept,
        std_thresholds[0],
        std_thresholds[1],
        std_thresholds[2],
        poster_thresholds[0],
        poster_thresholds[1],
        poster_thresholds[2],
        norm_eps,
        0,
    )
    header += _fixed_bytes(model_id, 64)
    header += _fixed_bytes(model_label, 72)
    assert len(header) == SLOP_HEADER_BYTES

    table = bytearray()
    payload = bytearray()
    cursor = data_start

    for name, arr in f32_tensors:
        a = np.ascontiguousarray(arr, dtype="<f4")
        dims = list(a.shape) + [0] * (4 - a.ndim)
        raw = a.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_F32, a.ndim, dims[0], dims[1], dims[2], dims[3], cursor)
        payload += raw
        cursor += len(raw)

    for name, mat in q8_tensors:
        scales, q = quantize_q8_row(mat)
        rows, cols = q.shape
        raw = scales.tobytes() + q.tobytes()
        table += _fixed_bytes(name, 32)
        table += struct.pack("<6IQ", SLOP_DTYPE_Q8_ROW, 2, rows, cols, 0, 0, cursor)
        payload += raw
        cursor += len(raw)

    return bytes(header + table + payload)


def _find_tensor(tensors: dict[str, np.ndarray], suffix: str) -> np.ndarray:
    if suffix in tensors:
        return tensors[suffix]
    matches = [v for k, v in tensors.items() if k.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"Could not uniquely locate ONNX tensor ending with '{suffix}' (found {len(matches)})")


def _orient_linear_weight(w: np.ndarray, out_dim: int, in_dim: int) -> np.ndarray:
    """Returns `[out_dim, in_dim]` whether ONNX stored PyTorch `[out, in]` or MatMul `[in, out]`."""
    if w.shape == (out_dim, in_dim):
        return w
    if w.shape == (in_dim, out_dim):
        return w.T.copy()
    raise ValueError(f"Unexpected linear weight shape {w.shape}, expected ({out_dim}, {in_dim}) or ({in_dim}, {out_dim})")


def load_onnx_bytes(onnx_path: Path | None, onnx_dir: Path | None) -> bytes:
    if onnx_path is not None:
        return onnx_path.read_bytes()
    assert onnx_dir is not None
    parts = sorted(onnx_dir.glob("*.part*"), key=lambda p: int(p.suffix.replace(".part", "")))
    if parts:
        return b"".join(p.read_bytes() for p in parts)
    direct = sorted(onnx_dir.glob("*.onnx"))
    if direct:
        return direct[0].read_bytes()
    raise FileNotFoundError(f"No .onnx or .part* files found under {onnx_dir}")


def convert_vit_onnx_to_slop(
    onnx_bytes: bytes,
    *,
    model_id: str,
    model_label: str,
    input_size: int,
    num_heads: int,
    calib_slope: float,
    calib_intercept: float,
    norm_eps: float,
) -> bytes:
    tensors = load_onnx_initializers(onnx_bytes)

    cls_tok = _find_tensor(tensors, "cls_token").reshape(-1)
    dim = int(cls_tok.shape[0])
    pos_emb = _find_tensor(tensors, "pos_embed").reshape(-1, dim)
    pe_w = _find_tensor(tensors, "patch_embed.proj.weight")
    pe_b = _find_tensor(tensors, "patch_embed.proj.bias").reshape(dim)
    _, in_ch, patch, _ = pe_w.shape
    pe_w_2d = pe_w.reshape(dim, in_ch * patch * patch)

    norm_w = _find_tensor(tensors, "norm.weight").reshape(dim)
    norm_b = _find_tensor(tensors, "norm.bias").reshape(dim)
    head_w = _find_tensor(tensors, "head.weight").reshape(dim)
    head_b = _find_tensor(tensors, "head.bias").reshape(1)

    depth = 0
    while any(k.endswith(f"blocks.{depth}.norm1.weight") for k in tensors):
        depth += 1
    if depth == 0:
        raise ValueError("No ViT transformer blocks (`blocks.0.norm1.weight`) found in ONNX.")

    first_fc1_b = _find_tensor(tensors, "blocks.0.mlp.fc1.bias").reshape(-1)
    mlp_dim = int(first_fc1_b.shape[0])

    f32_list: list[tuple[str, np.ndarray]] = [
        ("cls_token", cls_tok),
        ("pos_embed", pos_emb),
        ("patch_embed.w", pe_w_2d),
        ("patch_embed.b", pe_b),
    ]
    q8_list: list[tuple[str, np.ndarray]] = []

    # PyTorch ONNX export often folds transposed Linear weights into `onnx::MatMul_<id>`
    # in exact block order: (qkv, proj, fc1, fc2) x depth.
    matmul_inits: list[np.ndarray] = [
        v for k, v in tensors.items() if k.startswith("onnx::MatMul_")
    ]
    use_matmul_order = not any(k.endswith("blocks.0.attn.qkv.weight") for k in tensors)
    if use_matmul_order and len(matmul_inits) != depth * 4:
        raise ValueError(
            f"Expected {depth * 4} onnx::MatMul_* tensors for {depth} ViT blocks, found {len(matmul_inits)}"
        )

    for b in range(depth):
        pfx = f"blocks.{b}"
        f32_list.append((f"b{b}.n1.w", _find_tensor(tensors, f"{pfx}.norm1.weight").reshape(dim)))
        f32_list.append((f"b{b}.n1.b", _find_tensor(tensors, f"{pfx}.norm1.bias").reshape(dim)))
        f32_list.append((f"b{b}.qkv.b", _find_tensor(tensors, f"{pfx}.attn.qkv.bias").reshape(3 * dim)))
        f32_list.append((f"b{b}.proj.b", _find_tensor(tensors, f"{pfx}.attn.proj.bias").reshape(dim)))
        f32_list.append((f"b{b}.n2.w", _find_tensor(tensors, f"{pfx}.norm2.weight").reshape(dim)))
        f32_list.append((f"b{b}.n2.b", _find_tensor(tensors, f"{pfx}.norm2.bias").reshape(dim)))
        f32_list.append((f"b{b}.fc1.b", _find_tensor(tensors, f"{pfx}.mlp.fc1.bias").reshape(mlp_dim)))
        f32_list.append((f"b{b}.fc2.b", _find_tensor(tensors, f"{pfx}.mlp.fc2.bias").reshape(dim)))

        if use_matmul_order:
            # ONNX `MatMul(x, W)` always stores W in `[in_dim, out_dim]` layout,
            # including square `proj` (`384x384`), so ALL 4 must be transposed!
            w_qkv, w_proj, w_fc1, w_fc2 = matmul_inits[b * 4 : b * 4 + 4]
            q8_list.append((f"b{b}.qkv.w", w_qkv.T.copy()))
            q8_list.append((f"b{b}.proj.w", w_proj.T.copy()))
            q8_list.append((f"b{b}.fc1.w", w_fc1.T.copy()))
            q8_list.append((f"b{b}.fc2.w", w_fc2.T.copy()))
        else:
            w_qkv = _find_tensor(tensors, f"{pfx}.attn.qkv.weight")
            w_proj = _find_tensor(tensors, f"{pfx}.attn.proj.weight")
            w_fc1 = _find_tensor(tensors, f"{pfx}.mlp.fc1.weight")
            w_fc2 = _find_tensor(tensors, f"{pfx}.mlp.fc2.weight")
            q8_list.append((f"b{b}.qkv.w", _orient_linear_weight(w_qkv, 3 * dim, dim)))
            q8_list.append((f"b{b}.proj.w", _orient_linear_weight(w_proj, dim, dim)))
            q8_list.append((f"b{b}.fc1.w", _orient_linear_weight(w_fc1, mlp_dim, dim)))
            q8_list.append((f"b{b}.fc2.w", _orient_linear_weight(w_fc2, dim, mlp_dim)))

    f32_list.extend(
        [
            ("norm.w", norm_w),
            ("norm.b", norm_b),
            ("head.w", head_w),
            ("head.b", head_b),
        ]
    )

    return encode_slop_v1(
        arch_id=SLOP_ARCH_VIT_CLS,
        flags=SLOP_FLAG_POSTER_CALIBRATED,
        input_size=input_size,
        input_channels=int(in_ch),
        stem_stride=int(patch),
        embed_dim=dim,
        depth=depth,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        calib_slope=calib_slope,
        calib_intercept=calib_intercept,
        std_thresholds=DEFAULT_STD_THRESHOLDS,
        poster_thresholds=DEFAULT_POSTER_THRESHOLDS,
        norm_eps=norm_eps,
        model_id=model_id,
        model_label=model_label,
        f32_tensors=f32_list,
        q8_tensors=q8_list,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ViT-CLS ONNX to pure-Blood SLOP v1 Q8_ROW.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx", type=Path, help="Single .onnx file path")
    src.add_argument("--onnx-dir", type=Path, help="Directory with sharded .onnx.part0..N or .onnx")
    parser.add_argument("--out", type=Path, required=True, help="Output .slop file path")
    parser.add_argument("--model-id", default="slop-check-vit384-v10-q8")
    parser.add_argument("--model-label", default="Slop Check ViT-384 v10 (Pure-Blood Q8)")
    parser.add_argument("--input-size", type=int, default=384)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--calib-slope", type=float, default=DEFAULT_CALIB_SLOPE)
    parser.add_argument("--calib-intercept", type=float, default=DEFAULT_CALIB_INTERCEPT)
    parser.add_argument("--norm-eps", type=float, default=1e-6)
    args = parser.parse_args()

    onnx_bytes = load_onnx_bytes(args.onnx, args.onnx_dir)
    slop_bytes = convert_vit_onnx_to_slop(
        onnx_bytes,
        model_id=args.model_id,
        model_label=args.model_label,
        input_size=args.input_size,
        num_heads=args.num_heads,
        calib_slope=args.calib_slope,
        calib_intercept=args.calib_intercept,
        norm_eps=args.norm_eps,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(slop_bytes)
    digest = hashlib.sha256(slop_bytes).hexdigest()
    print(f"Wrote {args.out} ({len(slop_bytes):,} bytes / {len(slop_bytes)/1048576:.2f} MiB)")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
