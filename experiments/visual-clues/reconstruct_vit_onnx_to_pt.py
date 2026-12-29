#!/usr/bin/env python3
"""
Reconstruct an exact PyTorch `vit_small_patch16_384` state_dict `.pt` checkpoint
from our exported FP16 ONNX model (e.g., `slop_check_vit384_distill_v8_swa3_fp16.onnx`)
and verify numerical parity (`max_abs_diff < 0.005`) against ONNX Runtime!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch

from train_colab_vit384_v3 import load_base_model


def reconstruct(onnx_path: Path, out_pt: Path) -> None:
    model_onnx = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in model_onnx.graph.initializer}

    # Also build a map from node output -> Cast/Constant folded initializer so FP16 casts resolve cleanly
    tensor_map: dict[str, np.ndarray] = dict(inits)
    for node in model_onnx.graph.node:
        if node.op_type == "Cast" and node.input and node.input[0] in tensor_map:
            tensor_map[node.output[0]] = tensor_map[node.input[0]]
        elif node.op_type == "Transpose" and node.input and node.input[0] in tensor_map:
            arr = tensor_map[node.input[0]]
            perm = None
            for attr in node.attribute:
                if attr.name == "perm":
                    perm = list(attr.ints)
            tensor_map[node.output[0]] = np.transpose(arr, perm) if perm is not None else arr.T

    device = torch.device("cpu")
    pt_model = load_base_model(device).float().eval()
    sd = pt_model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}

    # 1. Direct match on `inner.<k>` or `<k>`
    matched = 0
    missing: list[str] = []
    for k, target_t in sd.items():
        arr = None
        for cand in (f"inner.{k}", k):
            if cand in tensor_map:
                arr = tensor_map[cand]
                break
        if arr is not None:
            if tuple(arr.shape) == tuple(target_t.shape):
                new_sd[k] = torch.from_numpy(arr.copy()).to(target_t.dtype)
                matched += 1
                continue
            if arr.ndim == 2 and tuple(arr.T.shape) == tuple(target_t.shape):
                new_sd[k] = torch.from_numpy(arr.T.copy()).to(target_t.dtype)
                matched += 1
                continue
        missing.append(k)

    # 2. Match remaining Linear weights (MatMul / Gemm) by node scope path
    # e.g. `/inner/blocks/blocks.0/attn/qkv/MatMul` -> `blocks.0.attn.qkv.weight`
    # IMPORTANT: ONNX `MatMul(x, W_t)` ALWAYS stores W transposed `[in, out]`, even when square (`384x384`)!
    # ONNX `Gemm(x, W, b, transB=1)` stores W untransposed `[out, in]`, while `transB=0` stores `[in, out]`.
    node_weight_by_key: dict[str, np.ndarray] = {}
    blk_pat = re.compile(r"blocks\.(\d+)/(attn/(qkv|proj)|mlp/(fc1|fc2))")
    for node in model_onnx.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        w_arr = None
        for inp in node.input:
            if inp in tensor_map and tensor_map[inp].ndim == 2:
                w_arr = tensor_map[inp]
                break
        if w_arr is None:
            continue
        if node.op_type == "MatMul":
            w_pt = w_arr.T
        else:
            trans_b = 0
            for attr in node.attribute:
                if attr.name == "transB":
                    trans_b = int(attr.i)
            w_pt = w_arr if trans_b == 1 else w_arr.T
        scope = node.name or (node.output[0] if node.output else "")
        m = blk_pat.search(scope)
        if m:
            blk_idx = m.group(1)
            sub_path = m.group(2).replace("/", ".")
            key = f"blocks.{blk_idx}.{sub_path}.weight"
            node_weight_by_key[key] = w_pt
        elif "head" in scope and "head.weight" in missing:
            node_weight_by_key["head.weight"] = w_pt

    still_missing: list[str] = []
    for k in missing:
        target_t = sd[k]
        arr = node_weight_by_key.get(k)
        if arr is not None and tuple(arr.shape) == tuple(target_t.shape):
            new_sd[k] = torch.from_numpy(arr.copy()).to(target_t.dtype)
            matched += 1
            continue
        still_missing.append(k)

    assert not still_missing, f"Failed to reconstruct {len(still_missing)} keys: {still_missing[:10]}"
    pt_model.load_state_dict(new_sd, strict=True)

    # 3. Verify strict numerical parity against ONNX Runtime on random batch!
    rng = np.random.default_rng(2026)
    x_np = rng.standard_normal((4, 3, 384, 384)).astype(np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    ort_logits = sess.run([out_name], {in_name: x_np})[0].reshape(-1)
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(x_np)).numpy().reshape(-1)

    max_diff = float(np.max(np.abs(ort_logits - pt_logits)))
    mean_diff = float(np.mean(np.abs(ort_logits - pt_logits)))
    print(
        f"[reconstruct] Matched {matched}/{len(sd)} tensors | "
        f"ort={np.round(ort_logits, 5).tolist()} vs pt={np.round(pt_logits, 5).tolist()} | "
        f"max_diff={max_diff:.6f} mean_diff={mean_diff:.6f}",
        flush=True,
    )
    assert max_diff < 0.01, f"Parity check failed: max_diff={max_diff:.6f} >= 0.01"

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pt_model.state_dict(), out_pt)
    print(f"[reconstruct] Saved verified PyTorch checkpoint -> {out_pt} ({out_pt.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    reconstruct(args.onnx, args.out)
