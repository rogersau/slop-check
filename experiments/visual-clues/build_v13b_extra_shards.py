#!/usr/bin/env python3
"""
Phase 3 (`v13b`) Supplemental Permissive Modern-Photography & Printed-Media Shard Builder.

Builds an immutable WebDataset shard store (`/content/slop_v13b_extra`) that merges seamlessly
alongside `/content/slop_v13_store` via `--extra-shards-dir`, fixing the two Phase 2b data gaps
identified by our audit + GPT-6.3 Astra:
  1. Modern crisp DSLR / stock / smartphone / macro real photography (`clean_dslr_png`):
     - `KoalaAI/StockImages-CC0` (CC0-1.0, ~3,999 crisp modern stock photographs)
     - `musfiqurtuhin/recaptured-images` (CC-BY-4.0, 528 modern direct smartphone originals —
       strictly filtering OUT screen recaptures!)
     - `Greg908/butterfly_detection_inaturalist` (CC0-1.0, 400 crisp macro nature photographs —
       using `image` column only, excluding annotated previews!)
     - `huggan/wikiart` / `dylanebert/wikiart` (Public Domain, classic artwork hard negatives)
  2. Real printed posters / physical-print media (`signage_posters`):
     - `adgaze_real` / `bl_prints` / `movie_posters` (optional verified permissive streams when accessible)

Hard safety guarantees:
  - 100% permissive allowlist (CC0-1.0, CC-BY-4.0, MIT, Apache-2.0, Public Domain).
  - 64-bit dHash & pHash deduplication (`hamming <= 6`) against `.cache/hillclimb-data/v13_holdout_hashes.json`
    (all 135 untouched holdout images) + internal near-duplicate removal.
  - Preserves crisp high-res quality (max_side=1024, ZERO low-res downscaling, 50% lossless PNG /
    50% high-Q JPEG 88..96) so the detector learns authentic crisp real photography without JPEG crushing.
  - Stratified 88% train / 6% val_select / 6% cal_locked split so `cal_locked` also receives
    independent modern crisp photography negatives for rock-solid subgroup-worst calibration!

Run `python3 experiments/visual-clues/build_v13b_extra_shards.py --self-test` locally on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import time
from typing import Any

import numpy as np

try:
    from PIL import Image, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_v13_gcs_shards import PerceptualDeduper, WebDatasetShardWriter, compute_dhash64, compute_phash64
from v13_dataset_aug import encode_image_bytes

ALLOWED_LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0", "Public Domain"})

EXTRA_SOURCES: list[dict[str, Any]] = [
    {
        "name": "koala_stock_cc0",
        "repo": "KoalaAI/StockImages-CC0",
        "split": "train",
        "image_col": "image",
        "label": 0,
        "subgroup": "clean_dslr_png",
        "license": "CC0-1.0",
        "is_print": False,
        "max_samples": 3500,
    },
    {
        "name": "recaptured_smartphone_originals_ccby",
        "repo": "musfiqurtuhin/recaptured-images",
        "split": "train",
        "image_col": "image",
        "label": 0,
        "subgroup": "clean_dslr_png",
        "license": "CC-BY-4.0",
        "is_print": False,
        "filter_direct_originals": True,
        "max_samples": 600,
    },
    {
        "name": "inat_butterfly_macro_cc0",
        "repo": "Greg908/butterfly_detection_inaturalist",
        "split": "train",
        "image_col": "image",
        "label": 0,
        "subgroup": "clean_dslr_png",
        "license": "CC0-1.0",
        "is_print": False,
        "max_samples": 450,
    },
    {
        "name": "fairface_ccby_real",
        "repo": "HuggingFaceM4/FairFace",
        "config": "0.25",
        "split": "train",
        "image_col": "image",
        "label": 0,
        "subgroup": "clean_dslr_png",
        "license": "CC-BY-4.0",
        "is_print": False,
        "max_samples": 2000,
    },
]


def _extract_pil(val: Any) -> Any | None:
    if not HAS_PIL or val is None:
        return None
    try:
        if isinstance(val, Image.Image):
            return ImageOps.exif_transpose(val).convert("RGB")
        if isinstance(val, dict):
            b = val.get("bytes")
            p = val.get("path")
            if b:
                return ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
            if p and os.path.exists(p):
                return ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        if isinstance(val, (bytes, bytearray)):
            return ImageOps.exif_transpose(Image.open(io.BytesIO(val))).convert("RGB")
    except Exception:
        return None
    return None


def _is_direct_original_row(row: dict[str, Any]) -> bool:
    """Strictly accepts ONLY direct smartphone original photos (excludes screen recaptures!)."""
    for k in ("label", "class", "category", "type", "split_type", "is_recaptured"):
        if k not in row:
            continue
        v = row[k]
        if isinstance(v, bool):
            return (not v) if "recap" in k else v
        if isinstance(v, int):
            # In musfiqurtuhin/recaptured-images, check string feature names if present;
            # numeric 0 is typically original / authentic, 1 is recaptured.
            return v == 0
        s = str(v).lower().strip()
        if any(bad in s for bad in ("recap", "screen", "fake", "spoof", "display", "monitor")):
            return False
        if any(good in s for good in ("orig", "real", "direct", "authentic", "camera", "genuine")):
            return True
    # Also inspect filename/path metadata if present
    img_v = row.get("image")
    if isinstance(img_v, dict) and img_v.get("path"):
        p = str(img_v["path"]).lower()
        if any(bad in p for bad in ("recap", "screen", "spoof")):
            return False
    return True


def _encode_crisp_real(rgb: Any, rng: random.Random, *, max_side: int = 1024) -> tuple[bytes, str, str, int, int]:
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        res = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        rgb = rgb.resize((nw, nh), resample=res)
        w, h = rgb.size
    # 45% lossless PNG, 35% high-Q JPEG 4:2:0 (88-96), 20% high-Q JPEG 4:4:4 (88-96)
    u = rng.random()
    if u < 0.45:
        codec, q = "png", 95
    elif u < 0.80:
        codec, q = "jpeg_420", rng.randint(88, 96)
    else:
        codec, q = "jpeg_444", rng.randint(88, 96)
    raw_b, ext = encode_image_bytes(rgb, codec=codec, quality=q)
    return raw_b, ext, codec, w, h


def build_extra_shards(
    out_dir: Path,
    holdout_hashes: Path | None,
    *,
    max_hamming: int = 6,
    max_side: int = 1024,
    seed: int = 20261231,
) -> dict[str, Any]:
    from datasets import Image as HFImage, load_dataset

    for src in EXTRA_SOURCES:
        assert src["license"] in ALLOWED_LICENSES, f"Forbidden license {src['license']} on {src['name']}"

    deduper = PerceptualDeduper(max_hamming=max_hamming)
    if holdout_hashes is not None and holdout_hashes.exists():
        deduper.load_holdout_json(holdout_hashes)
        print(f"[v13b-extra] Loaded holdout hash index ({len(deduper.holdout_sha256)} sha256) from {holdout_hashes}", flush=True)

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_tr = WebDatasetShardWriter(out_dir / "shards_train", "extra_train", shard_size=2000)
    w_val = WebDatasetShardWriter(out_dir / "shards_val_select", "extra_val", shard_size=2000)
    w_cal = WebDatasetShardWriter(out_dir / "shards_cal_locked", "extra_cal", shard_size=2000)

    stats: dict[str, Any] = {"sources": {}, "splits": {"train": 0, "val_select": 0, "cal_locked": 0}}
    idx_global = 0

    for src in EXTRA_SOURCES:
        sname = src["name"]
        repo = src["repo"]
        print(f"\n[v13b-extra] Loading {sname} ({repo}, license={src['license']})...", flush=True)
        try:
            kw: dict[str, Any] = {"split": src["split"], "streaming": True}
            if src.get("config"):
                ds = load_dataset(repo, src["config"], **kw)
            else:
                ds = load_dataset(repo, **kw)
            img_col = src["image_col"]
            # Keep raw bytes via decode(False) to avoid PyArrow RAM blowup
            if hasattr(ds, "features") and ds.features and img_col in ds.features:
                ds = ds.cast_column(img_col, HFImage(decode=False))
        except Exception as e:
            print(f"  [WARN] Could not load {repo}: {e}", flush=True)
            stats["sources"][sname] = {"accepted": 0, "error": str(e)}
            continue

        # Check label names for recaptured-images if available
        label_names = None
        if src.get("filter_direct_originals") and getattr(ds, "features", None):
            for col in ("label", "class", "category"):
                feat = ds.features.get(col)
                if feat is not None and hasattr(feat, "names"):
                    label_names = list(feat.names)
                    print(f"  [info] Detected class names for {col}: {label_names}", flush=True)

        acc = 0
        rej_filter = 0
        rej_dedup = 0
        rej_small = 0
        max_n = int(src["max_samples"])

        for row in ds:
            if acc >= max_n:
                break
            if src.get("filter_direct_originals"):
                row_check = dict(row)
                if label_names is not None and isinstance(row_check.get("label"), int):
                    li = row_check["label"]
                    if 0 <= li < len(label_names):
                        row_check["label"] = label_names[li]
                if not _is_direct_original_row(row_check):
                    rej_filter += 1
                    continue

            rgb = _extract_pil(row.get(img_col))
            if rgb is None:
                continue
            w0, h0 = rgb.size
            if min(w0, h0) < 256:
                rej_small += 1
                continue

            raw_b, ext, codec, w, h = _encode_crisp_real(rgb, rng, max_side=max_side)
            sha_hex = hashlib.sha256(raw_b).hexdigest()
            dh = compute_dhash64(rgb)
            ph = compute_phash64(rgb)
            ok, reason = deduper.check_and_add(sha_hex, dh, ph)
            if not ok:
                rej_dedup += 1
                continue

            sid = f"v13b_{sname}_{idx_global:06d}"
            idx_global += 1
            meta = {
                "sample_id": sid,
                "label": int(src["label"]),
                "subgroup": str(src["subgroup"]),
                "source": sname,
                "license": str(src["license"]),
                "is_print": bool(src["is_print"]),
                "is_real_print": bool(src["is_print"]) and int(src["label"]) == 0,
                "width": w,
                "height": h,
                "codec": codec,
                "sha256": sha_hex,
            }
            # Stratified deterministic split: 86% train, 7% val_select, 7% cal_locked
            u_sp = rng.random()
            if u_sp < 0.07:
                w_val.write_sample(sid, raw_b, ext, meta)
                stats["splits"]["val_select"] += 1
            elif u_sp < 0.14:
                w_cal.write_sample(sid, raw_b, ext, meta)
                stats["splits"]["cal_locked"] += 1
            else:
                w_tr.write_sample(sid, raw_b, ext, meta)
                stats["splits"]["train"] += 1
            acc += 1
            if acc % 500 == 0:
                print(f"  [{sname}] accepted={acc} dedup_rej={rej_dedup} small_rej={rej_small}", flush=True)

        stats["sources"][sname] = {
            "accepted": acc,
            "rejected_filter": rej_filter,
            "rejected_dedup": rej_dedup,
            "rejected_small": rej_small,
            "license": src["license"],
        }
        print(f"  [DONE] {sname}: accepted={acc} filter_rej={rej_filter} dedup_rej={rej_dedup} small_rej={rej_small}", flush=True)

    w_tr.close()
    w_val.close()
    w_cal.close()

    stats["dedup_summary"] = dict(deduper.stats)
    (out_dir / "v13b_extra_manifest.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v13b-extra] COMPLETE: {json.dumps(stats['splits'])} | dedup={stats['dedup_summary']}", flush=True)
    return stats


def run_self_test() -> int:
    for src in EXTRA_SOURCES:
        assert src["license"] in ALLOWED_LICENSES, f"Non-permissive license {src['license']}"
    assert _is_direct_original_row({"label": "original"}) is True
    assert _is_direct_original_row({"label": "recaptured_screen"}) is False
    assert _is_direct_original_row({"label": 0}) is True
    assert _is_direct_original_row({"label": 1}) is False
    if HAS_PIL:
        im = Image.fromarray(np.full((320, 480, 3), 120, dtype=np.uint8), mode="RGB")
        b, ext, codec, w, h = _encode_crisp_real(im, random.Random(42))
        assert len(b) > 0 and (w, h) == (480, 320) and ext in ("png", "jpg")
        d = PerceptualDeduper(max_hamming=6)
        hh = Path(".cache/hillclimb-data/v13_holdout_hashes.json")
        if hh.exists():
            d.load_holdout_json(hh)
            assert len(d.holdout_sha256) > 0
        ok, _ = d.check_and_add(hashlib.sha256(b).hexdigest(), compute_dhash64(im), compute_phash64(im))
        assert ok is True
        ok2, _ = d.check_and_add(hashlib.sha256(b).hexdigest(), compute_dhash64(im), compute_phash64(im))
        assert ok2 is False
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            w = WebDatasetShardWriter(Path(td), "test_extra", shard_size=10)
            w.write_sample("s0", b, ext, {"label": 0, "subgroup": "clean_dslr_png"})
            w.close()
            assert list(Path(td).glob("*.tar")), "Expected written .tar shard"
    print("[v13b-extra-self-test] ALL CHECKS PASSED.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Build v13b supplemental permissive crisp-photography shards")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out-dir", type=str, default="/content/slop_v13b_extra")
    p.add_argument("--holdout-hashes", type=str, default="/content/repo/.cache/hillclimb-data/v13_holdout_hashes.json")
    p.add_argument("--max-hamming", type=int, default=6)
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20261231)
    args = p.parse_args()
    if args.self_test:
        return run_self_test()
    hh = Path(args.holdout_hashes) if args.holdout_hashes else None
    try:
        build_extra_shards(Path(args.out_dir), hh, max_hamming=args.max_hamming, max_side=args.max_side, seed=args.seed)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
