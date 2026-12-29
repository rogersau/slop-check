#!/usr/bin/env python3
"""
Build the Phase-2 zero-leakage curated train pack (`train_pack_v8`) in modular
<95 MiB tarballs for reliable Colab upload without HTTP timeouts!

Combines STRICTLY `split == "train"` items across:
  1. Pre-2021 Anti-AI Waves 1-6 -> `pre2021_printed_real/`, `pre2021_digital_real/`
  2. Modern 2024-2026 iPhone/Pixel/C2PA Camera Negatives -> `modern_isp_real/`
  3. Helium/Nano Banana Batches 1-9 -> `helium_ai/`
  4. Real Photographed Printed-AI -> `printed_ai_real_world/`

Verifies ZERO SHA-256 overlap against ALL forbidden held-out eval/dev/test
sets (`Dig58`, `Print51` + excluded, `DevPrint22`, `CGL20`, `PosterRealEval`,
and EVERY `split == "eval"` item across Pre-2021 & Helium)!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tarfile

ROOT = Path("/home/james/git/image-provenance")
CACHE = ROOT / ".cache"
HC = CACHE / "hillclimb-data"
OUT_STAGE = HC / "train_pack_v8"
OUT_CHUNKS_DIR = HC / "train_pack_v8_chunks"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_forbidden_eval_hashes() -> tuple[set[str], dict[str, int]]:
    forbidden: set[str] = set()
    counts: dict[str, int] = {}

    # 1. Fixed benchmark directories (EVERY image inside is forbidden from train!)
    eval_dirs = [
        ("realworld_eval", CACHE / "realworld-eval" / "images"),
        ("physical_print_eval", CACHE / "physical-print-eval"),
        ("physical_print_dev", CACHE / "physical-print-dev"),
        ("poster_real_eval", CACHE / "poster-real-eval"),
        ("poster_real_eval_v2", CACHE / "poster-real-eval-v2"),
        ("visual_clues_eval", CACHE / "visual-clues-eval"),
    ]
    for tag, d in eval_dirs:
        if not d.exists():
            continue
        n = 0
        for fp in d.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                forbidden.add(sha256_file(fp))
                n += 1
        counts[tag] = n

    # 2. All `split == "eval"` items across Pre-2021 & Helium manifests
    n_split_eval = 0
    for man_path in sorted(HC.rglob("manifest.json")):
        try:
            data = json.loads(man_path.read_text())
        except Exception:
            continue
        items = data if isinstance(data, list) else data.get("items", [])
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            if str(it.get("split", "")).lower() != "eval":
                continue
            sha = it.get("sha256")
            if isinstance(sha, str) and len(sha) == 64:
                forbidden.add(sha.lower())
                n_split_eval += 1
            lp = it.get("localPath")
            if isinstance(lp, str):
                fp = ROOT / lp if not Path(lp).is_absolute() else Path(lp)
                if fp.is_file():
                    forbidden.add(sha256_file(fp))
    counts["split_eval_manifests"] = n_split_eval
    return forbidden, counts


def load_manifest_items(man_path: Path) -> list[dict]:
    if not man_path.exists():
        return []
    data = json.loads(man_path.read_text())
    return data if isinstance(data, list) else list(data.get("items", []))


def resolve_item_path(man_path: Path, item: dict) -> Path | None:
    lp = item.get("localPath")
    if isinstance(lp, str):
        p = Path(lp)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file():
            return p
        p2 = man_path.parent / lp
        if p2.is_file():
            return p2
    fn = item.get("filename") or item.get("file")
    if isinstance(fn, str):
        for cand in (man_path.parent / fn, man_path.parent / "printed-real" / fn, man_path.parent / "digital-hard-real" / fn):
            if cand.is_file():
                return cand
    return None


def main() -> None:
    forbidden, forb_counts = collect_forbidden_eval_hashes()
    print(f"[pack_v8] Collected {len(forbidden)} unique forbidden eval/dev hashes: {forb_counts}", flush=True)

    buckets: dict[str, list[tuple[str, Path, str]]] = {
        "pre2021_printed_real": [],
        "pre2021_digital_real": [],
        "modern_isp_real": [],
        "helium_ai": [],
        "printed_ai_real_world": [],
    }
    seen_train_sha: set[str] = set()
    skipped_dups = 0
    leaks_blocked = 0

    def try_add(bucket: str, fp: Path, stem_hint: str) -> None:
        nonlocal skipped_dups, leaks_blocked
        sha = sha256_file(fp)
        if sha in forbidden:
            leaks_blocked += 1
            print(f"[pack_v8] BLOCKED EVAL LEAK in {bucket}: {fp} ({sha[:12]})", flush=True)
            return
        if sha in seen_train_sha:
            skipped_dups += 1
            return
        seen_train_sha.add(sha)
        ext = fp.suffix.lower() if fp.suffix.lower() in IMG_EXTS else ".jpg"
        safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem_hint)[:64]
        buckets[bucket].append((sha, fp, f"{sha[:12]}_{safe_stem}{ext}"))

    # 1. Pre-2021 Waves 1-6 (strictly split == "train")
    for wave_dir in (
        "pre2021-anti-ai",
        "pre2021-anti-ai-wave2",
        "pre2021-anti-ai-wave3",
        "pre2021-anti-ai-wave4-train",
        "pre2021-anti-ai-wave5-train",
        "pre2021-anti-ai-wave6-train",
    ):
        mp = HC / wave_dir / "manifest.json"
        for it in load_manifest_items(mp):
            if str(it.get("split", "")).lower() != "train":
                continue
            fp = resolve_item_path(mp, it)
            if fp is None:
                continue
            b_raw = str(it.get("bucket", "")).lower()
            target = "pre2021_printed_real" if "printed" in b_raw else "pre2021_digital_real"
            hint = f"{it.get('subgenre') or it.get('subcollection') or it.get('id') or fp.stem}"
            try_add(target, fp, hint)

    # 2. Modern 2024-2026 iPhone/Pixel/C2PA camera negatives (train-only)
    mod_mp = HC / "modern-isp-real-train" / "manifest.json"
    if mod_mp.exists():
        for it in load_manifest_items(mod_mp):
            if str(it.get("split", "train")).lower() != "train":
                continue
            fp = resolve_item_path(mod_mp, it)
            if fp is not None:
                try_add("modern_isp_real", fp, str(it.get("id") or fp.stem))
    elif (HC / "modern-isp-real-train").is_dir():
        for fp in sorted((HC / "modern-isp-real-train").rglob("*")):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                try_add("modern_isp_real", fp, fp.stem)

    # 3. Helium Batches 1-9 (strictly split == "train")
    for bdir in sorted((HC / "helium-ai").iterdir()):
        if not bdir.is_dir():
            continue
        mp = bdir / "manifest.json"
        for it in load_manifest_items(mp):
            if str(it.get("split", "")).lower() != "train":
                continue
            fp = resolve_item_path(mp, it)
            if fp is not None:
                try_add("helium_ai", fp, str(it.get("id") or fp.stem))

    # 4. Real Photographed Printed-AI (train-only; strict label hygiene: ONLY strong / moderate-strong evidence!)
    pai_mp = HC / "printed-ai-real-world-train" / "manifest.json"
    if pai_mp.exists():
        for it in load_manifest_items(pai_mp):
            if str(it.get("split", "train")).lower() != "train":
                continue
            strength = str(it.get("documentationStrength", "strong")).lower().strip()
            if strength not in {"strong", "moderate-strong"}:
                continue
            fp = resolve_item_path(pai_mp, it)
            if fp is not None:
                try_add("printed_ai_real_world", fp, str(it.get("id") or fp.stem))
    elif (HC / "printed-ai-real-world-train").is_dir():
        for fp in sorted((HC / "printed-ai-real-world-train").rglob("*")):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                try_add("printed_ai_real_world", fp, fp.stem)

    assert leaks_blocked == 0, f"Found {leaks_blocked} eval leaks — inspect before continuing!"

    # Stage cleanly into `.cache/hillclimb-data/train_pack_v8/`
    if OUT_STAGE.exists():
        shutil.rmtree(OUT_STAGE)
    OUT_STAGE.mkdir(parents=True, exist_ok=True)
    manifest_out: dict[str, list[dict[str, str]]] = {}
    all_staged: list[tuple[Path, str]] = []

    for bname, rows in buckets.items():
        bdir = OUT_STAGE / bname
        bdir.mkdir(parents=True, exist_ok=True)
        manifest_out[bname] = []
        for sha, src, fname in rows:
            dst = bdir / fname
            shutil.copy2(src, dst)
            rel = f"{bname}/{fname}"
            manifest_out[bname].append({"relPath": rel, "sha256": sha})
            all_staged.append((dst, f"train_pack_v8/{rel}"))

    man_file = OUT_STAGE / "train_pack_manifest.json"
    man_file.write_text(json.dumps(manifest_out, indent=2))
    all_staged.append((man_file, "train_pack_v8/train_pack_manifest.json"))

    # Create modular <95 MiB tarballs (no compression needed for JPEGs; fast & zero timeouts!)
    if OUT_CHUNKS_DIR.exists():
        shutil.rmtree(OUT_CHUNKS_DIR)
    OUT_CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    max_chunk_bytes = 35 * 1024 * 1024
    chunk_idx = 1
    cur_bytes = 0
    cur_items: list[tuple[Path, str]] = []
    chunk_paths: list[Path] = []

    def flush_chunk() -> None:
        nonlocal chunk_idx, cur_bytes, cur_items
        if not cur_items:
            return
        tp = OUT_CHUNKS_DIR / f"train_pack_v8_part{chunk_idx}.tar"
        with tarfile.open(tp, "w") as tf:
            for src_p, arc_p in cur_items:
                tf.add(src_p, arcname=arc_p)
        chunk_paths.append(tp)
        chunk_idx += 1
        cur_bytes = 0
        cur_items = []

    for src_p, arc_p in all_staged:
        sz = src_p.stat().st_size
        if cur_items and cur_bytes + sz > max_chunk_bytes:
            flush_chunk()
        cur_items.append((src_p, arc_p))
        cur_bytes += sz
    flush_chunk()

    summary = {k: len(v) for k, v in buckets.items()}
    total_imgs = sum(summary.values())
    print(f"[pack_v8] SUCCESS! Total unique train images: {total_imgs} (dups skipped={skipped_dups}, leaks=0)", flush=True)
    print(f"[pack_v8] Counts by bucket: {summary}", flush=True)
    for cp in chunk_paths:
        print(f"  chunk: {cp} ({cp.stat().st_size / 1048576:.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
