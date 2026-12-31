#!/usr/bin/env python3
"""
Phase 1 Immutable WebDataset `.tar` GCS Shard Builder & Leak-Free Pipeline (Slop Check v13).

Builds a license-audited, holdout-deduplicated, shortcut-audited WebDataset store at
`gs://hafbot-runner_cloudbuild/slop-v13/` (bucket on GCP project `hafbot-runner`):

  gs://hafbot-runner_cloudbuild/slop-v13/
    manifests/
      v13_manifest.json         # Full provenance, license audit, subgroup counts, shortcut audit
      split_sha256.json         # Cryptographic SHA-256 digest of every shard + sorted split IDs
    shards_train/               # 2,000 samples/shard, native res <=1024px, original/codec-matched
    shards_recon_pairs/         # Adjacent real X + Apache-2.0 multi-VAE X_rec (identical codec!)
    shards_val_select/          # ~3,600 stratified images for checkpoint & SWA selection ONLY
    shards_cal_locked/          # ~2,000 stratified images across 6 explicit subgroups (LOCKED!)

Subgroups (explicitly stratified in `shards_cal_locked` & tracked in every sample JSON):
  1. `clean_dslr_png`           (Real: high-res / DSLR / lossless PNG photography)
  2. `web_jpeg`                 (Real: standard web / mobile JPEG photography)
  3. `art_illustration_ui`      (Real: pre-2021 paintings, illustrations, comics, UI screenshots)
  4. `signage_posters`          (Real: flat posters, ads, menus, typography, documents)
  5. `real_photographed_prints` (Real: photographed physical street posters/billboards, is_print=True)
  6. `diverse_ai`               (AI: multi-generator synthetic + edited + printed AI)

Core safety invariants:
  - **Strict 64-bit dHash & pHash deduplication (`hamming <= 6`)** against external holdout
    eval sets (`public/examples`, `.cache/realworld-eval/images`, `.cache/physical-print-eval`,
    `.cache/visual-clues-eval/images`) AND across all splits (`train`, `val_select`, `cal_locked`).
  - **Permissive license enforcement**: hard runtime rejection of `CC-BY-NC*` / non-commercial /
    unknown licenses.
  - **Automatic Shortcut Audit (`--audit-shards`)**: 5-fold stratified logistic regression on
    `(megapixels, aspect_ratio, is_png, jpeg_size_per_pixel)` flagging AUC > 0.58.

Local commands (CPU-only, fast):
  python3 experiments/visual-clues/build_v13_gcs_shards.py --self-test
  python3 experiments/visual-clues/build_v13_gcs_shards.py \\
      --build-holdout-hashes .cache/hillclimb-data/v13_holdout_hashes.json
  python3 experiments/visual-clues/build_v13_gcs_shards.py --audit-shards /path/to/shards_train
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterator

import numpy as np

try:
    from PIL import Image, ImageOps

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    HAS_PIL = False

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from v13_dataset_aug import align_recon_pair_codec_and_freq, encode_image_bytes

# ---------------------------------------------------------------------------
# Constants & Policy Configuration
# ---------------------------------------------------------------------------
DEFAULT_GCS_PREFIX = "gs://hafbot-runner_cloudbuild/slop-v13"
DEFAULT_HOLDOUT_DIRS = (
    "public/examples",
    ".cache/realworld-eval/images",
    ".cache/physical-print-eval",
    ".cache/visual-clues-eval/images",
)
DEFAULT_VAE_MODELS = (
    "black-forest-labs/FLUX.1-schnell::vae",
    "stabilityai/sdxl-vae::",
    "Qwen/Qwen-Image::vae",
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".avif"}

CAL_SUBGROUPS = (
    "clean_dslr_png",
    "web_jpeg",
    "art_illustration_ui",
    "signage_posters",
    "real_photographed_prints",
    "diverse_ai",
)

# License enforcement: explicitly allow permissive licenses and block NC / unknown terms.
ALLOWED_LICENSE_PREFIXES = (
    "cc0",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by-2.0",
    "cc-by-sa-4.0",
    "cc-by-sa-3.0",
    "apache-2.0",
    "mit",
    "bsd",
    "cdla-permissive",
    "public-domain",
    "unsplash-cc0",
    "verified-internal-cc0",
)
DENIED_LICENSE_SUBSTRINGS = (
    "-nc",
    "nc-",
    "noncommercial",
    "non-commercial",
    "unknown",
    "proprietary",
    "all-rights-reserved",
    "research-only",
)


def assert_permissive_license(source_name: str, license_str: str) -> str:
    """Hard license gate preventing CC-BY-NC-4.0 or unverified sources from entering shards."""
    norm = license_str.strip().lower()
    if not norm:
        raise ValueError(f"License gate rejected {source_name!r}: empty license string")
    for bad in DENIED_LICENSE_SUBSTRINGS:
        if bad in norm:
            raise ValueError(
                f"License gate rejected {source_name!r}: disallowed license {license_str!r} (matched {bad!r})"
            )
    if not any(norm.startswith(ok) for ok in ALLOWED_LICENSE_PREFIXES):
        raise ValueError(
            f"License gate rejected {source_name!r}: license {license_str!r} not in permissive allowlist"
        )
    return license_str.strip()


# ---------------------------------------------------------------------------
# 64-bit Perceptual Hashing (dHash + pHash) & Fast Vectorized Hamming Index
# ---------------------------------------------------------------------------
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _build_dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    m = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    m[0, :] *= math.sqrt(1.0 / n)
    m[1:, :] *= math.sqrt(2.0 / n)
    return m


_DCT32 = _build_dct_matrix(32)


def compute_dhash64(pil_rgb: Any) -> int:
    """Exact 64-bit difference hash (9x8 grayscale horizontal gradient comparison)."""
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    gray = np.asarray(pil_rgb.convert("L").resize((9, 8), resample=resample), dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).reshape(-1)
    h = 0
    for bit in bits:
        h = (h << 1) | int(bool(bit))
    return int(h)


def compute_phash64(pil_rgb: Any) -> int:
    """Exact 64-bit perceptual DCT hash (32x32 grayscale -> 2D Type-II DCT -> 8x8 low-freq median)."""
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    gray = np.asarray(pil_rgb.convert("L").resize((32, 32), resample=resample), dtype=np.float64)
    dct = (_DCT32 @ gray) @ _DCT32.T
    low = dct[:8, :8].reshape(-1)
    # Use AC median (exclude DC term at index 0) for luminance-shift invariance
    med = float(np.median(low[1:]))
    bits = low > med
    h = 0
    for bit in bits:
        h = (h << 1) | int(bool(bit))
    return int(h)


def hamming_distance_u64(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


def _min_hamming_against_array(query: int, bank: np.ndarray) -> int:
    if bank.size == 0:
        return 64
    xor_arr = np.bitwise_xor(bank, np.uint64(query))
    # Byte-wise popcount via lookup table (100% pure NumPy, ~microseconds for 10k hashes)
    bytes_view = xor_arr.view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[bytes_view].sum(axis=1)
    return int(dists.min())


class PerceptualDeduper:
    """
    Exact SHA-256 + 64-bit dHash/pHash near-duplicate filter (`hamming <= max_hamming`).
    Checks against both an immutable holdout hash bank and incrementally accepted samples.
    """

    def __init__(self, *, max_hamming: int = 6) -> None:
        self.max_hamming = int(max_hamming)
        self.holdout_sha256: set[str] = set()
        self.holdout_dhash: np.ndarray = np.empty((0,), dtype=np.uint64)
        self.holdout_phash: np.ndarray = np.empty((0,), dtype=np.uint64)

        self._seen_sha256: set[str] = set()
        self._seen_dhash_list: list[int] = []
        self._seen_phash_list: list[int] = []
        self._seen_dhash_arr: np.ndarray = np.empty((0,), dtype=np.uint64)
        self._seen_phash_arr: np.ndarray = np.empty((0,), dtype=np.uint64)
        self._dirty_count: int = 0

        self.stats: dict[str, int] = {
            "checked": 0,
            "rejected_holdout_sha256": 0,
            "rejected_holdout_dhash": 0,
            "rejected_holdout_phash": 0,
            "rejected_seen_sha256": 0,
            "rejected_seen_dhash": 0,
            "rejected_seen_phash": 0,
            "accepted": 0,
        }

    def load_holdout_json(self, path: Path) -> dict[str, Any]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.holdout_sha256 = set(data.get("sha256_list", []))
        self.holdout_dhash = np.array([int(x, 16) for x in data.get("dhash64_list", [])], dtype=np.uint64)
        self.holdout_phash = np.array([int(x, 16) for x in data.get("phash64_list", [])], dtype=np.uint64)
        return data

    def _flush_seen_arrays(self) -> None:
        if self._dirty_count > 0:
            self._seen_dhash_arr = np.array(self._seen_dhash_list, dtype=np.uint64)
            self._seen_phash_arr = np.array(self._seen_phash_list, dtype=np.uint64)
            self._dirty_count = 0

    def check_and_add(self, sha256_hex: str, dhash64: int, phash64: int) -> tuple[bool, str]:
        self.stats["checked"] += 1
        if sha256_hex in self.holdout_sha256:
            self.stats["rejected_holdout_sha256"] += 1
            return False, "holdout_sha256"
        if _min_hamming_against_array(dhash64, self.holdout_dhash) <= self.max_hamming:
            self.stats["rejected_holdout_dhash"] += 1
            return False, "holdout_dhash"
        if _min_hamming_against_array(phash64, self.holdout_phash) <= self.max_hamming:
            self.stats["rejected_holdout_phash"] += 1
            return False, "holdout_phash"

        if sha256_hex in self._seen_sha256:
            self.stats["rejected_seen_sha256"] += 1
            return False, "seen_sha256"

        # Check flushed array + small un-flushed tail
        if self._dirty_count >= 512:
            self._flush_seen_arrays()
        if _min_hamming_against_array(dhash64, self._seen_dhash_arr) <= self.max_hamming:
            self.stats["rejected_seen_dhash"] += 1
            return False, "seen_dhash"
        if _min_hamming_against_array(phash64, self._seen_phash_arr) <= self.max_hamming:
            self.stats["rejected_seen_phash"] += 1
            return False, "seen_phash"
        if self._dirty_count > 0:
            tail_start = len(self._seen_dhash_list) - self._dirty_count
            for h in self._seen_dhash_list[tail_start:]:
                if hamming_distance_u64(dhash64, h) <= self.max_hamming:
                    self.stats["rejected_seen_dhash"] += 1
                    return False, "seen_dhash"
            for h in self._seen_phash_list[tail_start:]:
                if hamming_distance_u64(phash64, h) <= self.max_hamming:
                    self.stats["rejected_seen_phash"] += 1
                    return False, "seen_phash"

        self._seen_sha256.add(sha256_hex)
        self._seen_dhash_list.append(int(dhash64))
        self._seen_phash_list.append(int(phash64))
        self._dirty_count += 1
        self.stats["accepted"] += 1
        return True, "ok"


def build_holdout_hash_index(
    holdout_dirs: list[Path],
    out_path: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """
    Scans all untouched external evaluation directories and writes a compact deterministic
    JSON index of `{sha256, dhash64, phash64}` for strict `hamming <= 6` holdout deduplication.
    """
    if not HAS_PIL:
        raise RuntimeError("Pillow (`PIL`) is required to compute holdout image hashes.")
    root = repo_root if repo_root is not None else Path.cwd()
    entries: list[dict[str, Any]] = []
    per_dir_counts: dict[str, int] = {}
    errors: list[dict[str, str]] = []

    for d_raw in holdout_dirs:
        d = d_raw if d_raw.is_absolute() else (root / d_raw)
        label = str(d_raw)
        count = 0
        if not d.exists():
            per_dir_counts[label] = 0
            continue
        files = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for fp in files:
            try:
                raw = fp.read_bytes()
                sha = hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = rgb.size
                    dh = compute_dhash64(rgb)
                    ph = compute_phash64(rgb)
                try:
                    rel = str(fp.relative_to(root))
                except ValueError:
                    rel = str(fp)
                entries.append(
                    {
                        "rel_path": rel,
                        "dataset": label,
                        "sha256": sha,
                        "dhash64": f"{dh:016x}",
                        "phash64": f"{ph:016x}",
                        "width": int(w),
                        "height": int(h),
                    }
                )
                count += 1
            except Exception as exc:
                errors.append({"path": str(fp), "error": f"{type(exc).__name__}: {exc}"})
        per_dir_counts[label] = count

    entries.sort(key=lambda e: e["rel_path"])
    sha_list = sorted({e["sha256"] for e in entries})
    dhash_list = sorted({e["dhash64"] for e in entries})
    phash_list = sorted({e["phash64"] for e in entries})

    payload: dict[str, Any] = {
        "schema_version": "v13-holdout-hashes-1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_hamming_recommended": 6,
        "holdout_dirs": [str(d) for d in holdout_dirs],
        "per_dir_counts": per_dir_counts,
        "total_images": len(entries),
        "unique_sha256": len(sha_list),
        "unique_dhash64": len(dhash_list),
        "unique_phash64": len(phash_list),
        "decode_errors": errors,
        "sha256_list": sha_list,
        "dhash64_list": dhash_list,
        "phash64_list": phash_list,
        "entries": entries,
    }
    canonical = json.dumps({"sha256_list": sha_list, "dhash64_list": dhash_list, "phash64_list": phash_list}, sort_keys=True)
    payload["index_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# License-Audited Source Registry (Zero CC-BY-NC-4.0 Sources!)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceSpec:
    name: str
    kind: str  # "train_pack_v8" | "hf_dataset" | "local_dir"
    repo_or_path: str
    label: int  # 0=real, 1=ai
    subgroup: str  # one of CAL_SUBGROUPS
    is_print: bool
    license: str
    image_columns: tuple[str, ...] = ("image",)
    split: str = "train"
    config: str | None = None
    max_samples_default: int = 3000
    notes: str = ""


def build_default_source_registry(train_pack_v8_dir: str | None = None) -> list[SourceSpec]:
    """
    Returns the license-audited permissive source catalog (Real + AI).
    Every entry passes `assert_permissive_license`; zero CC-BY-NC-4.0 sources are included.
    Optional HF sources that require auth or have moved fail gracefully with logged warnings.
    """
    pack_root = train_pack_v8_dir or "/content/train_pack_v8"
    specs: list[SourceSpec] = [
        # --- Verified Zero-Leakage Local Pack (train_pack_v8) ---
        SourceSpec(
            name="train_pack_v8_pre2021_printed_real",
            kind="train_pack_v8",
            repo_or_path=f"{pack_root}/pre2021_printed_real",
            label=0,
            subgroup="real_photographed_prints",
            is_print=True,
            license="CC-BY-4.0",
            max_samples_default=500,
            notes="Verified zero-leakage pre-2021 photographed real street posters & signage",
        ),
        SourceSpec(
            name="train_pack_v8_pre2021_digital_real",
            kind="train_pack_v8",
            repo_or_path=f"{pack_root}/pre2021_digital_real",
            label=0,
            subgroup="art_illustration_ui",
            is_print=False,
            license="CC-BY-4.0",
            max_samples_default=500,
            notes="Verified zero-leakage pre-2021 curated hard real illustrations/graphics/photos",
        ),
        SourceSpec(
            name="train_pack_v8_modern_isp_real",
            kind="train_pack_v8",
            repo_or_path=f"{pack_root}/modern_isp_real",
            label=0,
            subgroup="web_jpeg",
            is_print=False,
            license="CC-BY-4.0",
            max_samples_default=500,
            notes="Verified zero-leakage modern smartphone ISP real photography",
        ),
        SourceSpec(
            name="train_pack_v8_helium_ai",
            kind="train_pack_v8",
            repo_or_path=f"{pack_root}/helium_ai",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CC0-1.0",
            max_samples_default=500,
            notes="Verified zero-leakage modern AI generator pack",
        ),
        SourceSpec(
            name="train_pack_v8_printed_ai",
            kind="train_pack_v8",
            repo_or_path=f"{pack_root}/printed_ai_real_world",
            label=1,
            subgroup="diverse_ai",
            is_print=True,
            license="CC-BY-4.0",
            max_samples_default=500,
            notes="Verified zero-leakage real-world photographed printed AI posters",
        ),
        # --- Permissive Real Photography (DSLR/PNG + Mobile/Web JPEG) ---
        SourceSpec(
            name="div2k_real_highres",
            kind="hf_dataset",
            repo_or_path="yangtao9009/DIV2K",
            label=0,
            subgroup="clean_dslr_png",
            is_print=False,
            license="Apache-2.0",
            image_columns=("image",),
            max_samples_default=800,
            notes="High-resolution clean DSLR photography (DIV2K)",
        ),
        SourceSpec(
            name="aus_hist_photo_cc0",
            kind="hf_dataset",
            repo_or_path="Mediocreatmybest/Miscellany_of_Australian_Historical_Photography",
            label=0,
            subgroup="clean_dslr_png",
            is_print=False,
            license="CC0-1.0",
            image_columns=("image",),
            max_samples_default=2000,
            notes="Pre-AI historical high-res photography (CC0-1.0)",
        ),
        SourceSpec(
            name="laion_mobile_real",
            kind="hf_dataset",
            repo_or_path="laionmobile/laion-mobile",
            label=0,
            subgroup="web_jpeg",
            is_print=False,
            license="CC-BY-4.0",
            image_columns=("image", "jpg", "jpeg"),
            max_samples_default=6000,
            notes="Mobile smartphone real photography (graceful fallback if unavailable)",
        ),
        SourceSpec(
            name="coco2017_real",
            kind="hf_dataset",
            repo_or_path="finedet/coco2017",
            label=0,
            subgroup="web_jpeg",
            is_print=False,
            license="CC-BY-4.0",
            image_columns=("image",),
            max_samples_default=8000,
            notes="Pre-AI natural web photography (COCO 2017)",
        ),
        SourceSpec(
            name="flickr30k_real",
            kind="hf_dataset",
            repo_or_path="ai-enthusiasm-community/Flickr30k",
            label=0,
            subgroup="web_jpeg",
            is_print=False,
            license="CC-BY-4.0",
            image_columns=("image",),
            max_samples_default=6000,
            notes="Pre-AI Flickr photography",
        ),
        SourceSpec(
            name="imagenette_real",
            kind="hf_dataset",
            repo_or_path="frgfm/imagenette",
            label=0,
            subgroup="web_jpeg",
            is_print=False,
            license="Apache-2.0",
            image_columns=("image",),
            max_samples_default=4000,
            notes="Pre-AI ImageNet subset photography",
        ),
        SourceSpec(
            name="ade20k_real",
            kind="hf_dataset",
            repo_or_path="uva-cv-lab/ADE20k-150",
            label=0,
            subgroup="web_jpeg",
            is_print=False,
            license="MIT",
            image_columns=("image",),
            split="validation",
            max_samples_default=2000,
            notes="Pre-AI indoor/outdoor street scenes",
        ),
        # --- Permissive Pre-2021 Art / Illustration / UI / Signage & Posters ---
        SourceSpec(
            name="metmuseum_openaccess_cc0",
            kind="hf_dataset",
            repo_or_path="metmuseum/openaccess",
            label=0,
            subgroup="art_illustration_ui",
            is_print=False,
            license="CC0-1.0",
            image_columns=("image",),
            max_samples_default=3000,
            notes="Metropolitan Museum Open Access artwork (CC0, graceful fallback if URL-only/moved)",
        ),
        SourceSpec(
            name="cooper_hewitt_cc0",
            kind="hf_dataset",
            repo_or_path="biglam/cooper-hewitt-alt-text",
            label=0,
            subgroup="art_illustration_ui",
            is_print=False,
            license="CC0-1.0",
            image_columns=("image",),
            max_samples_default=4000,
            notes="Smithsonian Cooper Hewitt design/poster/illustration archive (CC0-1.0)",
        ),
        SourceSpec(
            name="rico_ui_real",
            kind="hf_dataset",
            repo_or_path="bevaya/RICO-Screen2Words",
            label=0,
            subgroup="art_illustration_ui",
            is_print=False,
            license="CC-BY-4.0",
            image_columns=("image",),
            max_samples_default=3000,
            notes="Pre-2021 real mobile UI screenshots (RICO)",
        ),
        SourceSpec(
            name="enrico_ui_real",
            kind="hf_dataset",
            repo_or_path="Leonardo6/enrico",
            label=0,
            subgroup="art_illustration_ui",
            is_print=False,
            license="Apache-2.0",
            image_columns=("images", "image"),
            max_samples_default=1400,
            notes="Pre-2021 real mobile UI designs",
        ),
        SourceSpec(
            name="openmoji_real",
            kind="hf_dataset",
            repo_or_path="creative-graphic-design/OpenMoji",
            label=0,
            subgroup="art_illustration_ui",
            is_print=False,
            license="CC-BY-SA-4.0",
            image_columns=("image_color",),
            max_samples_default=1500,
            notes="Vector graphic illustrations (OpenMoji)",
        ),
        SourceSpec(
            name="illustrated_ads_cc0",
            kind="hf_dataset",
            repo_or_path="biglam/illustrated_ads",
            label=0,
            subgroup="signage_posters",
            is_print=False,
            license="CC0-1.0",
            image_columns=("image",),
            max_samples_default=549,
            notes="Historical illustrated advertisements & posters (CC0-1.0)",
        ),
        SourceSpec(
            name="loc_beyond_words_cc0",
            kind="hf_dataset",
            repo_or_path="biglam/loc_beyond_words",
            label=0,
            subgroup="signage_posters",
            is_print=False,
            license="CC0-1.0",
            image_columns=("image",),
            max_samples_default=2500,
            notes="Library of Congress printed illustrations/ads/signage (CC0-1.0)",
        ),
        SourceSpec(
            name="publaynet_docs_real",
            kind="hf_dataset",
            repo_or_path="creative-graphic-design/PubLayNet",
            label=0,
            subgroup="signage_posters",
            is_print=False,
            license="CDLA-Permissive-1.0",
            image_columns=("image",),
            max_samples_default=3000,
            notes="Pre-AI graphic layout documents & typography",
        ),
        # --- Permissive Diverse AI Sources (4,803+ Generators + 2025/2026 Frontier) ---
        SourceSpec(
            name="community_forensics_ai",
            kind="hf_dataset",
            repo_or_path="OwensLab/CommunityForensics",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CC-BY-4.0",
            image_columns=("image_data", "image"),
            split="Systematic",
            max_samples_default=9000,
            notes="4,803-generator forensic dataset (CC-BY-4.0); Systematic split",
        ),
        SourceSpec(
            name="dda_training_set_ai",
            kind="hf_dataset",
            repo_or_path="Junwei-Xi/DDA-Training-Set",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="Apache-2.0",
            image_columns=("image",),
            max_samples_default=4000,
            notes="Dual-Data Alignment synthetic set (graceful fallback if gated/moved)",
        ),
        SourceSpec(
            name="rapidata_flux2_pro_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/Flux-2-pro_t2i_human_preference",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=3500,
            notes="2025/2026 FLUX.2-pro + opponents",
        ),
        SourceSpec(
            name="rapidata_imagen4_ultra_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/Imagen-4-ultra-24-7-25_t2i_human_preference",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=3500,
            notes="2025 Imagen-4-ultra + opponents",
        ),
        SourceSpec(
            name="rapidata_recraft_v3_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/Recraft-v3-24-7-25_t2i_human_preference",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=3000,
            notes="2025 Recraft-v3 graphic/photo AI",
        ),
        SourceSpec(
            name="rapidata_seedream3_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/Seedream-3_t2i_human_preference",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=3000,
            notes="2025 Seedream-3 AI",
        ),
        SourceSpec(
            name="rapidata_aurora_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/xAI_Aurora_t2i_human_preferences",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=2500,
            notes="2025 xAI Aurora + opponents",
        ),
        SourceSpec(
            name="rapidata_hunyuan21_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/HunyuanImage-2.1_t2i_human_preference",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=2500,
            notes="2025 HunyuanImage-2.1 + opponents",
        ),
        SourceSpec(
            name="rapidata_face_bench_ai",
            kind="hf_dataset",
            repo_or_path="Rapidata/Face_Generation_Benchmark",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CDLA-Permissive-2.0",
            image_columns=("image1", "image2"),
            max_samples_default=2000,
            notes="2025 multi-generator face benchmark (Qwen-Image, Wan2.2, Ideogram3, Imagen4-fast)",
        ),
        SourceSpec(
            name="photoroom_mjv6_ai",
            kind="hf_dataset",
            repo_or_path="Photoroom/midjourney-v6-recap",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="MIT",
            image_columns=("image",),
            max_samples_default=3500,
            notes="Midjourney v6 diverse photography/illustration",
        ),
        SourceSpec(
            name="magicbrush_inpaint_ai",
            kind="hf_dataset",
            repo_or_path="osunlp/MagicBrush",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="CC-BY-4.0",
            image_columns=("target_img",),
            max_samples_default=2000,
            notes="Localized AI inpainting / editing",
        ),
        SourceSpec(
            name="omniedit_ai",
            kind="hf_dataset",
            repo_or_path="TIGER-Lab/OmniEdit-Filtered-1.2M",
            label=1,
            subgroup="diverse_ai",
            is_print=False,
            license="MIT",
            image_columns=("edited_img",),
            max_samples_default=3000,
            notes="Multi-task AI edited imagery",
        ),
    ]
    for s in specs:
        assert_permissive_license(s.name, s.license)
    return specs


# ---------------------------------------------------------------------------
# Sample Normalization, Codec-Parity & WebDataset `.tar` Shard Writer
# ---------------------------------------------------------------------------
@dataclass
class PreparedSample:
    sample_id: str
    raw_bytes: bytes
    ext: str
    meta: dict[str, Any]
    pil_rgb: Any = None  # Kept transiently only when generating multi-VAE recon pairs
    blob_path: Path | None = None
    blob_offset: int = 0
    blob_size: int = 0

    def get_bytes(self) -> bytes:
        if self.raw_bytes:
            return self.raw_bytes
        if self.blob_path is not None and self.blob_size > 0:
            with self.blob_path.open("rb") as f:
                f.seek(self.blob_offset)
                return f.read(self.blob_size)
        return b""


def _detect_codec_from_bytes(raw: bytes) -> tuple[str, str]:
    if raw[:2] == b"\xff\xd8":
        return "jpeg", "jpg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "png", "png"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "webp", "webp"
    return "other", "jpg"


def prepare_image_bytes(
    raw_or_pil: Any,
    *,
    max_side: int = 1024,
    codec_parity: bool = True,
    preserve_original_bytes: bool = False,
    subgroup: str = "web_jpeg",
    rng: random.Random | None = None,
) -> tuple[bytes, str, str, str, int, int, Any]:
    """
    Normalizes an incoming image to native resolution `<= max_side` (aspect-preserving,
    NEVER upscaling!), preserving original bytes when `preserve_original_bytes=True` and
    within `max_side`, or harmonizing codec/quality (`codec_parity=True`) so Real vs AI
    carry zero format/quantization leakage.

    Returns `(final_bytes, ext, final_codec, orig_codec, width, height, pil_rgb)`.
    """
    if not HAS_PIL:
        raise RuntimeError("Pillow (`PIL`) is required for image preparation.")
    r = rng if rng is not None else random.Random()
    orig_bytes: bytes | None = None
    orig_codec = "pil"
    orig_ext = "jpg"

    if isinstance(raw_or_pil, (bytes, bytearray, memoryview)):
        orig_bytes = bytes(raw_or_pil)
        orig_codec, orig_ext = _detect_codec_from_bytes(orig_bytes)
        with Image.open(io.BytesIO(orig_bytes)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    elif isinstance(raw_or_pil, Image.Image):
        rgb = ImageOps.exif_transpose(raw_or_pil).convert("RGB")
    else:
        arr = np.asarray(raw_or_pil, dtype=np.uint8)
        rgb = Image.fromarray(arr, mode="RGB")

    w, h = rgb.size
    resized = False
    if max(w, h) > int(max_side):
        scale = float(max_side) / float(max(w, h))
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        rgb = rgb.resize((nw, nh), resample=resample)
        w, h = rgb.size
        resized = True

    if preserve_original_bytes and orig_bytes is not None and not resized and orig_codec in ("jpeg", "png", "webp"):
        return orig_bytes, orig_ext, orig_codec, orig_codec, w, h, rgb

    if not codec_parity and orig_bytes is not None and not resized and orig_codec in ("jpeg", "png", "webp"):
        return orig_bytes, orig_ext, orig_codec, orig_codec, w, h, rgb

    # Balanced class-agnostic codec-parity distribution (identical for label=0 and label=1!)
    if subgroup == "clean_dslr_png" and not codec_parity:
        final_bytes, ext = encode_image_bytes(rgb, codec="png", quality=95)
        return final_bytes, ext, "png", orig_codec, w, h, rgb

    u = r.random()
    if u < 0.68:
        codec = "jpeg_420"
        q = r.randint(60, 95)
    elif u < 0.84:
        codec = "jpeg_444"
        q = r.randint(72, 95)
    elif u < 0.92:
        codec = "webp"
        q = r.randint(65, 95)
    else:
        codec = "png"
        q = 95
    final_bytes, ext = encode_image_bytes(rgb, codec=codec, quality=q)
    return final_bytes, ext, codec, orig_codec, w, h, rgb


class WebDatasetShardWriter:
    """Streams `(sample_id, raw_bytes, ext, meta_dict)` into immutable `*.tar` shards."""

    def __init__(self, out_dir: Path, prefix: str, *, shard_size: int = 2000) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = str(prefix)
        self.shard_size = max(1, int(shard_size))
        self._shard_idx = 0
        self._count_in_shard = 0
        self._tar: tarfile.TarFile | None = None
        self._current_path: Path | None = None
        self.shard_paths: list[Path] = []
        self.sample_ids: list[str] = []
        self.subgroup_counts: dict[str, int] = {}
        self.label_counts: dict[str, int] = {"0": 0, "1": 0}
        self.total_samples = 0

    def _open_next(self) -> None:
        if self._tar is not None:
            self._tar.close()
        path = self.out_dir / f"{self.prefix}-{self._shard_idx:06d}.tar"
        self._current_path = path
        self._tar = tarfile.open(path, mode="w")
        self.shard_paths.append(path)
        self._shard_idx += 1
        self._count_in_shard = 0

    def write_sample(self, sample_id: str, raw_bytes: bytes, ext: str, meta: dict[str, Any]) -> None:
        if self._tar is None or self._count_in_shard >= self.shard_size:
            self._open_next()
        assert self._tar is not None
        key = f"{self.total_samples:08d}_{sample_id}"
        img_name = f"{key}.{ext}"
        json_name = f"{key}.json"
        meta_bytes = (json.dumps(meta, sort_keys=True) + "\n").encode("utf-8")

        ti_img = tarfile.TarInfo(name=img_name)
        ti_img.size = len(raw_bytes)
        ti_img.mtime = 0  # Deterministic tar mtime for reproducible SHA-256!
        self._tar.addfile(ti_img, io.BytesIO(raw_bytes))

        ti_json = tarfile.TarInfo(name=json_name)
        ti_json.size = len(meta_bytes)
        ti_json.mtime = 0
        self._tar.addfile(ti_json, io.BytesIO(meta_bytes))

        self._count_in_shard += 1
        self.total_samples += 1
        self.sample_ids.append(sample_id)
        sg = str(meta.get("subgroup", "unknown"))
        self.subgroup_counts[sg] = self.subgroup_counts.get(sg, 0) + 1
        lk = str(int(meta.get("label", 0)))
        self.label_counts[lk] = self.label_counts.get(lk, 0) + 1

    def write_pair(self, real_sample: PreparedSample, recon_sample: PreparedSample) -> None:
        """Guarantees paired `(X, X_rec)` samples stay strictly adjacent inside the SAME shard."""
        if self._tar is None or (self._count_in_shard + 2) > self.shard_size:
            self._open_next()
        self.write_sample(real_sample.sample_id, real_sample.raw_bytes, real_sample.ext, real_sample.meta)
        self.write_sample(recon_sample.sample_id, recon_sample.raw_bytes, recon_sample.ext, recon_sample.meta)

    def close(self) -> dict[str, Any]:
        if self._tar is not None:
            self._tar.close()
            self._tar = None
        shard_digests: dict[str, str] = {}
        for p in self.shard_paths:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            shard_digests[p.name] = h.hexdigest()
        sorted_ids = "\n".join(sorted(self.sample_ids)).encode("utf-8")
        return {
            "prefix": self.prefix,
            "num_shards": len(self.shard_paths),
            "total_samples": self.total_samples,
            "label_counts": self.label_counts,
            "subgroup_counts": self.subgroup_counts,
            "split_ids_sha256": hashlib.sha256(sorted_ids).hexdigest(),
            "shard_sha256": shard_digests,
        }


# ---------------------------------------------------------------------------
# Multi-VAE Reconstruction Pair Generator (Apache-2.0 / Permissive VAEs)
# ---------------------------------------------------------------------------
def _parse_vae_spec(spec: str) -> tuple[str, str | None]:
    if "::" in spec:
        repo, sub = spec.split("::", 1)
        return repo.strip(), (sub.strip() or None)
    return spec.strip(), None


class MultiVaeReconstructor:
    """
    Reconstructs real images through permissive multi-VAE checkpoints
    (`black-forest-labs/FLUX.1-schnell` VAE, `stabilityai/sdxl-vae`, `Qwen/Qwen-Image` VAE)
    on Colab GPU/CPU. Gracefully skips any unavailable checkpoint without fabricating outputs.
    """

    def __init__(self, model_specs: list[str], *, device: str = "auto") -> None:
        self.model_specs = list(model_specs)
        self.loaded: list[tuple[str, Any, str]] = []
        self.skipped: list[dict[str, str]] = []
        self._torch: Any = None
        self._device: str = "cpu"

        if not model_specs:
            return
        try:
            import torch
            from diffusers import AutoencoderKL

            self._torch = torch
        except Exception as exc:
            self.skipped.append({"model": "ALL", "reason": f"torch/diffusers unavailable: {exc}"})
            return

        if device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device
        dtype = torch.bfloat16 if (self._device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

        for raw_spec in model_specs:
            # Automatic Apache-2.0 FLUX.1 16-ch fallback if gated black-forest-labs/FLUX.1-schnell is inaccessible
            spec_candidates = [raw_spec]
            if raw_spec.strip().lower() == "black-forest-labs/flux.1-schnell::vae":
                spec_candidates.append("ostris/Flex.1-alpha::vae")

            vae = None
            loaded_repo = ""
            loaded_sub: str | None = None
            err_msg = ""
            for cand_spec in spec_candidates:
                repo, subfolder = _parse_vae_spec(cand_spec)
                kwargs: dict[str, Any] = {"torch_dtype": dtype}
                if subfolder:
                    kwargs["subfolder"] = subfolder
                cls_candidates: list[Any] = []
                if "qwen" in repo.lower():
                    try:
                        from diffusers import AutoencoderKLQwenImage  # type: ignore[attr-defined]

                        cls_candidates.append(AutoencoderKLQwenImage)
                    except Exception:
                        pass
                cls_candidates.append(AutoencoderKL)

                for cls in cls_candidates:
                    try:
                        vae = cls.from_pretrained(repo, **kwargs)
                        loaded_repo = repo
                        loaded_sub = subfolder
                        break
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                if vae is not None:
                    if cand_spec != raw_spec:
                        print(
                            f"[VAE] Fallback {raw_spec} -> {cand_spec} (Apache-2.0 FLUX.1 16-ch VAE)",
                            flush=True,
                        )
                    break

            if vae is None:
                self.skipped.append({"model": raw_spec, "reason": err_msg})
                print(f"[VAE] Skipping {raw_spec}: {err_msg}", file=sys.stderr, flush=True)
                continue
            vae = vae.to(self._device).eval()
            slug = loaded_repo.split("/")[-1].lower().replace(".", "_")
            self.loaded.append((slug, vae, loaded_repo))
            print(f"[VAE] Loaded {loaded_repo} (subfolder={loaded_sub}) on {self._device} ({dtype})", flush=True)

    def reconstruct(self, pil_rgb: Any, model_index: int) -> tuple[Any, str] | None:
        if not self.loaded or self._torch is None:
            return None
        torch = self._torch
        slug, vae, repo = self.loaded[model_index % len(self.loaded)]
        w, h = pil_rgb.size
        # Pad to multiple of 16 for clean latent downsampling (FLUX/SDXL/Qwen all use 8x or 16x)
        tw = max(64, (w // 16) * 16)
        th = max(64, (h // 16) * 16)
        resample = Image.Resampling.BICUBIC if hasattr(Image, "Resampling") else Image.BICUBIC
        work_im = pil_rgb if (tw == w and th == h) else pil_rgb.resize((tw, th), resample=resample)

        arr = np.asarray(work_im, dtype=np.float32).transpose(2, 0, 1) * (2.0 / 255.0) - 1.0
        x = torch.from_numpy(arr).unsqueeze(0).to(device=self._device, dtype=vae.dtype)

        with torch.no_grad():
            # Handle both 4D image VAEs (FLUX/SDXL) and 5D video/image VAEs (Qwen-Image: [B, C, T=1, H, W])
            is_5d = False
            try:
                enc = vae.encode(x)
            except Exception:
                x5 = x.unsqueeze(2)
                enc = vae.encode(x5)
                is_5d = True
            lat = enc.latent_dist.mean if hasattr(enc, "latent_dist") else enc.latents
            dec = vae.decode(lat)
            rec = dec.sample if hasattr(dec, "sample") else dec[0]
            if is_5d and rec.ndim == 5:
                rec = rec[:, :, 0, :, :]

        rec_np = ((rec[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).cpu().numpy()
        rec_u8 = np.clip(np.round(rec_np.transpose(1, 2, 0)), 0, 255).astype(np.uint8)
        rec_pil = Image.fromarray(rec_u8, mode="RGB")
        if rec_pil.size != (w, h):
            rec_pil = rec_pil.resize((w, h), resample=resample)
        return rec_pil, f"vae:{slug} ({repo})"


# ---------------------------------------------------------------------------
# Source Streaming Iterators (Local Folders, train_pack_v8, HuggingFace)
# ---------------------------------------------------------------------------
def _iter_local_dir_images(root: Path, max_samples: int, seed: int) -> Iterator[tuple[bytes, str]]:
    if not root.exists():
        return
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rng = random.Random(seed)
    rng.shuffle(files)
    for fp in files[:max_samples]:
        try:
            yield fp.read_bytes(), fp.stem
        except Exception:
            continue


def _extract_image_from_hf_row(row: dict[str, Any], col: str) -> Any | None:
    val = row.get(col)
    if val is None:
        return None
    if isinstance(val, list):
        if not val:
            return None
        val = val[0]
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val)
    if HAS_PIL and isinstance(val, Image.Image):
        return val
    if isinstance(val, dict):
        if isinstance(val.get("bytes"), (bytes, bytearray)):
            return bytes(val["bytes"])
        if val.get("path") and Path(val["path"]).exists():
            return Path(val["path"]).read_bytes()
    return None


def _iter_hf_dataset_images(spec: SourceSpec, max_samples: int, seed: int) -> Iterator[tuple[Any, str, int]]:
    """
    Streams a permissive HuggingFace dataset with `streaming=True` and `Image(decode=False)`
    (keeps raw compressed bytes in the shuffle buffer -> 100x less RAM & survives corrupt rows!).
    Yields `(image_or_bytes, hint_id, resolved_label)`.
    """
    try:
        from datasets import Image as HfImage, Sequence as HfSequence, load_dataset
    except Exception as exc:
        print(f"[HF] Skipping {spec.name} ({spec.repo_or_path}): `datasets` not installed ({exc})", file=sys.stderr, flush=True)
        return

    try:
        ds = load_dataset(
            spec.repo_or_path,
            spec.config,
            split=spec.split,
            streaming=True,
        )
    except Exception as exc:
        print(
            f"[HF] Graceful fallback — skipping {spec.name} ({spec.repo_or_path}): {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return

    # Disable PIL decoding inside `datasets` so corrupt images skip cleanly and shuffle stays tiny in RAM
    if hasattr(ds, "decode"):
        try:
            ds = ds.decode(False)
        except Exception:
            pass
    else:
        feats = getattr(ds, "features", None)
        if feats is not None:
            for col in spec.image_columns:
                if col not in feats:
                    continue
                ft = feats[col]
                try:
                    if isinstance(ft, HfImage):
                        ds = ds.cast_column(col, HfImage(decode=False))
                    elif isinstance(ft, HfSequence) and isinstance(getattr(ft, "feature", None), HfImage):
                        ds = ds.cast_column(col, HfSequence(HfImage(decode=False)))
                except Exception:
                    pass

    try:
        # Keep streaming shuffle buffer bounded so high-res datasets start yielding promptly
        ds = ds.shuffle(seed=seed, buffer_size=min(64, max(16, max_samples // 32)))
    except Exception:
        pass

    yielded = 0
    try:
        for idx, row in enumerate(ds):
            if yielded >= max_samples:
                break
            # Special handling for mixed-label forensic benchmarks like CommunityForensics
            resolved_label = spec.label
            if "label" in row and isinstance(row["label"], (int, np.integer)) and spec.name == "community_forensics_ai":
                if int(row["label"]) == 0:
                    continue  # Keep AI split cleanly separated from real sources
                resolved_label = 1
            elif "is_fake" in row and spec.name == "community_forensics_ai":
                if not bool(row["is_fake"]):
                    continue
                resolved_label = 1

            for col in spec.image_columns:
                if yielded >= max_samples:
                    break
                img_obj = _extract_image_from_hf_row(row, col)
                if img_obj is None:
                    continue
                row_id = str(row.get("id", row.get("image_id", f"{idx}_{col}")))
                yield img_obj, f"{spec.name}_{row_id}", resolved_label
                yielded += 1
    except Exception as exc:
        print(
            f"[HF] Stream ended early for {spec.name} after {yielded} samples: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )


# ---------------------------------------------------------------------------
# Automatic Metadata / Container Shortcut Audit (`--audit-shards`)
# ---------------------------------------------------------------------------
def _sigmoid_f64(z: np.ndarray) -> np.ndarray:
    c = np.clip(z, -50.0, 50.0)
    return np.where(c >= 0.0, 1.0 / (1.0 + np.exp(-c)), np.exp(c) / (1.0 + np.exp(c)))


def _roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Rank-based exact Mann-Whitney U (O(N log N), handles large shard audits instantly!)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1.0) * 0.5
    return u / (n_pos * n_neg)


def _fit_logreg_irls_np(X: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 35) -> np.ndarray:
    """Pure-NumPy L2-regularized logistic regression via damped Newton-Raphson (IRLS)."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros((d + 1,), dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[-1, -1] = 1e-6  # Do not shrink bias
    for _ in range(max_iter):
        z = Xb @ w
        p = _sigmoid_f64(z)
        g = Xb.T @ (p - y) + reg @ w
        wt = np.clip(p * (1.0 - p), 1e-9, 0.25)
        H = (Xb.T * wt) @ Xb + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-4 * np.eye(d + 1), g, rcond=None)[0]
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return w


def audit_shards_for_shortcuts(
    shard_paths: list[Path],
    *,
    auc_threshold: float = 0.58,
    n_folds: int = 5,
    seed: int = 20261231,
) -> dict[str, Any]:
    """
    Automatic Shortcut Audit:
    Reads WebDataset `.tar` shards and trains a 5-fold stratified logistic regression on
    `(megapixels, aspect_ratio, is_png, jpeg_size_per_pixel)` to verify that container/
    metadata features cannot separate Real vs AI (flags if OOF AUC > `auc_threshold`).
    """
    feats: list[list[float]] = []
    labels: list[int] = []
    codecs_by_class: dict[str, dict[str, int]] = {"0": {}, "1": {}}

    for tar_path in sorted(shard_paths):
        with tarfile.open(tar_path, mode="r") as tf:
            members = tf.getmembers()
            img_sizes: dict[str, tuple[int, str]] = {}
            metas: dict[str, dict[str, Any]] = {}
            for m in members:
                if not m.isfile():
                    continue
                if m.name.endswith(".json"):
                    key = m.name[:-5]
                    fobj = tf.extractfile(m)
                    if fobj is not None:
                        metas[key] = json.loads(fobj.read().decode("utf-8"))
                else:
                    stem, dot, ext = m.name.rpartition(".")
                    if dot:
                        img_sizes[stem] = (int(m.size), ext.lower())

            for key, meta in metas.items():
                if key not in img_sizes:
                    continue
                nbytes, ext = img_sizes[key]
                w = max(1, int(meta.get("width", 1)))
                h = max(1, int(meta.get("height", 1)))
                lbl = int(meta.get("label", 0))
                codec = str(meta.get("codec", ext)).lower()
                is_png = 1.0 if (ext == "png" or codec == "png") else 0.0
                megapixels = float(w * h) / 1_000_000.0
                aspect_ratio = float(w) / float(h)
                jpeg_bpp = float(nbytes) / float(w * h)
                feats.append([megapixels, aspect_ratio, is_png, jpeg_bpp])
                labels.append(lbl)
                lk = str(lbl)
                codecs_by_class[lk][codec] = codecs_by_class[lk].get(codec, 0) + 1

    feat_names = ["megapixels", "aspect_ratio", "is_png", "jpeg_size_per_pixel"]
    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    n_total = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    if n_total < 10 or n_pos < 2 or n_neg < 2:
        return {
            "num_shards": len(shard_paths),
            "num_samples": n_total,
            "n_real": n_neg,
            "n_ai": n_pos,
            "oof_auc": 0.5,
            "per_feature_auc": {k: 0.5 for k in feat_names},
            "auc_threshold": float(auc_threshold),
            "shortcut_detected": False,
            "status": "insufficient_samples",
            "codecs_by_class": codecs_by_class,
        }

    # Stratified K-fold indices
    k = min(int(n_folds), n_pos, n_neg)
    rng = np.random.default_rng(seed)
    folds = np.zeros((n_total,), dtype=np.int32)
    for cls in (0, 1):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        for rank, ii in enumerate(idx):
            folds[ii] = rank % k

    oof_preds = np.zeros((n_total,), dtype=np.float64)
    for f in range(k):
        tr = folds != f
        va = folds == f
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        X_tr = (X[tr] - mu) / sd
        X_va = (X[va] - mu) / sd
        w = _fit_logreg_irls_np(X_tr, y[tr].astype(np.float64), l2=1.0)
        oof_preds[va] = _sigmoid_f64(np.hstack([X_va, np.ones((X_va.shape[0], 1))]) @ w)

    oof_auc = _roc_auc_np(y, oof_preds)
    per_feat_auc: dict[str, float] = {}
    for j, name in enumerate(feat_names):
        a = _roc_auc_np(y, X[:, j])
        # Symmetric separability (0.50 = zero signal; 1.0 = perfect shortcut in either direction)
        per_feat_auc[name] = round(max(a, 1.0 - a), 4)

    shortcut_detected = bool(oof_auc > float(auc_threshold))
    return {
        "num_shards": len(shard_paths),
        "num_samples": n_total,
        "n_real": n_neg,
        "n_ai": n_pos,
        "oof_auc": round(float(oof_auc), 4),
        "per_feature_auc": per_feat_auc,
        "auc_threshold": float(auc_threshold),
        "shortcut_detected": shortcut_detected,
        "status": "FAIL_SHORTCUT" if shortcut_detected else "PASS",
        "codecs_by_class": codecs_by_class,
    }


# ---------------------------------------------------------------------------
# GCS Upload Helper (google.cloud.storage or gcloud storage / gsutil fallback)
# ---------------------------------------------------------------------------
def upload_directory_to_gcs(local_dir: Path, gcs_prefix: str) -> dict[str, Any]:
    """Uploads all generated shards & manifests under `local_dir` to `gs://<bucket>/<prefix>/`."""
    prefix = gcs_prefix.rstrip("/")
    if not prefix.startswith("gs://"):
        raise ValueError(f"Expected gs:// prefix, got {gcs_prefix!r}")
    without_scheme = prefix[5:]
    bucket_name, _, blob_prefix = without_scheme.partition("/")
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())

    try:
        from google.cloud import storage  # type: ignore[import-untyped]

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        uploaded = 0
        for fp in files:
            rel = fp.relative_to(local_dir).as_posix()
            blob_name = f"{blob_prefix}/{rel}" if blob_prefix else rel
            bucket.blob(blob_name).upload_from_filename(str(fp))
            uploaded += 1
        return {"method": "google-cloud-storage", "gcs_prefix": prefix, "uploaded_files": uploaded}
    except Exception as exc:
        print(f"[GCS] Python client unavailable ({exc}); trying `gcloud storage cp` / `gsutil`...", file=sys.stderr)

    for cmd_base in (
        ["gcloud", "storage", "cp", "-r", f"{local_dir}/*", f"{prefix}/"],
        ["gsutil", "-m", "cp", "-r", f"{local_dir}/*", f"{prefix}/"],
    ):
        if shutil.which(cmd_base[0]):
            # Upload each subdirectory explicitly so glob expansion works without shell=True
            for sub in sorted(local_dir.iterdir()):
                dest = f"{prefix}/{sub.name}"
                subprocess.run(cmd_base[:3] + ["-r", str(sub), dest], check=True)
            return {"method": cmd_base[0], "gcs_prefix": prefix, "uploaded_files": len(files)}
    raise RuntimeError("No GCS uploader available (`google-cloud-storage`, `gcloud`, or `gsutil`).")


# ---------------------------------------------------------------------------
# End-to-End V13 Store Builder
# ---------------------------------------------------------------------------
def _sample_class_agnostic_codec(rng: random.Random) -> tuple[str, int]:
    u = rng.random()
    if u < 0.68:
        return "jpeg_420", rng.randint(60, 95)
    if u < 0.84:
        return "jpeg_444", rng.randint(72, 95)
    if u < 0.92:
        return "webp", rng.randint(65, 95)
    return "png", 95


def _crop_and_downscale_sample(
    sample: PreparedSample,
    target_w: int,
    target_h: int,
    *,
    codec: str,
    quality: int,
    rng: random.Random,
    stage_writer: tuple[Any, Path, Any] | None = None,
) -> bool:
    """
    Strictly non-upscaling aspect-crop + clean downscale of `sample` to `(target_w, target_h)`.
    Returns True if modified, False if already within 2px of target.
    """
    w = int(sample.meta["width"])
    h = int(sample.meta["height"])
    tw = min(int(target_w), w)
    th = min(int(target_h), h)
    if tw < 64 or th < 64:
        return False
    if abs(w - tw) <= 2 and abs(h - th) <= 2:
        return False

    with Image.open(io.BytesIO(sample.get_bytes())) as im:
        rgb = im.convert("RGB")
    rw, rh = rgb.size
    tw = min(tw, rw)
    th = min(th, rh)
    if tw < 64 or th < 64 or (abs(rw - tw) <= 2 and abs(rh - th) <= 2):
        return False

    target_ar = float(tw) / float(th)
    cur_ar = float(rw) / float(rh)
    if cur_ar > target_ar:
        cw = max(tw, min(rw, int(round(rh * target_ar))))
        ch = rh
    else:
        cw = rw
        ch = max(th, min(rh, int(round(rw / target_ar))))
    if cw < rw or ch < rh:
        x0 = rng.randint(0, max(0, rw - cw))
        y0 = rng.randint(0, max(0, rh - ch))
        rgb = rgb.crop((x0, y0, x0 + cw, y0 + ch))

    if rgb.size != (tw, th):
        if hasattr(Image, "Resampling"):
            filters = (Image.Resampling.LANCZOS, Image.Resampling.BICUBIC, Image.Resampling.BILINEAR)
        else:
            filters = (Image.LANCZOS, Image.BICUBIC, Image.BILINEAR)
        rgb = rgb.resize((tw, th), resample=rng.choice(filters))

    raw_bytes, ext = encode_image_bytes(rgb, codec=codec, quality=quality)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if stage_writer is not None:
        fh, path_obj, lock = stage_writer
        with lock:
            off = fh.tell()
            fh.write(raw_bytes)
        sample.raw_bytes = b""
        sample.blob_path = path_obj
        sample.blob_offset = off
        sample.blob_size = len(raw_bytes)
    else:
        sample.raw_bytes = raw_bytes
        sample.blob_path = None
        sample.blob_offset = 0
        sample.blob_size = 0
    sample.ext = ext
    sample.meta["codec"] = codec
    sample.meta["width"] = int(tw)
    sample.meta["height"] = int(th)
    sample.meta["sha256"] = sha
    sample.meta["dhash64"] = f"{compute_dhash64(rgb):016x}"
    sample.meta["phash64"] = f"{compute_phash64(rgb):016x}"
    sample.meta["geometry_harmonized"] = True
    return True


def harmonize_geometry_parity(
    samples: list[PreparedSample],
    *,
    seed: int = 20261231,
    stage_dir: Path | None = None,
) -> tuple[list[PreparedSample], dict[str, Any]]:
    """
    Matches the joint `(megapixels, aspect_ratio)` distribution between Real (`label=0`) and
    AI (`label=1`) via strictly non-upscaling quantile-paired crop/downscale (ZERO upscaling!)
    so container/resolution shortcuts cannot separate Real vs AI (`shortcut_audit` AUC <= 0.58).
    Physical prints (`is_print=True`) are preserved untouched to keep authentic street framing.
    """
    rng = random.Random(seed ^ 0x51A7F00D)
    real_nonprint = [s for s in samples if int(s.meta["label"]) == 0 and not bool(s.meta.get("is_print", False))]
    ai_nonprint = [s for s in samples if int(s.meta["label"]) == 1 and not bool(s.meta.get("is_print", False))]
    prints = [s for s in samples if bool(s.meta.get("is_print", False))]

    if not real_nonprint or not ai_nonprint:
        return samples, {"applied": False, "reason": "single_class"}

    # Sort each class into 4 area quartiles, then by aspect ratio inside each quartile
    def _strat_sort(pool: list[PreparedSample]) -> list[PreparedSample]:
        by_area = sorted(pool, key=lambda s: int(s.meta["width"]) * int(s.meta["height"]))
        n = len(by_area)
        out: list[PreparedSample] = []
        n_bins = 4 if n >= 16 else 1
        for b in range(n_bins):
            lo = (b * n) // n_bins
            hi = ((b + 1) * n) // n_bins
            chunk = by_area[lo:hi]
            chunk.sort(key=lambda s: float(s.meta["width"]) / max(1.0, float(s.meta["height"])))
            out.extend(chunk)
        return out

    # Balance class pools for clean 1-to-1 quantile matching (preserve real/AI prints untouched,
    # and use prints' dimensions to pair against excess opposite-class non-print samples!)
    rng.shuffle(real_nonprint)
    rng.shuffle(ai_nonprint)
    real_prints = [s for s in prints if int(s.meta["label"]) == 0]
    ai_prints = [s for s in prints if int(s.meta["label"]) == 1]

    m = min(len(real_nonprint), len(ai_nonprint))
    real_paired = _strat_sort(real_nonprint[:m])
    ai_paired = _strat_sort(ai_nonprint[:m])
    real_rem = real_nonprint[m:]
    ai_rem = ai_nonprint[m:]

    modified_real = 0
    modified_ai = 0
    work_items: list[tuple[PreparedSample, int, int, str, int, int, int]] = []

    for p_idx, (r_s, a_s) in enumerate(zip(real_paired, ai_paired)):
        w1, h1 = int(r_s.meta["width"]), int(r_s.meta["height"])
        w2, h2 = int(a_s.meta["width"]), int(a_s.meta["height"])
        ar_star = math.sqrt((float(w1) / max(1.0, float(h1))) * (float(w2) / max(1.0, float(h2))))

        def _max_rect(w: int, h: int, ar: float) -> tuple[int, int]:
            if float(w) / max(1.0, float(h)) > ar:
                return max(64, min(w, int(round(h * ar)))), h
            return w, max(64, min(h, int(round(w / max(1e-6, ar)))))

        cw1, ch1 = _max_rect(w1, h1, ar_star)
        cw2, ch2 = _max_rect(w2, h2, ar_star)
        tw = max(64, (min(cw1, cw2, w1, w2) // 2) * 2)
        th = max(64, (min(ch1, ch2, h1, h2) // 2) * 2)

        codec, quality = _sample_class_agnostic_codec(rng)
        work_items.append((r_s, tw, th, codec, quality, seed ^ (p_idx * 2 + 1), 0))
        work_items.append((a_s, tw, th, codec, quality, seed ^ (p_idx * 2 + 2), 1))

    # Pair any surplus non-print samples against opposite-class prints (adjusting ONLY the non-print sample)
    kept_extra: list[PreparedSample] = []
    for e_idx, (rp, a_s) in enumerate(zip(real_prints, ai_rem)):
        tw, th = int(rp.meta["width"]), int(rp.meta["height"])
        codec, quality = _sample_class_agnostic_codec(rng)
        work_items.append((a_s, tw, th, codec, quality, seed ^ (900000 + e_idx), 1))
        kept_extra.append(a_s)
    for e_idx, (ap, r_s) in enumerate(zip(ai_prints, real_rem)):
        tw, th = int(ap.meta["width"]), int(ap.meta["height"])
        codec, quality = _sample_class_agnostic_codec(rng)
        work_items.append((r_s, tw, th, codec, quality, seed ^ (950000 + e_idx), 0))
        kept_extra.append(r_s)

    from concurrent.futures import ThreadPoolExecutor
    import threading

    patch_fh = None
    stage_writer: tuple[Any, Path, Any] | None = None
    if stage_dir is not None:
        patch_path = Path(stage_dir) / "geom_patched.bin"
        patch_fh = patch_path.open("wb")
        stage_writer = (patch_fh, patch_path, threading.Lock())

    def _run_crop_item(item: tuple[PreparedSample, int, int, str, int, int, int]) -> tuple[int, bool]:
        s_obj, tw, th, codec, quality, sub_seed, lbl_tag = item
        changed = _crop_and_downscale_sample(
            s_obj,
            tw,
            th,
            codec=codec,
            quality=quality,
            rng=random.Random(sub_seed),
            stage_writer=stage_writer,
        )
        return lbl_tag, changed

    try:
        if len(work_items) > 32:
            with ThreadPoolExecutor(max_workers=min(8, max(2, (os.cpu_count() or 4)))) as ex:
                for lbl_tag, changed in ex.map(_run_crop_item, work_items):
                    if changed:
                        if lbl_tag == 0:
                            modified_real += 1
                        else:
                            modified_ai += 1
        else:
            for item in work_items:
                lbl_tag, changed = _run_crop_item(item)
                if changed:
                    if lbl_tag == 0:
                        modified_real += 1
                    else:
                        modified_ai += 1
    finally:
        if patch_fh is not None:
            patch_fh.flush()
            patch_fh.close()

    # Keep prints + balanced matched pairs (guarantees ~50/50 Real/AI & zero resolution shortcut!)
    kept = prints + real_paired + ai_paired + kept_extra
    dropped_excess = len(samples) - len(kept)
    rng.shuffle(kept)
    stats = {
        "applied": True,
        "paired_count_per_class": m,
        "prints_preserved": len(prints),
        "print_counterpaired": len(kept_extra),
        "dropped_class_excess": dropped_excess,
        "modified_real": modified_real,
        "modified_ai": modified_ai,
        "total_kept": len(kept),
    }
    return kept, stats


def _allocate_splits(
    samples: list[PreparedSample],
    *,
    val_target: int,
    cal_target: int,
    seed: int,
) -> tuple[list[PreparedSample], list[PreparedSample], list[PreparedSample]]:
    """
    Stratified deterministic split into strictly disjoint:
      - `cal_locked`: stratified across the 6 explicit `CAL_SUBGROUPS` (NEVER touched until final calibration!)
      - `val_select`: stratified across subgroups + classes (checkpoint & SWA selection ONLY)
      - `train`: remaining samples
    """
    rng = random.Random(seed)
    by_subgroup: dict[str, list[PreparedSample]] = {sg: [] for sg in CAL_SUBGROUPS}
    for s in samples:
        sg = str(s.meta.get("subgroup", "web_jpeg"))
        if sg not in by_subgroup:
            sg = "diverse_ai" if int(s.meta.get("label", 0)) == 1 else "web_jpeg"
        by_subgroup[sg].append(s)

    for sg in CAL_SUBGROUPS:
        rng.shuffle(by_subgroup[sg])

    # Target ~50% Real (split across the 5 real subgroups) and ~50% AI (`diverse_ai`) in cal_locked & val_select
    real_sgs = [sg for sg in CAL_SUBGROUPS if sg != "diverse_ai"]
    ai_cal_q = cal_target // 2
    real_cal_total = cal_target - ai_cal_q
    ai_val_q = val_target // 2
    real_val_total = val_target - ai_val_q

    def _allocate_real_quotas(target_total: int, avail: dict[str, int]) -> dict[str, int]:
        quotas = {sg: 0 for sg in real_sgs}
        rem = int(target_total)
        active = [sg for sg in real_sgs if avail.get(sg, 0) > 0]
        while rem > 0 and active:
            share = max(1, rem // len(active))
            next_active: list[str] = []
            progressed = False
            for sg in active:
                cap_left = avail[sg] - quotas[sg]
                take = min(share, cap_left, rem)
                if take > 0:
                    quotas[sg] += take
                    rem -= take
                    progressed = True
                if avail[sg] - quotas[sg] > 0:
                    next_active.append(sg)
            if not progressed:
                break
            active = next_active
        return quotas

    max_hold_by_sg: dict[str, int] = {}
    for sg in CAL_SUBGROUPS:
        n = len(by_subgroup[sg])
        # Never drain >40% of a scarce subgroup (like real photographed prints) into cal+val
        max_hold_by_sg[sg] = max(2, int(round(n * 0.40))) if n >= 6 else (n // 3)

    cal_cap_real = {sg: max_hold_by_sg[sg] // 2 if max_hold_by_sg[sg] >= 2 else 0 for sg in real_sgs}
    cal_quotas = _allocate_real_quotas(real_cal_total, cal_cap_real)
    cal_quotas["diverse_ai"] = min(ai_cal_q, max_hold_by_sg["diverse_ai"] // 2 if max_hold_by_sg["diverse_ai"] >= 2 else 0)

    val_cap_real = {sg: max(0, max_hold_by_sg[sg] - cal_quotas[sg]) for sg in real_sgs}
    val_quotas = _allocate_real_quotas(real_val_total, val_cap_real)
    val_quotas["diverse_ai"] = min(ai_val_q, max(0, max_hold_by_sg["diverse_ai"] - cal_quotas["diverse_ai"]))

    cal_samples: list[PreparedSample] = []
    val_samples: list[PreparedSample] = []
    train_samples: list[PreparedSample] = []

    for sg in CAL_SUBGROUPS:
        pool = by_subgroup[sg]
        n = len(pool)
        n_cal = min(cal_quotas[sg], n)
        n_val = min(val_quotas[sg], n - n_cal)
        cal_samples.extend(pool[:n_cal])
        val_samples.extend(pool[n_cal : n_cal + n_val])
        train_samples.extend(pool[n_cal + n_val :])

    rng.shuffle(cal_samples)
    rng.shuffle(val_samples)
    rng.shuffle(train_samples)
    return train_samples, val_samples, cal_samples


def _stage_single_source_to_cache(
    *,
    s_idx: int,
    spec: SourceSpec,
    cache_dir: Path,
    max_side: int,
    codec_parity: bool,
    preserve_original_bytes: bool,
    max_per_source_override: int | None,
    seed: int,
) -> dict[str, Any]:
    """Stages a single source into `cache_dir` (`.bin` + `.jsonl` + `.done.json`) so each worker exits cleanly and releases 100% of PyArrow/jemalloc RAM."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{s_idx:03d}_{spec.name}"
    done_path = cache_dir / f"{stem}.done.json"
    blob_path = cache_dir / f"{stem}.bin"
    meta_path = cache_dir / f"{stem}.jsonl"

    if done_path.exists() and blob_path.exists() and meta_path.exists():
        return json.loads(done_path.read_text(encoding="utf-8"))

    t_src = time.time()
    src_rng = random.Random(seed + s_idx * 9973)
    cap = max_per_source_override if max_per_source_override is not None else spec.max_samples_default
    if spec.kind in ("train_pack_v8", "local_dir"):
        iterator = ((b, hint, spec.label) for b, hint in _iter_local_dir_images(Path(spec.repo_or_path), cap, seed + s_idx))
    elif spec.kind == "hf_dataset":
        iterator = _iter_hf_dataset_images(spec, cap, seed + s_idx)
    else:
        raise ValueError(f"Unknown source kind: {spec.kind!r}")

    fetched = 0
    prep_rejected = 0
    tmp_blob = cache_dir / f"{stem}.bin.tmp"
    tmp_meta = cache_dir / f"{stem}.jsonl.tmp"
    with tmp_blob.open("wb") as bf, tmp_meta.open("w", encoding="utf-8") as mf:
        for img_obj, hint_id, resolved_label in iterator:
            try:
                raw_bytes, ext, codec, orig_codec, w, h, pil_rgb = prepare_image_bytes(
                    img_obj,
                    max_side=max_side,
                    codec_parity=codec_parity,
                    preserve_original_bytes=preserve_original_bytes,
                    subgroup=spec.subgroup,
                    rng=src_rng,
                )
            except Exception:
                prep_rejected += 1
                continue
            if min(w, h) < 64:
                prep_rejected += 1
                continue
            sha = hashlib.sha256(raw_bytes).hexdigest()
            dh = compute_dhash64(pil_rgb)
            ph = compute_phash64(pil_rgb)
            sid = f"{spec.name[:18]}_{sha[:12]}"
            meta = {
                "id": sid,
                "label": int(resolved_label),
                "subgroup": spec.subgroup,
                "is_print": bool(spec.is_print),
                "is_real_print": bool(spec.is_print and int(resolved_label) == 0),
                "source": spec.name,
                "license": spec.license,
                "codec": codec,
                "orig_codec": orig_codec,
                "width": int(w),
                "height": int(h),
                "sha256": sha,
                "dhash64": f"{dh:016x}",
                "phash64": f"{ph:016x}",
                "pair_id": None,
            }
            off = bf.tell()
            bf.write(raw_bytes)
            rec = {
                "sample_id": sid,
                "ext": ext,
                "offset": off,
                "size": len(raw_bytes),
                "dhash64_int": dh,
                "phash64_int": ph,
                "meta": meta,
            }
            mf.write(json.dumps(rec) + "\n")
            fetched += 1

    tmp_blob.replace(blob_path)
    tmp_meta.replace(meta_path)
    summary = {
        "s_idx": s_idx,
        "name": spec.name,
        "fetched": fetched,
        "prep_rejected": prep_rejected,
        "elapsed_s": round(time.time() - t_src, 2),
        "blob_path": str(blob_path),
        "meta_path": str(meta_path),
    }
    done_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_v13_store(
    *,
    out_dir: Path,
    sources: list[SourceSpec],
    holdout_hashes_path: Path | None,
    shard_size: int = 2000,
    max_side: int = 1024,
    recon_max_side: int = 768,
    max_hamming: int = 6,
    val_target: int = 3600,
    cal_target: int = 2000,
    recon_pair_count: int = 4000,
    vae_models: list[str] | None = None,
    skip_vae: bool = False,
    codec_parity: bool = True,
    geometry_parity: bool = True,
    preserve_original_bytes: bool = False,
    seed: int = 20261231,
    max_per_source_override: int | None = None,
    shortcut_auc_threshold: float = 0.58,
    gcs_prefix: str | None = None,
    upload_gcs: bool = False,
    extra_samples: list[PreparedSample] | None = None,
    synthetic_recon_fn: Any = None,
    source_cache_dir: Path | None = None,
    train_pack_v8_dir: str | None = None,
    extra_real_dirs: list[str] | None = None,
    extra_ai_dirs: list[str] | None = None,
) -> dict[str, Any]:
    """
    Executes the full Phase 1 build:
      1. Validates all source licenses.
      2. Loads holdout hash bank (`hamming <= 6`).
      3. Ingests & deduplicates all samples.
      4. Optionally harmonizes Real vs AI `(megapixels, aspect_ratio)` geometry parity (never upscaling).
      5. Splits cleanly into `shards_train`, `shards_val_select`, `shards_cal_locked`.
      6. Generates adjacent codec+DDA-aligned multi-VAE reconstruction pairs in `shards_recon_pairs`.
      7. Writes `manifests/v13_manifest.json` & `manifests/split_sha256.json`.
      8. Runs automatic shortcut audit across `shards_train` & `shards_recon_pairs`.
      9. Optionally uploads to `gs://hafbot-runner_cloudbuild/slop-v13/`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    t_build_start = time.time()

    # 1. License gate check
    for spec in sources:
        assert_permissive_license(spec.name, spec.license)

    # 2. Load holdout perceptual hash bank
    deduper = PerceptualDeduper(max_hamming=max_hamming)
    holdout_meta: dict[str, Any] = {"loaded": False}
    if holdout_hashes_path is not None and Path(holdout_hashes_path).exists():
        hdata = deduper.load_holdout_json(Path(holdout_hashes_path))
        holdout_meta = {
            "loaded": True,
            "path": str(holdout_hashes_path),
            "total_images": hdata.get("total_images", 0),
            "index_sha256": hdata.get("index_sha256", ""),
        }
        print(
            f"[Phase1] Loaded holdout hash bank: {holdout_meta['total_images']} images (max_hamming={max_hamming})",
            flush=True,
        )

    # 3. Ingest all sources with strict dedup
    accepted: list[PreparedSample] = []
    source_stats: dict[str, dict[str, Any]] = {}

    if extra_samples:
        for s in extra_samples:
            assert_permissive_license(str(s.meta.get("source", "extra")), str(s.meta.get("license", "")))
            dh = int(s.meta["dhash64"], 16)
            ph = int(s.meta["phash64"], 16)
            ok, reason = deduper.check_and_add(s.meta["sha256"], dh, ph)
            if ok:
                accepted.append(s)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    import ctypes
    import gc

    stage_dir = out_dir / "_stage_tmp"
    stage_dir.mkdir(parents=True, exist_ok=True)

    def _release_mem() -> None:
        gc.collect()
        try:
            import pyarrow as pa

            pa.default_memory_pool().release_unused()
        except Exception:
            pass
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _ingest_one_source(s_idx: int, spec: SourceSpec) -> tuple[int, SourceSpec, list[tuple[PreparedSample, int, int]], int, float]:
        t_src = time.time()
        src_rng = random.Random(seed + s_idx * 9973)
        cap = max_per_source_override if max_per_source_override is not None else spec.max_samples_default
        if spec.kind in ("train_pack_v8", "local_dir"):
            iterator = ((b, hint, spec.label) for b, hint in _iter_local_dir_images(Path(spec.repo_or_path), cap, seed + s_idx))
        elif spec.kind == "hf_dataset":
            iterator = _iter_hf_dataset_images(spec, cap, seed + s_idx)
        else:
            raise ValueError(f"Unknown source kind: {spec.kind!r}")

        blob_path = stage_dir / f"src_{s_idx:03d}_{spec.name[:24]}.bin"
        local_items: list[tuple[PreparedSample, int, int]] = []
        prep_rejected = 0
        with blob_path.open("wb") as bf:
            for img_obj, hint_id, resolved_label in iterator:
                try:
                    raw_bytes, ext, codec, orig_codec, w, h, pil_rgb = prepare_image_bytes(
                        img_obj,
                        max_side=max_side,
                        codec_parity=codec_parity,
                        preserve_original_bytes=preserve_original_bytes,
                        subgroup=spec.subgroup,
                        rng=src_rng,
                    )
                except Exception:
                    prep_rejected += 1
                    continue
                if min(w, h) < 64:
                    prep_rejected += 1
                    continue
                sha = hashlib.sha256(raw_bytes).hexdigest()
                dh = compute_dhash64(pil_rgb)
                ph = compute_phash64(pil_rgb)
                sid = f"{spec.name[:18]}_{sha[:12]}"
                meta = {
                    "id": sid,
                    "label": int(resolved_label),
                    "subgroup": spec.subgroup,
                    "is_print": bool(spec.is_print),
                    "is_real_print": bool(spec.is_print and int(resolved_label) == 0),
                    "source": spec.name,
                    "license": spec.license,
                    "codec": codec,
                    "orig_codec": orig_codec,
                    "width": int(w),
                    "height": int(h),
                    "sha256": sha,
                    "dhash64": f"{dh:016x}",
                    "phash64": f"{ph:016x}",
                    "pair_id": None,
                }
                off = bf.tell()
                bf.write(raw_bytes)
                local_items.append(
                    (
                        PreparedSample(
                            sample_id=sid,
                            raw_bytes=b"",
                            ext=ext,
                            meta=meta,
                            pil_rgb=None,
                            blob_path=blob_path,
                            blob_offset=off,
                            blob_size=len(raw_bytes),
                        ),
                        dh,
                        ph,
                    )
                )
        _release_mem()
        return s_idx, spec, local_items, prep_rejected, time.time() - t_src

    try:
        source_results: dict[int, tuple[SourceSpec, list[tuple[PreparedSample, int, int]], int, float]] = {}
        if source_cache_dir is not None and len(sources) > 0:
            # Isolated subprocess per source (max 3 concurrent) -> 0 PyArrow/jemalloc RAM leak + resumable NVMe cache!
            cache_dir = Path(source_cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            script_path = str(Path(__file__).resolve())

            def _run_source_subprocess(s_idx: int, spec: SourceSpec) -> tuple[int, dict[str, Any]]:
                stem = f"{s_idx:03d}_{spec.name}"
                done_p = cache_dir / f"{stem}.done.json"
                if done_p.exists():
                    return s_idx, json.loads(done_p.read_text(encoding="utf-8"))
                cmd = [
                    sys.executable,
                    "-u",
                    script_path,
                    "--stage-source-idx",
                    str(s_idx),
                    "--source-cache-dir",
                    str(cache_dir),
                    "--max-side",
                    str(max_side),
                    "--seed",
                    str(seed),
                ]
                if train_pack_v8_dir:
                    cmd += ["--train-pack-v8", str(train_pack_v8_dir)]
                for rd in extra_real_dirs or []:
                    cmd += ["--extra-real-dir", rd]
                for ad in extra_ai_dirs or []:
                    cmd += ["--extra-ai-dir", ad]
                if not codec_parity:
                    cmd.append("--no-codec-parity")
                if preserve_original_bytes:
                    cmd.append("--preserve-original-bytes")
                if max_per_source_override is not None:
                    cmd += ["--max-per-source", str(max_per_source_override)]
                t0_sub = time.time()
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
                    if proc.returncode != 0:
                        print(
                            f"[Subproc WARN] source {s_idx} ({spec.name}) rc={proc.returncode}: "
                            f"{(proc.stderr or proc.stdout)[-300:]}",
                            file=sys.stderr,
                            flush=True,
                        )
                except subprocess.TimeoutExpired:
                    print(f"[Subproc WARN] source {s_idx} ({spec.name}) timed out after 900s", file=sys.stderr, flush=True)
                if done_p.exists():
                    return s_idx, json.loads(done_p.read_text(encoding="utf-8"))
                return s_idx, {
                    "s_idx": s_idx,
                    "name": spec.name,
                    "fetched": 0,
                    "prep_rejected": 0,
                    "elapsed_s": round(time.time() - t0_sub, 2),
                }

            max_w = min(3, len(sources))
            print(
                f"[Phase1] Staging {len(sources)} sources in isolated subprocesses ({max_w} concurrent) -> {cache_dir}",
                flush=True,
            )
            summaries: dict[int, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=max_w) as ex:
                futs = [ex.submit(_run_source_subprocess, s_idx, spec) for s_idx, spec in enumerate(sources)]
                done_cnt = 0
                for fut in as_completed(futs):
                    s_idx, summ = fut.result()
                    summaries[s_idx] = summ
                    done_cnt += 1
                    print(
                        f"[Stage {done_cnt:2d}/{len(sources)}] {summ['name']:30s} fetched={summ.get('fetched', 0):5d} "
                        f"(prep_rej={summ.get('prep_rejected', 0):4d}) in {summ.get('elapsed_s', 0.0):5.1f}s",
                        flush=True,
                    )

            for s_idx, spec in enumerate(sources):
                summ = summaries.get(s_idx, {})
                local_items: list[tuple[PreparedSample, int, int]] = []
                bpath_s = summ.get("blob_path")
                mpath_s = summ.get("meta_path")
                if bpath_s and mpath_s and Path(bpath_s).exists() and Path(mpath_s).exists():
                    bpath = Path(bpath_s)
                    with Path(mpath_s).open("r", encoding="utf-8") as mf:
                        for line in mf:
                            if not line.strip():
                                continue
                            rec = json.loads(line)
                            ps = PreparedSample(
                                sample_id=rec["sample_id"],
                                raw_bytes=b"",
                                ext=rec["ext"],
                                meta=rec["meta"],
                                pil_rgb=None,
                                blob_path=bpath,
                                blob_offset=int(rec["offset"]),
                                blob_size=int(rec["size"]),
                            )
                            local_items.append((ps, int(rec["dhash64_int"]), int(rec["phash64_int"])))
                source_results[s_idx] = (spec, local_items, int(summ.get("prep_rejected", 0)), float(summ.get("elapsed_s", 0.0)))
        elif len(sources) > 1:
            max_w = min(4, len(sources))
            print(f"[Phase1] Streaming & disk-staging {len(sources)} sources with {max_w} parallel workers...", flush=True)
            with ThreadPoolExecutor(max_workers=max_w) as ex:
                futs = [ex.submit(_ingest_one_source, s_idx, spec) for s_idx, spec in enumerate(sources)]
                done_cnt = 0
                for fut in as_completed(futs):
                    s_idx, spec, local_items, prep_rej, dt_s = fut.result()
                    source_results[s_idx] = (spec, local_items, prep_rej, dt_s)
                    done_cnt += 1
                    print(
                        f"[Fetch {done_cnt:2d}/{len(sources)}] {spec.name:30s} fetched={len(local_items):5d} "
                        f"(prep_rej={prep_rej:4d}) in {dt_s:5.1f}s",
                        flush=True,
                    )
        else:
            for s_idx, spec in enumerate(sources):
                _, _, local_items, prep_rej, dt_s = _ingest_one_source(s_idx, spec)
                source_results[s_idx] = (spec, local_items, prep_rej, dt_s)

        for s_idx in range(len(sources)):
            spec, local_items, prep_rej, dt_s = source_results[s_idx]
            st = {"license": spec.license, "subgroup": spec.subgroup, "label": spec.label, "accepted": 0, "rejected": prep_rej}
            for sample, dh, ph in local_items:
                ok, _reason = deduper.check_and_add(sample.meta["sha256"], dh, ph)
                if not ok:
                    st["rejected"] += 1
                    continue
                accepted.append(sample)
                st["accepted"] += 1
            source_stats[spec.name] = st
            n_real_now = sum(1 for x in accepted if int(x.meta["label"]) == 0)
            n_ai_now = len(accepted) - n_real_now
            print(
                f"[Dedup {s_idx + 1:2d}/{len(sources)}] {spec.name:30s} "
                f"+{st['accepted']:5d} (rej={st['rejected']:4d}) | "
                f"total={len(accepted)} (real={n_real_now}, ai={n_ai_now})",
                flush=True,
            )
        source_results.clear()
        _release_mem()

        # 3b. Strictly non-upscaling geometry & aspect-ratio parity harmonization
        geom_stats: dict[str, Any] = {"applied": False}
        if geometry_parity and not preserve_original_bytes:
            t_geom = time.time()
            print(f"[Phase1] Running non-upscaling geometry parity on {len(accepted)} samples...", flush=True)
            accepted, geom_stats = harmonize_geometry_parity(accepted, seed=seed, stage_dir=stage_dir)
            print(f"[Phase1] Geometry parity done in {time.time() - t_geom:.1f}s: {geom_stats}", flush=True)

        # 4. Split cleanly into train / val_select / cal_locked
        train_s, val_s, cal_s = _allocate_splits(accepted, val_target=val_target, cal_target=cal_target, seed=seed)
        print(
            f"[Phase1] Writing shards: train={len(train_s)}, val_select={len(val_s)}, cal_locked={len(cal_s)}",
            flush=True,
        )

        train_writer = WebDatasetShardWriter(out_dir / "shards_train", "train", shard_size=shard_size)
        for s in train_s:
            s.meta["split"] = "train"
            train_writer.write_sample(s.sample_id, s.get_bytes(), s.ext, s.meta)
        train_summary = train_writer.close()

        val_writer = WebDatasetShardWriter(out_dir / "shards_val_select", "val_select", shard_size=shard_size)
        for s in val_s:
            s.meta["split"] = "val_select"
            val_writer.write_sample(s.sample_id, s.get_bytes(), s.ext, s.meta)
        val_summary = val_writer.close()

        cal_writer = WebDatasetShardWriter(out_dir / "shards_cal_locked", "cal_locked", shard_size=shard_size)
        for s in cal_s:
            s.meta["split"] = "cal_locked"
            cal_writer.write_sample(s.sample_id, s.get_bytes(), s.ext, s.meta)
        cal_summary = cal_writer.close()

        # 5. Multi-VAE Reconstruction Pairs (`shards_recon_pairs/`) built ONLY from train real non-print images!
        recon_writer = WebDatasetShardWriter(out_dir / "shards_recon_pairs", "recon_pairs", shard_size=shard_size)
        vae_info: dict[str, Any] = {"skipped": bool(skip_vae), "loaded_models": [], "skipped_models": [], "pairs_written": 0}
        if not skip_vae and recon_pair_count > 0:
            real_train_pool = [s for s in train_s if int(s.meta["label"]) == 0 and not bool(s.meta["is_print"])]
            rng.shuffle(real_train_pool)
            candidates = real_train_pool[: min(recon_pair_count, len(real_train_pool))]

            reconstructor = None
            if synthetic_recon_fn is None:
                reconstructor = MultiVaeReconstructor(list(vae_models or DEFAULT_VAE_MODELS))
                vae_info["loaded_models"] = [repo for _, _, repo in reconstructor.loaded]
                vae_info["skipped_models"] = reconstructor.skipped

            t_vae = time.time()
            resample_down = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
            for idx, base in enumerate(candidates):
                try:
                    with Image.open(io.BytesIO(base.get_bytes())) as im:
                        base_rgb = im.convert("RGB")
                    if recon_max_side > 0 and max(base_rgb.size) > int(recon_max_side):
                        bw, bh = base_rgb.size
                        sc = float(recon_max_side) / float(max(bw, bh))
                        base_rgb = base_rgb.resize(
                            (max(64, int(round(bw * sc))), max(64, int(round(bh * sc)))),
                            resample=resample_down,
                        )
                    if synthetic_recon_fn is not None:
                        rec_pil, vae_tag = synthetic_recon_fn(base_rgb, idx)
                    elif reconstructor is not None and reconstructor.loaded:
                        res = reconstructor.reconstruct(base_rgb, idx)
                        if res is None:
                            continue
                        rec_pil, vae_tag = res
                    else:
                        break
                except Exception as exc:
                    print(f"[VAE] Skipping pair idx={idx}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    continue

                # Identical codec + quantization table + DDA color/freq alignment -> ZERO format shortcut!
                pair_codec = "jpeg_420" if rng.random() < 0.72 else ("jpeg_444" if rng.random() < 0.88 else "webp")
                pair_q = rng.randint(68, 94)
                aligned = align_recon_pair_codec_and_freq(
                    base_rgb,
                    rec_pil,
                    codec=pair_codec,
                    quality=pair_q,
                    color_align_strength=0.60,
                    freq_align_strength=0.35,
                    pixel_mix_alpha=0.0,
                )
                pair_id = f"pair_{idx:06d}_{base.meta['sha256'][:10]}"
                sha_x = hashlib.sha256(aligned["real_bytes"]).hexdigest()
                sha_r = hashlib.sha256(aligned["recon_bytes"]).hexdigest()

                s_real = PreparedSample(
                    sample_id=f"{pair_id}_real",
                    raw_bytes=aligned["real_bytes"],
                    ext=aligned["ext"],
                    meta={
                        "id": f"{pair_id}_real",
                        "label": 0,
                        "subgroup": base.meta["subgroup"],
                        "is_print": False,
                        "is_real_print": False,
                        "source": base.meta["source"],
                        "license": base.meta["license"],
                        "codec": pair_codec,
                        "quality": pair_q,
                        "width": aligned["width"],
                        "height": aligned["height"],
                        "sha256": sha_x,
                        "dhash64": base.meta["dhash64"],
                        "phash64": base.meta["phash64"],
                        "pair_id": pair_id,
                        "pair_role": "real",
                        "vae_model": vae_tag,
                        "split": "recon_pairs",
                    },
                )
                s_rec = PreparedSample(
                    sample_id=f"{pair_id}_recon",
                    raw_bytes=aligned["recon_bytes"],
                    ext=aligned["ext"],
                    meta={
                        "id": f"{pair_id}_recon",
                        "label": 1,
                        "subgroup": "diverse_ai",
                        "is_print": False,
                        "is_real_print": False,
                        "source": vae_tag,
                        "license": "Apache-2.0",
                        "codec": pair_codec,
                        "quality": pair_q,
                        "width": aligned["width"],
                        "height": aligned["height"],
                        "sha256": sha_r,
                        "dhash64": f"{compute_dhash64(Image.fromarray(aligned['recon_rgb'])):016x}",
                        "phash64": f"{compute_phash64(Image.fromarray(aligned['recon_rgb'])):016x}",
                        "pair_id": pair_id,
                        "pair_role": "vae_recon",
                        "vae_model": vae_tag,
                        "split": "recon_pairs",
                    },
                )
                recon_writer.write_pair(s_real, s_rec)
                vae_info["pairs_written"] += 1
                if vae_info["pairs_written"] % 250 == 0 or vae_info["pairs_written"] == len(candidates):
                    dt_v = max(1e-3, time.time() - t_vae)
                    rate = vae_info["pairs_written"] / dt_v
                    eta = (len(candidates) - vae_info["pairs_written"]) / max(1e-3, rate)
                    print(
                        f"[VAE] {vae_info['pairs_written']}/{len(candidates)} pairs ({rate:.2f} pairs/s, ETA {eta/60:.1f}m)",
                        flush=True,
                    )
        recon_summary = recon_writer.close()
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    # 6. Automatic Shortcut Audit on train & recon_pairs
    print(f"[Phase1] Running automatic shortcut audit (elapsed {(time.time() - t_build_start)/60:.1f}m)...", flush=True)
    train_tars = sorted((out_dir / "shards_train").glob("*.tar"))
    recon_tars = sorted((out_dir / "shards_recon_pairs").glob("*.tar"))
    audit_train = audit_shards_for_shortcuts(train_tars, auc_threshold=shortcut_auc_threshold, seed=seed)
    audit_recon = (
        audit_shards_for_shortcuts(recon_tars, auc_threshold=shortcut_auc_threshold, seed=seed)
        if recon_tars
        else {"status": "skipped", "num_samples": 0}
    )
    print(
        f"[Phase1] Shortcut audit: train_oof_auc={audit_train.get('oof_auc')} ({audit_train.get('status')}), "
        f"recon_oof_auc={audit_recon.get('oof_auc')} ({audit_recon.get('status')})",
        flush=True,
    )

    # 7. Write immutable manifests (`manifests/v13_manifest.json` + `manifests/split_sha256.json`)
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    split_sha_doc = {
        "schema_version": "v13-split-sha256-1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gcs_prefix": gcs_prefix or DEFAULT_GCS_PREFIX,
        "splits": {
            "shards_train": {
                "split_ids_sha256": train_summary["split_ids_sha256"],
                "total_samples": train_summary["total_samples"],
                "shard_sha256": train_summary["shard_sha256"],
            },
            "shards_recon_pairs": {
                "split_ids_sha256": recon_summary["split_ids_sha256"],
                "total_samples": recon_summary["total_samples"],
                "shard_sha256": recon_summary["shard_sha256"],
            },
            "shards_val_select": {
                "split_ids_sha256": val_summary["split_ids_sha256"],
                "total_samples": val_summary["total_samples"],
                "shard_sha256": val_summary["shard_sha256"],
            },
            "shards_cal_locked": {
                "split_ids_sha256": cal_summary["split_ids_sha256"],
                "total_samples": cal_summary["total_samples"],
                "shard_sha256": cal_summary["shard_sha256"],
            },
        },
    }
    (manifests_dir / "split_sha256.json").write_text(json.dumps(split_sha_doc, indent=2) + "\n", encoding="utf-8")

    manifest_doc: dict[str, Any] = {
        "schema_version": "v13-gcs-manifest-1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gcs_prefix": gcs_prefix or DEFAULT_GCS_PREFIX,
        "config": {
            "shard_size": int(shard_size),
            "max_side": int(max_side),
            "recon_max_side": int(recon_max_side),
            "max_hamming": int(max_hamming),
            "val_target": int(val_target),
            "cal_target": int(cal_target),
            "recon_pair_count": int(recon_pair_count),
            "codec_parity": bool(codec_parity),
            "geometry_parity": bool(geometry_parity),
            "preserve_original_bytes": bool(preserve_original_bytes),
            "seed": int(seed),
            "cal_subgroups": list(CAL_SUBGROUPS),
        },
        "holdout_dedup": holdout_meta,
        "dedup_stats": deduper.stats,
        "geometry_parity": geom_stats,
        "vae_reconstruction": vae_info,
        "splits": {
            "shards_train": train_summary,
            "shards_recon_pairs": recon_summary,
            "shards_val_select": val_summary,
            "shards_cal_locked": cal_summary,
        },
        "sources": source_stats,
        "shortcut_audit": {
            "shards_train": audit_train,
            "shards_recon_pairs": audit_recon,
        },
    }
    (manifests_dir / "v13_manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")

    # 8. Optional GCS upload
    if upload_gcs:
        upload_res = upload_directory_to_gcs(out_dir, gcs_prefix or DEFAULT_GCS_PREFIX)
        manifest_doc["gcs_upload"] = upload_res
        (manifests_dir / "v13_manifest.json").write_text(json.dumps(manifest_doc, indent=2) + "\n", encoding="utf-8")

    return manifest_doc


# ---------------------------------------------------------------------------
# Fast Synthetic CPU-Only Self-Test
# ---------------------------------------------------------------------------
def _make_distinct_rgb(seed: int, w: int, h: int) -> Any:
    """Generates visually distinct synthetic PIL RGB images (so perceptual hashes are well separated)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Sum several random 2D Fourier modes + random geometric blocks -> distinct dHash/pHash per seed
    for c in range(3):
        base = np.full((h, w), float(rng.uniform(0.25, 0.75)), dtype=np.float32)
        for _ in range(4):
            fx = float(rng.uniform(0.8, 5.5))
            fy = float(rng.uniform(0.8, 5.5))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            amp = float(rng.uniform(0.08, 0.28))
            base += amp * np.sin(2.0 * math.pi * (fx * xx + fy * yy) + ph)
        img[:, :, c] = base
    # Random colored rectangle for strong structural signature
    rx0, rx1 = sorted([int(rng.integers(0, w)), int(rng.integers(0, w))])
    ry0, ry1 = sorted([int(rng.integers(0, h)), int(rng.integers(0, h))])
    if rx1 > rx0 + 8 and ry1 > ry0 + 8:
        img[ry0:ry1, rx0:rx1, :] = rng.uniform(0.0, 1.0, size=(1, 1, 3)).astype(np.float32)
    u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def run_self_test() -> int:
    t0 = time.perf_counter()
    print("[build_v13_gcs_shards] Running CPU-only synthetic self-test...")
    assert HAS_PIL, "Pillow is required for self-test."

    # 1. Verify license gate blocks CC-BY-NC-4.0 & unknown
    for bad_lic in ("CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "NonCommercial", "unknown", ""):
        blocked = False
        try:
            assert_permissive_license("bad_source", bad_lic)
        except ValueError:
            blocked = True
        assert blocked, f"License gate failed to block {bad_lic!r}!"
    for ok_lic in ("CC0-1.0", "CC-BY-4.0", "Apache-2.0", "MIT", "CDLA-Permissive-2.0"):
        assert_permissive_license("ok_source", ok_lic)
    # Also verify entire default registry passes license gate
    reg = build_default_source_registry()
    assert len(reg) >= 20
    print(f"  [PASS] License gate verified (blocked 5 non-permissive terms, audited {len(reg)} registry sources)")

    with tempfile.TemporaryDirectory(prefix="v13_shards_selftest_") as tmp:
        tmp_path = Path(tmp)
        holdout_dir = tmp_path / "holdout"
        holdout_dir.mkdir()
        out_store = tmp_path / "store"
        holdout_json = tmp_path / "holdout_hashes.json"

        # 2. Build mini holdout hash index
        holdout_imgs = [_make_distinct_rgb(9000 + i, 320, 240) for i in range(5)]
        for i, im in enumerate(holdout_imgs):
            im.save(holdout_dir / f"holdout_{i}.jpg", format="JPEG", quality=90)
        h_idx = build_holdout_hash_index([holdout_dir], holdout_json, repo_root=tmp_path)
        assert h_idx["total_images"] == 5 and len(h_idx["dhash64_list"]) == 5

        # 3. Create synthetic samples across all 6 subgroups + intentional near-duplicate leak + cross-dup
        rng = random.Random(2026)
        extra_samples: list[PreparedSample] = []

        def _pack_sample(
            im: Any, sid: str, label: int, subgroup: str, is_print: bool, codec: str, quality: int
        ) -> PreparedSample:
            raw, ext = encode_image_bytes(im, codec=codec, quality=quality)
            sha = hashlib.sha256(raw).hexdigest()
            return PreparedSample(
                sample_id=sid,
                raw_bytes=raw,
                ext=ext,
                meta={
                    "id": sid,
                    "label": label,
                    "subgroup": subgroup,
                    "is_print": is_print,
                    "source": "synthetic_selftest",
                    "license": "CC0-1.0",
                    "codec": codec,
                    "orig_codec": codec,
                    "width": im.width,
                    "height": im.height,
                    "sha256": sha,
                    "dhash64": f"{compute_dhash64(im):016x}",
                    "phash64": f"{compute_phash64(im):016x}",
                    "pair_id": None,
                },
            )

        # Balanced real (5 subgroups x 16 = 80) + AI (`diverse_ai` = 80) with matching sizes & codecs
        real_sgs = [
            ("clean_dslr_png", False),
            ("web_jpeg", False),
            ("art_illustration_ui", False),
            ("signage_posters", False),
            ("real_photographed_prints", True),
        ]
        seed_ctr = 100
        for sg, is_pr in real_sgs:
            for k in range(16):
                seed_ctr += 1
                w, h = rng.choice([(320, 240), (384, 384), (400, 300)])
                codec = rng.choice(["jpeg_420", "jpeg_420", "jpeg_444", "webp", "png"])
                q = rng.randint(72, 94)
                im = _make_distinct_rgb(seed_ctr, w, h)
                extra_samples.append(_pack_sample(im, f"r_{sg[:6]}_{k}", 0, sg, is_pr, codec, q))

        for k in range(80):
            seed_ctr += 1
            w, h = rng.choice([(320, 240), (384, 384), (400, 300)])
            codec = rng.choice(["jpeg_420", "jpeg_420", "jpeg_444", "webp", "png"])
            q = rng.randint(72, 94)
            im = _make_distinct_rgb(seed_ctr, w, h)
            extra_samples.append(_pack_sample(im, f"a_div_{k}", 1, "diverse_ai", False, codec, q))

        # Inject intentional holdout near-duplicate (resized + mild brightness shift -> different SHA256, hamming <= 6!)
        leaked_arr = np.clip(np.asarray(holdout_imgs[0], dtype=np.float32) * 1.04 + 2.0, 0, 255).astype(np.uint8)
        leaked_im = Image.fromarray(leaked_arr, mode="RGB").resize((280, 210))
        extra_samples.append(_pack_sample(leaked_im, "LEAKED_HOLDOUT_NEAR_DUP", 0, "web_jpeg", False, "jpeg_420", 85))

        # Inject intentional within-dataset near-duplicate
        dup_arr = np.clip(np.asarray(_make_distinct_rgb(101, 320, 240), dtype=np.float32) * 0.98 + 1.0, 0, 255).astype(np.uint8)
        extra_samples.append(
            _pack_sample(Image.fromarray(dup_arr, mode="RGB"), "INTERNAL_NEAR_DUP", 0, "web_jpeg", False, "jpeg_420", 85)
        )

        # Synthetic lightweight recon function (simulates VAE pass on CPU)
        def _fake_cpu_vae(pil_im: Any, idx: int) -> tuple[Any, str]:
            arr = np.asarray(pil_im, dtype=np.float32)
            # Subtle 3-tap horizontal blur simulating VAE smoothing
            blurred = arr.copy()
            blurred[:, 1:-1, :] = 0.25 * arr[:, :-2, :] + 0.5 * arr[:, 1:-1, :] + 0.25 * arr[:, 2:, :]
            return Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8), mode="RGB"), f"mock_vae_{idx % 3}"

        manifest = build_v13_store(
            out_dir=out_store,
            sources=[],
            holdout_hashes_path=holdout_json,
            shard_size=40,
            max_side=1024,
            max_hamming=6,
            val_target=30,
            cal_target=24,
            recon_pair_count=16,
            skip_vae=False,
            seed=2026,
            extra_samples=extra_samples,
            synthetic_recon_fn=_fake_cpu_vae,
        )

        # 4. Verify dedup caught BOTH the near-duplicate holdout leak and internal near-dup!
        ds = manifest["dedup_stats"]
        holdout_rej = ds["rejected_holdout_sha256"] + ds["rejected_holdout_dhash"] + ds["rejected_holdout_phash"]
        seen_rej = ds["rejected_seen_sha256"] + ds["rejected_seen_dhash"] + ds["rejected_seen_phash"]
        assert holdout_rej >= 1, f"Expected holdout near-dup rejection >= 1, got {ds}"
        assert seen_rej >= 1, f"Expected internal near-dup rejection >= 1, got {ds}"
        print(f"  [PASS] Strict 64-bit dHash/pHash dedup (hamming<=6): holdout_rejected={holdout_rej}, internal_rejected={seen_rej}")

        # 5. Verify all 4 shard dirs + manifests + split_sha256 integrity
        split_sha = json.loads((out_store / "manifests" / "split_sha256.json").read_text())
        for split_name in ("shards_train", "shards_recon_pairs", "shards_val_select", "shards_cal_locked"):
            info = split_sha["splits"][split_name]
            assert info["total_samples"] > 0, f"Split {split_name} unexpectedly empty!"
            for tar_name, expected_sha in info["shard_sha256"].items():
                actual_sha = hashlib.sha256((out_store / split_name / tar_name).read_bytes()).hexdigest()
                assert actual_sha == expected_sha, f"SHA-256 mismatch for {split_name}/{tar_name}!"
        cal_sgs = manifest["splits"]["shards_cal_locked"]["subgroup_counts"]
        assert set(cal_sgs.keys()) == set(CAL_SUBGROUPS), f"Missing subgroups in cal_locked: {cal_sgs}"
        assert manifest["splits"]["shards_recon_pairs"]["total_samples"] == 32  # 16 pairs x 2
        print(
            f"  [PASS] WebDataset store + manifests verified: train={manifest['splits']['shards_train']['total_samples']}, "
            f"recon_pairs={manifest['splits']['shards_recon_pairs']['total_samples']}, "
            f"val={manifest['splits']['shards_val_select']['total_samples']}, "
            f"cal_locked={manifest['splits']['shards_cal_locked']['total_samples']} (6/6 subgroups)"
        )

        # 6. Verify shortcut audit passes on balanced shards AND catches poisoned PNG=AI shortcut!
        tr_audit = manifest["shortcut_audit"]["shards_train"]
        rc_audit = manifest["shortcut_audit"]["shards_recon_pairs"]
        assert not tr_audit["shortcut_detected"], f"Balanced train shards triggered shortcut audit: {tr_audit}"
        assert not rc_audit["shortcut_detected"], f"Aligned recon pairs triggered shortcut audit: {rc_audit}"

        # Build intentionally poisoned shard (Real=JPEG Q60, AI=PNG) and verify audit catches it!
        poison_dir = tmp_path / "poison"
        pw = WebDatasetShardWriter(poison_dir, "poison", shard_size=100)
        for i in range(40):
            im = _make_distinct_rgb(5000 + i, 256, 256)
            lbl = i % 2
            codec = "png" if lbl == 1 else "jpeg_420"
            s = _pack_sample(im, f"p_{i}", lbl, "diverse_ai" if lbl else "web_jpeg", False, codec, 60)
            pw.write_sample(s.sample_id, s.raw_bytes, s.ext, s.meta)
        pw.close()
        poison_audit = audit_shards_for_shortcuts(sorted(poison_dir.glob("*.tar")), auc_threshold=0.58)
        assert poison_audit["shortcut_detected"] and poison_audit["oof_auc"] > 0.90, (
            f"Shortcut audit failed to catch PNG=AI poison shard: {poison_audit}"
        )
        print(
            f"  [PASS] Shortcut audit: train_oof_auc={tr_audit['oof_auc']}, "
            f"recon_oof_auc={rc_audit['oof_auc']}, poisoned_oof_auc={poison_audit['oof_auc']} (flagged=True)"
        )

    dt = time.perf_counter() - t0
    print(f"[build_v13_gcs_shards] ALL SELF-TESTS PASSED in {dt:.2f}s!")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Slop Check v13 Phase 1 GCS WebDataset Shard Builder, Holdout Hasher & Shortcut Auditor"
    )
    parser.add_argument("--self-test", action="store_true", help="Run fast CPU-only synthetic self-test")
    parser.add_argument(
        "--build-holdout-hashes",
        type=str,
        default=None,
        help="Build 64-bit dHash/pHash + SHA-256 JSON index from untouched local eval sets and exit",
    )
    parser.add_argument(
        "--holdout-dirs",
        nargs="+",
        default=list(DEFAULT_HOLDOUT_DIRS),
        help="Directories scanned by --build-holdout-hashes",
    )
    parser.add_argument(
        "--audit-shards",
        type=str,
        default=None,
        help="Run automatic metadata/container shortcut audit on a shard directory or .tar file",
    )
    parser.add_argument("--shortcut-auc-threshold", type=float, default=0.58)
    parser.add_argument("--fail-on-shortcut", action="store_true")

    # Build options (Colab / GCP)
    parser.add_argument("--out-dir", type=str, default="/content/slop_v13_store")
    parser.add_argument("--gcs-prefix", type=str, default=DEFAULT_GCS_PREFIX)
    parser.add_argument("--upload-gcs", action="store_true", help="Upload built store to --gcs-prefix")
    parser.add_argument("--holdout-hashes", type=str, default=None, help="Path to v13_holdout_hashes.json")
    parser.add_argument("--train-pack-v8", type=str, default="/content/train_pack_v8")
    parser.add_argument("--extra-real-dir", action="append", default=[], help="Extra permissive local real image dir")
    parser.add_argument("--extra-ai-dir", action="append", default=[], help="Extra permissive local AI image dir")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--recon-max-side", type=int, default=768)
    parser.add_argument("--max-hamming", type=int, default=6)
    parser.add_argument("--val-target", type=int, default=3600)
    parser.add_argument("--cal-target", type=int, default=2000)
    parser.add_argument("--recon-pair-count", type=int, default=4000)
    parser.add_argument(
        "--vae-models",
        type=str,
        default=",".join(DEFAULT_VAE_MODELS),
        help="Comma-separated `repo::subfolder` VAE specs for shards_recon_pairs",
    )
    parser.add_argument("--skip-vae", action="store_true", help="Skip multi-VAE reconstruction pair generation")
    parser.add_argument("--no-codec-parity", action="store_true", help="Disable codec-parity re-encoding")
    parser.add_argument("--no-geometry-parity", action="store_true", help="Disable non-upscaling geometry parity")
    parser.add_argument("--preserve-original-bytes", action="store_true", help="Keep original bytes when <= max-side")
    parser.add_argument("--max-per-source", type=int, default=None, help="Override per-source cap (useful for dry runs)")
    parser.add_argument(
        "--source-cache-dir",
        type=str,
        default=None,
        help="Resumable NVMe cache dir; runs each source in an isolated subprocess (zero PyArrow RAM leak!)",
    )
    parser.add_argument("--stage-source-idx", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=20261231)

    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.build_holdout_hashes:
        out_p = Path(args.build_holdout_hashes)
        res = build_holdout_hash_index([Path(d) for d in args.holdout_dirs], out_p)
        print(
            json.dumps(
                {
                    "out_path": str(out_p),
                    "total_images": res["total_images"],
                    "unique_sha256": res["unique_sha256"],
                    "unique_dhash64": res["unique_dhash64"],
                    "unique_phash64": res["unique_phash64"],
                    "per_dir_counts": res["per_dir_counts"],
                    "decode_errors": len(res["decode_errors"]),
                    "index_sha256": res["index_sha256"],
                },
                indent=2,
            )
        )
        return 0

    if args.audit_shards:
        target = Path(args.audit_shards)
        tars = [target] if target.is_file() else sorted(target.rglob("*.tar"))
        res = audit_shards_for_shortcuts(tars, auc_threshold=args.shortcut_auc_threshold, seed=args.seed)
        print(json.dumps(res, indent=2))
        if args.fail_on_shortcut and res.get("shortcut_detected"):
            return 2
        return 0

    sources = build_default_source_registry(train_pack_v8_dir=args.train_pack_v8)
    for idx, rdir in enumerate(args.extra_real_dir):
        sources.append(
            SourceSpec(
                name=f"extra_real_{idx}",
                kind="local_dir",
                repo_or_path=rdir,
                label=0,
                subgroup="clean_dslr_png",
                is_print=False,
                license="CC-BY-4.0",
                max_samples_default=5000,
            )
        )
    for idx, adir in enumerate(args.extra_ai_dir):
        sources.append(
            SourceSpec(
                name=f"extra_ai_{idx}",
                kind="local_dir",
                repo_or_path=adir,
                label=1,
                subgroup="diverse_ai",
                is_print=False,
                license="CC-BY-4.0",
                max_samples_default=5000,
            )
        )

    if args.stage_source_idx is not None:
        if not args.source_cache_dir:
            raise ValueError("--stage-source-idx requires --source-cache-dir")
        s_idx = int(args.stage_source_idx)
        summ = _stage_single_source_to_cache(
            s_idx=s_idx,
            spec=sources[s_idx],
            cache_dir=Path(args.source_cache_dir),
            max_side=args.max_side,
            codec_parity=not args.no_codec_parity,
            preserve_original_bytes=args.preserve_original_bytes,
            max_per_source_override=args.max_per_source,
            seed=args.seed,
        )
        print(json.dumps(summ))
        return 0

    vae_list = [x.strip() for x in args.vae_models.split(",") if x.strip()]
    manifest = build_v13_store(
        out_dir=Path(args.out_dir),
        sources=sources,
        holdout_hashes_path=Path(args.holdout_hashes) if args.holdout_hashes else None,
        shard_size=args.shard_size,
        max_side=args.max_side,
        recon_max_side=args.recon_max_side,
        max_hamming=args.max_hamming,
        val_target=args.val_target,
        cal_target=args.cal_target,
        recon_pair_count=args.recon_pair_count,
        vae_models=vae_list,
        skip_vae=args.skip_vae,
        codec_parity=not args.no_codec_parity,
        geometry_parity=not args.no_geometry_parity,
        preserve_original_bytes=args.preserve_original_bytes,
        seed=args.seed,
        max_per_source_override=args.max_per_source,
        shortcut_auc_threshold=args.shortcut_auc_threshold,
        gcs_prefix=args.gcs_prefix,
        upload_gcs=args.upload_gcs,
        source_cache_dir=Path(args.source_cache_dir) if args.source_cache_dir else None,
        train_pack_v8_dir=args.train_pack_v8,
        extra_real_dirs=args.extra_real_dir,
        extra_ai_dirs=args.extra_ai_dir,
    )
    print(
        json.dumps(
            {
                "out_dir": args.out_dir,
                "gcs_prefix": args.gcs_prefix,
                "splits": {k: v["total_samples"] for k, v in manifest["splits"].items()},
                "dedup_stats": manifest["dedup_stats"],
                "shortcut_audit": manifest["shortcut_audit"],
            },
            indent=2,
        )
    )
    if args.fail_on_shortcut and manifest["shortcut_audit"]["shards_train"].get("shortcut_detected"):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
