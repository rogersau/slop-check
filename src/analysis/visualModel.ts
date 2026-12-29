/**
 * Production in-browser neural AI image visual-clues configuration, scoring,
 * ensemble blending, and calibrated qualitative interpretation.
 *
 * Every model artifact is pinned to an immutable Hugging Face revision and
 * verified against its SHA-256 hash before ONNX Runtime execution. Visual
 * scores are heuristic screening signals — never calibrated authorship
 * probabilities and never replacements for cryptographic C2PA provenance.
 */
import type { PreprocessSpec } from "./imageResample";
import type { VisualMultiCropSummary } from "./visualMultiCrop";

export type VisualBackend = "webgpu" | "wasm";

export type VisualScanMode = "standard" | "printed-poster";

export type VisualScanTier = "standard" | "deep";

export type VisualCropSource = "auto-screenshot" | "manual-screenshot";

export type VisualCroppedRegion = {
  rect: { x: number; y: number; width: number; height: number };
  source: VisualCropSource;
  croppedWidth: number;
  croppedHeight: number;
  originalWidth: number;
  originalHeight: number;
};

export type VisualVerdict =
  | "strong-ai-visual"
  | "moderate-ai-visual"
  | "inconclusive"
  | "no-strong-ai-visual";

export type VisualScanPhase = "downloading" | "initializing" | "inferring";

export type VisualScanProgress = {
  phase: VisualScanPhase;
  /** 0..100 integer progress percentage for the current phase. */
  percent: number;
  bytesLoaded: number;
  bytesTotal: number;
  detail?: string;
};

export type OutputRule =
  | { kind: "sigmoid"; slope: number; intercept: number }
  | { kind: "softmax"; aiIndices: readonly number[]; numClasses: number };

export type VisualModelSpec = {
  id: string;
  label: string;
  repoId: string;
  revision: string;
  license: string;
  localSlug: string;
  subfolder: string;
  modelFileName: string;
  onnxPath: string;
  /** Number of equal same-origin static shards (`.part0`..`.partN-1`) when > 1 (keeps each file < 25 MiB for Workers Static Assets). */
  shardCount?: number;
  /** Optional pinned archival URL used by build-time staging scripts (`scripts/stage-visual-model.mjs`). */
  releaseAssetUrl?: string;
  /** Controls runtime remote fallback if same-origin weights are missing. Default: "huggingface". */
  remoteFallback?: "huggingface" | "none";
  /** Maximum native 1:1 detail patches scored alongside the global view in standard mode (0 disables multi-crop). */
  multiCropMaxPatches?: number;
  sizeBytes: number;
  sha256: string;
  weight: number;
  /** Optional override weight used in `printed-poster` mode (defaults to `weight`). */
  posterWeight?: number;
  preprocess: PreprocessSpec;
  output: OutputRule;
};

export type VisualThresholds = {
  /** Scores <= noStrongMax -> "no-strong-ai-visual". */
  noStrongMax: number;
  /** Scores >= moderateMin and < strongMin -> "moderate-ai-visual". */
  moderateMin: number;
  /** Scores >= strongMin -> "strong-ai-visual". */
  strongMin: number;
};

export type VisualBenchmarkSummary = {
  corpusSize: number;
  aiRecall: number;
  nonAiFpr: number;
  evaluatedAt: string;
  rocAuc?: number;
  tprAt5Fpr?: number;
};

export type PerModelScore = {
  modelId: string;
  modelLabel: string;
  weight: number;
  rawScore: number;
  rawLogit: number | null;
  inferenceMs: number;
};

export type VisualModelResult = {
  modelId: string;
  modelLabel: string;
  revision: string;
  backend: VisualBackend;
  scanTier?: VisualScanTier;
  aiScore: number;
  verdict: VisualVerdict;
  verdictLabel: string;
  summary: string;
  scanMode?: VisualScanMode;
  descreened?: boolean;
  croppedRegion?: VisualCroppedRegion;
  multiCrop?: VisualMultiCropSummary;
  perModel?: PerModelScore[];
  inferenceMs: number;
  loadMs: number;
  preprocessingParity: string;
  benchmarkSummary: VisualBenchmarkSummary;
  limitations: string[];
  inputSha256?: string;
};

export type VisualDetectorProfile = {
  id: string;
  label: string;
  revision: string;
  license: string;
  models: readonly VisualModelSpec[];
  ensembleMethod?: "linear" | "log-odds";
  totalSizeBytes: number;
  thresholds: VisualThresholds;
  preprocessingParity: string;
  benchmarkSummary: VisualBenchmarkSummary;
  limitations: readonly string[];
};

export const VISUAL_MODEL_CACHE_NAME = "slop-check-visual-models-v2";
export const MAX_VISUAL_SCAN_BYTES = 10 * 1024 * 1024;
export const MAX_VISUAL_SCAN_PIXELS = 40_000_000;

/**
 * Empirically validated printed-poster ("analog hole") thresholds for
 * `slop-check-vit384-v10-fp16` and `slop-check-deep-ensemble-v4` with a wide
 * abstention band (0.35–0.88) to absorb print halftone, paper grain, camera
 * optics, and border/typography drift.
 *
 * Calibrated on 56 non-test real prints (20 CGL commercial posters + 25
 * held-out pre-2021 photographed prints + 11 Wave-2/3 pre-2021 prints: 0/56 FPR,
 * max real 0.753 Standard / 0.822 Deep Scan) and evaluated on 51 held-out real
 * camera/smartphone photographs of physically printed posters, exhibition
 * panels, banners, billboards, signs, and menus (21 printed-AI vs. 30 pre-2022
 * printed-real across 35+ distinct cameras: 0/30 FPR).
 */
export const PRINT_POSTER_THRESHOLDS: VisualThresholds = {
  noStrongMax: 0.35,
  moderateMin: 0.88,
  strongMin: 0.94,
};

/**
 * Empirically measured held-out real physical-print benchmark summary for
 * `slop-check-vit384-v10-fp16` + `PosterQuadNet-v1` + Resolution-Gated Multi-View
 * Poster Scan on 51 untouched real camera/smartphone photographs of physically
 * printed materials (21 printed-AI vs. 30 pre-2022 printed-real across 35+
 * cameras, `2026-12-29`):
 *   - `@0.88` (`moderateMin`): 6/21 (28.6%) AI recall, 0/30 (0.0%) non-AI FPR (`@0.94`: 5/21 = 23.8%, 0/30 FPR)
 *   - `ROC-AUC`: 0.8238 overall (0.8151 on auto-rectified prints), `TPR@5%FPR`: 38.1%
 *   - Deep Scan (`ViT-384 v10 + SigLIP2-SRM 384 v7`, 30/70 poster log-odds)
 *     reaches 0.8746 overall / 0.8529 auto-rectified, 6/21 (28.6%) strong recall
 *     at 0/30 FPR (`>=0.94`, max real 0.714), and 61.9% TPR@5%FPR.
 */
export const PRINT_POSTER_BENCHMARK_SUMMARY: VisualBenchmarkSummary = {
  corpusSize: 51,
  aiRecall: 0.2857,
  nonAiFpr: 0.0,
  evaluatedAt: "2026-12-29T05:00:00.000Z",
  rocAuc: 0.8238,
  tprAt5Fpr: 0.381,
};

export const PRINT_POSTER_ANALOG_HOLE_CAVEAT =
  "Visual AI accuracy is substantially lower on photographed prints than on original digital files — treat this as a screening clue, not proof.";

export const PRINT_POSTER_LIMITATIONS: readonly string[] = [
  PRINT_POSTER_ANALOG_HOLE_CAVEAT,
  "Measured on 51 real held-out camera/smartphone photos of physically printed posters, signs, banners, and menus (21 printed-AI vs. 30 pre-2022 printed-real): 29% recall at 0% FPR (>=0.88), ROC-AUC 0.824 (Deep Scan 0.875 overall / 0.853 auto-rectified, 29% strong recall at >=0.94 with 0% FPR, 62% TPR@5%FPR).",
  "Crisp poster borders and vector typography can raise false positives — framing the artwork interior improves reliability.",
  "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
  "Many distant, weathered, backlit, or painterly printed AI posters score low or inconclusive — no strong signal never proves a print is human-made.",
];

/**
 * Empirically validated default browser detector profile.
 * Phase-2 spatial-patch distilled print- and social-invariant `ViT-Small/384 v10`
 * (FP16, 41.74 MiB) distilled from dual-stream `SigLIP2-SRM Base/384 v7` and
 * `DINOv2-Base/336 v5b` with training-time 24x24 spatial CutMix patch-mask
 * supervision (0 extra ONNX bytes), dual Clean-to-Social and Clean-to-Print EMA
 * alignment, domain-adversarial GRL, and FP16-safe SAM over 53 zero-leakage
 * Parquet streams + verified pre-2021 real, 2024-2026 modern iPhone/Pixel/C2PA
 * camera negatives, real photographed printed-AI, and 2026 Helium AI packs.
 * Self-hosted as two <21 MiB same-origin static shards verified against the
 * full-file SHA-256 before ONNX Runtime execution.
 */
export const ACTIVE_VISUAL_PROFILE: VisualDetectorProfile = {
  id: "slop-check-vit384-v10-fp16",
  label: "Slop Check ViT-384 v10 (Spatial-Distilled · FP16)",
  revision: "6bb662ca1ff2c6c1675cb8d643af34ce214dc0c3",
  license: "CC-BY-NC-4.0 (fine-tuned from MIT CommunityForensics-2026 base)",
  totalSizeBytes: 43_772_290,
  models: [
    {
      id: "slop-check-vit384-v10-fp16",
      label: "Slop Check ViT-384 v10 (Spatial-Distilled · FP16)",
      repoId: "rogersau/slop-check",
      revision: "6bb662ca1ff2c6c1675cb8d643af34ce214dc0c3",
      license: "CC-BY-NC-4.0",
      localSlug: "slop-check-vit384-v10-fp16",
      subfolder: "",
      modelFileName: "slop_check_vit384_v10_fp16",
      onnxPath: "slop_check_vit384_v10_fp16.onnx",
      shardCount: 2,
      releaseAssetUrl:
        "https://github.com/rogersau/slop-check/releases/download/model-vit384-v10-2026-12/slop_check_vit384_v10_fp16.onnx",
      remoteFallback: "none",
      multiCropMaxPatches: 3,
      sizeBytes: 43_772_290,
      sha256: "6bb662ca1ff2c6c1675cb8d643af34ce214dc0c314ea4aede871578d88ead45a",
      weight: 1.0,
      preprocess: {
        resize: {
          kind: "shortest-edge",
          shortestEdge: 440,
          cropWidth: 384,
          cropHeight: 384,
        },
        resample: "bicubic",
        rescaleFactor: 1 / 255,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
      },
      output: {
        kind: "sigmoid",
        slope: 2.362236,
        intercept: -0.8886,
      },
    },
  ],
  thresholds: {
    noStrongMax: 0.35,
    moderateMin: 0.78,
    strongMin: 0.85,
  },
  preprocessingParity:
    "Pillow-parity bicubic global view (440 -> 384x384) + up to 3 native 1:1 440px detail patches (ImageNet normalization)",
  benchmarkSummary: {
    corpusSize: 58,
    aiRecall: 0.875,
    nonAiFpr: 0.0714,
    evaluatedAt: "2026-12-29T05:00:00.000Z",
    rocAuc: 0.9896,
    tprAt5Fpr: 0.875,
  },
  limitations: [
    "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
    "Severe downscaling (e.g., <=128px), multi-hop social-media re-encoding, small partial AI edits, or unseen future generators can reduce recall.",
    "Heavily processed photographs, classical fine-art paintings, stylized digital illustrations, and screenshots can still occasionally trigger false positives.",
    "No strong visual AI signal does not prove an image is human-made.",
  ],
};

/**
 * Optional orthogonal "Deep Scan" 2-model ensemble profile pairing our spatial-
 * distilled `ViT-Small/384 v10` (41.7 MiB FP16) with dual-stream
 * `SigLIP2-SRM Base/384 v7` (Apache-2.0 Google SigLIP-2 WebLI 10B backbone +
 * 15-channel high-pass SRM noise-residual micro-CNN + gated cross-modal fusion,
 * Q4 MatMulNBits 64.2 MiB in 3 same-origin <21.5 MiB shards, with native
 * ImageNet -> [0,1] SRM & [-1,1] SigLIP-2 affine transforms baked into the ONNX
 * graph). Combines both architectures via clamped Bayesian log-odds (55/45 on
 * digital scans, 30/70 on photographed printed posters to prioritize the high-
 * pass SRM forensic branch) — reaching 1.0000 Clean / 1.0000 Social ROC-AUC on
 * held-out 2026 Helium AI vs. pre-2021 real (0/24 FP), 0.9911 Dig58 ROC-AUC
 * (87.5% TPR@0%FPR, 93.8% TPR@5%FPR), 0% Wave-2/3 hard-negative FPR, and 0.8746
 * Print51 ROC-AUC (0.8529 auto-rectified, 61.9% TPR@5%FPR, 0/30 FPR).
 */
export const DEEP_VISUAL_PROFILE: VisualDetectorProfile | null = {
  id: "slop-check-deep-ensemble-v4",
  label: "Slop Check Deep Scan (ViT-384 v10 + SigLIP2-SRM 384 v7 · 2-Model Ensemble)",
  revision: "97ecaecc676c487d17eefd9b3489282b1751e000",
  license: "CC-BY-NC-4.0 (ViT-384 v10 + Apache-2.0 SigLIP-2 Base/384 SRM fine-tune)",
  ensembleMethod: "log-odds",
  totalSizeBytes: 43_772_290 + 67_328_955,
  models: [
    {
      ...ACTIVE_VISUAL_PROFILE.models[0]!,
      weight: 0.55,
      posterWeight: 0.3,
    },
    {
      id: "slop-check-siglip2-srm-v7-q4",
      label: "Slop Check SigLIP2-SRM 384 v7 (High-Pass Forensic · Q4)",
      repoId: "rogersau/slop-check",
      revision: "97ecaecc676c487d17eefd9b3489282b1751e000",
      license: "CC-BY-NC-4.0",
      localSlug: "slop-check-siglip2-srm-v7-q4",
      subfolder: "",
      modelFileName: "slop_check_siglip2_srm_v7_q4",
      onnxPath: "slop_check_siglip2_srm_v7_q4.onnx",
      shardCount: 3,
      releaseAssetUrl:
        "https://github.com/rogersau/slop-check/releases/download/model-siglip2-srm-v7-2026-12/slop_check_siglip2_srm_v7_q4.onnx",
      remoteFallback: "none",
      multiCropMaxPatches: 0,
      sizeBytes: 67_328_955,
      sha256: "97ecaecc676c487d17eefd9b3489282b1751e000b8e093003769531014291624",
      weight: 0.45,
      posterWeight: 0.7,
      preprocess: {
        resize: {
          kind: "shortest-edge",
          shortestEdge: 440,
          cropWidth: 384,
          cropHeight: 384,
        },
        resample: "bicubic",
        rescaleFactor: 1 / 255,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
      },
      output: {
        kind: "sigmoid",
        slope: 1.111234,
        intercept: -0.706858,
      },
    },
  ],
  thresholds: {
    noStrongMax: 0.35,
    moderateMin: 0.78,
    strongMin: 0.85,
  },
  preprocessingParity:
    "2-architecture ensemble: ViT-384 v10 (440 -> 384x384 + up to 3 native 1:1 patches) + dual-stream SigLIP2-SRM 384 v7 (shared 440 -> 384x384 + 15-channel high-pass SRM residual CNN) blended via clamped Bayesian log-odds",
  benchmarkSummary: {
    corpusSize: 58,
    aiRecall: 0.875,
    nonAiFpr: 0.0476,
    evaluatedAt: "2026-12-29T05:00:00.000Z",
    rocAuc: 0.9911,
    tprAt5Fpr: 0.9375,
  },
  limitations: [
    "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
    "Combining two distinct architectures (ViT-384 + SigLIP-2 with a high-pass SRM forensic branch) improves wild-social and photographed-print robustness and reduces fine-art false positives, but heavy downscaling, partial edits, or unseen generators can still reduce accuracy.",
    "Stylized digital illustrations and heavily processed photographs can occasionally trigger false positives even across two architectures.",
    "No strong visual AI signal does not prove an image is human-made.",
  ],
};

/** Returns the active detector profile for the requested scan tier, falling back safely to standard if Deep Scan is disabled. */
export function getVisualProfileForTier(tier: VisualScanTier = "standard"): VisualDetectorProfile {
  return tier === "deep" && DEEP_VISUAL_PROFILE ? DEEP_VISUAL_PROFILE : ACTIVE_VISUAL_PROFILE;
}

/** Extra download bytes required for Deep Scan beyond the standard profile (0 if unavailable). */
export function getDeepScanExtraBytes(): number {
  if (!DEEP_VISUAL_PROFILE) return 0;
  const standardIds = new Set(ACTIVE_VISUAL_PROFILE.models.map((m) => m.id));
  return DEEP_VISUAL_PROFILE.models
    .filter((m) => !standardIds.has(m.id))
    .reduce((sum, m) => sum + m.sizeBytes, 0);
}

/** Numerically stable logistic sigmoid. */
export function sigmoid(x: number): number {
  if (!Number.isFinite(x)) {
    throw new RangeError(`Expected finite logit for sigmoid, got ${x}`);
  }
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/** Numerically stable softmax over finite logits. */
export function softmax(logits: readonly number[]): number[] {
  if (logits.length === 0) {
    throw new RangeError("Cannot compute softmax over an empty logit vector");
  }
  let maxVal = -Infinity;
  for (const v of logits) {
    if (!Number.isFinite(v)) {
      throw new RangeError(`Expected finite logit for softmax, got ${v}`);
    }
    if (v > maxVal) maxVal = v;
  }
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  if (!Number.isFinite(sum) || sum <= 0) {
    throw new RangeError("Softmax normalization failed");
  }
  return exps.map((e) => e / sum);
}

/** Maps raw ONNX output logits to a bounded [0, 1] synthetic-pattern score. */
export function scoreFromLogits(
  logitsLike: ArrayLike<number>,
  output: OutputRule,
): { score: number; rawLogit: number | null } {
  const logits = Array.from(logitsLike, Number);
  if (output.kind === "sigmoid") {
    const raw = logits[0];
    if (logits.length < 1 || raw === undefined || !Number.isFinite(raw)) {
      throw new RangeError(`Expected finite single logit, got length=${logits.length}`);
    }
    const score = sigmoid(output.slope * raw + output.intercept);
    return { score, rawLogit: raw };
  }

  if (logits.length !== output.numClasses) {
    throw new RangeError(`Expected ${output.numClasses} class logits, got ${logits.length}`);
  }
  const probs = softmax(logits);
  let score = 0;
  for (const idx of output.aiIndices) {
    const p = probs[idx];
    if (p === undefined) {
      throw new RangeError(`AI class index ${idx} out of bounds for ${logits.length} classes`);
    }
    score += p;
  }
  const clamped = Math.min(1, Math.max(0, score));
  let rawLogit: number | null = null;
  if (logits.length === 2 && output.aiIndices.length === 1) {
    const aiIdx = output.aiIndices[0] ?? 0;
    const realIdx = 1 - aiIdx;
    rawLogit = (logits[aiIdx] ?? 0) - (logits[realIdx] ?? 0);
  }
  return { score: clamped, rawLogit };
}

/** Combines multiple model scores with positive weights into a single [0, 1] score. */
export function combineEnsembleScores(
  entries: readonly { score: number; weight: number }[],
): number {
  if (entries.length === 0) {
    throw new RangeError("At least one model score is required");
  }
  let weightedSum = 0;
  let weightTotal = 0;
  for (const entry of entries) {
    if (!Number.isFinite(entry.score) || entry.score < 0 || entry.score > 1) {
      throw new RangeError(`Invalid model score: ${entry.score}`);
    }
    if (!Number.isFinite(entry.weight) || entry.weight <= 0) {
      throw new RangeError(`Invalid model weight: ${entry.weight}`);
    }
    weightedSum += entry.score * entry.weight;
    weightTotal += entry.weight;
  }
  return Math.min(1, Math.max(0, weightedSum / weightTotal));
}

/**
 * Combines independent calibrated model scores in clamped Bayesian log-odds
 * space so a high-certainty detection from one architecture isn't washed out
 * by mild uncertainty in the other, while still allowing strong real-image
 * consensus to suppress false positives.
 */
export function combineEnsembleLogOdds(
  entries: readonly { score: number; weight: number }[],
  cap = 6.0,
): number {
  if (entries.length === 0) {
    throw new RangeError("At least one model score is required");
  }
  if (!Number.isFinite(cap) || cap <= 0) {
    throw new RangeError(`Invalid log-odds cap: ${cap}`);
  }
  for (const entry of entries) {
    if (!Number.isFinite(entry.score) || entry.score < 0 || entry.score > 1) {
      throw new RangeError(`Invalid model score: ${entry.score}`);
    }
    if (!Number.isFinite(entry.weight) || entry.weight <= 0) {
      throw new RangeError(`Invalid model weight: ${entry.weight}`);
    }
  }
  if (entries.length === 1) {
    return entries[0]!.score;
  }
  let weightedLogOdds = 0;
  let weightTotal = 0;
  for (const entry of entries) {
    const p = Math.min(1 - 1e-6, Math.max(1e-6, entry.score));
    const lo = Math.min(cap, Math.max(-cap, Math.log(p / (1 - p))));
    weightedLogOdds += lo * entry.weight;
    weightTotal += entry.weight;
  }
  return sigmoid(weightedLogOdds / weightTotal);
}

/** Returns the calibrated threshold set for the active scan mode. */
export function getVisualThresholdsForMode(
  scanMode: VisualScanMode = "standard",
  profile: VisualDetectorProfile = ACTIVE_VISUAL_PROFILE,
): VisualThresholds {
  return scanMode === "printed-poster" ? PRINT_POSTER_THRESHOLDS : profile.thresholds;
}

/** Returns the mode-appropriate measured benchmark summary (never showing 100%/0% digital stats for printed posters). */
export function getVisualBenchmarkSummaryForMode(
  scanMode: VisualScanMode = "standard",
  profile: VisualDetectorProfile = ACTIVE_VISUAL_PROFILE,
): VisualBenchmarkSummary {
  return scanMode === "printed-poster"
    ? { ...PRINT_POSTER_BENCHMARK_SUMMARY }
    : { ...profile.benchmarkSummary };
}

/**
 * Converts a [0, 1] visual model score into a calibrated qualitative verdict
 * with an explicit abstention band and honest epistemic framing.
 */
export function interpretVisualScore(
  score: number,
  thresholds?: VisualThresholds,
  scanMode: VisualScanMode = "standard",
): { verdict: VisualVerdict; verdictLabel: string; summary: string } {
  const effectiveThresholds = thresholds ?? getVisualThresholdsForMode(scanMode);
  if (!Number.isFinite(score) || score < 0 || score > 1) {
    throw new RangeError(`Visual score must be finite and within [0, 1], got ${score}`);
  }
  if (
    !(
      0 <= effectiveThresholds.noStrongMax &&
      effectiveThresholds.noStrongMax <= effectiveThresholds.moderateMin &&
      effectiveThresholds.moderateMin <= effectiveThresholds.strongMin &&
      effectiveThresholds.strongMin <= 1
    )
  ) {
    throw new RangeError("Invalid threshold ordering");
  }

  if (scanMode === "printed-poster") {
    if (score >= effectiveThresholds.strongMin) {
      return {
        verdict: "strong-ai-visual",
        verdictLabel: "Strong visual AI pattern (poster scan)",
        summary:
          "Visual patterns in the straightened poster strongly match AI-generated images. Accuracy is substantially lower on photographed prints than on original digital files — treat as a screening clue, not proof.",
      };
    }
    if (score >= effectiveThresholds.moderateMin) {
      return {
        verdict: "moderate-ai-visual",
        verdictLabel: "Moderate visual AI pattern (poster scan)",
        summary:
          "Visual patterns in the straightened poster lean synthetic, though print dots and camera capture raise false positives. Accuracy is lower on photographed prints — treat as a screening clue, not proof.",
      };
    }
    if (score > effectiveThresholds.noStrongMax) {
      return {
        verdict: "inconclusive",
        verdictLabel: "Inconclusive (poster scan)",
        summary:
          "Score is inside the wide printed-poster abstention band where photographed real and AI prints overlap. Accuracy is lower on photographed prints than on original digital files.",
      };
    }
    return {
      verdict: "no-strong-ai-visual",
      verdictLabel: "No strong AI pattern",
      summary:
        "No strong AI visual patterns found in the straightened poster. Printing and camera capture can obscure AI cues — does not prove human authorship.",
    };
  }

  if (score >= effectiveThresholds.strongMin) {
    return {
      verdict: "strong-ai-visual",
      verdictLabel: "Strong visual AI pattern",
      summary: "Visual patterns strongly match AI-generated images. Heuristic signal — not proof.",
    };
  }
  if (score >= effectiveThresholds.moderateMin) {
    return {
      verdict: "moderate-ai-visual",
      verdictLabel: "Moderate visual AI pattern",
      summary: "Visual patterns lean synthetic. Check credentials or source context.",
    };
  }
  if (score > effectiveThresholds.noStrongMax) {
    return {
      verdict: "inconclusive",
      verdictLabel: "Inconclusive",
      summary: "Score is inside the abstention band where real and AI images overlap.",
    };
  }
  return {
    verdict: "no-strong-ai-visual",
    verdictLabel: "No strong AI pattern",
    summary: "No strong AI visual patterns found. Does not prove human authorship.",
  };
}

/** Formats model download size cleanly for UI disclosure. */
export function formatModelSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "Unknown size";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Builds same-origin self-hosted URLs (single-file and optional static shards),
 * optional pinned Hugging Face Hub fallback URL, and a content-addressed Cache API key.
 */
export function buildModelUrls(
  spec: VisualModelSpec,
  origin?: string,
): { localUrl: string; localPartUrls: string[]; hubUrl: string | null; cacheKey: string } {
  const resolveLocal = (path: string): string => (origin ? new URL(path, origin).href : path);
  const localPath = `/models/${spec.localSlug}/${spec.onnxPath}`;
  const localUrl = resolveLocal(localPath);
  const shardCount =
    spec.shardCount !== undefined && Number.isInteger(spec.shardCount) && spec.shardCount > 1
      ? spec.shardCount
      : 0;
  const localPartUrls =
    shardCount > 1
      ? Array.from({ length: shardCount }, (_, idx) => resolveLocal(`${localPath}.part${idx}`))
      : [];
  const hubUrl =
    spec.remoteFallback === "none"
      ? null
      : `https://huggingface.co/${spec.repoId}/resolve/${spec.revision}/${spec.onnxPath}`;
  const cacheKey = `https://slopcheck.local/models/${spec.localSlug}/${spec.sha256}/${spec.onnxPath}`;
  return { localUrl, localPartUrls, hubUrl, cacheKey };
}

/** Returns the qualitative meter position (0..100) for UI display without claiming a probability. */
export function verdictMeterPercent(score: number): number {
  if (!Number.isFinite(score)) return 50;
  return Math.round(Math.min(1, Math.max(0, score)) * 100);
}
