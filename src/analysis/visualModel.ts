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

export type VisualBackend = "webgpu" | "wasm";

export type VisualScanMode = "standard" | "printed-poster";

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
  sizeBytes: number;
  sha256: string;
  weight: number;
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
  aiScore: number;
  verdict: VisualVerdict;
  verdictLabel: string;
  summary: string;
  scanMode?: VisualScanMode;
  descreened?: boolean;
  croppedRegion?: VisualCroppedRegion;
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
  totalSizeBytes: number;
  thresholds: VisualThresholds;
  preprocessingParity: string;
  benchmarkSummary: VisualBenchmarkSummary;
  limitations: readonly string[];
};

export const VISUAL_MODEL_CACHE_NAME = "slop-check-visual-models-v1";
export const MAX_VISUAL_SCAN_BYTES = 10 * 1024 * 1024;
export const MAX_VISUAL_SCAN_PIXELS = 40_000_000;

/**
 * Empirically calibrated printed-poster ("analog hole") thresholds for
 * `commfor-lowq-2026-fp16` with a wide abstention band (0.35–0.94) to absorb
 * print halftone, paper grain, and border/typography drift.
 *
 * Provisional pending physical real-printer + real-smartphone validation.
 */
export const PRINT_POSTER_THRESHOLDS: VisualThresholds = {
  noStrongMax: 0.35,
  moderateMin: 0.94,
  strongMin: 0.965,
};

/**
 * Empirically measured synthetic print-and-recapture benchmark summary for
 * `commfor-lowq-2026-fp16` on tuned Cond C1 (rectified + selective 2D FFT notch)
 * at `@0.965` strongMin (16/18 AI recall, 1/18 non-AI FPR, 0.9475 ROC-AUC,
 * 11/18 strict 0% FPR `tprAt5Fpr`). Provisional pending physical print validation.
 */
export const PRINT_POSTER_BENCHMARK_SUMMARY: VisualBenchmarkSummary = {
  corpusSize: 36,
  aiRecall: 0.8889,
  nonAiFpr: 0.0556,
  evaluatedAt: "2026-12-24T01:14:03.780Z",
  rocAuc: 0.9475,
  tprAt5Fpr: 0.6111,
};

export const PRINT_POSTER_ANALOG_HOLE_CAVEAT =
  "Visual AI accuracy is lower on photographed prints than on original digital files — treat this as a screening clue, not proof. Print-mode thresholds are provisional pending real-printer and real-phone validation.";

export const PRINT_POSTER_LIMITATIONS: readonly string[] = [
  PRINT_POSTER_ANALOG_HOLE_CAVEAT,
  "Crisp poster borders and vector typography can raise false positives — framing the artwork interior improves reliability.",
  "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
  "No strong visual AI signal does not prove a printed poster is human-made.",
];

/**
 * Empirically validated default browser detector profile.
 * Updated from the real Chromium multi-model benchmark (`latest-benchmark.json`).
 */
export const ACTIVE_VISUAL_PROFILE: VisualDetectorProfile = {
  id: "commfor-lowq-2026-fp16",
  label: "CommunityForensics Low-Quality 2026 (ViT-Small 384 · FP16)",
  revision: "6fca3e7f4365363ee5c0fdb1a17d73917d54413d",
  license: "MIT (model card/config; OwensLab MIT base)",
  totalSizeBytes: 43_778_110,
  models: [
    {
      id: "commfor-lowq-2026-fp16",
      label: "CommunityForensics Low-Quality 2026 ViT-384 (FP16)",
      repoId: "Thermostatic/community-forensics-low-quality-detector-2026-08",
      revision: "6fca3e7f4365363ee5c0fdb1a17d73917d54413d",
      license: "MIT",
      localSlug: "commfor-lowq-2026-fp16",
      subfolder: "",
      modelFileName: "community_forensics_low_quality_fp16",
      onnxPath: "community_forensics_low_quality_fp16.onnx",
      sizeBytes: 43_778_110,
      sha256: "88ca8e90e5ab33e6e13887124614e14ba96d7c8cc9ecb21505b63cdc6549ff17",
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
        slope: 0.6352260751077209,
        intercept: -0.2643220522904507,
      },
    },
  ],
  thresholds: {
    noStrongMax: 0.35,
    moderateMin: 0.78,
    strongMin: 0.85,
  },
  preprocessingParity:
    "Exact Pillow-parity separable bicubic resize (short edge 440 -> center-crop 384x384, ImageNet normalization)",
  benchmarkSummary: {
    corpusSize: 36,
    aiRecall: 1.0,
    nonAiFpr: 0.0,
    evaluatedAt: "2026-12-23T02:56:52.345Z",
    rocAuc: 1.0,
    tprAt5Fpr: 1.0,
  },
  limitations: [
    "Visual model scores are learned pattern indicators, not calibrated probabilities or cryptographic proof of authorship.",
    "Severe downscaling (e.g., <=128px), multi-hop social-media re-encoding, small partial AI edits, or unseen future generators can reduce recall.",
    "Heavily processed photographs, digital illustrations, and screenshots can occasionally trigger false positives.",
    "No strong visual AI signal does not prove an image is human-made.",
  ],
};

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
          "Visual patterns in the straightened poster strongly match AI-generated images. Accuracy is lower on photographed prints than on original digital files — treat as a screening clue, not proof (provisional pending real-printer and real-phone validation).",
      };
    }
    if (score >= effectiveThresholds.moderateMin) {
      return {
        verdict: "moderate-ai-visual",
        verdictLabel: "Moderate visual AI pattern (poster scan)",
        summary:
          "Visual patterns in the straightened poster lean synthetic, but print dots and camera capture raise false positives. Accuracy is lower on photographed prints — treat as a screening clue, not proof (provisional pending real-printer and real-phone validation).",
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
 * Builds the same-origin self-hosted URL and the immutable pinned Hugging Face
 * Hub revision URL for a model artifact.
 */
export function buildModelUrls(
  spec: VisualModelSpec,
  origin?: string,
): { localUrl: string; hubUrl: string; cacheKey: string } {
  const localPath = `/models/${spec.localSlug}/${spec.onnxPath}`;
  const localUrl = origin ? new URL(localPath, origin).href : localPath;
  const hubUrl = `https://huggingface.co/${spec.repoId}/resolve/${spec.revision}/${spec.onnxPath}`;
  return { localUrl, hubUrl, cacheKey: hubUrl };
}

/** Returns the qualitative meter position (0..100) for UI display without claiming a probability. */
export function verdictMeterPercent(score: number): number {
  if (!Number.isFinite(score)) return 50;
  return Math.round(Math.min(1, Math.max(0, score)) * 100);
}
