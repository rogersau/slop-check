import type { ForensicContext } from "../analysis/forensicContext";
import { METADATA_RULES } from "../analysis/metadataRules";
import type { PixelForensicsMetrics } from "../analysis/pixelForensics";
import type { VisualModelResult } from "../analysis/visualModel";
import type { ImageInfo } from "../acquisition/imageInfo";
import type { Finding } from "./analysis";
import type { Headline } from "./headline";
import type { SanitisedReport } from "./report";
import type {
  FusionJpegFingerprint,
  FusionPixelMetrics,
  FusionVisualResult,
  FusionWatermarkReport,
} from "./signalFusion";

export type CompareLayerSummary = {
  watermarks?: FusionWatermarkReport | null;
  jpegFingerprint?: FusionJpegFingerprint | null;
  pixelMetrics?: PixelForensicsMetrics | FusionPixelMetrics | null;
  pixelPhase?: "deferred" | "running" | "ready" | "error";
  visualResult?: VisualModelResult | FusionVisualResult | null;
  visualStatus?: "idle" | "running" | "completed" | "cancelled" | "error";
};

export type CompareLayerSummariesMap = Record<string, CompareLayerSummary | undefined>;

export type CompareItem = {
  id: string;
  label: string;
  previewUrl: string | null;
  info: ImageInfo;
  hashSha256: string | null;
  headline: Headline;
  findings: Finding[];
  hasC2pa: boolean;
  c2paValidationState: string | null;
  forensics: ForensicContext | null;
  /** Optional L1–L4 enrichments (100% backward-compatible). */
  watermarks?: FusionWatermarkReport | null;
  pixelMetrics?: PixelForensicsMetrics | FusionPixelMetrics | null;
  visualResult?: VisualModelResult | FusionVisualResult | null;
};

export type CompareGroup =
  | "Content Credentials"
  | "Metadata"
  | "Pixel Forensics"
  | "Visual AI Scan"
  | "File";

export type CompareDiff = "kept" | "stripped" | "changed" | "added" | "absent";

export type CompareRow = {
  id: string;
  group: CompareGroup;
  label: string;
  a: string | null;
  b: string | null;
  diff: CompareDiff;
  delta?: string;
};

export type BuildComparisonOptions = {
  leftLayers?: CompareLayerSummary | null;
  rightLayers?: CompareLayerSummary | null;
  layerSummaries?: CompareLayerSummariesMap | null;
};

export type ComparisonReport = {
  identicalBytes: boolean;
  sizeDeltaPercent: number | null;
  keptCount: number;
  totalInA: number;
  takeaway: string;
  rows: CompareRow[];
};

const AI_TOOL_RE = METADATA_RULES.find((r) => r.id === "generator-tool")?.value;
const EDIT_TOOL_RE = METADATA_RULES.find((r) => r.id === "edit-tool")?.value;

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function splitSoftware(forensics: ForensicContext | null): {
  aiTool: string | null;
  editApp: string | null;
} {
  let aiTool: string | null = null;
  let editApp: string | null = null;
  for (const name of forensics?.software ?? []) {
    if (!aiTool && AI_TOOL_RE?.test(name)) aiTool = name;
    else if (!editApp && EDIT_TOOL_RE?.test(name)) editApp = name;
    else if (!editApp) editApp = name;
  }
  return { aiTool, editApp };
}

function cameraLabel(forensics: ForensicContext | null): string | null {
  const cam = forensics?.camera;
  if (!cam) return null;
  const body = [cam.make, cam.model].filter(Boolean).join(" ").trim();
  return body || null;
}

function signalDiff(a: string | null, b: string | null): CompareDiff {
  if (a === null && b === null) return "absent";
  if (a !== null && b === null) return "stripped";
  if (a === null && b !== null) return "added";
  return a === b ? "kept" : "changed";
}

function comparisonDiffNoStrip(a: string | null, b: string | null): CompareDiff {
  if (a === null && b === null) return "absent";
  if (a === null && b !== null) return "added";
  if (a !== null && b === null) return "changed";
  return a === b ? "kept" : "changed";
}

function pctDelta(a: number, b: number, unit: string): string | undefined {
  if (a <= 0 || a === b) return undefined;
  const pct = Math.round(((b - a) / a) * 100);
  if (pct === 0) return undefined;
  const sign = pct > 0 ? "+" : "−";
  return `${sign}${Math.abs(pct)}% ${unit}`;
}

export function formatWatermarkSummary(
  watermarks?: FusionWatermarkReport | null,
  findings?: readonly Finding[],
): string | null {
  const labels: string[] = [];
  const seen = new Set<string>();

  for (const hit of watermarks?.hits ?? []) {
    const entry = `${hit.label} (${hit.confidence})`;
    if (!seen.has(entry)) {
      seen.add(entry);
      labels.push(entry);
    }
  }

  for (const finding of findings ?? []) {
    if (finding.kind !== "watermark" || finding.detection !== "detected") continue;
    const entry = finding.issuer
      ? `${finding.issuer} (${finding.technique})`
      : `Watermark (${finding.technique})`;
    if (!seen.has(entry)) {
      seen.add(entry);
      labels.push(entry);
    }
  }

  return labels.length > 0 ? labels.join("; ") : null;
}

export function formatJpegFingerprintShort(
  fp: FusionJpegFingerprint | null | undefined,
): string | null {
  if (!fp) return null;
  const parts: string[] = [];
  if (fp.estimatedQuality !== null) parts.push(`~Q${fp.estimatedQuality}`);
  if (fp.subsampling && fp.subsampling !== "unknown") parts.push(fp.subsampling);
  parts.push(fp.matchesStandardAnnexK ? "Standard tables" : "Custom tables");
  if (fp.doubleCompressionSuspected) parts.push("re-saved?");
  return parts.join(" · ");
}

function hasFullPixelMetrics(
  metrics: PixelForensicsMetrics | FusionPixelMetrics | null | undefined,
): metrics is PixelForensicsMetrics {
  return Boolean(metrics && "ela" in metrics && "noise" in metrics && "fft" in metrics);
}

function formatOverallPixel(
  metrics: PixelForensicsMetrics | FusionPixelMetrics | null | undefined,
  phase?: CompareLayerSummary["pixelPhase"],
): string | null {
  if (metrics) {
    if (metrics.overallAnomalyLevel === "notable") return "Notable anomalies";
    if (metrics.overallAnomalyLevel === "mild") return "Mild variations";
    return "Typical";
  }
  if (phase === "running") return "Running…";
  if (phase === "deferred") return "Paused (large image)";
  if (phase === "error") return "Error";
  return null;
}

function statusWord(status: "elevated" | "typical" | "inconclusive"): string {
  if (status === "elevated") return "Flagged";
  if (status === "typical") return "Normal";
  return "Unclear";
}

function formatPixelIndicator(
  metrics: PixelForensicsMetrics | FusionPixelMetrics | null | undefined,
  ids: readonly string[],
): string | null {
  if (!metrics) return null;
  const matched = metrics.indicators.filter((ind) => ids.includes(ind.id));
  if (matched.length === 0) return null;
  const elevated = matched.find((ind) => ind.status === "elevated");
  const primary = elevated ?? matched.find((ind) => ind.status === "typical") ?? matched[0]!;
  let text = statusWord(primary.status);

  if (hasFullPixelMetrics(metrics)) {
    if (primary.id === "ela-splice") {
      text = `${text} (${metrics.ela.regionVarianceRatio.toFixed(1)}×)`;
    } else if (primary.id === "noise-inconsistency") {
      text = `${text} (${metrics.noise.varianceRatio.toFixed(1)}×)`;
    } else if (primary.id === "fft-periodic" || primary.id === "fft-rolloff") {
      text = `${text} (${metrics.fft.periodicSpikeRatio.toFixed(1)}× peak)`;
    } else if (primary.id === "cfa-demosaic") {
      text = metrics.cfa.applicable
        ? `${text} (${metrics.cfa.bayerScore.toFixed(2)})`
        : "Not applicable";
    }
  }

  return text;
}

function formatCaptureMedium(
  metrics: PixelForensicsMetrics | FusionPixelMetrics | null | undefined,
): string | null {
  if (!metrics) return null;
  const parts: string[] = [];
  if (metrics.recapture && metrics.recapture.likelihoodTier !== "none") {
    if (metrics.recapture.surfaceClassification === "likely-print") {
      parts.push("Photo of print");
    } else if (metrics.recapture.surfaceClassification === "likely-screen") {
      parts.push("Photo of screen");
    } else {
      parts.push("Possible print/screen photo");
    }
  }
  if (metrics.screenshotCrop?.detected) {
    parts.push("Phone screenshot framing");
  }
  return parts.length > 0 ? parts.join("; ") : null;
}

function formatVisualVerdict(
  result: VisualModelResult | FusionVisualResult | null | undefined,
  status?: CompareLayerSummary["visualStatus"],
): string | null {
  if (result) return result.verdictLabel;
  if (status === "running") return "Running…";
  if (status === "error") return "Error";
  if (status === "cancelled") return "Cancelled";
  return null;
}

function formatVisualMode(
  result: VisualModelResult | FusionVisualResult | null | undefined,
): string | null {
  if (!result) return null;
  const parts: string[] = [];
  parts.push(result.scanTier === "deep" ? "Deep Scan" : "Standard");
  if (result.scanMode === "printed-poster") parts.push("Printed poster");
  if (result.croppedRegion) parts.push("Cropped screenshot");
  return parts.join(" · ");
}

function resolveItemLayers(
  item: CompareItem,
  explicit: CompareLayerSummary | null | undefined,
  map: CompareLayerSummariesMap | null | undefined,
): CompareLayerSummary {
  const fromMap = map?.[item.id];
  return {
    watermarks: explicit?.watermarks ?? fromMap?.watermarks ?? item.watermarks ?? null,
    jpegFingerprint:
      explicit?.jpegFingerprint ??
      fromMap?.jpegFingerprint ??
      item.forensics?.jpegFingerprint ??
      null,
    pixelMetrics: explicit?.pixelMetrics ?? fromMap?.pixelMetrics ?? item.pixelMetrics ?? null,
    pixelPhase: explicit?.pixelPhase ?? fromMap?.pixelPhase,
    visualResult: explicit?.visualResult ?? fromMap?.visualResult ?? item.visualResult ?? null,
    visualStatus: explicit?.visualStatus ?? fromMap?.visualStatus,
  };
}

export function buildComparisonRows(
  left: CompareItem,
  right: CompareItem,
  options: BuildComparisonOptions = {},
): CompareRow[] {
  const identicalBytes =
    left.hashSha256 !== null && right.hashSha256 !== null && left.hashSha256 === right.hashSha256;

  const leftLayers = resolveItemLayers(left, options.leftLayers, options.layerSummaries);
  const rightLayers = resolveItemLayers(right, options.rightLayers, options.layerSummaries);

  const leftC2pa = left.hasC2pa ? "Present" : null;
  const rightC2pa = right.hasC2pa ? "Present" : null;
  const leftTrust = left.hasC2pa ? (left.c2paValidationState ?? "Unverified") : null;
  const rightTrust = right.hasC2pa ? (right.c2paValidationState ?? "Unverified") : null;
  const leftWatermarks = formatWatermarkSummary(leftLayers.watermarks, left.findings);
  const rightWatermarks = formatWatermarkSummary(rightLayers.watermarks, right.findings);

  const leftIptc = left.forensics?.digitalSourceType?.label ?? null;
  const rightIptc = right.forensics?.digitalSourceType?.label ?? null;
  const leftSw = splitSoftware(left.forensics);
  const rightSw = splitSoftware(right.forensics);
  const leftCam = cameraLabel(left.forensics);
  const rightCam = cameraLabel(right.forensics);
  const leftLens = left.forensics?.camera?.lens ?? null;
  const rightLens = right.forensics?.camera?.lens ?? null;
  const leftDate = left.forensics?.camera?.capturedAt ?? null;
  const rightDate = right.forensics?.camera?.capturedAt ?? null;
  const leftGps = left.forensics?.privacy.hasGps ? "Present (withheld)" : null;
  const rightGps = right.forensics?.privacy.hasGps ? "Present (withheld)" : null;
  const leftPrompt =
    (left.forensics?.privacy.redactedFieldCount ?? 0) > 0 ? "Present (withheld)" : null;
  const rightPrompt =
    (right.forensics?.privacy.redactedFieldCount ?? 0) > 0 ? "Present (withheld)" : null;

  const leftDims = `${left.info.width} × ${left.info.height}`;
  const rightDims = `${right.info.width} × ${right.info.height}`;
  const leftFmt = left.info.format.toUpperCase();
  const rightFmt = right.info.format.toUpperCase();
  const leftProfile = left.forensics?.colorProfile ?? null;
  const rightProfile = right.forensics?.colorProfile ?? null;

  const leftJpegFp = leftLayers.jpegFingerprint ?? null;
  const rightJpegFp = rightLayers.jpegFingerprint ?? null;
  const leftJpegText = formatJpegFingerprintShort(leftJpegFp);
  const rightJpegText = formatJpegFingerprintShort(rightJpegFp);
  let jpegDelta: string | undefined;
  if (
    leftJpegFp?.estimatedQuality !== null &&
    leftJpegFp?.estimatedQuality !== undefined &&
    rightJpegFp?.estimatedQuality !== null &&
    rightJpegFp?.estimatedQuality !== undefined &&
    leftJpegFp.estimatedQuality !== rightJpegFp.estimatedQuality
  ) {
    const dq = rightJpegFp.estimatedQuality - leftJpegFp.estimatedQuality;
    jpegDelta = `${dq > 0 ? "+" : "−"}${Math.abs(dq)} Q`;
  } else if (leftJpegText && !rightJpegText && right.info.format !== "jpeg") {
    jpegDelta = `Re-encoded as ${rightFmt}`;
  } else if (!leftJpegText && rightJpegText && left.info.format !== "jpeg") {
    jpegDelta = `Re-encoded from ${leftFmt}`;
  }

  const rows: CompareRow[] = [
    // Layer 1: Content Credentials & Watermarks
    {
      id: "c2pa-manifest",
      group: "Content Credentials",
      label: "C2PA manifest",
      a: leftC2pa,
      b: rightC2pa,
      diff: signalDiff(leftC2pa, rightC2pa),
    },
    {
      id: "c2pa-trust",
      group: "Content Credentials",
      label: "Verification state",
      a: leftTrust,
      b: rightTrust,
      diff: signalDiff(leftTrust, rightTrust),
    },
    {
      id: "watermarks",
      group: "Content Credentials",
      label: "Watermarks (open / provider)",
      a: leftWatermarks,
      b: rightWatermarks,
      diff: signalDiff(leftWatermarks, rightWatermarks),
    },
    // Layer 2: Metadata
    {
      id: "iptc-dst",
      group: "Metadata",
      label: "IPTC DigitalSourceType",
      a: leftIptc,
      b: rightIptc,
      diff: signalDiff(leftIptc, rightIptc),
    },
    {
      id: "ai-tool",
      group: "Metadata",
      label: "AI tool named",
      a: leftSw.aiTool,
      b: rightSw.aiTool,
      diff: signalDiff(leftSw.aiTool, rightSw.aiTool),
    },
    {
      id: "edit-app",
      group: "Metadata",
      label: "Software / editing app",
      a: leftSw.editApp,
      b: rightSw.editApp,
      diff: signalDiff(leftSw.editApp, rightSw.editApp),
    },
    {
      id: "camera",
      group: "Metadata",
      label: "Camera (Make / Model)",
      a: leftCam,
      b: rightCam,
      diff: signalDiff(leftCam, rightCam),
    },
    {
      id: "lens",
      group: "Metadata",
      label: "Lens",
      a: leftLens,
      b: rightLens,
      diff: signalDiff(leftLens, rightLens),
    },
    {
      id: "captured",
      group: "Metadata",
      label: "Capture date",
      a: leftDate,
      b: rightDate,
      diff: signalDiff(leftDate, rightDate),
    },
    {
      id: "gps",
      group: "Metadata",
      label: "GPS tags",
      a: leftGps,
      b: rightGps,
      diff: signalDiff(leftGps, rightGps),
    },
    {
      id: "prompt",
      group: "Metadata",
      label: "Prompt / parameter text",
      a: leftPrompt,
      b: rightPrompt,
      diff: signalDiff(leftPrompt, rightPrompt),
    },
  ];

  // Layer 3: Pixel Forensics (included when either side has L3 data or phase)
  const hasPixelInfo = Boolean(
    leftLayers.pixelMetrics ||
    rightLayers.pixelMetrics ||
    leftLayers.pixelPhase ||
    rightLayers.pixelPhase,
  );
  if (hasPixelInfo) {
    const leftOverall = formatOverallPixel(leftLayers.pixelMetrics, leftLayers.pixelPhase);
    const rightOverall = formatOverallPixel(rightLayers.pixelMetrics, rightLayers.pixelPhase);
    const leftEla = formatPixelIndicator(leftLayers.pixelMetrics, ["ela-splice"]);
    const rightEla = formatPixelIndicator(rightLayers.pixelMetrics, ["ela-splice"]);
    const leftNoise = formatPixelIndicator(leftLayers.pixelMetrics, ["noise-inconsistency"]);
    const rightNoise = formatPixelIndicator(rightLayers.pixelMetrics, ["noise-inconsistency"]);
    const leftFft = formatPixelIndicator(leftLayers.pixelMetrics, ["fft-periodic", "fft-rolloff"]);
    const rightFft = formatPixelIndicator(rightLayers.pixelMetrics, [
      "fft-periodic",
      "fft-rolloff",
    ]);
    const leftCfa = formatPixelIndicator(leftLayers.pixelMetrics, ["cfa-demosaic"]);
    const rightCfa = formatPixelIndicator(rightLayers.pixelMetrics, ["cfa-demosaic"]);
    const leftCapture = formatCaptureMedium(leftLayers.pixelMetrics);
    const rightCapture = formatCaptureMedium(rightLayers.pixelMetrics);

    rows.push(
      {
        id: "pixel-overall",
        group: "Pixel Forensics",
        label: "Pixel forensics overall",
        a: leftOverall,
        b: rightOverall,
        diff: comparisonDiffNoStrip(leftOverall, rightOverall),
      },
      {
        id: "pixel-ela",
        group: "Pixel Forensics",
        label: "Compression check (ELA)",
        a: leftEla,
        b: rightEla,
        diff: comparisonDiffNoStrip(leftEla, rightEla),
      },
      {
        id: "pixel-noise",
        group: "Pixel Forensics",
        label: "Grain consistency (Noise)",
        a: leftNoise,
        b: rightNoise,
        diff: comparisonDiffNoStrip(leftNoise, rightNoise),
      },
      {
        id: "pixel-fft",
        group: "Pixel Forensics",
        label: "Grid & sharpness (2D FFT)",
        a: leftFft,
        b: rightFft,
        diff: comparisonDiffNoStrip(leftFft, rightFft),
      },
      {
        id: "pixel-cfa",
        group: "Pixel Forensics",
        label: "Camera sensor (Bayer CFA)",
        a: leftCfa,
        b: rightCfa,
        diff: comparisonDiffNoStrip(leftCfa, rightCfa),
      },
    );

    if (leftCapture || rightCapture) {
      rows.push({
        id: "pixel-capture-context",
        group: "Pixel Forensics",
        label: "Capture medium clues",
        a: leftCapture,
        b: rightCapture,
        diff: comparisonDiffNoStrip(leftCapture, rightCapture),
      });
    }
  }

  // Layer 4: Visual AI Scan (included when either side has L4 data or status)
  const hasVisualInfo = Boolean(
    leftLayers.visualResult ||
    rightLayers.visualResult ||
    (leftLayers.visualStatus && leftLayers.visualStatus !== "idle") ||
    (rightLayers.visualStatus && rightLayers.visualStatus !== "idle"),
  );
  if (hasVisualInfo) {
    const leftVerdict = formatVisualVerdict(leftLayers.visualResult, leftLayers.visualStatus);
    const rightVerdict = formatVisualVerdict(rightLayers.visualResult, rightLayers.visualStatus);
    const leftScore =
      leftLayers.visualResult && Number.isFinite(leftLayers.visualResult.aiScore)
        ? leftLayers.visualResult.aiScore
        : null;
    const rightScore =
      rightLayers.visualResult && Number.isFinite(rightLayers.visualResult.aiScore)
        ? rightLayers.visualResult.aiScore
        : null;
    const leftScoreText = leftScore !== null ? leftScore.toFixed(3) : null;
    const rightScoreText = rightScore !== null ? rightScore.toFixed(3) : null;
    let scoreDelta: string | undefined;
    if (leftScore !== null && rightScore !== null) {
      const diffScore = rightScore - leftScore;
      if (Math.abs(diffScore) >= 0.001) {
        scoreDelta = `${diffScore > 0 ? "+" : "−"}${Math.abs(diffScore).toFixed(3)}`;
      }
    } else if (leftScore !== null && rightScore === null) {
      scoreDelta = "Not run on B";
    } else if (leftScore === null && rightScore !== null) {
      scoreDelta = "Not run on A";
    }

    const leftMode = formatVisualMode(leftLayers.visualResult);
    const rightMode = formatVisualMode(rightLayers.visualResult);

    rows.push(
      {
        id: "visual-verdict",
        group: "Visual AI Scan",
        label: "Visual AI verdict",
        a: leftVerdict ?? "Not run",
        b: rightVerdict ?? "Not run",
        diff: comparisonDiffNoStrip(leftVerdict, rightVerdict),
      },
      {
        id: "visual-score",
        group: "Visual AI Scan",
        label: "Visual score (heuristic, 0–1)",
        a: leftScoreText,
        b: rightScoreText,
        diff: comparisonDiffNoStrip(leftScoreText, rightScoreText),
        delta: scoreDelta,
      },
      {
        id: "visual-mode",
        group: "Visual AI Scan",
        label: "Visual scan mode",
        a: leftMode,
        b: rightMode,
        diff: comparisonDiffNoStrip(leftMode, rightMode),
      },
    );
  }

  // File & Container
  rows.push({
    id: "format",
    group: "File",
    label: "Format",
    a: leftFmt,
    b: rightFmt,
    diff: leftFmt === rightFmt ? "kept" : "changed",
  });

  if (leftJpegText !== null || rightJpegText !== null) {
    rows.push({
      id: "jpeg-fingerprint",
      group: "File",
      label: "JPEG fingerprint",
      a: leftJpegText,
      b: rightJpegText,
      diff: comparisonDiffNoStrip(leftJpegText, rightJpegText),
      delta: jpegDelta,
    });
  }

  rows.push(
    {
      id: "icc",
      group: "File",
      label: "ICC colour profile",
      a: leftProfile,
      b: rightProfile,
      diff: signalDiff(leftProfile, rightProfile),
    },
    {
      id: "dimensions",
      group: "File",
      label: "Dimensions",
      a: leftDims,
      b: rightDims,
      diff: leftDims === rightDims ? "kept" : "changed",
      delta: pctDelta(
        left.info.width * left.info.height,
        right.info.width * right.info.height,
        "px",
      ),
    },
    {
      id: "size",
      group: "File",
      label: "File size",
      a: fmtBytes(left.info.bytes),
      b: fmtBytes(right.info.bytes),
      diff: left.info.bytes === right.info.bytes ? "kept" : "changed",
      delta: pctDelta(left.info.bytes, right.info.bytes, "bytes"),
    },
    {
      id: "sha256",
      group: "File",
      label: "SHA-256 bytes",
      a: left.hashSha256 ? `${left.hashSha256.slice(0, 12)}…` : null,
      b: right.hashSha256 ? `${right.hashSha256.slice(0, 12)}…` : null,
      diff: identicalBytes ? "kept" : "absent",
      delta: identicalBytes ? "Identical file" : "Different bytes",
    },
  );

  return rows;
}

export function buildComparison(
  left: CompareItem,
  right: CompareItem,
  options: BuildComparisonOptions = {},
): ComparisonReport {
  const identicalBytes =
    left.hashSha256 !== null && right.hashSha256 !== null && left.hashSha256 === right.hashSha256;
  const sizeDeltaPercent =
    left.info.bytes > 0
      ? Math.round(((right.info.bytes - left.info.bytes) / left.info.bytes) * 100)
      : null;

  const rows = buildComparisonRows(left, right, options);

  const leftDims = `${left.info.width} × ${left.info.height}`;
  const rightDims = `${right.info.width} × ${right.info.height}`;
  const leftFmt = left.info.format.toUpperCase();
  const rightFmt = right.info.format.toUpperCase();

  // Only count L1 provenance & L2 metadata survival for the stripped-signals takeaway.
  const signalRows = rows.filter(
    (r) => r.group === "Content Credentials" || r.group === "Metadata",
  );
  const totalInA = signalRows.filter((r) => r.a !== null).length;
  const keptCount = signalRows.filter((r) => r.a !== null && r.diff === "kept").length;
  const strippedLabels = signalRows
    .filter((r) => r.diff === "stripped")
    .map((r) => r.label.toLowerCase());

  let takeaway: string;
  if (identicalBytes) {
    takeaway = "Identical file — both specimens have the exact same SHA-256 fingerprint.";
  } else if (strippedLabels.length > 0) {
    const sizeText =
      sizeDeltaPercent !== null && sizeDeltaPercent < -5
        ? `is ${Math.abs(sizeDeltaPercent)}% smaller and `
        : "";
    takeaway = `B kept ${keptCount} of ${totalInA} provenance signals found in A. Copy B ${sizeText}stripped ${strippedLabels.join(", ")} — consistent with a re-encoded, messaging or screenshot copy.`;
  } else if (leftDims !== rightDims || leftFmt !== rightFmt) {
    takeaway =
      "The two files differ in dimensions or encoding, which indicates re-exporting or resizing.";
  } else {
    takeaway = "The two files contain different bytes with matching provenance fields.";
  }

  return { identicalBytes, sizeDeltaPercent, keptCount, totalInA, takeaway, rows };
}

/** Markdown summary card — omits filename, source URL, GPS coordinates and raw prompt text. */
export function buildMarkdownSummary(
  report: SanitisedReport,
  forensics: ForensicContext | null = null,
): string {
  const lines: string[] = [
    `### Slop Check — ${report.headline.title}`,
    "",
    `> ${report.headline.detail}`,
    "",
  ];
  if (report.evidence) {
    lines.push(`- **Evidence strength:** ${report.evidence.label}`);
  }
  if (report.image) {
    lines.push(
      `- **File:** ${report.image.format.toUpperCase()} · ${report.image.width} × ${report.image.height} px · ${fmtBytes(report.image.bytes)}`,
    );
  }
  if (forensics?.digitalSourceType) {
    lines.push(`- **IPTC DigitalSourceType:** ${forensics.digitalSourceType.label}`);
  }
  if (forensics?.software.length) {
    lines.push(`- **Named software/tool (unverified):** ${forensics.software.join(", ")}`);
  }
  if (forensics?.camera) {
    const cam = [forensics.camera.make, forensics.camera.model, forensics.camera.lens]
      .filter(Boolean)
      .join(" · ");
    if (cam) lines.push(`- **Camera EXIF (unverified):** ${cam}`);
  }
  if (forensics?.privacy.hasGps) {
    lines.push("- **Privacy note:** GPS location tags present in file (coordinates omitted)");
  }
  if (report.coverage.completed.length > 0) {
    lines.push(`- **Checks run:** ${report.coverage.completed.join(", ")}`);
  }
  lines.push("", `_${report.caveats[0] ?? ""}_`);
  return lines.join("\n");
}
