/**
 * Pure, allowlisted batch summary builder + formula-safe CSV and JSON export helpers.
 *
 * Privacy guarantee: filenames, source URLs, raw GPS coordinates, and prompt text
 * are strictly omitted by default. Every CSV cell neutralizes spreadsheet formula
 * prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`).
 */
import type { ForensicContext } from "../analysis/forensicContext";
import type { PixelForensicsMetrics } from "../analysis/pixelForensics";
import type { VisualModelResult } from "../analysis/visualModel";
import type { Finding } from "./analysis";
import {
  formatJpegFingerprintShort,
  formatWatermarkSummary,
  type CompareItem,
  type CompareLayerSummary,
} from "./compare";
import { NEGATIVE_CAVEAT, type HeadlineKind } from "./headline";
import { APP_VERSION } from "./report";
import type {
  FusionJpegFingerprint,
  FusionPixelMetrics,
  FusionVisualResult,
  FusionWatermarkReport,
} from "./signalFusion";

export const BATCH_EXPORT_SCHEMA_VERSION = 1;

export const BATCH_PRIVACY_NOTICE =
  "Filenames, source URLs, raw GPS coordinates, and prompt text are omitted by default.";

export type BatchVerdictOverride = {
  kind: HeadlineKind;
  title?: string;
};

export type BatchQueueItemLike = {
  id: string;
  status: "checking" | "done" | "error";
  kind?: HeadlineKind;
  title?: string;
};

export type BatchExportItemInput = {
  index: number;
  status: "checking" | "done" | "error";
  headlineKind?: HeadlineKind | null;
  headlineTitle?: string | null;
  format?: string | null;
  width?: number | null;
  height?: number | null;
  bytes?: number | null;
  sha256?: string | null;
  hasC2pa?: boolean | null;
  c2paValidationState?: string | null;
  watermarks?: FusionWatermarkReport | null;
  jpegFingerprint?: FusionJpegFingerprint | null;
  findings?: readonly Finding[];
  forensics?: ForensicContext | null;
  pixelMetrics?: PixelForensicsMetrics | FusionPixelMetrics | null;
  visualResult?: VisualModelResult | FusionVisualResult | null;
};

export type SanitisedBatchRow = {
  itemIndex: number;
  specimen: string;
  status: "checking" | "done" | "error";
  verdictKind: HeadlineKind | "unknown";
  verdict: string;
  format: string | null;
  dimensions: string | null;
  bytes: number | null;
  sha256: string | null;
  c2paStatus: string;
  watermarkStatus: string;
  metadataClues: string;
  hasGpsTags: boolean | null;
  hasRedactedPrompts: boolean | null;
  jpegFingerprint: string | null;
  pixelForensics: string;
  visualAiVerdict: string;
  visualAiScore: number | null;
};

export type SanitisedBatchCounts = {
  aiProvenance: number;
  aiRelated: number;
  credentials: number;
  unverifiedCredentials: number;
  noSignals: number;
  review: number;
  incompleteOrError: number;
  checking: number;
};

export type SanitisedBatchSummary = {
  schemaVersion: number;
  appVersion: string;
  exportedAt: string;
  totalCount: number;
  counts: SanitisedBatchCounts;
  privacyNotice: string;
  caveat: string;
  items: SanitisedBatchRow[];
};

const CSV_FORMULA_PREFIX_RE = /^[=+\-@\t\r]/;
const CSV_LEADING_WS_FORMULA_RE = /^[ \t\r\n]+[=+\-@]/;

export const BATCH_CSV_HEADERS: readonly string[] = [
  "Specimen",
  "Status",
  "Verdict",
  "Verdict Kind",
  "Format",
  "Dimensions",
  "Bytes",
  "SHA-256",
  "C2PA",
  "Watermarks",
  "Metadata Clues (Unverified)",
  "GPS Tags Present",
  "Prompt Text Present",
  "JPEG Fingerprint",
  "Pixel Forensics",
  "Visual AI Verdict",
  "Visual AI Score (Heuristic)",
  "Caveat",
];

function stripLineBreaks(text: string): string {
  return text.replace(/[\r\n]+/g, " ").trim();
}

function formatC2paCell(input: BatchExportItemInput): string {
  if (input.status === "checking") return "Checking";
  if (input.status === "error") return "Error";
  if (input.hasC2pa === true) {
    return input.c2paValidationState ? stripLineBreaks(input.c2paValidationState) : "Present";
  }
  if (input.hasC2pa === false) return "None";
  return "Unknown";
}

function formatWatermarkCell(input: BatchExportItemInput): string {
  if (input.status === "checking") return "Checking";
  if (input.status === "error") return "Error";
  const hitSummary = formatWatermarkSummary(input.watermarks, input.findings);
  if (hitSummary) return stripLineBreaks(hitSummary);
  if (input.watermarks && input.watermarks.checked.length > 0) return "None found";
  return "Not checked";
}

function formatMetadataCluesCell(forensics: ForensicContext | null | undefined): string {
  if (!forensics) return "";
  const parts: string[] = [];
  if (forensics.digitalSourceType?.label) {
    parts.push(stripLineBreaks(forensics.digitalSourceType.label));
  }
  for (const sw of forensics.software) {
    const cleaned = stripLineBreaks(sw);
    if (cleaned) parts.push(cleaned);
  }
  if (forensics.camera) {
    const cam = [forensics.camera.make, forensics.camera.model]
      .filter((v): v is string => Boolean(v && v.trim()))
      .map(stripLineBreaks)
      .join(" ");
    if (cam) parts.push(`Camera: ${cam}`);
  }
  return parts.join("; ");
}

function formatPixelForensicsCell(
  metrics: PixelForensicsMetrics | FusionPixelMetrics | null | undefined,
): string {
  if (!metrics) return "Not run";
  const elevated = metrics.indicators
    .filter((ind) => ind.status === "elevated")
    .map((ind) => stripLineBreaks(ind.label));
  if (metrics.overallAnomalyLevel === "notable") {
    return elevated.length > 0 ? `Notable anomalies (${elevated.join(", ")})` : "Notable anomalies";
  }
  if (metrics.overallAnomalyLevel === "mild") {
    return elevated.length > 0 ? `Mild variations (${elevated.join(", ")})` : "Mild variations";
  }
  return "Typical";
}

function formatVerdictText(input: BatchExportItemInput): string {
  if (input.status === "checking") return "Checking";
  if (input.status === "error") return "Check failed";
  if (input.headlineTitle && input.headlineTitle.trim().length > 0) {
    return stripLineBreaks(input.headlineTitle);
  }
  return "Checked";
}

export function compareItemToBatchInput(
  item: CompareItem,
  index: number,
  layers?: CompareLayerSummary | null,
  verdictOverride?: BatchVerdictOverride | null,
): BatchExportItemInput {
  return {
    index,
    status: "done",
    headlineKind: verdictOverride?.kind ?? item.headline.kind,
    headlineTitle: verdictOverride?.title ?? item.headline.title,
    format: item.info.format,
    width: item.info.width,
    height: item.info.height,
    bytes: item.info.bytes,
    sha256: item.hashSha256,
    hasC2pa: item.hasC2pa,
    c2paValidationState: item.c2paValidationState,
    watermarks: layers?.watermarks ?? item.watermarks ?? null,
    jpegFingerprint: layers?.jpegFingerprint ?? item.forensics?.jpegFingerprint ?? null,
    findings: item.findings,
    forensics: item.forensics,
    pixelMetrics: layers?.pixelMetrics ?? item.pixelMetrics ?? null,
    visualResult: layers?.visualResult ?? item.visualResult ?? null,
  };
}

export function queueItemToBatchInput(
  item: BatchQueueItemLike,
  index: number,
  verdictOverride?: BatchVerdictOverride | null,
): BatchExportItemInput {
  return {
    index,
    status: item.status,
    headlineKind: item.status === "done" ? (verdictOverride?.kind ?? item.kind ?? null) : null,
    headlineTitle:
      item.status === "done"
        ? (verdictOverride?.title ?? item.title ?? "Checked")
        : item.status === "checking"
          ? "Checking"
          : "Check failed",
  };
}

/**
 * Builds a strictly sanitised batch summary from an explicit field allowlist.
 * Filenames, source URLs, raw GPS coordinates, and prompts are never copied.
 */
export function buildBatchExportSummary(
  inputs: readonly BatchExportItemInput[],
  options: { exportedAt?: Date } = {},
): SanitisedBatchSummary {
  const counts: SanitisedBatchCounts = {
    aiProvenance: 0,
    aiRelated: 0,
    credentials: 0,
    unverifiedCredentials: 0,
    noSignals: 0,
    review: 0,
    incompleteOrError: 0,
    checking: 0,
  };

  const items: SanitisedBatchRow[] = inputs.map((input, idx) => {
    const itemIndex = Number.isInteger(input.index) && input.index > 0 ? input.index : idx + 1;
    const verdictKind: HeadlineKind | "unknown" =
      input.status === "done" && input.headlineKind ? input.headlineKind : "unknown";

    if (input.status === "checking") {
      counts.checking += 1;
    } else if (input.status === "error") {
      counts.incompleteOrError += 1;
    } else {
      switch (verdictKind) {
        case "ai-provenance":
          counts.aiProvenance += 1;
          break;
        case "ai-related":
          counts.aiRelated += 1;
          break;
        case "credentials":
          counts.credentials += 1;
          break;
        case "unverified-credentials":
          counts.unverifiedCredentials += 1;
          break;
        case "no-signals":
          counts.noSignals += 1;
          break;
        case "review":
          counts.review += 1;
          break;
        default:
          counts.incompleteOrError += 1;
          break;
      }
    }

    const format = input.format ? stripLineBreaks(input.format).toUpperCase() : null;
    const dimensions =
      typeof input.width === "number" &&
      typeof input.height === "number" &&
      input.width > 0 &&
      input.height > 0
        ? `${input.width}x${input.height}`
        : null;
    const bytes =
      typeof input.bytes === "number" && Number.isFinite(input.bytes) && input.bytes >= 0
        ? Math.round(input.bytes)
        : null;
    const sha256 =
      typeof input.sha256 === "string" && /^[0-9a-f]{64}$/i.test(input.sha256.trim())
        ? input.sha256.trim().toLowerCase()
        : null;

    const jpegFingerprint = formatJpegFingerprintShort(
      input.jpegFingerprint ?? input.forensics?.jpegFingerprint ?? null,
    );
    const visualScore =
      input.visualResult && Number.isFinite(input.visualResult.aiScore)
        ? Number(Math.min(1, Math.max(0, input.visualResult.aiScore)).toFixed(3))
        : null;

    return {
      itemIndex,
      specimen: `Image ${itemIndex}`,
      status: input.status,
      verdictKind,
      verdict: formatVerdictText(input),
      format,
      dimensions,
      bytes,
      sha256,
      c2paStatus: formatC2paCell(input),
      watermarkStatus: formatWatermarkCell(input),
      metadataClues: formatMetadataCluesCell(input.forensics),
      hasGpsTags: input.forensics ? input.forensics.privacy.hasGps : null,
      hasRedactedPrompts: input.forensics ? input.forensics.privacy.redactedFieldCount > 0 : null,
      jpegFingerprint,
      pixelForensics: formatPixelForensicsCell(input.pixelMetrics),
      visualAiVerdict: input.visualResult
        ? stripLineBreaks(input.visualResult.verdictLabel)
        : "Not run",
      visualAiScore: visualScore,
    };
  });

  return {
    schemaVersion: BATCH_EXPORT_SCHEMA_VERSION,
    appVersion: APP_VERSION,
    exportedAt: (options.exportedAt ?? new Date()).toISOString(),
    totalCount: items.length,
    counts,
    privacyNotice: BATCH_PRIVACY_NOTICE,
    caveat: NEGATIVE_CAVEAT,
    items,
  };
}

/**
 * Escapes a single CSV value using RFC 4180 quoting and neutralizes spreadsheet
 * formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`).
 */
export function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return "";
  let str: string;
  if (typeof value === "boolean") {
    str = value ? "true" : "false";
  } else if (typeof value === "number") {
    str = Number.isFinite(value) ? String(value) : "";
  } else {
    str = value;
  }

  if (CSV_FORMULA_PREFIX_RE.test(str) || CSV_LEADING_WS_FORMULA_RE.test(str)) {
    str = `'${str}`;
  }

  if (/[",\r\n]/.test(str)) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

export function serializeBatchCsv(summary: SanitisedBatchSummary): string {
  const lines: string[] = [BATCH_CSV_HEADERS.map(escapeCsvCell).join(",")];
  for (const row of summary.items) {
    const cells = [
      row.specimen,
      row.status,
      row.verdict,
      row.verdictKind,
      row.format ?? "",
      row.dimensions ?? "",
      row.bytes ?? "",
      row.sha256 ?? "",
      row.c2paStatus,
      row.watermarkStatus,
      row.metadataClues,
      row.hasGpsTags === null ? "" : row.hasGpsTags ? "Yes (coordinates omitted)" : "No",
      row.hasRedactedPrompts === null ? "" : row.hasRedactedPrompts ? "Yes (omitted)" : "No",
      row.jpegFingerprint ?? "",
      row.pixelForensics,
      row.visualAiVerdict,
      row.visualAiScore !== null ? row.visualAiScore.toFixed(3) : "",
      summary.caveat,
    ];
    lines.push(cells.map(escapeCsvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function serializeBatchJson(summary: SanitisedBatchSummary): string {
  return `${JSON.stringify(summary, null, 2)}\n`;
}

function triggerBrowserDownload(content: string, mimeType: string, filename: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1_000);
}

export function downloadBatchCsv(
  summary: SanitisedBatchSummary,
  filename = "slop-check-batch-summary.csv",
): void {
  triggerBrowserDownload(serializeBatchCsv(summary), "text/csv;charset=utf-8", filename);
}

export function downloadBatchJson(
  summary: SanitisedBatchSummary,
  filename = "slop-check-batch-summary.json",
): void {
  triggerBrowserDownload(serializeBatchJson(summary), "application/json", filename);
}
