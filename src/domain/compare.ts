import type { ForensicContext } from "../analysis/forensicContext";
import { METADATA_RULES } from "../analysis/metadataRules";
import type { ImageInfo } from "../acquisition/imageInfo";
import type { Finding } from "./analysis";
import type { Headline } from "./headline";
import type { SanitisedReport } from "./report";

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
};

export type CompareGroup = "Content Credentials" | "Metadata" | "File";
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

function pctDelta(a: number, b: number, unit: string): string | undefined {
  if (a <= 0 || a === b) return undefined;
  const pct = Math.round(((b - a) / a) * 100);
  if (pct === 0) return undefined;
  const sign = pct > 0 ? "+" : "−";
  return `${sign}${Math.abs(pct)}% ${unit}`;
}

export function buildComparison(left: CompareItem, right: CompareItem): ComparisonReport {
  const identicalBytes =
    left.hashSha256 !== null && right.hashSha256 !== null && left.hashSha256 === right.hashSha256;
  const sizeDeltaPercent =
    left.info.bytes > 0
      ? Math.round(((right.info.bytes - left.info.bytes) / left.info.bytes) * 100)
      : null;

  const leftC2pa = left.hasC2pa ? "Present" : null;
  const rightC2pa = right.hasC2pa ? "Present" : null;
  const leftTrust = left.hasC2pa ? (left.c2paValidationState ?? "Unverified") : null;
  const rightTrust = right.hasC2pa ? (right.c2paValidationState ?? "Unverified") : null;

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

  const rows: CompareRow[] = [
    // Content Credentials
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
    // Metadata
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
    // File
    {
      id: "format",
      group: "File",
      label: "Format",
      a: leftFmt,
      b: rightFmt,
      diff: leftFmt === rightFmt ? "kept" : "changed",
    },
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
  ];

  const signalRows = rows.filter((r) => r.group !== "File");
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
    `### Image Provenance — ${report.headline.title}`,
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
