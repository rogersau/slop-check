import type { Finding } from "./analysis";
import { NEGATIVE_CAVEAT, type CheckOutcome } from "./headline";

export type FusionWatermarkHit = {
  technique: string;
  label: string;
  confidence: "strong" | "moderate";
  bitAccuracy?: number;
  matchedPayload?: string;
  summary: string;
  aiRelated: boolean;
};

export type FusionWatermarkReport = {
  checked: readonly string[];
  hits: readonly FusionWatermarkHit[];
};

export type FusionJpegFingerprint = {
  estimatedQuality: number | null;
  subsampling: string;
  matchesStandardAnnexK: boolean;
  encoderHint: string;
  doubleCompressionSuspected: boolean;
  notes: readonly string[];
};

export type FusionPixelIndicator = {
  id: string;
  label: string;
  status: "elevated" | "typical" | "inconclusive";
  score: number;
  summary: string;
};

export type FusionRecaptureContext = {
  likelihoodTier: "none" | "possible-print-or-screen" | "likely-print-recapture";
  surfaceClassification: "none" | "likely-print" | "likely-screen" | "ambiguous-print-or-screen";
  summary: string;
  screenVsPrintNote: string;
};

export type FusionScreenshotContext = {
  detected: boolean;
  layoutKind: "none" | "letterbox" | "social-feed" | "mixed-chrome";
  removedAreaFraction: number;
  summary: string;
};

export type FusionPixelMetrics = {
  overallAnomalyLevel: "none" | "mild" | "notable";
  indicators: readonly FusionPixelIndicator[];
  /** Optional embedded print/screen recapture context attached by the forensics worker. */
  recapture?: FusionRecaptureContext | null;
  /** Optional phone screenshot UI/letterbox capture context attached by the forensics worker. */
  screenshotCrop?: FusionScreenshotContext | null;
};

export type FusionVisualBenchmarkSummary = {
  corpusSize: number;
  aiRecall: number;
  nonAiFpr: number;
};

export type FusionVisualScanMode = "standard" | "printed-poster";

export type FusionVisualCroppedRegion = {
  source: "auto-screenshot" | "manual-screenshot";
  croppedWidth: number;
  croppedHeight: number;
  originalWidth: number;
  originalHeight: number;
};

export type FusionVisualMultiCrop = {
  viewCount: number;
  patchCount: number;
  globalScore: number;
  nativeMedianScore: number;
  nativeMaxScore: number;
  localizedPeak?: {
    score: number;
    rect: { x: number; y: number; width: number; height: number };
  };
};

export type FusionVisualResult = {
  modelId: string;
  modelLabel: string;
  backend: "webgpu" | "wasm";
  scanTier?: "standard" | "deep";
  aiScore: number;
  verdict: "strong-ai-visual" | "moderate-ai-visual" | "inconclusive" | "no-strong-ai-visual";
  verdictLabel: string;
  summary: string;
  scanMode?: FusionVisualScanMode;
  descreened?: boolean;
  croppedRegion?: FusionVisualCroppedRegion;
  multiCrop?: FusionVisualMultiCrop;
  benchmarkSummary?: FusionVisualBenchmarkSummary;
};

export type SignalFusionInput = {
  outcomes: readonly CheckOutcome[];
  watermarks?: FusionWatermarkReport | null;
  jpegFingerprint?: FusionJpegFingerprint | null;
  pixelMetrics?: FusionPixelMetrics | null;
  /** Optional print/screen recapture capture context (never an AI-generation trigger). */
  recapture?: FusionRecaptureContext | null;
  /** Optional phone screenshot capture context (never an AI-generation trigger). */
  screenshotContext?: FusionScreenshotContext | null;
  visualResult?: FusionVisualResult | null;
  /** Optional visual scan mode override (defaults to `visualResult?.scanMode ?? "standard"`). */
  visualScanMode?: FusionVisualScanMode;
  /** Optional explicit errors from optional/async layers so failures never look clean. */
  watermarkError?: string | null;
  pixelError?: string | null;
  visualError?: string | null;
};

export type SignalFusionTier =
  | "verified-ai"
  | "strong-ai-signals"
  | "possible-ai-signals"
  | "verified-camera"
  | "conflicting"
  | "incomplete"
  | "no-signals";

export type FusionLayerId =
  | "provenance-watermarks"
  | "metadata-container"
  | "pixel-forensics"
  | "visual-model";

export type FusionLayerStatus =
  | "ai-verified"
  | "ai-clue"
  | "authentic-signal"
  | "anomaly"
  | "clean"
  | "not-run"
  | "inconclusive"
  | "error";

export type FusionDetailTone = "flagged" | "ok" | "muted" | "info";

export type FusionDetailRow = {
  /** Plain-English check name (e.g. "Grain consistency"). */
  label: string;
  /** Optional short technical tag (e.g. "Noise", "ELA", "WebGPU"). */
  tech?: string;
  /** Short status badge (e.g. "Flagged", "Normal", "Unclear", "0.997"). */
  status: string;
  /** Visual emphasis tone so flagged items stand out immediately. */
  tone: FusionDetailTone;
  /** One crisp plain-English takeaway. */
  note: string;
};

export type FusionLayerSummary = {
  id: FusionLayerId;
  title: string;
  status: FusionLayerStatus;
  badge: string;
  summary: string;
  details: string[];
  detailRows: FusionDetailRow[];
  caveat: string;
};

export type SignalFusionSummary = {
  tier: SignalFusionTier;
  title: string;
  subtitle: string;
  strengthLabel: string;
  caveat: string;
  layers: [FusionLayerSummary, FusionLayerSummary, FusionLayerSummary, FusionLayerSummary];
};

const LAYER_TITLES: Record<FusionLayerId, string> = {
  "provenance-watermarks": "Digital Signature & Watermarks",
  "metadata-container": "File Info & Metadata",
  "pixel-forensics": "Pixel Forensics",
  "visual-model": "Visual AI Model",
};

const PROVENANCE_CAVEAT =
  "C2PA verifies the signer, not whether the scene is real. Open watermarks can be stripped.";

const METADATA_CAVEAT =
  "Metadata and JPEG tables are editable clues, not proof, and social apps often strip them.";

const PIXEL_CAVEAT =
  "Pixel forensics highlight editing, splicing, or upsampling. Resizing and filters can also trigger them.";

const PIXEL_RECAPTURE_CAVEAT =
  "Recapture cues describe the capture medium (a photo of a print or screen), never whether the artwork is AI-generated. Halftone dots and poster-on-wall edges can elevate pixel checks.";

const PIXEL_SCREENSHOT_CAVEAT =
  "Phone screenshots strip digital history and add flat app bars or crisp UI text that can elevate compression, grain, and sharpness checks without indicating AI generation.";

const VISUAL_CAVEAT =
  "Visual AI models produce heuristic scores with nonzero false positives and never override C2PA.";

const VISUAL_POSTER_CAVEAT =
  "Visual AI accuracy is substantially lower on photographed prints than on original digital files — heuristic screening clue only, and never overrides C2PA.";

function isStealthTechnique(technique: string): boolean {
  return /stealth/i.test(technique);
}

function formatRateAsPercent(value: number): string {
  if (!Number.isFinite(value)) return "unknown";
  const pct = value >= 0 && value <= 1 ? value * 100 : value;
  const clamped = Math.max(0, Math.min(100, pct));
  return `${clamped.toFixed(1)}%`;
}

function formatList(items: readonly string[]): string {
  if (items.length === 0) return "";
  if (items.length === 1) return items[0] ?? "";
  if (items.length === 2) return `${items[0]} and ${items[1]}`;
  return `${items.slice(0, -1).join(", ")}, and ${items[items.length - 1]}`;
}

function unrunLayerNote(layers: readonly FusionLayerSummary[]): string {
  const unrun = layers.filter((layer) => layer.status === "not-run").map((layer) => layer.title);
  if (unrun.length === 0) return "";
  return ` Unchecked: ${formatList(unrun)}.`;
}

function describeFinding(finding: Finding): string {
  const parts: string[] = [];
  if (finding.fieldPath) parts.push(finding.fieldPath);
  else parts.push(finding.technique);
  if (finding.issuer) parts.push(`issuer: ${finding.issuer}`);
  if (finding.model) parts.push(`model: ${finding.model}`);
  const prefix = parts.join(" · ");
  return finding.summary ? `${prefix} — ${finding.summary}` : prefix;
}

type ExtractedSignals = {
  completedOutcomes: CheckOutcome[];
  pendingOutcomes: CheckOutcome[];
  errorOutcomes: CheckOutcome[];
  trustedAiC2pa: Finding[];
  trustedAiGen: Finding[];
  trustedAiEdit: Finding[];
  trustedAiIngredient: Finding[];
  vendorWatermarks: Finding[];
  trustedCaptureC2pa: Finding[];
  trustedNonAiC2pa: Finding[];
  untrustedAiC2pa: Finding[];
  untrustedNonAiC2pa: Finding[];
  invalidOrIncompleteC2pa: Finding[];
  strongOpenWatermarks: FusionWatermarkHit[];
  moderateOpenWatermarks: FusionWatermarkHit[];
  stealthWatermarks: FusionWatermarkHit[];
  otherWatermarks: FusionWatermarkHit[];
  aiMetadataFindings: Finding[];
  nonAiMetadataFindings: Finding[];
  incompleteMetadataFindings: Finding[];
  remoteStatisticalFindings: Finding[];
  c2paOutcome: CheckOutcome | undefined;
  metadataOutcome: CheckOutcome | undefined;
  remoteOutcomes: CheckOutcome[];
};

function extractSignals(input: SignalFusionInput): ExtractedSignals {
  const outcomes = input.outcomes;
  const completedOutcomes = outcomes.filter((o) => o.status === "completed");
  const pendingOutcomes = outcomes.filter((o) => o.status === "running" || o.status === "queued");
  const errorOutcomes = outcomes.filter((o) => o.status === "error" || o.status === "cancelled");
  const completedFindings = completedOutcomes.flatMap((o) => o.findings);

  const c2paFindings = completedFindings.filter((f) => f.kind === "c2pa");
  const watermarkFindings = completedFindings.filter((f) => f.kind === "watermark");
  const metadataFindings = completedFindings.filter((f) => f.kind === "metadata");

  const trustedAiC2pa = c2paFindings.filter(
    (f) => f.aiRelated && f.detection === "detected" && f.validation === "trusted",
  );
  const trustedAiGen = trustedAiC2pa.filter((f) => f.scope === "generation");
  const trustedAiEdit = trustedAiC2pa.filter((f) => f.scope === "edit");
  const trustedAiIngredient = trustedAiC2pa.filter((f) => f.scope === "ingredient");

  const vendorWatermarks = watermarkFindings.filter(
    (f) => f.aiRelated && f.detection === "detected" && f.validation === "not_applicable",
  );

  const trustedCaptureC2pa = c2paFindings.filter(
    (f) => f.detection === "detected" && f.scope === "capture" && f.validation === "trusted",
  );
  const trustedNonAiC2pa = c2paFindings.filter(
    (f) => f.detection !== "not_detected" && f.validation === "trusted" && !f.aiRelated,
  );
  const untrustedAiC2pa = c2paFindings.filter(
    (f) => f.aiRelated && f.detection === "detected" && f.validation === "valid_untrusted",
  );
  const untrustedNonAiC2pa = c2paFindings.filter(
    (f) => f.detection !== "not_detected" && f.validation === "valid_untrusted" && !f.aiRelated,
  );
  const invalidOrIncompleteC2pa = c2paFindings.filter(
    (f) =>
      f.detection !== "not_detected" &&
      (f.validation === "invalid" || f.validation === "incomplete"),
  );

  const localHits = input.watermarks?.hits ?? [];
  const aiLocalHits = localHits.filter((h) => h.aiRelated);
  const stealthWatermarks = aiLocalHits.filter((h) => isStealthTechnique(h.technique));
  const openSignalHits = aiLocalHits.filter((h) => !isStealthTechnique(h.technique));
  const strongOpenWatermarks = openSignalHits.filter((h) => h.confidence === "strong");
  const moderateOpenWatermarks = openSignalHits.filter((h) => h.confidence === "moderate");
  const otherWatermarks = localHits.filter((h) => !h.aiRelated);

  const aiMetadataFindings = metadataFindings.filter(
    (f) =>
      f.aiRelated &&
      f.detection === "detected" &&
      f.validation !== "invalid" &&
      f.validation !== "incomplete",
  );
  const nonAiMetadataFindings = metadataFindings.filter(
    (f) => !f.aiRelated && f.detection === "detected",
  );
  const incompleteMetadataFindings = metadataFindings.filter(
    (f) => f.detection === "inconclusive" || f.validation === "incomplete",
  );
  const remoteStatisticalFindings = completedFindings.filter(
    (f) => f.kind === "unknown" && f.technique === "google-verify-ai",
  );

  const c2paOutcome = outcomes.find(
    (o) => o.checkerId === "local-c2pa" || o.findings.some((f) => f.kind === "c2pa"),
  );
  const metadataOutcome = outcomes.find(
    (o) => o.checkerId === "local-metadata" || o.findings.some((f) => f.kind === "metadata"),
  );
  const remoteOutcomes = outcomes.filter(
    (o) => o.checkerId !== "local-c2pa" && o.checkerId !== "local-metadata",
  );

  return {
    completedOutcomes,
    pendingOutcomes,
    errorOutcomes,
    trustedAiC2pa,
    trustedAiGen,
    trustedAiEdit,
    trustedAiIngredient,
    vendorWatermarks,
    trustedCaptureC2pa,
    trustedNonAiC2pa,
    untrustedAiC2pa,
    untrustedNonAiC2pa,
    invalidOrIncompleteC2pa,
    strongOpenWatermarks,
    moderateOpenWatermarks,
    stealthWatermarks,
    otherWatermarks,
    aiMetadataFindings,
    nonAiMetadataFindings,
    incompleteMetadataFindings,
    remoteStatisticalFindings,
    c2paOutcome,
    metadataOutcome,
    remoteOutcomes,
  };
}

const PIXEL_FRIENDLY_NAMES: Record<string, { label: string; tech: string }> = {
  "ela-splice": { label: "Compression check", tech: "ELA" },
  "noise-inconsistency": { label: "Grain consistency", tech: "Noise" },
  "fft-periodic": { label: "Grid artifacts", tech: "2D FFT" },
  "fft-rolloff": { label: "Detail sharpness", tech: "Roll-off" },
  "cfa-demosaic": { label: "Camera sensor", tech: "Bayer" },
};

function pixelRowMeta(ind: FusionPixelIndicator): { label: string; tech?: string } {
  const known = PIXEL_FRIENDLY_NAMES[ind.id];
  if (known) return known;
  return { label: ind.label };
}

function friendlyPixelIndicatorName(ind: FusionPixelIndicator): string {
  const known = PIXEL_FRIENDLY_NAMES[ind.id];
  if (known) return known.label.toLowerCase();
  const stripped = ind.label.replace(/\s*\([^)]*\)\s*/g, "").trim();
  return (stripped || ind.label).toLowerCase();
}

function pixelStatusMeta(status: FusionPixelIndicator["status"]): {
  label: string;
  tone: FusionDetailTone;
  order: number;
} {
  if (status === "elevated") return { label: "Flagged", tone: "flagged", order: 0 };
  if (status === "typical") return { label: "Normal", tone: "ok", order: 1 };
  return { label: "Unclear", tone: "muted", order: 2 };
}

function formatModelShortName(modelLabel: string): string {
  return modelLabel.replace(/\s*\([^)]*\)\s*/g, "").trim() || modelLabel;
}

function buildProvenanceLayer(input: SignalFusionInput, s: ExtractedSignals): FusionLayerSummary {
  const details: string[] = [];
  const detailRows: FusionDetailRow[] = [];

  for (const f of s.trustedAiC2pa) {
    details.push(`Trusted C2PA AI (${f.scope}): ${describeFinding(f)}`);
    detailRows.push({
      label: `Content Credentials (${f.scope})`,
      tech: "C2PA",
      status: "Verified AI",
      tone: "flagged",
      note: f.issuer ? `Signed by ${f.issuer} — ${f.summary}` : f.summary,
    });
  }
  for (const f of s.vendorWatermarks) {
    details.push(`Vendor watermark: ${describeFinding(f)}`);
    detailRows.push({
      label: "Provider watermark",
      tech: f.technique,
      status: "Found",
      tone: "flagged",
      note: f.issuer ? `${f.issuer} — ${f.summary}` : f.summary,
    });
  }
  for (const f of s.trustedCaptureC2pa) {
    details.push(`Trusted camera capture: ${describeFinding(f)}`);
    detailRows.push({
      label: "Camera capture record",
      tech: "C2PA",
      status: "Verified",
      tone: "ok",
      note: f.issuer ? `Signed by ${f.issuer}` : f.summary,
    });
  }
  for (const f of s.trustedNonAiC2pa) {
    if (f.scope !== "capture") {
      details.push(`Trusted record (${f.scope}): ${describeFinding(f)}`);
      detailRows.push({
        label: `Content Credentials (${f.scope})`,
        tech: "C2PA",
        status: "Verified",
        tone: "ok",
        note: f.issuer ? `Signed by ${f.issuer}` : f.summary,
      });
    }
  }
  for (const f of s.untrustedAiC2pa) {
    details.push(`Untrusted C2PA AI claim: ${describeFinding(f)}`);
    detailRows.push({
      label: "Signed AI claim",
      tech: "C2PA",
      status: "Untrusted",
      tone: "flagged",
      note: f.issuer ? `Signer "${f.issuer}" is not in the trust list.` : f.summary,
    });
  }
  for (const f of s.untrustedNonAiC2pa) {
    details.push(`Untrusted C2PA claim: ${describeFinding(f)}`);
    detailRows.push({
      label: "Signed record",
      tech: "C2PA",
      status: "Untrusted",
      tone: "muted",
      note: f.issuer ? `Signer "${f.issuer}" is not in the trust list.` : f.summary,
    });
  }
  for (const f of s.invalidOrIncompleteC2pa) {
    details.push(`Unverified C2PA record (${f.validation}): ${describeFinding(f)}`);
    detailRows.push({
      label: "Content Credentials",
      tech: "C2PA",
      status: f.validation === "invalid" ? "Failed" : "Incomplete",
      tone: "flagged",
      note: f.summary,
    });
  }

  for (const hit of [
    ...s.strongOpenWatermarks,
    ...s.moderateOpenWatermarks,
    ...s.stealthWatermarks,
    ...s.otherWatermarks,
  ]) {
    const bitInfo =
      typeof hit.bitAccuracy === "number" && Number.isFinite(hit.bitAccuracy)
        ? ` · bit match ${formatRateAsPercent(hit.bitAccuracy)}`
        : "";
    const payloadInfo = hit.matchedPayload ? ` · payload "${hit.matchedPayload}"` : "";
    details.push(
      `${hit.label} (${hit.technique}, ${hit.confidence}${bitInfo}${payloadInfo}): ${hit.summary}`,
    );
    detailRows.push({
      label: hit.label,
      tech: hit.technique,
      status: hit.confidence === "strong" ? "Found" : "Possible",
      tone: hit.aiRelated ? "flagged" : "info",
      note: `${hit.summary}${bitInfo}`,
    });
  }

  if (input.watermarks) {
    if (input.watermarks.hits.length === 0 && input.watermarks.checked.length > 0) {
      details.push(
        `Local watermark decoders checked (${input.watermarks.checked.join(", ")}): no hits.`,
      );
      detailRows.push({
        label: "Open & stealth watermarks",
        tech: input.watermarks.checked.join(" · "),
        status: "None",
        tone: "muted",
        note: "Checked locally — no embedded watermark matched.",
      });
    } else if (input.watermarks.checked.length > 0) {
      details.push(`Local watermark decoders checked: ${input.watermarks.checked.join(", ")}.`);
    }
  }
  if (input.watermarkError) {
    details.push(`Local watermark decoder error: ${input.watermarkError}`);
    detailRows.push({
      label: "Open watermarks",
      status: "Error",
      tone: "flagged",
      note: input.watermarkError,
    });
  }

  if (s.c2paOutcome?.status === "error") {
    details.push(`C2PA check error: ${s.c2paOutcome.reasonCode ?? "failed to complete"}.`);
    detailRows.push({
      label: "Content Credentials",
      tech: "C2PA",
      status: "Error",
      tone: "flagged",
      note: s.c2paOutcome.reasonCode ?? "Failed to complete.",
    });
  } else if (
    s.c2paOutcome?.status === "completed" &&
    s.trustedAiC2pa.length === 0 &&
    s.trustedCaptureC2pa.length === 0 &&
    s.trustedNonAiC2pa.length === 0 &&
    s.untrustedAiC2pa.length === 0 &&
    s.untrustedNonAiC2pa.length === 0 &&
    s.invalidOrIncompleteC2pa.length === 0
  ) {
    if (s.c2paOutcome.findings.length === 0) {
      details.push("Local C2PA verification completed: no embedded Content Credentials found.");
    }
    detailRows.push({
      label: "Content Credentials",
      tech: "C2PA",
      status: "None",
      tone: "muted",
      note: "No embedded signed record in this file.",
    });
  }

  for (const remote of s.remoteOutcomes) {
    if (remote.status === "unavailable") {
      details.push(`${remote.label}: unavailable (${remote.reasonCode ?? "not configured"}).`);
      detailRows.push({
        label: remote.label,
        tech: "Remote",
        status: "Off",
        tone: "muted",
        note: remote.reasonCode ?? "Not enabled in this version.",
      });
    } else if (remote.status === "skipped") {
      details.push(`${remote.label}: not run (requires per-scan opt-in).`);
      detailRows.push({
        label: remote.label,
        tech: "Remote",
        status: "Not run",
        tone: "muted",
        note: "Requires opt-in below.",
      });
    } else if (remote.status === "error" || remote.status === "cancelled") {
      details.push(`${remote.label}: ${remote.status} (${remote.reasonCode ?? "failed"}).`);
      detailRows.push({
        label: remote.label,
        tech: "Remote",
        status: remote.status === "cancelled" ? "Cancelled" : "Error",
        tone: "flagged",
        note: remote.reasonCode ?? "Check did not complete.",
      });
    } else if (remote.status === "completed" && remote.findings.length === 0) {
      details.push(`${remote.label}: completed with no provenance detections.`);
      detailRows.push({
        label: remote.label,
        tech: "Remote",
        status: "None",
        tone: "ok",
        note: "No provider provenance signals found.",
      });
    }
  }

  const hasDirectProvenanceConflict =
    s.trustedCaptureC2pa.length > 0 && (s.trustedAiGen.length > 0 || s.vendorWatermarks.length > 0);

  let status: FusionLayerStatus;
  let badge: string;
  let summary: string;

  if (hasDirectProvenanceConflict) {
    status = "anomaly";
    badge = "Conflicting";
    summary = "Trusted camera capture conflicts with an AI generation or watermark record.";
  } else if (s.trustedAiC2pa.length > 0 || s.vendorWatermarks.length > 0) {
    status = "ai-verified";
    badge = "Verified AI";
    if (s.trustedAiGen.length > 0) {
      summary = "Trusted Content Credential declares AI generation.";
    } else if (s.trustedAiEdit.length > 0) {
      summary =
        s.trustedCaptureC2pa.length > 0
          ? "Trusted record shows AI edits on a camera photo."
          : "Trusted Content Credential declares AI editing.";
    } else if (s.trustedAiIngredient.length > 0) {
      summary = "Trusted record lists an AI source ingredient.";
    } else if (s.vendorWatermarks.length > 0) {
      summary = "Provider detected its AI watermark.";
    } else {
      summary = "Trusted Content Credential notes AI involvement.";
    }
  } else if (s.strongOpenWatermarks.length > 0) {
    status = "ai-clue";
    badge = "Open watermark found";
    const labels = s.strongOpenWatermarks.map((h) => h.label);
    summary = `Open AI watermark detected (${formatList(labels)}). Not a verified signature.`;
  } else if (
    s.stealthWatermarks.length > 0 ||
    s.moderateOpenWatermarks.length > 0 ||
    s.untrustedAiC2pa.length > 0
  ) {
    status = "ai-clue";
    if (s.untrustedAiC2pa.length > 0) {
      badge = "Untrusted AI claim";
      summary = "Signed AI credential found, but signer isn't trusted.";
    } else if (s.stealthWatermarks.length > 0) {
      badge = "Stealth watermark";
      summary = "Hidden stealth PNG parameters found (editable clue).";
    } else {
      badge = "Open watermark clue";
      summary = "Moderate open-source watermark match (not verified provenance).";
    }
  } else if (s.trustedCaptureC2pa.length > 0) {
    status = "authentic-signal";
    badge = "Verified camera";
    summary = "Trusted Content Credential for camera capture.";
  } else if (s.trustedNonAiC2pa.length > 0) {
    status = "authentic-signal";
    badge = "Verified record";
    summary = "Trusted Content Credential with non-AI history.";
  } else if (s.invalidOrIncompleteC2pa.length > 0) {
    status = "inconclusive";
    badge = "Unverified";
    summary = "Content Credentials present, but validation failed.";
  } else if (s.untrustedNonAiC2pa.length > 0) {
    status = "inconclusive";
    badge = "Signer unverified";
    summary = "Signed record found, but signer isn't in the trust list.";
  } else if (
    s.c2paOutcome?.status === "error" ||
    s.c2paOutcome?.status === "cancelled" ||
    Boolean(input.watermarkError)
  ) {
    status = "error";
    badge = "Failed";
    summary =
      s.c2paOutcome?.reasonCode ?? input.watermarkError ?? "Provenance check didn't finish.";
  } else if (
    (s.c2paOutcome === undefined ||
      s.c2paOutcome.status === "running" ||
      s.c2paOutcome.status === "queued" ||
      s.c2paOutcome.status === "skipped") &&
    !input.watermarks
  ) {
    status = "not-run";
    badge =
      s.c2paOutcome?.status === "running" || s.c2paOutcome?.status === "queued"
        ? "Running…"
        : "Not run";
    summary = "Not checked yet.";
  } else {
    status = "clean";
    badge = "None found";
    summary = "No Content Credentials or watermarks found.";
  }

  if (details.length === 0) {
    details.push("No provenance assertions or watermark matches recorded.");
  }
  if (detailRows.length === 0) {
    detailRows.push({
      label: "Digital signature & watermarks",
      status: status === "not-run" ? "Pending" : "None",
      tone: "muted",
      note: summary,
    });
  }

  return {
    id: "provenance-watermarks",
    title: LAYER_TITLES["provenance-watermarks"],
    status,
    badge,
    summary,
    details,
    detailRows,
    caveat: PROVENANCE_CAVEAT,
  };
}

function buildMetadataLayer(input: SignalFusionInput, s: ExtractedSignals): FusionLayerSummary {
  const details: string[] = [];
  const detailRows: FusionDetailRow[] = [];

  for (const f of s.aiMetadataFindings) {
    details.push(`Unsigned AI metadata: ${describeFinding(f)}`);
    detailRows.push({
      label: "AI tag found",
      tech: f.fieldPath ?? f.technique,
      status: "Flagged",
      tone: "flagged",
      note: f.summary,
    });
  }
  for (const f of s.nonAiMetadataFindings) {
    details.push(`Non-AI file detail: ${describeFinding(f)}`);
    detailRows.push({
      label: "File tag",
      tech: f.fieldPath ?? f.technique,
      status: "Info",
      tone: "info",
      note: f.summary,
    });
  }
  for (const f of s.incompleteMetadataFindings) {
    details.push(`Partial metadata coverage: ${f.summary}`);
    detailRows.push({
      label: "Metadata coverage",
      status: "Partial",
      tone: "muted",
      note: f.summary,
    });
  }

  const fp = input.jpegFingerprint;
  if (fp) {
    const qText = fp.estimatedQuality !== null ? `Q≈${fp.estimatedQuality}` : "unknown quality";
    const annexText = fp.matchesStandardAnnexK
      ? "standard Annex-K tables"
      : "custom quantization tables";
    details.push(
      `JPEG fingerprint: ${qText}, subsampling ${fp.subsampling}, ${annexText}, encoder hint "${fp.encoderHint}".`,
    );
    detailRows.push({
      label: "JPEG encoder",
      tech: `${qText} · ${fp.subsampling}`,
      status: fp.doubleCompressionSuspected ? "Re-saved" : "Info",
      tone: fp.doubleCompressionSuspected ? "flagged" : "info",
      note: fp.doubleCompressionSuspected
        ? `Double compression suspected (${annexText}).`
        : `${fp.matchesStandardAnnexK ? "Standard software" : "Custom camera/app"} quantization tables.`,
    });
    if (fp.doubleCompressionSuspected) {
      details.push(
        "Double JPEG compression suspected (indicates re-saving or re-encoding; does not by itself prove AI).",
      );
    }
    for (const note of fp.notes) {
      details.push(`Container note: ${note}`);
    }
  }

  if (s.metadataOutcome?.status === "error" || s.metadataOutcome?.status === "cancelled") {
    details.push(`Metadata check error: ${s.metadataOutcome.reasonCode ?? "failed to complete"}.`);
    detailRows.push({
      label: "Metadata parser",
      status: "Error",
      tone: "flagged",
      note: s.metadataOutcome.reasonCode ?? "Could not inspect file metadata.",
    });
  }

  let status: FusionLayerStatus;
  let badge: string;
  let summary: string;

  if (s.aiMetadataFindings.length > 0) {
    status = "ai-clue";
    badge = "AI metadata";
    summary =
      s.aiMetadataFindings.length === 1
        ? `Unsigned AI tag (${s.aiMetadataFindings[0]?.fieldPath ?? s.aiMetadataFindings[0]?.technique}). Editable clue.`
        : `${s.aiMetadataFindings.length} unsigned AI tags found. Editable clues.`;
  } else if (s.metadataOutcome?.status === "error" || s.metadataOutcome?.status === "cancelled") {
    status = "error";
    badge = "Failed";
    summary = s.metadataOutcome.reasonCode ?? "Metadata check failed.";
  } else if (s.incompleteMetadataFindings.length > 0) {
    status = "inconclusive";
    badge = "Partial";
    summary = "Some metadata exceeded size limits.";
  } else if (fp?.doubleCompressionSuspected) {
    status = "anomaly";
    badge = "Re-encoded JPEG";
    summary = "No AI tags; JPEG tables suggest re-saving.";
  } else if (s.metadataOutcome?.status === "completed" || fp != null) {
    status = "clean";
    badge = s.nonAiMetadataFindings.length > 0 ? "Non-AI tags" : "No AI tags";
    summary =
      s.nonAiMetadataFindings.length > 0
        ? "Editing or camera tags found; no AI fields."
        : "No AI tags in EXIF, XMP, IPTC, or PNG.";
  } else {
    status = "not-run";
    badge =
      s.metadataOutcome?.status === "running" || s.metadataOutcome?.status === "queued"
        ? "Running…"
        : "Not run";
    summary = "Not checked yet.";
  }

  if (details.length === 0) {
    details.push("No EXIF, XMP, IPTC, PNG text, or JPEG container anomalies recorded.");
  }
  if (detailRows.length === 0) {
    detailRows.push({
      label: "Embedded headers",
      tech: "EXIF · XMP · IPTC · PNG",
      status: status === "not-run" ? "Pending" : "None",
      tone: "muted",
      note: "No AI generator fields found.",
    });
  }

  return {
    id: "metadata-container",
    title: LAYER_TITLES["metadata-container"],
    status,
    badge,
    summary,
    details,
    detailRows,
    caveat: METADATA_CAVEAT,
  };
}

function buildRecaptureDetailRow(recapture: FusionRecaptureContext): FusionDetailRow | null {
  if (recapture.likelihoodTier === "none") return null;

  if (recapture.likelihoodTier === "likely-print-recapture") {
    return {
      label: "Capture medium",
      tech: "Print recapture",
      status: "Likely print",
      tone: "info",
      note: "Photo of a printed surface (analog hole). Printing strips digital credentials and watermarks; halftone dots and poster-on-wall contrast can elevate pixel checks.",
    };
  }

  const isScreen = recapture.surfaceClassification === "likely-screen";
  const isPrint = recapture.surfaceClassification === "likely-print";
  return {
    label: "Capture medium",
    tech: isScreen ? "Screen recapture" : isPrint ? "Print recapture" : "Recapture",
    status: isScreen ? "Possible screen" : isPrint ? "Possible print" : "Print / screen",
    tone: "info",
    note: recapture.screenVsPrintNote || recapture.summary,
  };
}

function buildScreenshotDetailRow(screenshot: FusionScreenshotContext): FusionDetailRow | null {
  if (!screenshot.detected) return null;
  const trimmedPct = Math.round(Math.max(0, Math.min(1, screenshot.removedAreaFraction)) * 100);
  return {
    label: "Capture medium",
    tech: screenshot.layoutKind === "letterbox" ? "Letterbox" : "Phone screenshot",
    status: trimmedPct > 0 ? `${trimmedPct}% UI bars` : "Screenshot",
    tone: "info",
    note: "Phone screenshot UI/letterbox bars detected. Screenshots strip history tags and can elevate compression, grain, and sharpness checks.",
  };
}

function buildPixelLayer(
  input: SignalFusionInput,
  recapture: FusionRecaptureContext | null,
  screenshotContext: FusionScreenshotContext | null,
  suppressPixelAnomalyForPrintContext: boolean,
  suppressPixelAnomalyForScreenshot: boolean,
): FusionLayerSummary {
  const hasRecaptureSignal = recapture !== null && recapture.likelihoodTier !== "none";
  const hasScreenshotSignal = Boolean(screenshotContext?.detected);
  const suppressPixelAnomaly =
    suppressPixelAnomalyForPrintContext || suppressPixelAnomalyForScreenshot;
  const recaptureRow = recapture ? buildRecaptureDetailRow(recapture) : null;
  const screenshotRow =
    !recaptureRow && screenshotContext ? buildScreenshotDetailRow(screenshotContext) : null;
  const pixelCaveat = hasRecaptureSignal
    ? PIXEL_RECAPTURE_CAVEAT
    : hasScreenshotSignal
      ? PIXEL_SCREENSHOT_CAVEAT
      : PIXEL_CAVEAT;

  if (input.pixelError) {
    return {
      id: "pixel-forensics",
      title: LAYER_TITLES["pixel-forensics"],
      status: "error",
      badge: "Analysis failed",
      summary: `Pixel and frequency analysis failed: ${input.pixelError}`,
      details: [`Worker error: ${input.pixelError}`],
      detailRows: [
        {
          label: "Pixel worker",
          status: "Error",
          tone: "flagged",
          note: input.pixelError,
        },
      ],
      caveat: pixelCaveat,
    };
  }

  const metrics = input.pixelMetrics;
  if (!metrics) {
    const details = ["Runs locally on a decoded copy without altering original bytes."];
    const detailRows: FusionDetailRow[] = [];
    if (recaptureRow && recapture) {
      detailRows.push(recaptureRow);
      details.unshift(
        `Capture context (${recapture.likelihoodTier}, ${recapture.surfaceClassification}): ${recapture.summary}`,
        `Screen vs. print: ${recapture.screenVsPrintNote}`,
      );
    } else if (screenshotRow && screenshotContext) {
      detailRows.push(screenshotRow);
      details.unshift(`Capture context (phone screenshot): ${screenshotContext.summary}`);
    }
    detailRows.push({
      label: "Local pixel checks",
      tech: "ELA · Noise · 2D FFT · Bayer",
      status: "Not run",
      tone: "muted",
      note: "Runs locally on a decoded copy without altering original bytes.",
    });
    return {
      id: "pixel-forensics",
      title: LAYER_TITLES["pixel-forensics"],
      status: "not-run",
      badge: "Not run",
      summary: "ELA, noise, FFT, and Bayer checks haven't run yet.",
      details,
      detailRows,
      caveat: pixelCaveat,
    };
  }

  const elevated = metrics.indicators.filter((ind) => ind.status === "elevated");
  const allInconclusive =
    metrics.indicators.length > 0 &&
    metrics.indicators.every((ind) => ind.status === "inconclusive");

  const details = metrics.indicators.map(
    (ind) => `${ind.label} (${ind.status}, index ${ind.score.toFixed(2)}): ${ind.summary}`,
  );
  if (details.length === 0) {
    details.push(`Overall pixel anomaly level: ${metrics.overallAnomalyLevel}.`);
  }
  if (hasRecaptureSignal && recapture) {
    details.unshift(
      `Capture context (${recapture.likelihoodTier}, ${recapture.surfaceClassification}): ${recapture.summary}`,
      `Screen vs. print: ${recapture.screenVsPrintNote}`,
    );
  } else if (hasScreenshotSignal && screenshotContext) {
    details.unshift(`Capture context (phone screenshot): ${screenshotContext.summary}`);
  }

  // Sort flagged checks first so users see what actually triggered immediately
  const indicatorRows: FusionDetailRow[] = [...metrics.indicators]
    .sort((a, b) => pixelStatusMeta(a.status).order - pixelStatusMeta(b.status).order)
    .map((ind) => {
      const meta = pixelRowMeta(ind);
      const st = pixelStatusMeta(ind.status);
      return {
        label: meta.label,
        tech: meta.tech,
        status: st.label,
        tone: st.tone,
        note: ind.summary,
      };
    });

  const detailRows: FusionDetailRow[] = [];
  if (recaptureRow) {
    detailRows.push(recaptureRow);
  } else if (screenshotRow) {
    detailRows.push(screenshotRow);
  }
  if (indicatorRows.length > 0) {
    detailRows.push(...indicatorRows);
  } else {
    detailRows.push({
      label: "Overall pixel check",
      status: metrics.overallAnomalyLevel,
      tone: metrics.overallAnomalyLevel === "notable" && !suppressPixelAnomaly ? "flagged" : "ok",
      note: `Anomaly level: ${metrics.overallAnomalyLevel}.`,
    });
  }

  let status: FusionLayerStatus;
  let badge: string;
  let summary: string;

  if (metrics.overallAnomalyLevel === "notable" && suppressPixelAnomalyForPrintContext) {
    status = "inconclusive";
    badge = "Print context";
    summary =
      "Pixel variations (such as halftone dots or poster-on-wall contrast) are expected on photographed prints and are not counted as AI-generation clues.";
  } else if (metrics.overallAnomalyLevel === "notable" && suppressPixelAnomalyForScreenshot) {
    status = "inconclusive";
    badge = "Screenshot context";
    summary =
      "Pixel variations (from flat app bars and crisp UI text) are expected on phone screenshots and are not counted as AI-generation clues.";
  } else if (metrics.overallAnomalyLevel === "notable") {
    status = "anomaly";
    badge = "Notable anomalies";
    const names = elevated.map((ind) => pixelRowMeta(ind).label.toLowerCase());
    summary =
      names.length > 0
        ? `Unusual ${formatList(names)} — inspect the heatmap below.`
        : "Notable pixel anomalies found. Inspect the heatmaps below.";
  } else if (metrics.overallAnomalyLevel === "mild") {
    status = "inconclusive";
    badge = "Mild variations";
    const names = elevated.map((ind) => pixelRowMeta(ind).label.toLowerCase());
    summary =
      names.length > 0
        ? `Mild variation in ${formatList(names)} — consistent with routine edits.`
        : "Mild pixel variations consistent with routine compression.";
  } else if (allInconclusive) {
    status = "inconclusive";
    badge = "Inconclusive";
    summary = "Inconclusive (small dimensions or heavy re-encoding).";
  } else {
    status = "clean";
    badge = "Typical";
    summary = hasRecaptureSignal
      ? "No notable pixel anomalies; recapture cues reflect the photographed surface."
      : "No notable pixel or frequency anomalies.";
  }

  return {
    id: "pixel-forensics",
    title: LAYER_TITLES["pixel-forensics"],
    status,
    badge,
    summary,
    details,
    detailRows,
    caveat: pixelCaveat,
  };
}

function remoteStatisticalMeta(finding: Finding): {
  level: "strong" | "moderate" | "low" | "inconclusive";
  statusLabel: string;
  tone: FusionDetailTone;
} {
  const path = finding.fieldPath ?? "";
  if (path.endsWith(":VERY_HIGH")) {
    return { level: "strong", statusLabel: "Very high", tone: "flagged" };
  }
  if (path.endsWith(":HIGH")) {
    return { level: "strong", statusLabel: "High", tone: "flagged" };
  }
  if (path.endsWith(":MEDIUM")) {
    return { level: "moderate", statusLabel: "Moderate", tone: "flagged" };
  }
  if (path.endsWith(":VERY_LOW")) {
    return { level: "low", statusLabel: "Very low", tone: "ok" };
  }
  if (path.endsWith(":LOW")) {
    return { level: "low", statusLabel: "Low", tone: "ok" };
  }
  if (finding.aiRelated && finding.detection === "detected") {
    return { level: "moderate", statusLabel: "Flagged", tone: "flagged" };
  }
  if (finding.detection === "not_detected") {
    return { level: "low", statusLabel: "Low", tone: "ok" };
  }
  return { level: "inconclusive", statusLabel: "Unclear", tone: "muted" };
}

function buildVisualLayer(
  input: SignalFusionInput,
  effectiveVisualScanMode: FusionVisualScanMode,
  remoteStatisticalFindings: readonly Finding[],
): FusionLayerSummary {
  const isPosterMode = effectiveVisualScanMode === "printed-poster";
  const visualCaveat = isPosterMode ? VISUAL_POSTER_CAVEAT : VISUAL_CAVEAT;
  const remoteRows: FusionDetailRow[] = remoteStatisticalFindings.map((finding) => {
    const meta = remoteStatisticalMeta(finding);
    return {
      label: "Google Verify AI",
      tech: finding.model ? `External · ${finding.model}` : "External",
      status: meta.statusLabel,
      tone: meta.tone,
      note: finding.summary,
    };
  });
  const remoteDetails = remoteStatisticalFindings.map((finding) => describeFinding(finding));

  if (input.visualError) {
    return {
      id: "visual-model",
      title: LAYER_TITLES["visual-model"],
      status: "error",
      badge: "Model failed",
      summary: `Local visual AI model scan failed: ${input.visualError}`,
      details: [`Runtime error: ${input.visualError}`, ...remoteDetails],
      detailRows: [
        {
          label: "Visual AI model",
          status: "Error",
          tone: "flagged",
          note: input.visualError,
        },
        ...remoteRows,
      ],
      caveat: visualCaveat,
    };
  }

  const visual = input.visualResult;
  if (!visual) {
    if (remoteStatisticalFindings.length > 0) {
      const primary = remoteStatisticalFindings[0]!;
      const meta = remoteStatisticalMeta(primary);
      const status: FusionLayerStatus =
        meta.level === "strong" || meta.level === "moderate"
          ? "ai-clue"
          : meta.level === "low"
            ? "clean"
            : "inconclusive";
      const badge =
        meta.level === "strong"
          ? `Verify AI: ${meta.statusLabel}`
          : meta.level === "moderate"
            ? "Verify AI: Moderate"
            : meta.level === "low"
              ? `Verify AI: ${meta.statusLabel}`
              : "Verify AI: Unclear";
      return {
        id: "visual-model",
        title: LAYER_TITLES["visual-model"],
        status,
        badge,
        summary: primary.summary,
        details: remoteDetails,
        detailRows: [
          ...remoteRows,
          {
            label: "On-device neural scan",
            tech: "WebGPU / WASM",
            status: "Not run",
            tone: "muted",
            note: "Local model has not run yet; click Run Visual AI Scan for an on-device check.",
          },
        ],
        caveat: visualCaveat,
      };
    }
    return {
      id: "visual-model",
      title: LAYER_TITLES["visual-model"],
      status: "not-run",
      badge: "Not run",
      summary: "Opt-in on-device scan. Click below to run.",
      details: ["Weights download only when you click Run Visual AI Scan."],
      detailRows: [
        {
          label: "On-device neural scan",
          tech: "WebGPU / WASM",
          status: "Not run",
          tone: "muted",
          note: "Downloads weights once when you click Run Visual AI Scan.",
        },
      ],
      caveat: visualCaveat,
    };
  }

  const backendLabel = visual.backend === "webgpu" ? "WebGPU" : "WASM";
  const details: string[] = [
    `Model: ${visual.modelLabel} (${visual.modelId}) · Local ${backendLabel} runtime.`,
    `Raw model score: ${visual.aiScore.toFixed(3)} (uncalibrated statistical score, NOT an authorship probability).`,
  ];
  if (isPosterMode) {
    details.push(
      `Printed-poster mode (${visual.descreened ? "rectified + selective 2D FFT halftone notch" : "rectified artwork"}): stricter printed-poster thresholds apply; accuracy is substantially lower on photographed prints than on original digital files.`,
    );
  } else if (visual.croppedRegion) {
    const cr = visual.croppedRegion;
    details.push(
      `${cr.source === "auto-screenshot" ? "Auto-cropped" : "Manually cropped"} screenshot region (${cr.croppedWidth}×${cr.croppedHeight} from ${cr.originalWidth}×${cr.originalHeight}) from a decoded copy; original file bytes stayed untouched.`,
    );
  }

  const isAiVisual =
    visual.verdict === "strong-ai-visual" || visual.verdict === "moderate-ai-visual";
  const detailRows: FusionDetailRow[] = [
    {
      label: "Pattern score",
      tech: "0–1 index",
      status: visual.aiScore.toFixed(3),
      tone: isAiVisual ? "flagged" : visual.verdict === "inconclusive" ? "muted" : "ok",
      note: "Heuristic index — not a probability of AI authorship.",
    },
    {
      label: "Model",
      tech: backendLabel,
      status: "On-device",
      tone: "info",
      note: formatModelShortName(visual.modelLabel),
    },
  ];
  if (isPosterMode) {
    detailRows.push({
      label: "Scan mode",
      tech: visual.descreened ? "Poster · FFT notch" : "Poster",
      status: "Print mode",
      tone: "info",
      note: "Stricter printed-poster band validated on real photographed prints; lower accuracy than original digital files.",
    });
  } else if (visual.croppedRegion) {
    const cr = visual.croppedRegion;
    detailRows.push({
      label: "Cropped region",
      tech: cr.source === "auto-screenshot" ? "Auto crop" : "Manual crop",
      status: `${cr.croppedWidth}×${cr.croppedHeight}`,
      tone: "info",
      note: "Trimmed screenshot UI/letterbox bars from a decoded copy before scanning; original file bytes stayed untouched.",
    });
  }

  if (visual.multiCrop) {
    detailRows.push({
      label: "Multi-view scan",
      tech: `${visual.multiCrop.viewCount} views (1 global + ${visual.multiCrop.patchCount} 1:1)`,
      status: visual.multiCrop.localizedPeak ? "Local peak" : "Native 1:1",
      tone: visual.multiCrop.localizedPeak ? "flagged" : "info",
      note: visual.multiCrop.localizedPeak
        ? `Global index ${visual.multiCrop.globalScore.toFixed(2)}, native 1:1 median ${visual.multiCrop.nativeMedianScore.toFixed(2)}, localized peak ${visual.multiCrop.localizedPeak.score.toFixed(2)} (possible collage or partial edit).`
        : `Blends global resized view (${visual.multiCrop.globalScore.toFixed(2)}) with ${visual.multiCrop.patchCount} native 1:1 detail patches (median ${visual.multiCrop.nativeMedianScore.toFixed(2)}).`,
    });
  }

  if (visual.benchmarkSummary) {
    const { corpusSize, aiRecall, nonAiFpr } = visual.benchmarkSummary;
    if (isPosterMode) {
      details.push(
        `Measured real physical-print benchmark (${corpusSize} photographed prints): ${formatRateAsPercent(aiRecall)} AI recall, ${formatRateAsPercent(nonAiFpr)} non-AI false-positive rate.`,
      );
      detailRows.push({
        label: "Benchmark",
        tech: `${corpusSize} real prints`,
        status: `${formatRateAsPercent(aiRecall)} recall`,
        tone: "info",
        note: `${formatRateAsPercent(nonAiFpr)} false-positive rate on real photographed non-AI prints (recall is lower on prints than on digital originals).`,
      });
    } else {
      details.push(
        `Measured benchmark (${corpusSize} images): ${formatRateAsPercent(aiRecall)} AI recall, ${formatRateAsPercent(nonAiFpr)} non-AI false-positive rate.`,
      );
      detailRows.push({
        label: "Benchmark",
        tech: `${corpusSize} images`,
        status: `${formatRateAsPercent(aiRecall)} recall`,
        tone: "info",
        note: `${formatRateAsPercent(nonAiFpr)} false-positive rate on non-AI test images.`,
      });
    }
  }

  if (remoteRows.length > 0) {
    details.push(...remoteDetails);
    detailRows.push(...remoteRows);
  }

  let status: FusionLayerStatus;
  let badge: string;

  switch (visual.verdict) {
    case "strong-ai-visual":
      status = "ai-clue";
      badge = visual.verdictLabel || "Strong visual AI clue";
      break;
    case "moderate-ai-visual":
      status = "ai-clue";
      badge = visual.verdictLabel || "Moderate visual AI clue";
      break;
    case "inconclusive":
      status = "inconclusive";
      badge = visual.verdictLabel || "Inconclusive";
      break;
    case "no-strong-ai-visual":
      status = "clean";
      badge = visual.verdictLabel || "No strong visual AI signal";
      break;
  }

  if (
    status !== "ai-clue" &&
    remoteStatisticalFindings.some((f) => {
      const level = remoteStatisticalMeta(f).level;
      return level === "strong" || level === "moderate";
    })
  ) {
    status = "ai-clue";
    badge = "External AI clue";
  }

  return {
    id: "visual-model",
    title: LAYER_TITLES["visual-model"],
    status,
    badge,
    summary: visual.summary,
    details,
    detailRows,
    caveat: visualCaveat,
  };
}

/**
 * Pure multi-layer signal fusion across all 4 detection tiers:
 * 1. Cryptographic Provenance & Watermarks
 * 2. File Metadata & Container Forensics
 * 3. Pixel & Frequency Forensics
 * 4. Local Visual AI Model
 *
 * Strictly enforces cryptographic precedence, honest conflict surfacing,
 * zero fabricated authorship percentages, capture-context separation for
 * print/screen recapture, and the negative-result caveat.
 */
export function fuseDetectionSignals(input: SignalFusionInput): SignalFusionSummary {
  const s = extractSignals(input);

  const recapture =
    input.recapture !== undefined ? input.recapture : (input.pixelMetrics?.recapture ?? null);
  const screenshotContext =
    input.screenshotContext !== undefined
      ? input.screenshotContext
      : (input.pixelMetrics?.screenshotCrop ?? null);
  const effectiveVisualScanMode: FusionVisualScanMode =
    input.visualScanMode ?? input.visualResult?.scanMode ?? "standard";
  const isLikelyPrintRecapture = recapture?.likelihoodTier === "likely-print-recapture";
  const isLikelyScreenRecapture = recapture?.surfaceClassification === "likely-screen";
  const isPosterScanMode = effectiveVisualScanMode === "printed-poster";
  const isPhoneScreenshot = Boolean(screenshotContext?.detected);
  // Invariant: when print/screen recapture is likely, Poster Mode is active, or a phone
  // screenshot with UI chrome/letterbox bars is detected, Layer 3 pixel anomalies are expected
  // capture artifacts and MUST NOT trigger possible-ai-signals alone, double-count with Layer 4
  // into strong-ai-signals, or falsely conflict with a C2PA camera signature.
  const suppressPixelAnomalyForPrintContext =
    isLikelyPrintRecapture || isLikelyScreenRecapture || isPosterScanMode;
  const suppressPixelAnomalyForScreenshot =
    isPhoneScreenshot && !suppressPixelAnomalyForPrintContext;

  const layer1 = buildProvenanceLayer(input, s);
  const layer2 = buildMetadataLayer(input, s);
  const layer3 = buildPixelLayer(
    input,
    recapture,
    screenshotContext,
    suppressPixelAnomalyForPrintContext,
    suppressPixelAnomalyForScreenshot,
  );
  const layer4 = buildVisualLayer(input, effectiveVisualScanMode, s.remoteStatisticalFindings);
  const layers: [FusionLayerSummary, FusionLayerSummary, FusionLayerSummary, FusionLayerSummary] = [
    layer1,
    layer2,
    layer3,
    layer4,
  ];

  const hasTrustedAiC2pa = s.trustedAiC2pa.length > 0;
  const hasTrustedAiGen = s.trustedAiGen.length > 0;
  const hasTrustedAiEdit = s.trustedAiEdit.length > 0;
  const hasTrustedAiIngredient = s.trustedAiIngredient.length > 0;
  const hasVendorWatermark = s.vendorWatermarks.length > 0;
  const hasTrustedCapture = s.trustedCaptureC2pa.length > 0;
  const hasTrustedNonAiCred = s.trustedNonAiC2pa.length > 0;

  const hasStrongOpenWatermark = s.strongOpenWatermarks.length > 0;
  const hasModerateOpenWatermark = s.moderateOpenWatermarks.length > 0;
  const hasStealthWatermark = s.stealthWatermarks.length > 0;
  const hasUntrustedAiC2pa = s.untrustedAiC2pa.length > 0;
  const hasUnsignedAiMetadata = s.aiMetadataFindings.length > 0;

  const hasNotablePixelAnomaly = input.pixelMetrics?.overallAnomalyLevel === "notable";
  const hasActionablePixelAnomaly =
    hasNotablePixelAnomaly &&
    !suppressPixelAnomalyForPrintContext &&
    !suppressPixelAnomalyForScreenshot;
  const hasStrongVisualAi = input.visualResult?.verdict === "strong-ai-visual";
  const hasModerateVisualAi = input.visualResult?.verdict === "moderate-ai-visual";
  const hasStrongRemoteStatisticalAi = s.remoteStatisticalFindings.some(
    (f) => remoteStatisticalMeta(f).level === "strong",
  );
  const hasModerateRemoteStatisticalAi = s.remoteStatisticalFindings.some(
    (f) => remoteStatisticalMeta(f).level === "moderate",
  );

  // Rule 1 & Rule 4 (camera capture conflicts first — never silently erase either fact!)
  if (hasTrustedCapture && (hasTrustedAiGen || hasVendorWatermark)) {
    const conflicts: string[] = [];
    if (hasTrustedAiGen) conflicts.push("a trusted AI generation claim");
    if (hasVendorWatermark) conflicts.push("an authoritative provider AI watermark");
    return {
      tier: "conflicting",
      title: "Conflicting provenance signals",
      subtitle: `Trusted camera capture conflicts with ${formatList(conflicts)}. Review both below.`,
      strengthLabel: "Conflicting records",
      caveat: "Conflicting provenance needs manual source review.",
      layers,
    };
  }

  // Rule 1: Trusted C2PA AI generation/edit/ingredient OR authoritative vendor watermark -> verified-ai
  // (Pixel forensics and visual ML NEVER override or erase cryptographic provenance!)
  if (hasTrustedAiC2pa || hasVendorWatermark) {
    let title: string;
    let subtitle: string;

    if (hasTrustedAiGen) {
      title = "Verified AI generation";
      subtitle = "A trusted Content Credential states AI generated this image.";
    } else if (hasTrustedAiEdit) {
      title = "Verified AI editing";
      subtitle = hasTrustedCapture
        ? "Trusted record shows AI editing on a camera-captured image (does not mean the entire image was AI-generated)."
        : "Trusted record shows AI editing (does not mean the entire image was AI-generated).";
    } else if (hasTrustedAiIngredient) {
      title = "Verified AI source material";
      subtitle =
        "Trusted record lists an AI source ingredient (does not mean the entire final image was AI-generated).";
    } else if (hasVendorWatermark) {
      title = "Verified provider AI watermark";
      subtitle = "A provider detected its AI watermark in this image.";
    } else {
      title = "Verified AI provenance";
      subtitle = "A trusted Content Credential notes AI involvement.";
    }

    return {
      tier: "verified-ai",
      title,
      subtitle,
      strengthLabel: "Verified provenance",
      caveat: "Provenance verifies the record or watermark, not whether the scene is real.",
      layers,
    };
  }

  // Rule 4: Trusted camera capture C2PA contradicted by strong visual AI, actionable notable pixel
  // anomaly, open/stealth AI watermark, or unsigned AI metadata -> conflicting (never override C2PA!)
  if (hasTrustedCapture) {
    const nonCryptoConflicts: string[] = [];
    if (hasStrongOpenWatermark) nonCryptoConflicts.push("a strong open AI watermark");
    if (hasStealthWatermark) nonCryptoConflicts.push("stealth AI parameters");
    if (hasUnsignedAiMetadata) nonCryptoConflicts.push("unsigned AI metadata");
    if (hasActionablePixelAnomaly) nonCryptoConflicts.push("notable pixel anomalies");
    if (hasStrongVisualAi) {
      nonCryptoConflicts.push(
        isPosterScanMode || isLikelyPrintRecapture
          ? "a strong poster visual AI clue"
          : "a strong visual AI scan clue",
      );
    }
    if (hasStrongRemoteStatisticalAi) {
      nonCryptoConflicts.push("a high Google Verify AI statistical signal");
    }

    if (nonCryptoConflicts.length > 0) {
      const isPosterCameraConflict =
        hasStrongVisualAi && (isPosterScanMode || isLikelyPrintRecapture);
      return {
        tier: "conflicting",
        title: "Camera credential conflicts with other signals",
        subtitle: isPosterCameraConflict
          ? `A trusted camera signed the photo you took — not how the printed poster inside it was made. Trusted camera capture credential conflicts with ${formatList(nonCryptoConflicts)}. Both are shown below.`
          : `Trusted camera capture credential conflicts with ${formatList(nonCryptoConflicts)}. Both are shown below.`,
        strengthLabel: "Conflicting signals",
        caveat: isPosterCameraConflict
          ? "A trusted camera signature is never overridden; visual AI scores on photographed prints are heuristic screening clues, not proof."
          : "Heuristic layers can false-positive and cannot invalidate a signature; signed photos can still capture screens or edits.",
        layers,
      };
    }

    // Rule 5: Trusted camera capture C2PA with no conflicting signals -> verified-camera
    const minorNotes: string[] = [];
    if (hasModerateVisualAi) minorNotes.push("a moderate visual model clue");
    if (input.pixelMetrics?.overallAnomalyLevel === "mild") {
      minorNotes.push("mild pixel variations");
    }
    const minorSuffix =
      minorNotes.length > 0 ? ` Minor heuristic note: ${formatList(minorNotes)}.` : "";

    return {
      tier: "verified-camera",
      title: "Verified camera capture record",
      subtitle: `Trusted camera capture record with no conflicting AI signals.${minorSuffix}${unrunLayerNote(layers)}`,
      strengthLabel: "Verified camera",
      caveat: "Confirms a trusted camera signature; doesn't prove the depicted scene is unedited.",
      layers,
    };
  }

  // Collect independent non-cryptographic AI layers for Rules 2 & 3
  // (Recapture is strictly capture context and NEVER added here.)
  const nonCryptoLayerTriggers: { layerId: FusionLayerId; label: string }[] = [];

  if (hasStrongOpenWatermark) {
    nonCryptoLayerTriggers.push({
      layerId: "provenance-watermarks",
      label: `strong open watermark (${formatList(s.strongOpenWatermarks.map((h) => h.label))})`,
    });
  } else if (hasStealthWatermark) {
    nonCryptoLayerTriggers.push({
      layerId: "provenance-watermarks",
      label: `stealth PNG info (${formatList(s.stealthWatermarks.map((h) => h.label))})`,
    });
  } else if (hasModerateOpenWatermark) {
    nonCryptoLayerTriggers.push({
      layerId: "provenance-watermarks",
      label: `moderate open watermark (${formatList(s.moderateOpenWatermarks.map((h) => h.label))})`,
    });
  } else if (hasUntrustedAiC2pa) {
    nonCryptoLayerTriggers.push({
      layerId: "provenance-watermarks",
      label: "an AI Content Credential from an untrusted signer",
    });
  }

  if (hasUnsignedAiMetadata) {
    nonCryptoLayerTriggers.push({
      layerId: "metadata-container",
      label: "unsigned AI metadata",
    });
  }

  if (hasActionablePixelAnomaly) {
    const elevatedNames = (input.pixelMetrics?.indicators ?? [])
      .filter((i) => i.status === "elevated")
      .map((i) => friendlyPixelIndicatorName(i));
    nonCryptoLayerTriggers.push({
      layerId: "pixel-forensics",
      label:
        elevatedNames.length > 0
          ? `pixel clues in ${formatList(elevatedNames)}`
          : "notable pixel anomalies",
    });
  }

  if (hasStrongVisualAi) {
    nonCryptoLayerTriggers.push({
      layerId: "visual-model",
      label: isPosterScanMode ? "a strong poster visual AI clue" : "a strong visual AI scan clue",
    });
  } else if (hasModerateVisualAi) {
    nonCryptoLayerTriggers.push({
      layerId: "visual-model",
      label: isPosterScanMode
        ? "a moderate poster visual AI clue"
        : "a moderate visual AI scan clue",
    });
  } else if (hasStrongRemoteStatisticalAi) {
    nonCryptoLayerTriggers.push({
      layerId: "visual-model",
      label: "a high Google Verify AI statistical signal",
    });
  } else if (hasModerateRemoteStatisticalAi) {
    nonCryptoLayerTriggers.push({
      layerId: "visual-model",
      label: "a moderate Google Verify AI statistical signal",
    });
  }

  // Rule 2: Strong open watermark OR >= 2 corroborating independent AI layers -> strong-ai-signals
  if (hasStrongOpenWatermark || nonCryptoLayerTriggers.length >= 2) {
    const triggerText = formatList(nonCryptoLayerTriggers.map((t) => t.label));
    return {
      tier: "strong-ai-signals",
      title: "Strong AI signals found",
      subtitle: `Flagged ${triggerText}. Strong clues, but not a verified digital signature.${unrunLayerNote(layers)}`,
      strengthLabel:
        hasStrongVisualAi || hasModerateVisualAi
          ? "Visual clues · not signed proof"
          : "Strong clues · not signed proof",
      caveat: "Strong leads when checks agree, but not verified digital proof.",
      layers,
    };
  }

  // Rule 3: Single non-cryptographic AI indicator -> possible-ai-signals
  if (nonCryptoLayerTriggers.length === 1) {
    const trigger = nonCryptoLayerTriggers[0]!;
    return {
      tier: "possible-ai-signals",
      title: "Possible AI signals found",
      subtitle: `Flagged ${trigger.label}. Single clue — not proof.${unrunLayerNote(layers)}`,
      strengthLabel: "Single clue",
      caveat: "A single visual or file clue can be edited or triggered by normal photo edits.",
      layers,
    };
  }

  // Check for unverified/invalid/incomplete credentials when no AI signals were found
  if (s.invalidOrIncompleteC2pa.length > 0) {
    return {
      tier: "incomplete",
      title: "Content Credentials could not be verified",
      subtitle: `Validation failed or required info was missing (does not prove tampering).${unrunLayerNote(layers)}`,
      strengthLabel: "Unverified",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  // Check if nothing completed yet or any active/failed checks prevent a clean negative
  const hasAnyCompletedLayer =
    s.completedOutcomes.length > 0 ||
    input.watermarks != null ||
    input.jpegFingerprint != null ||
    input.pixelMetrics != null ||
    input.visualResult != null;

  if (!hasAnyCompletedLayer) {
    const pending = s.pendingOutcomes.length > 0;
    return {
      tier: "incomplete",
      title: pending ? "Checks still running" : "Checks could not finish",
      subtitle: pending ? "Updating as each layer finishes." : "No detection layers completed.",
      strengthLabel: pending ? "Running" : "Incomplete",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  const hasLayerError =
    s.errorOutcomes.length > 0 ||
    Boolean(input.watermarkError) ||
    Boolean(input.pixelError) ||
    Boolean(input.visualError);

  const hasInconclusiveCoreOutcome =
    s.incompleteMetadataFindings.length > 0 ||
    s.completedOutcomes.some((o) =>
      o.findings.some((f) => f.detection === "inconclusive" && f.kind !== "unknown"),
    );

  if (s.pendingOutcomes.length > 0) {
    return {
      tier: "incomplete",
      title: "Checks still running",
      subtitle: "No AI signals in completed layers yet.",
      strengthLabel: "Running",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  if (hasLayerError || hasInconclusiveCoreOutcome) {
    return {
      tier: "incomplete",
      title: "Some checks did not complete",
      subtitle: `A layer failed or hit limits — missing signals aren't a clean result.${unrunLayerNote(layers)}`,
      strengthLabel: "Incomplete",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  // Trusted non-AI edit/credential (without camera capture) + no AI signals
  if (hasTrustedNonAiCred) {
    return {
      tier: "no-signals",
      title: "Verified edit record — no AI signals",
      subtitle: `Trusted non-AI record; no AI clues found.${unrunLayerNote(layers)}`,
      strengthLabel: "Verified edit record",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  // Rule 6: No signals found -> always preserve negative-result caveat!
  return {
    tier: "no-signals",
    title: "No AI signals found",
    subtitle: `No provenance, metadata, or AI signals detected.${unrunLayerNote(layers)}`,
    strengthLabel: "No signals",
    caveat: NEGATIVE_CAVEAT,
    layers,
  };
}
