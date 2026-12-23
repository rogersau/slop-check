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

export type FusionPixelMetrics = {
  overallAnomalyLevel: "none" | "mild" | "notable";
  indicators: readonly FusionPixelIndicator[];
};

export type FusionVisualBenchmarkSummary = {
  corpusSize: number;
  aiRecall: number;
  nonAiFpr: number;
};

export type FusionVisualResult = {
  modelId: string;
  modelLabel: string;
  backend: "webgpu" | "wasm";
  aiScore: number;
  verdict: "strong-ai-visual" | "moderate-ai-visual" | "inconclusive" | "no-strong-ai-visual";
  verdictLabel: string;
  summary: string;
  benchmarkSummary?: FusionVisualBenchmarkSummary;
};

export type SignalFusionInput = {
  outcomes: readonly CheckOutcome[];
  watermarks?: FusionWatermarkReport | null;
  jpegFingerprint?: FusionJpegFingerprint | null;
  pixelMetrics?: FusionPixelMetrics | null;
  visualResult?: FusionVisualResult | null;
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

export type FusionLayerSummary = {
  id: FusionLayerId;
  title: string;
  status: FusionLayerStatus;
  badge: string;
  summary: string;
  details: string[];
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
  "provenance-watermarks": "Cryptographic Provenance & Watermarks",
  "metadata-container": "File Metadata & Container Forensics",
  "pixel-forensics": "Pixel & Frequency Forensics",
  "visual-model": "Local Visual AI Model",
};

const PROVENANCE_CAVEAT =
  "A valid C2PA signature verifies who signed the record, not whether the depicted scene is true. Open or stealth watermarks are non-cryptographic and can be stripped or copied.";

const METADATA_CAVEAT =
  "Unsigned file metadata and JPEG quantization tables are editable clues, never cryptographic proof of origin. Social platforms and editors routinely strip or re-encode container headers.";

const PIXEL_CAVEAT =
  "Error level analysis, noise residuals, FFT spectra, and Bayer CFA checks highlight compression, splicing, or upsampling patterns. Resizing, filters, and re-saving can trigger anomalies without AI involvement.";

const VISUAL_CAVEAT =
  "In-browser visual AI models produce uncalibrated statistical scores with nonzero false positives (especially on artwork, screenshots, and recompressed images). They never override cryptographic provenance or prove human authorship.";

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
  return ` Not yet checked: ${formatList(unrun)}.`;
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
    c2paOutcome,
    metadataOutcome,
    remoteOutcomes,
  };
}

function buildProvenanceLayer(input: SignalFusionInput, s: ExtractedSignals): FusionLayerSummary {
  const details: string[] = [];

  for (const f of s.trustedAiC2pa)
    details.push(`Trusted C2PA AI (${f.scope}): ${describeFinding(f)}`);
  for (const f of s.vendorWatermarks) details.push(`Vendor watermark: ${describeFinding(f)}`);
  for (const f of s.trustedCaptureC2pa)
    details.push(`Trusted camera capture: ${describeFinding(f)}`);
  for (const f of s.trustedNonAiC2pa) {
    if (f.scope !== "capture") details.push(`Trusted record (${f.scope}): ${describeFinding(f)}`);
  }
  for (const f of s.untrustedAiC2pa) {
    details.push(`Untrusted C2PA AI claim: ${describeFinding(f)}`);
  }
  for (const f of s.untrustedNonAiC2pa) {
    details.push(`Untrusted C2PA claim: ${describeFinding(f)}`);
  }
  for (const f of s.invalidOrIncompleteC2pa) {
    details.push(`Unverified C2PA record (${f.validation}): ${describeFinding(f)}`);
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
  }

  if (input.watermarks) {
    if (input.watermarks.hits.length === 0 && input.watermarks.checked.length > 0) {
      details.push(
        `Local watermark decoders checked (${input.watermarks.checked.join(", ")}): no hits.`,
      );
    } else if (input.watermarks.checked.length > 0) {
      details.push(`Local watermark decoders checked: ${input.watermarks.checked.join(", ")}.`);
    }
  }
  if (input.watermarkError) {
    details.push(`Local watermark decoder error: ${input.watermarkError}`);
  }

  if (s.c2paOutcome?.status === "error") {
    details.push(`C2PA check error: ${s.c2paOutcome.reasonCode ?? "failed to complete"}.`);
  } else if (s.c2paOutcome?.status === "completed" && s.c2paOutcome.findings.length === 0) {
    details.push("Local C2PA verification completed: no embedded Content Credentials found.");
  }

  for (const remote of s.remoteOutcomes) {
    if (remote.status === "unavailable") {
      details.push(`${remote.label}: unavailable (${remote.reasonCode ?? "not configured"}).`);
    } else if (remote.status === "skipped") {
      details.push(`${remote.label}: not run (requires per-scan opt-in).`);
    } else if (remote.status === "error" || remote.status === "cancelled") {
      details.push(`${remote.label}: ${remote.status} (${remote.reasonCode ?? "failed"}).`);
    } else if (remote.status === "completed" && remote.findings.length === 0) {
      details.push(`${remote.label}: completed with no provenance detections.`);
    }
  }

  const hasDirectProvenanceConflict =
    s.trustedCaptureC2pa.length > 0 && (s.trustedAiGen.length > 0 || s.vendorWatermarks.length > 0);

  let status: FusionLayerStatus;
  let badge: string;
  let summary: string;

  if (hasDirectProvenanceConflict) {
    status = "anomaly";
    badge = "Conflicting provenance";
    summary =
      "Both a trusted camera capture credential and a trusted AI generation or vendor watermark record are present.";
  } else if (s.trustedAiC2pa.length > 0 || s.vendorWatermarks.length > 0) {
    status = "ai-verified";
    badge = "Verified AI provenance";
    if (s.trustedAiGen.length > 0) {
      summary = "A trusted Content Credential explicitly asserts AI image generation.";
    } else if (s.trustedAiEdit.length > 0) {
      summary =
        s.trustedCaptureC2pa.length > 0
          ? "A trusted Content Credential records AI editing applied to a camera-captured image."
          : "A trusted Content Credential records AI editing on this image.";
    } else if (s.trustedAiIngredient.length > 0) {
      summary = "A trusted Content Credential identifies an AI-generated source ingredient.";
    } else if (s.vendorWatermarks.length > 0) {
      summary = "An authoritative provenance provider detected its AI watermark in this image.";
    } else {
      summary = "A trusted Content Credential records AI involvement in this image.";
    }
  } else if (s.strongOpenWatermarks.length > 0) {
    status = "ai-clue";
    badge = "Open watermark found";
    const labels = s.strongOpenWatermarks.map((h) => h.label);
    summary = `Detected open-source AI watermark (${formatList(labels)}). Non-cryptographic signal — not a signed credential.`;
  } else if (
    s.stealthWatermarks.length > 0 ||
    s.moderateOpenWatermarks.length > 0 ||
    s.untrustedAiC2pa.length > 0
  ) {
    status = "ai-clue";
    if (s.untrustedAiC2pa.length > 0) {
      badge = "Untrusted AI claim";
      summary =
        "Found a signed AI Content Credential, but its signer is not in the trusted anchor list.";
    } else if (s.stealthWatermarks.length > 0) {
      badge = "Stealth watermark clue";
      summary =
        "Detected hidden pixel-LSB generator parameters (stealth PNG info). Treat as an editable clue, not cryptographic proof.";
    } else {
      badge = "Open watermark clue";
      summary =
        "Detected a moderate-confidence open-source watermark match. Treat as a clue, not verified provenance.";
    }
  } else if (s.trustedCaptureC2pa.length > 0) {
    status = "authentic-signal";
    badge = "Verified camera record";
    summary =
      "A trusted Content Credential passed signature and trust-policy checks for a camera capture.";
  } else if (s.trustedNonAiC2pa.length > 0) {
    status = "authentic-signal";
    badge = "Verified content record";
    summary =
      "A trusted Content Credential passed verification and records non-AI creation or editing history.";
  } else if (s.invalidOrIncompleteC2pa.length > 0) {
    status = "inconclusive";
    badge = "Unverified credential";
    summary =
      "Content Credentials are present, but integrity or trust validation did not complete cleanly.";
  } else if (s.untrustedNonAiC2pa.length > 0) {
    status = "inconclusive";
    badge = "Signer unverified";
    summary =
      "A signed Content Credential is present, but its signer is outside the bundled trust snapshot.";
  } else if (
    s.c2paOutcome?.status === "error" ||
    s.c2paOutcome?.status === "cancelled" ||
    Boolean(input.watermarkError)
  ) {
    status = "error";
    badge = "Check failed";
    summary =
      s.c2paOutcome?.reasonCode ??
      input.watermarkError ??
      "Provenance or watermark inspection could not complete.";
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
    summary = "Cryptographic provenance and watermark checks have not completed yet.";
  } else {
    status = "clean";
    badge = "No record found";
    summary = "No Content Credentials or supported watermarks were found in the completed checks.";
  }

  if (details.length === 0) {
    details.push("No provenance assertions or watermark matches recorded.");
  }

  return {
    id: "provenance-watermarks",
    title: LAYER_TITLES["provenance-watermarks"],
    status,
    badge,
    summary,
    details,
    caveat: PROVENANCE_CAVEAT,
  };
}

function buildMetadataLayer(input: SignalFusionInput, s: ExtractedSignals): FusionLayerSummary {
  const details: string[] = [];

  for (const f of s.aiMetadataFindings) {
    details.push(`Unsigned AI metadata: ${describeFinding(f)}`);
  }
  for (const f of s.nonAiMetadataFindings) {
    details.push(`Non-AI file detail: ${describeFinding(f)}`);
  }
  for (const f of s.incompleteMetadataFindings) {
    details.push(`Partial metadata coverage: ${f.summary}`);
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
  }

  let status: FusionLayerStatus;
  let badge: string;
  let summary: string;

  if (s.aiMetadataFindings.length > 0) {
    status = "ai-clue";
    badge = "Unsigned AI metadata";
    summary =
      s.aiMetadataFindings.length === 1
        ? `Found an unsigned AI-related metadata tag (${s.aiMetadataFindings[0]?.fieldPath ?? s.aiMetadataFindings[0]?.technique}). Editable hint, not verified origin.`
        : `Found ${s.aiMetadataFindings.length} unsigned AI-related metadata clues in container headers. Editable hints, not verified origin.`;
  } else if (s.metadataOutcome?.status === "error" || s.metadataOutcome?.status === "cancelled") {
    status = "error";
    badge = "Check failed";
    summary = s.metadataOutcome.reasonCode ?? "Embedded file metadata could not be inspected.";
  } else if (s.incompleteMetadataFindings.length > 0) {
    status = "inconclusive";
    badge = "Metadata partial";
    summary =
      "Some embedded metadata fields exceeded parser safety limits, so container coverage is partial.";
  } else if (fp?.doubleCompressionSuspected) {
    status = "anomaly";
    badge = "Re-encoded JPEG";
    summary =
      "No AI metadata tags found, but JPEG quantization tables suggest double compression from re-saving or editing.";
  } else if (s.metadataOutcome?.status === "completed" || fp != null) {
    status = "clean";
    badge = s.nonAiMetadataFindings.length > 0 ? "Non-AI metadata" : "No AI metadata";
    if (s.nonAiMetadataFindings.length > 0) {
      summary =
        "Found non-AI editing or capture tags in file metadata, with no AI generator fields.";
    } else if (fp) {
      summary =
        "No AI generator tags found in EXIF, XMP, IPTC, or text chunks; JPEG container tables inspected.";
    } else {
      summary = "No AI generator tags found in EXIF, XMP, IPTC, or PNG text chunks.";
    }
  } else {
    status = "not-run";
    badge =
      s.metadataOutcome?.status === "running" || s.metadataOutcome?.status === "queued"
        ? "Running…"
        : "Not run";
    summary = "Embedded file metadata and container fingerprinting have not completed yet.";
  }

  if (details.length === 0) {
    details.push("No EXIF, XMP, IPTC, PNG text, or JPEG container anomalies recorded.");
  }

  return {
    id: "metadata-container",
    title: LAYER_TITLES["metadata-container"],
    status,
    badge,
    summary,
    details,
    caveat: METADATA_CAVEAT,
  };
}

function buildPixelLayer(input: SignalFusionInput): FusionLayerSummary {
  if (input.pixelError) {
    return {
      id: "pixel-forensics",
      title: LAYER_TITLES["pixel-forensics"],
      status: "error",
      badge: "Analysis failed",
      summary: `Pixel and frequency analysis failed: ${input.pixelError}`,
      details: [`Worker error: ${input.pixelError}`],
      caveat: PIXEL_CAVEAT,
    };
  }

  const metrics = input.pixelMetrics;
  if (!metrics) {
    return {
      id: "pixel-forensics",
      title: LAYER_TITLES["pixel-forensics"],
      status: "not-run",
      badge: "Not run",
      summary:
        "Error Level Analysis (ELA), noise residual, 2D FFT spectrum, and Bayer CFA checks have not been run yet.",
      details: [
        "Runs 100% locally in a browser worker on a copy of the decoded pixels without modifying original bytes.",
      ],
      caveat: PIXEL_CAVEAT,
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

  let status: FusionLayerStatus;
  let badge: string;
  let summary: string;

  if (metrics.overallAnomalyLevel === "notable") {
    status = "anomaly";
    badge = "Notable anomalies";
    const names = elevated.map((ind) => ind.label);
    summary =
      names.length > 0
        ? `Notable pixel-level anomalies flagged in ${formatList(names)}. Inspect the heatmaps carefully; non-AI editing or splicing can also cause this.`
        : "Notable pixel-level or frequency anomalies were detected. Inspect the heatmaps before drawing conclusions.";
  } else if (metrics.overallAnomalyLevel === "mild") {
    status = "inconclusive";
    badge = "Mild variations";
    const names = elevated.map((ind) => ind.label);
    summary =
      names.length > 0
        ? `Mild forensic variations observed in ${formatList(names)}, consistent with routine compression or light editing.`
        : "Mild pixel-level variations observed; insufficient on their own to flag manipulation or AI.";
  } else if (allInconclusive) {
    status = "inconclusive";
    badge = "Inconclusive";
    summary =
      "Pixel and frequency indicators were inconclusive (for example, small dimensions or heavy re-encoding).";
  } else {
    status = "clean";
    badge = "No strong anomalies";
    summary =
      "ELA, noise residual, 2D FFT, and CFA checks did not flag notable structural anomalies.";
  }

  return {
    id: "pixel-forensics",
    title: LAYER_TITLES["pixel-forensics"],
    status,
    badge,
    summary,
    details,
    caveat: PIXEL_CAVEAT,
  };
}

function buildVisualLayer(input: SignalFusionInput): FusionLayerSummary {
  if (input.visualError) {
    return {
      id: "visual-model",
      title: LAYER_TITLES["visual-model"],
      status: "error",
      badge: "Model failed",
      summary: `Local visual AI model scan failed: ${input.visualError}`,
      details: [`Runtime error: ${input.visualError}`],
      caveat: VISUAL_CAVEAT,
    };
  }

  const visual = input.visualResult;
  if (!visual) {
    return {
      id: "visual-model",
      title: LAYER_TITLES["visual-model"],
      status: "not-run",
      badge: "Not run",
      summary:
        "Optional on-device visual AI scan has not been run. Runs locally via WebGPU/WASM only when requested.",
      details: [
        "No neural weights are downloaded until you explicitly start the Deep Visual AI Scan.",
      ],
      caveat: VISUAL_CAVEAT,
    };
  }

  const backendLabel = visual.backend === "webgpu" ? "WebGPU" : "WASM";
  const details: string[] = [
    `Model: ${visual.modelLabel} (${visual.modelId}) · Local ${backendLabel} runtime.`,
    `Raw model score: ${visual.aiScore.toFixed(3)} (uncalibrated statistical score, NOT an authorship probability).`,
  ];

  if (visual.benchmarkSummary) {
    const { corpusSize, aiRecall, nonAiFpr } = visual.benchmarkSummary;
    details.push(
      `Measured benchmark (${corpusSize} images): ${formatRateAsPercent(aiRecall)} AI recall, ${formatRateAsPercent(nonAiFpr)} non-AI false-positive rate.`,
    );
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

  return {
    id: "visual-model",
    title: LAYER_TITLES["visual-model"],
    status,
    badge,
    summary: visual.summary,
    details,
    caveat: VISUAL_CAVEAT,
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
 * zero fabricated authorship percentages, and the negative-result caveat.
 */
export function fuseDetectionSignals(input: SignalFusionInput): SignalFusionSummary {
  const s = extractSignals(input);

  const layer1 = buildProvenanceLayer(input, s);
  const layer2 = buildMetadataLayer(input, s);
  const layer3 = buildPixelLayer(input);
  const layer4 = buildVisualLayer(input);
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
  const hasStrongVisualAi = input.visualResult?.verdict === "strong-ai-visual";
  const hasModerateVisualAi = input.visualResult?.verdict === "moderate-ai-visual";

  // Rule 1 & Rule 4 (camera capture conflicts first — never silently erase either fact!)
  if (hasTrustedCapture && (hasTrustedAiGen || hasVendorWatermark)) {
    const conflicts: string[] = [];
    if (hasTrustedAiGen) conflicts.push("a trusted AI generation claim");
    if (hasVendorWatermark) conflicts.push("an authoritative provider AI watermark");
    return {
      tier: "conflicting",
      title: "Conflicting provenance signals",
      subtitle: `A trusted camera capture Content Credential conflicts with ${formatList(conflicts)}. Both records are shown below rather than guessing which is right.`,
      strengthLabel: "Conflicting verified records",
      caveat:
        "Conflicting provenance requires manual review of the original source file and chain of custody.",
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
      subtitle =
        "A trusted Content Credential explicitly states AI generated this image. Provenance verifies the signed record, not whether the depicted event is accurate.";
    } else if (hasTrustedAiEdit) {
      title = "Verified AI editing";
      subtitle = hasTrustedCapture
        ? "A trusted Content Credential records AI editing applied to a camera-captured image. This does not mean the entire image was AI-generated."
        : "A trusted Content Credential states AI was used to edit part of this image. This does not mean the entire image was AI-generated.";
    } else if (hasTrustedAiIngredient) {
      title = "Verified AI source material";
      subtitle =
        "A trusted Content Credential identifies an AI-generated source ingredient in this image's history. This does not mean the entire final image was AI-generated.";
    } else if (hasVendorWatermark) {
      title = "Verified provider AI watermark";
      subtitle =
        "An authoritative provenance provider detected its AI watermark in this image. This supports AI involvement without proving the whole image was generated or accurate.";
    } else {
      title = "Verified AI provenance";
      subtitle =
        "A trusted Content Credential establishes AI involvement in this image. Provenance does not prove whether the depicted scene is accurate.";
    }

    return {
      tier: "verified-ai",
      title,
      subtitle,
      strengthLabel: "Cryptographic / authoritative provenance",
      caveat:
        "Verified provenance records how the file was signed or watermarked, not whether the depicted event is real or accurate.",
      layers,
    };
  }

  // Rule 4: Trusted camera capture C2PA contradicted by strong visual AI, notable pixel anomaly,
  // open/stealth AI watermark, or unsigned AI metadata -> conflicting
  if (hasTrustedCapture) {
    const nonCryptoConflicts: string[] = [];
    if (hasStrongOpenWatermark) nonCryptoConflicts.push("a strong open AI watermark");
    if (hasStealthWatermark) nonCryptoConflicts.push("stealth AI parameters");
    if (hasUnsignedAiMetadata) nonCryptoConflicts.push("unsigned AI metadata");
    if (hasNotablePixelAnomaly) nonCryptoConflicts.push("a notable pixel-forensic anomaly");
    if (hasStrongVisualAi) nonCryptoConflicts.push("a strong visual AI model signal");

    if (nonCryptoConflicts.length > 0) {
      return {
        tier: "conflicting",
        title: "Camera credential conflicts with other signals",
        subtitle: `A trusted camera capture Content Credential is present, but other layers flagged ${formatList(nonCryptoConflicts)}. Both facts are surfaced below — neither silently erases the other.`,
        strengthLabel: "Conflicting signals",
        caveat:
          "Visual models and pixel forensics have nonzero false positives and cannot invalidate a cryptographic signature, while signed images can still depict screens, prints, or edited scenes.",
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
      minorNotes.length > 0
        ? ` Note: ${formatList(minorNotes)} appeared in heuristic checks and is shown below for context, without overriding the signed camera credential.`
        : "";

    return {
      tier: "verified-camera",
      title: "Verified camera capture record",
      subtitle: `A trusted Content Credential records camera capture with no conflicting AI provenance or notable splice anomalies.${minorSuffix}${unrunLayerNote(layers)}`,
      strengthLabel: "Verified capture provenance",
      caveat:
        "A camera capture credential confirms the signed record chains to a trusted camera/app issuer; it does not prove the photographed subject itself is unedited or authentic.",
      layers,
    };
  }

  // Collect independent non-cryptographic AI layers for Rules 2 & 3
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

  if (hasNotablePixelAnomaly) {
    const elevatedLabels = (input.pixelMetrics?.indicators ?? [])
      .filter((i) => i.status === "elevated")
      .map((i) => i.label);
    nonCryptoLayerTriggers.push({
      layerId: "pixel-forensics",
      label:
        elevatedLabels.length > 0
          ? `notable pixel-forensic anomalies (${formatList(elevatedLabels)})`
          : "a notable pixel-forensic anomaly",
    });
  }

  if (hasStrongVisualAi) {
    nonCryptoLayerTriggers.push({
      layerId: "visual-model",
      label: "a strong local visual AI model signal",
    });
  } else if (hasModerateVisualAi) {
    nonCryptoLayerTriggers.push({
      layerId: "visual-model",
      label: "a moderate local visual AI model signal",
    });
  }

  // Rule 2: Strong open watermark OR >= 2 corroborating independent AI layers -> strong-ai-signals
  if (hasStrongOpenWatermark || nonCryptoLayerTriggers.length >= 2) {
    const triggerText = formatList(nonCryptoLayerTriggers.map((t) => t.label));
    return {
      tier: "strong-ai-signals",
      title: "Strong AI signals found",
      subtitle: `Non-cryptographic evidence points to AI involvement via ${triggerText}. These signals are not a cryptographically verified signature, so review the layer details below.${unrunLayerNote(layers)}`,
      strengthLabel: "Strong non-cryptographic clues",
      caveat:
        "Open watermarks, unsigned metadata, pixel anomalies, and visual models are strong leads when they agree, but they are not cryptographic proof of authorship.",
      layers,
    };
  }

  // Rule 3: Single non-cryptographic AI indicator -> possible-ai-signals
  if (nonCryptoLayerTriggers.length === 1) {
    const trigger = nonCryptoLayerTriggers[0]!;
    return {
      tier: "possible-ai-signals",
      title: "Possible AI signals found",
      subtitle: `A single non-cryptographic layer flagged ${trigger.label}. Treat this as a clue rather than proof, and consider running additional checks.${unrunLayerNote(layers)}`,
      strengthLabel: "Single non-cryptographic clue",
      caveat:
        "Single unsigned metadata tags, stealth parameters, pixel anomalies, or visual classifier scores can be forged, stripped, or triggered by non-AI edits.",
      layers,
    };
  }

  // Check for unverified/invalid/incomplete credentials when no AI signals were found
  if (s.invalidOrIncompleteC2pa.length > 0) {
    return {
      tier: "incomplete",
      title: "Content Credentials could not be verified",
      subtitle: `A digital record is attached to this image, but validation failed or required information was missing. This does not prove tampering.${unrunLayerNote(layers)}`,
      strengthLabel: "Verification incomplete",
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
      subtitle: pending
        ? "Analysis is still in progress. Results will update as each layer finishes."
        : "No detection layers completed, so there is nothing reliable to report yet.",
      strengthLabel: pending ? "Checks in progress" : "Incomplete",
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
      subtitle: "Some checks are still running. Completed layers have found no AI signals so far.",
      strengthLabel: "Checks in progress",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  if (hasLayerError || hasInconclusiveCoreOutcome) {
    return {
      tier: "incomplete",
      title: "Some checks did not complete",
      subtitle: `One or more layers failed or hit safety limits before finishing, so a missing signal here cannot be treated as a clean result.${unrunLayerNote(layers)}`,
      strengthLabel: "Incomplete coverage",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  // Trusted non-AI edit/credential (without camera capture) + no AI signals
  if (hasTrustedNonAiCred) {
    return {
      tier: "no-signals",
      title: "Verified edit record — no AI signals found",
      subtitle: `A trusted Content Credential records non-AI history, and completed layers found no AI indicators. ${NEGATIVE_CAVEAT}${unrunLayerNote(layers)}`,
      strengthLabel: "Verified non-AI record",
      caveat: NEGATIVE_CAVEAT,
      layers,
    };
  }

  // Rule 6: No signals found -> always preserve negative-result caveat!
  return {
    tier: "no-signals",
    title: "No supported AI or provenance signals found",
    subtitle: `${NEGATIVE_CAVEAT}${unrunLayerNote(layers)}`,
    strengthLabel: "No signals detected",
    caveat: NEGATIVE_CAVEAT,
    layers,
  };
}
