/**
 * Pure result normalisation, redaction helpers and UI-safe storage snapshots.
 *
 * Guardrails:
 * - Never claim a valid signature proves a trusted identity.
 * - Never claim an absent signal proves human authorship.
 * - Never expose or persist raw GPS coordinates, prompts, workflows, or file bytes.
 * - Only known, bounded, sanitised text fields are copied into stored snapshots.
 */

export const MAX_BYTES = 10 * 1024 * 1024;
export const DEFAULT_APP_URL = "https://slop-check-blood.azurewebsites.net/app";
export const APP_URL_STORAGE_KEY = "slopCheckAppUrl";

export const NEGATIVE_CAVEAT =
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.";

export const WASM_BUILD_HINT =
  "Run ./extension/build.sh from the repository root to build packages/prov_wasm and copy the trust list into extension/wasm/.";

const MAX_CLUES = 24;
const MAX_FIELD_LEN = 400;

export function sanitizeText(raw, maxLen = MAX_FIELD_LEN) {
  if (typeof raw !== "string") return null;
  let out = "";
  let count = 0;
  for (const ch of raw) {
    const code = ch.codePointAt(0) ?? 0;
    if (code < 0x20 || code === 0x7f) continue;
    out += ch;
    count += 1;
    if (count >= maxLen) break;
  }
  const trimmed = out.trim();
  return trimmed.length > 0 ? trimmed : null;
}

export function formatByteSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function sanitizeAppUrl(value) {
  try {
    const parsed = new URL(String(value));
    if (parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    // Fall back to the documented default app URL.
  }
  return DEFAULT_APP_URL;
}

export function normalizeTone(raw) {
  switch (String(raw ?? "").toLowerCase()) {
    case "ai":
      return "ai";
    case "caution":
      return "caution";
    case "conflict":
    case "warn":
      return "warn";
    case "verified":
    case "neutral":
    default:
      return "neutral";
  }
}

function normalizeHeadlineKind(raw) {
  switch (String(raw ?? "")) {
    case "AiProvenance":
    case "ai-provenance":
      return "ai-provenance";
    case "AiRelated":
    case "ai-related":
      return "ai-related";
    case "Credentials":
    case "credentials":
      return "credentials";
    case "UnverifiedCredentials":
    case "unverified-credentials":
      return "unverified-credentials";
    case "NoSignals":
    case "no-signals":
      return "no-signals";
    case "Incomplete":
    case "incomplete":
      return "incomplete";
    case "Review":
    case "review":
      return "review";
    default:
      return null;
  }
}

function normalizeSha256(raw) {
  if (typeof raw !== "string") return null;
  const value = raw.trim().toLowerCase();
  return /^[0-9a-f]{64}$/.test(value) ? value : null;
}

function cleanOptional(raw, maxLen) {
  if (raw === null || raw === undefined) return null;
  return sanitizeText(String(raw), maxLen);
}

function buildClues(result) {
  const clues = [];
  const { c2pa, ai, privacyRisk } = result;

  if (c2pa.present) {
    const status = c2pa.status;
    const tone =
      status === "Invalid" ? "warn" : status === "Trusted" ? "neutral" : "caution";
    const detailParts = [];
    detailParts.push(`C2PA status: ${c2pa.statusLabel}.`);
    if (c2pa.signerName || c2pa.signerIssuer) {
      const signer = c2pa.signerName ? `Signer: ${c2pa.signerName}` : "Signer issuer";
      const issuer =
        c2pa.signerIssuer && c2pa.signerIssuer !== c2pa.signerName
          ? ` (issuer: ${c2pa.signerIssuer})`
          : "";
      detailParts.push(`${signer}${issuer}.`);
    }
    if (c2pa.signer?.time) detailParts.push(`Signed: ${c2pa.signer.time}.`);
    if (c2pa.signer?.alg) detailParts.push(`Algorithm: ${c2pa.signer.alg}.`);
    if (c2pa.claimGenerator) {
      detailParts.push(`Claim generator: ${c2pa.claimGenerator}.`);
    }
    detailParts.push(
      "Checked locally in Blood Wasm. A valid signature shows the record was not altered; it does not prove trusted identity.",
    );
    clues.push({
      id: "c2pa-status",
      kind: "c2pa",
      tone,
      label: c2pa.label || `Content Credentials — ${c2pa.statusLabel}`,
      detail: sanitizeText(detailParts.join(" "), 420) ?? "",
      field: "c2pa",
    });
  }

  if (ai.signal) {
    const generator = ai.generator || ai.family || "AI-related tool";
    const label =
      ai.status === "AttributedVerified"
        ? `AI provenance signal: ${generator}`
        : `AI generator clue: ${generator}`;
    clues.push({
      id: "ai-generator",
      kind: "ai-metadata",
      tone: "ai",
      label: sanitizeText(label, 160) ?? "AI-related metadata clue",
      detail:
        sanitizeText(ai.summary, 320) ??
        "Unsigned or unverified AI-related file metadata was found. Treat it as a clue, not proof.",
      field: "ai_generator",
    });
  }

  if (privacyRisk && privacyRisk !== "clear") {
    const label =
      privacyRisk === "unknown"
        ? "Metadata privacy status unknown"
        : `Sensitive metadata risk: ${privacyRisk}`;
    clues.push({
      id: "privacy-risk",
      kind: "privacy",
      tone: privacyRisk === "high" ? "caution" : "neutral",
      label,
      detail:
        "File metadata may contain GPS coordinates, prompts, or personal fields. Raw values are never displayed, stored, or transmitted.",
      field: "privacy",
    });
  }

  clues.push({
    id: "watermark-check",
    kind: "watermark",
    tone: "neutral",
    label: "Watermark and pixel forensics: not run in quick inspect",
    detail:
      "Quick inspect checks C2PA and metadata locally. Use the Slop Check app for watermark and deep pixel-forensics checks.",
    field: "quick-inspect",
  });

  return clues.slice(0, MAX_CLUES);
}

function emptyC2pa() {
  return {
    present: false,
    status: "Incomplete",
    statusLabel: "Not checked",
    label: null,
    signer: null,
    signerName: null,
    signerIssuer: null,
    claimGenerator: null,
    signatureValid: false,
    trusted: false,
  };
}

export function makeErrorResult({
  headline,
  summary,
  kind = "error",
  tone = "warn",
  code = "error",
  bytes = 0,
} = {}) {
  const safeHeadline = sanitizeText(String(headline ?? "Could not inspect image"), 160) ?? "Could not inspect image";
  const safeSummary = sanitizeText(String(summary ?? ""), 480) ?? "";
  const safeBytes = Number.isFinite(bytes) ? Math.max(0, Math.floor(bytes)) : 0;
  return {
    ok: false,
    error: {
      code: sanitizeText(String(code), 32) ?? "error",
      message: safeSummary,
      detectedFormat: null,
      tip: null,
    },
    schemaVersion: null,
    abiVersion: null,
    format: null,
    mime: null,
    width: null,
    height: null,
    dimensions: null,
    bytes: safeBytes,
    sha256: null,
    verdict: {
      kind: sanitizeText(String(kind), 32) ?? "error",
      tone: normalizeTone(tone),
      headline: safeHeadline,
      summary: safeSummary,
    },
    c2pa: emptyC2pa(),
    ai: {
      signal: false,
      generator: null,
      family: null,
      status: "None",
      summary: "",
    },
    watermark: { checked: false, status: "not-run" },
    fusionTier: "incomplete",
    privacyRisk: "unknown",
    privacy: { risk: "unknown" },
    clues: [],
    limitations: [],
    caveat: NEGATIVE_CAVEAT,
  };
}

export function normalizeQuickResult(raw, fallbackBytes = 0) {
  const src = raw && typeof raw === "object" ? raw : {};
  const format = cleanOptional(src.format, 16);
  const mime = cleanOptional(src.mime, 64);
  const width = Number.isInteger(src.width) ? Math.max(0, src.width) : null;
  const height = Number.isInteger(src.height) ? Math.max(0, src.height) : null;
  const bytes = Number.isFinite(src.bytes)
    ? Math.max(0, Math.floor(src.bytes))
    : Math.max(0, Math.floor(fallbackBytes));
  const dimensions =
    cleanOptional(src.dimensions, 40) ??
    (width !== null && height !== null ? `${width}x${height}` : null);

  const c2paPresent = Boolean(src.c2pa_manifest_present);
  const status =
    cleanOptional(src.c2pa_status, 32) ??
    (c2paPresent ? "Incomplete" : "NotPresent");
  const statusLabel =
    cleanOptional(src.c2pa_status_label, 120) ??
    (c2paPresent ? status : "Not present");
  const signerRaw =
    src.c2pa_signer && typeof src.c2pa_signer === "object" ? src.c2pa_signer : null;
  const signer = signerRaw
    ? {
        signer: cleanOptional(signerRaw.signer, 120),
        commonName: cleanOptional(signerRaw.common_name, 120),
        issuer: cleanOptional(signerRaw.issuer, 160),
        time: cleanOptional(signerRaw.time, 64),
        alg: cleanOptional(signerRaw.alg, 32),
      }
    : null;
  const signerName =
    cleanOptional(src.c2pa_signer_name, 120) ??
    signer?.signer ??
    signer?.commonName ??
    null;
  const signerIssuer =
    cleanOptional(src.c2pa_signer_issuer, 160) ?? signer?.issuer ?? null;
  const claimGenerator = cleanOptional(src.c2pa_claim_generator, 160);
  const signatureValid = status === "Trusted" || status === "ValidUntrusted";
  const trusted = status === "Trusted";
  const c2pa = {
    present: c2paPresent,
    status,
    statusLabel,
    label: c2paPresent ? `Content Credentials — ${statusLabel}` : null,
    signer,
    signerName,
    signerIssuer,
    claimGenerator,
    signatureValid,
    trusted,
  };

  const ai = {
    signal: Boolean(src.ai_generator_signal),
    generator: cleanOptional(src.ai_generator, 80),
    family: cleanOptional(src.ai_generator_family, 80),
    status: cleanOptional(src.ai_generator_status, 32) ?? "None",
    summary: cleanOptional(src.ai_generator_summary, 320) ?? "",
  };

  const headlineRaw =
    src.headline && typeof src.headline === "object" ? src.headline : null;
  const kind =
    normalizeHeadlineKind(src.headline_kind) ??
    normalizeHeadlineKind(headlineRaw?.kind) ??
    (ai.signal ? "ai-related" : c2paPresent ? "credentials" : "no-signals");
  const tone = normalizeTone(src.headline_tone ?? headlineRaw?.tone);
  const headline =
    cleanOptional(src.headline_title, 160) ??
    cleanOptional(headlineRaw?.title, 160) ??
    "Quick check complete";
  const summary =
    cleanOptional(src.headline_detail, 400) ??
    cleanOptional(headlineRaw?.detail, 400) ??
    "";
  const privacyRisk = cleanOptional(src.privacy_risk, 16) ?? "unknown";
  const fusionTier = cleanOptional(src.fusion_tier, 40) ?? "incomplete";

  const result = {
    ok: true,
    error: null,
    schemaVersion: Number.isInteger(src.schema_version) ? src.schema_version : null,
    abiVersion: Number.isInteger(src.abi_version) ? src.abi_version : null,
    format,
    mime,
    width,
    height,
    dimensions,
    bytes,
    sha256: normalizeSha256(src.sha256),
    verdict: {
      kind,
      tone,
      headline,
      summary,
    },
    c2pa,
    ai,
    watermark: { checked: false, status: "not-run" },
    fusionTier,
    privacyRisk,
    privacy: { risk: privacyRisk },
    clues: [],
    limitations: [
      "Quick inspect runs local C2PA cryptographic verification and metadata analysis only; pixel forensics and watermark detection are not run.",
    ],
    caveat: NEGATIVE_CAVEAT,
  };
  result.clues = buildClues(result);
  return result;
}

export function sanitizeResultForStorage(result, sourceMeta = {}) {
  const safeClues = Array.isArray(result?.clues)
    ? result.clues.slice(0, MAX_CLUES).map((clue) => ({
        id: sanitizeText(String(clue?.id ?? ""), 64) ?? "clue",
        kind: sanitizeText(String(clue?.kind ?? "info"), 32) ?? "info",
        tone: normalizeTone(clue?.tone),
        label: sanitizeText(String(clue?.label ?? ""), 160) ?? "",
        detail: sanitizeText(String(clue?.detail ?? ""), 280) ?? "",
        field: clue?.field ? sanitizeText(String(clue.field), 80) : null,
      }))
    : [];

  const c2paRaw = result?.c2pa && typeof result.c2pa === "object" ? result.c2pa : {};
  const signerRaw =
    c2paRaw.signer && typeof c2paRaw.signer === "object" ? c2paRaw.signer : null;
  const signer = signerRaw
    ? {
        signer: cleanOptional(signerRaw.signer, 120),
        commonName: cleanOptional(signerRaw.commonName, 120),
        issuer: cleanOptional(signerRaw.issuer, 160),
        time: cleanOptional(signerRaw.time, 64),
        alg: cleanOptional(signerRaw.alg, 32),
      }
    : null;

  const aiRaw = result?.ai && typeof result.ai === "object" ? result.ai : {};
  const errorRaw =
    result?.error && typeof result.error === "object" ? result.error : null;
  const watermarkRaw =
    result?.watermark && typeof result.watermark === "object" ? result.watermark : {};
  const privacyRisk =
    cleanOptional(result?.privacy?.risk, 16) ??
    cleanOptional(result?.privacyRisk, 16) ??
    "unknown";

  return {
    ok: Boolean(result?.ok),
    error: errorRaw
      ? {
          code: sanitizeText(String(errorRaw.code ?? "error"), 32) ?? "error",
          message: sanitizeText(String(errorRaw.message ?? ""), 480) ?? "",
          detectedFormat: cleanOptional(errorRaw.detectedFormat, 32),
          tip: cleanOptional(errorRaw.tip, 240),
        }
      : null,
    schemaVersion: Number.isInteger(result?.schemaVersion) ? result.schemaVersion : null,
    abiVersion: Number.isInteger(result?.abiVersion) ? result.abiVersion : null,
    format: result?.format ? cleanOptional(result.format, 16) : null,
    mime: result?.mime ? cleanOptional(result.mime, 64) : null,
    width: Number.isInteger(result?.width) ? Math.max(0, result.width) : null,
    height: Number.isInteger(result?.height) ? Math.max(0, result.height) : null,
    dimensions: cleanOptional(result?.dimensions, 40),
    bytes: Number.isFinite(result?.bytes) ? Math.max(0, Math.floor(result.bytes)) : 0,
    sha256: normalizeSha256(result?.sha256),
    verdict: {
      kind: sanitizeText(String(result?.verdict?.kind ?? "error"), 32) ?? "error",
      tone: normalizeTone(result?.verdict?.tone),
      headline:
        sanitizeText(String(result?.verdict?.headline ?? "Quick check complete"), 160) ??
        "Quick check complete",
      summary: sanitizeText(String(result?.verdict?.summary ?? ""), 400) ?? "",
    },
    c2pa: {
      present: Boolean(c2paRaw.present),
      status: sanitizeText(String(c2paRaw.status ?? "NotPresent"), 32) ?? "NotPresent",
      statusLabel:
        sanitizeText(
          String(
            c2paRaw.statusLabel ??
              (c2paRaw.present ? "Content Credentials present" : "Not present"),
          ),
          120,
        ) ?? "Not present",
      label: c2paRaw.present && c2paRaw.label ? cleanOptional(c2paRaw.label, 140) : null,
      signer,
      signerName: cleanOptional(c2paRaw.signerName, 120),
      signerIssuer: cleanOptional(c2paRaw.signerIssuer, 160),
      claimGenerator: cleanOptional(c2paRaw.claimGenerator, 160),
      signatureValid: Boolean(c2paRaw.signatureValid),
      trusted: Boolean(c2paRaw.trusted),
    },
    ai: {
      signal: Boolean(aiRaw.signal),
      generator: cleanOptional(aiRaw.generator, 80),
      family: cleanOptional(aiRaw.family, 80),
      status: sanitizeText(String(aiRaw.status ?? "None"), 32) ?? "None",
      summary: sanitizeText(String(aiRaw.summary ?? ""), 320) ?? "",
    },
    watermark: {
      checked: Boolean(watermarkRaw.checked),
      status: sanitizeText(String(watermarkRaw.status ?? "not-run"), 32) ?? "not-run",
    },
    fusionTier: cleanOptional(result?.fusionTier, 40),
    privacyRisk,
    privacy: { risk: privacyRisk },
    clues: safeClues,
    limitations: Array.isArray(result?.limitations)
      ? result.limitations
          .slice(0, 6)
          .map((item) => sanitizeText(String(item), 200))
          .filter(Boolean)
      : [],
    caveat: NEGATIVE_CAVEAT,
    sourceLabel: sanitizeText(String(sourceMeta.sourceLabel ?? "Image"), 80) ?? "Image",
    sourceKind: sanitizeText(String(sourceMeta.sourceKind ?? "web"), 24) ?? "web",
    checkedAt: sanitizeText(String(sourceMeta.checkedAt ?? new Date().toISOString()), 40) ?? "",
    clipboardWarning: Boolean(sourceMeta.clipboardWarning),
  };
}
