import type { Finding } from "../../shared/analysis";
import { getGoogleAccessToken, type FetchLike } from "./googleAuth.ts";
import type { OpenAIErrorCode } from "./openai";

/**
 * Google Cloud Verify AI (`ai-content-detection:detectContent`) adapter.
 *
 * Official documentation reviewed 2026-12-26 (page last updated 2026-12-23 UTC):
 *   https://docs.cloud.google.com/gemini/platform/models/safety/verify-ai
 *
 * Contract:
 *   POST https://aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/global/publishers/google/models/ai-content-detection:detectContent
 *   Headers: Authorization: Bearer <token>, X-Goog-User-Project: <PROJECT_ID>, Content-Type: application/json
 *   Body: { content: { parts: [{ inlineData: { mimeType, data: "<base64>" } }] } }
 *   Supported formats: JPEG, PNG, WebP (up to 20 MiB decoded; app keeps stricter 10 MiB cap).
 *   Access: Allowlist-only on Google Cloud ("Commercial access to Verify AI on GCP").
 *
 * Epistemic invariants:
 * - `aiGeneratedLikelihood` is a probabilistic/statistical pixel + embedded-signature score.
 *   It NEVER maps to `kind: "watermark"` or `validation: "trusted"` so it can never be
 *   mistaken for cryptographic proof or override verified C2PA credentials.
 * - `c2pa[].outcome === "VALID_MANIFEST"` maps conservatively to `validation: "valid_untrusted"`
 *   because Google documents that `VALID_MANIFEST` validates the signature chain without
 *   exposing the issuing CA or guaranteeing assertion truthfulness.
 * - `claimGenerator` is NEVER promoted to `issuer` per Google's own documentation warning.
 * - Raw upstream response bodies, access tokens, service account keys, and project IDs are
 *   never returned in errors or client payloads.
 */

export const GOOGLE_VERIFY_AI_ORIGIN = "https://aiplatform.googleapis.com";
export const GOOGLE_VERIFY_AI_MODEL = "ai-content-detection";
export const GOOGLE_ADAPTER_DEADLINE_MS = 30_000;
export const GOOGLE_VERIFY_AI_TECHNIQUE = "google-verify-ai";

const MAX_DEADLINE_MS = GOOGLE_ADAPTER_DEADLINE_MS;
const MAX_RESPONSE_BYTES = 131_072;
const MAX_C2PA_ENTRIES = 16;
const MAX_ARRAY_STRINGS = 64;
const MAX_ISSUER_LENGTH = 256;
const MAX_MODEL_LENGTH = 128;
const MAX_TIMESTAMP_LENGTH = 64;
const MAX_RETRY_AFTER_MS = 300_000;

/** GCP project IDs: 6–30 lowercase letters, digits, or hyphens; starts with letter, ends with letter/digit. */
const GCP_PROJECT_ID_PATTERN = /^[a-z][a-z0-9-]{4,28}[a-z0-9]$/;
const SUPPORTED_MEDIA_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

const LIKELIHOOD_LEVELS = new Set([
  "VERY_LOW",
  "LOW",
  "MEDIUM",
  "HIGH",
  "VERY_HIGH",
  "AI_GENERATED_LIKELIHOOD_UNSPECIFIED",
]);

const REAL_LIFE_CREATION_TYPES = new Set([
  "REAL_LIFE_CAPTURE",
  "REAL_LIFE_CAPTURE_WITH_IN_LINE_NON_GENAI_ENHANCEMENTS",
  "REAL_LIFE_STITCHED_CAPTURE",
]);

const GENAI_CREATION_TYPES = new Set(["FULLY_GENAI_CREATION", "PARTLY_GENAI_CREATION"]);

const ALLOWED_NON_GENAI_ACTIONS = new Set([
  "ADJUSTED_COLOR_USING_NON_GENAI_TOOLS",
  "CHANGED_ORIENTATION",
  "CROPPED_USING_NON_GENAI_TOOLS",
  "DELETED_CONTENT_USING_NON_GENAI_TOOLS",
  "EDITED_USING_NON_GENAI_TOOLS",
  "EDITED_METADATA",
  "ENHANCED_WITHOUT_CHANGING_CONTENT",
  "STYLIZED_USING_NON_GENAI_FILTERS",
  "REMOVED_SENSITIVE_METADATA",
]);

const BASE_LIMITATIONS = [
  "Google Verify AI's likelihood level is a statistical detection signal, not cryptographic proof of AI or human authorship.",
  "A LOW or VERY_LOW likelihood, or absent C2PA manifest, does not prove an image is human-made.",
  "Verify AI's VALID_MANIFEST verifies the signature chain without exposing the issuing CA; signer trust is not independently established by this remote summary alone.",
];

export type GoogleErrorCode = OpenAIErrorCode;

export type GoogleCheckOutcome =
  | {
      ok: true;
      httpStatus: number;
      findings: Finding[];
      limitations: string[];
    }
  | {
      ok: false;
      httpStatus: number | null;
      errorCode: GoogleErrorCode;
      message: string;
      retryAfterMs: number | null;
    };

export type GoogleVerifyAICheckOptions = {
  projectId: string;
  /** Either a service account JSON string (production & dev) or a pre-minted OAuth access token (dev/CLI). */
  serviceAccountJson?: string;
  accessToken?: string;
  /** Exact received image bytes; never a re-encoded preview. */
  bytes: Uint8Array;
  mediaType: string;
  signal?: AbortSignal;
  deadlineMs?: number;
  fetchImpl?: FetchLike;
  now?: () => number;
};

export function isValidGcpProjectId(projectId: string | undefined): projectId is string {
  return typeof projectId === "string" && GCP_PROJECT_ID_PATTERN.test(projectId.trim());
}

/** Builds the pinned global Verify AI REST URL for a validated GCP project ID. */
export function buildGoogleVerifyAIUrl(projectId: string): string | null {
  const trimmed = projectId.trim();
  if (!isValidGcpProjectId(trimmed)) return null;
  return `${GOOGLE_VERIFY_AI_ORIGIN}/v1/projects/${trimmed}/locations/global/publishers/google/models/${GOOGLE_VERIFY_AI_MODEL}:detectContent`;
}

/** Chunk-safe, padding-preserving base64 encoder for exact binary bytes in Web/Workers runtimes. */
export function encodeBytesBase64(bytes: Uint8Array): string {
  const CHUNK_SIZE = 30_720; // Multiple of 3 so every non-final chunk encodes without '=' padding.
  const parts: string[] = [];
  for (let offset = 0; offset < bytes.byteLength; offset += CHUNK_SIZE) {
    const end = Math.min(offset + CHUNK_SIZE, bytes.byteLength);
    let binary = "";
    for (let i = offset; i < end; i += 1) {
      binary += String.fromCharCode(bytes[i]!);
    }
    parts.push(btoa(binary));
  }
  return parts.join("");
}

/** Builds the documented `:detectContent` JSON payload from exact received image bytes. */
export function buildGoogleVerifyAIRequestBody(
  bytes: Uint8Array,
  mediaType: string,
): {
  content: { parts: [{ inlineData: { mimeType: string; data: string } }] };
} | null {
  if (!SUPPORTED_MEDIA_TYPES.has(mediaType) || bytes.byteLength === 0) return null;
  return {
    content: {
      parts: [
        {
          inlineData: {
            mimeType: mediaType,
            data: encodeBytesBase64(bytes),
          },
        },
      ],
    },
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

type Field<T> = { ok: true; value: T } | { ok: false };

function optionalString(value: unknown, maxLength: number): Field<string | null> {
  if (value === undefined || value === null) return { ok: true, value: null };
  if (typeof value !== "string" || value.length > maxLength) return { ok: false };
  const trimmed = value.trim();
  return { ok: true, value: trimmed.length > 0 ? trimmed : null };
}

function optionalStringArray(value: unknown, maxItems: number, maxLength: number): Field<string[]> {
  if (value === undefined || value === null) return { ok: true, value: [] };
  if (!Array.isArray(value) || value.length > maxItems) return { ok: false };
  const out: string[] = [];
  for (const item of value) {
    if (typeof item !== "string" || item.length > maxLength) return { ok: false };
    out.push(item);
  }
  return { ok: true, value: out };
}

function mappingFailure(message: string): GoogleCheckOutcome {
  return {
    ok: false,
    httpStatus: 200,
    errorCode: "malformed_response",
    message,
    retryAfterMs: null,
  };
}

function mapLikelihoodFinding(
  likelihood: string,
  modelVersion: string | null,
): { finding: Finding; note: string | null } {
  const base = {
    // Keep statistical detection out of `kind: "watermark"` and `validation: "trusted"`
    // so it never claims cryptographic proof or overrides verified C2PA credentials.
    kind: "unknown" as const,
    technique: GOOGLE_VERIFY_AI_TECHNIQUE,
    validation: "not_applicable" as const,
    issuer: "Google Cloud Verify AI",
    model: modelVersion,
    generatedAt: null,
    fieldPath: `aiGeneratedLikelihood:${likelihood}`,
  };

  if (likelihood === "VERY_HIGH") {
    return {
      finding: {
        ...base,
        detection: "detected",
        scope: "generation",
        aiRelated: true,
        summary:
          "Google Verify AI reported a very high statistical AI-generation likelihood (VERY_HIGH). Statistical signal — not cryptographic proof.",
      },
      note: null,
    };
  }
  if (likelihood === "HIGH") {
    return {
      finding: {
        ...base,
        detection: "detected",
        scope: "generation",
        aiRelated: true,
        summary:
          "Google Verify AI reported a high statistical AI-generation likelihood (HIGH). Statistical signal — not cryptographic proof.",
      },
      note: null,
    };
  }
  if (likelihood === "MEDIUM") {
    return {
      finding: {
        ...base,
        detection: "detected",
        scope: "unknown",
        aiRelated: true,
        summary:
          "Google Verify AI reported a moderate/ambiguous AI-generation likelihood (MEDIUM), which can occur with partial AI edits, 3D/digital art, or heavy re-encoding.",
      },
      note: null,
    };
  }
  if (likelihood === "LOW") {
    return {
      finding: {
        ...base,
        detection: "not_detected",
        scope: "unknown",
        aiRelated: false,
        summary:
          "Google Verify AI reported a weak statistical AI-generation signal (LOW). Does not prove human authorship.",
      },
      note: null,
    };
  }
  if (likelihood === "VERY_LOW") {
    return {
      finding: {
        ...base,
        detection: "not_detected",
        scope: "unknown",
        aiRelated: false,
        summary:
          "Google Verify AI reported minimal to no statistical AI-generation signal (VERY_LOW). Does not prove human authorship.",
      },
      note: null,
    };
  }
  if (likelihood === "AI_GENERATED_LIKELIHOOD_UNSPECIFIED") {
    return {
      finding: {
        ...base,
        detection: "inconclusive",
        scope: "unknown",
        aiRelated: false,
        summary: "Google Verify AI did not return a statistical AI-generation likelihood level.",
      },
      note: "Google Verify AI returned AI_GENERATED_LIKELIHOOD_UNSPECIFIED.",
    };
  }
  return {
    finding: {
      ...base,
      fieldPath: "aiGeneratedLikelihood:unrecognised",
      detection: "inconclusive",
      scope: "unknown",
      aiRelated: false,
      summary: "Google Verify AI returned an unrecognised likelihood level.",
    },
    note: "An unrecognised Verify AI likelihood level was reported as inconclusive.",
  };
}

function mapC2paEntry(
  entry: Record<string, unknown>,
): { finding: Finding; note: string | null } | null {
  if (typeof entry.outcome !== "string") return null;
  const outcome = entry.outcome;

  if (outcome === "NOT_DETECTED") {
    return {
      finding: {
        kind: "c2pa",
        technique: "c2pa",
        detection: "not_detected",
        validation: "not_present",
        scope: "unknown",
        aiRelated: false,
        issuer: null,
        model: null,
        generatedAt: null,
        fieldPath: null,
        summary: "Google Verify AI found no C2PA Content Credentials manifest.",
      },
      note: null,
    };
  }

  if (outcome === "INVALID_MANIFEST") {
    return {
      finding: {
        kind: "c2pa",
        technique: "c2pa",
        detection: "detected",
        validation: "invalid",
        scope: "unknown",
        aiRelated: false,
        issuer: null,
        model: null,
        generatedAt: null,
        fieldPath: null,
        summary:
          "Google Verify AI found a C2PA manifest that failed cryptographic or structural validation.",
      },
      note: null,
    };
  }

  if (outcome === "UNSUPPORTED_FORMAT") {
    return {
      finding: {
        kind: "c2pa",
        technique: "c2pa",
        detection: "inconclusive",
        validation: "incomplete",
        scope: "unknown",
        aiRelated: false,
        issuer: null,
        model: null,
        generatedAt: null,
        fieldPath: null,
        summary: "Google Verify AI reported that C2PA extraction is unsupported for this format.",
      },
      note: "Google Verify AI does not support C2PA extraction for this image format.",
    };
  }

  if (outcome !== "VALID_MANIFEST") {
    return {
      finding: {
        kind: "c2pa",
        technique: "c2pa",
        detection: "inconclusive",
        validation: "incomplete",
        scope: "unknown",
        aiRelated: false,
        issuer: null,
        model: null,
        generatedAt: null,
        fieldPath: null,
        summary: "Google Verify AI returned a C2PA outcome this app does not recognise.",
      },
      note: "An unrecognised Verify AI C2PA outcome was reported as inconclusive.",
    };
  }

  const rawManifest = entry.manifest;
  if (rawManifest !== undefined && rawManifest !== null && !isRecord(rawManifest)) {
    return null;
  }
  const manifest = isRecord(rawManifest) ? rawManifest : {};

  const creationTypes = optionalStringArray(manifest.creationTypes, MAX_ARRAY_STRINGS, 96);
  const actions = optionalStringArray(manifest.actions, MAX_ARRAY_STRINGS, 96);
  const signerOrganization = optionalString(manifest.signerOrganization, MAX_ISSUER_LENGTH);
  const signerCommonName = optionalString(manifest.signerCommonName, MAX_ISSUER_LENGTH);
  const claimGenerator = optionalString(manifest.claimGenerator, MAX_MODEL_LENGTH);
  const signTime = optionalString(manifest.signTime, MAX_TIMESTAMP_LENGTH);
  if (
    !creationTypes.ok ||
    !actions.ok ||
    !signerOrganization.ok ||
    !signerCommonName.ok ||
    !claimGenerator.ok ||
    !signTime.ok
  ) {
    return null;
  }

  // Per Google Verify AI docs: never rely on claimGenerator for signer identity.
  const issuer =
    signerOrganization.value &&
    signerCommonName.value &&
    signerOrganization.value !== signerCommonName.value
      ? `${signerOrganization.value} (${signerCommonName.value})`
      : (signerOrganization.value ?? signerCommonName.value ?? null);

  const hasFullGenAi = creationTypes.value.includes("FULLY_GENAI_CREATION");
  const hasPartlyGenAi = creationTypes.value.includes("PARTLY_GENAI_CREATION");
  const hasGenAiAction = actions.value.some((action) => /_USING_GENAI_/.test(action));
  const hasPossibleGenAi =
    creationTypes.value.some((type) => /_WHICH_MAY_CONTAIN_GENAI_CONTENT$/.test(type)) ||
    actions.value.some((action) => /_POSSIBLY_POWERED_BY_GENAI$/.test(action));
  const onlyRealLifeCapture =
    creationTypes.value.length > 0 &&
    creationTypes.value.every((type) => REAL_LIFE_CREATION_TYPES.has(type)) &&
    actions.value.every((action) => ALLOWED_NON_GENAI_ACTIONS.has(action));

  let scope: Finding["scope"] = "unknown";
  let aiRelated = false;
  let summary =
    "Google Verify AI verified a C2PA signature chain (issuing CA trust not independently confirmed).";

  if (hasFullGenAi) {
    scope = "generation";
    aiRelated = true;
    summary =
      "Google Verify AI reports a valid C2PA manifest asserting full generative AI creation (signer CA not independently trusted).";
  } else if (hasPartlyGenAi || hasGenAiAction) {
    scope = "edit";
    aiRelated = true;
    summary =
      "Google Verify AI reports a valid C2PA manifest recording generative AI creation or editing (signer CA not independently trusted).";
  } else if (onlyRealLifeCapture && !hasPossibleGenAi) {
    scope = "capture";
    aiRelated = false;
    summary =
      "Google Verify AI reports a valid C2PA manifest asserting real-life capture with no generative AI actions recorded (signer CA not independently trusted).";
  } else if (hasPossibleGenAi) {
    scope = "unknown";
    aiRelated = false;
    summary =
      "Google Verify AI reports a valid C2PA manifest noting tools or compositions that may involve generative AI (signer CA not independently trusted).";
  } else if (
    creationTypes.value.some(
      (type) => !GENAI_CREATION_TYPES.has(type) && type === "NON_GENAI_DIGITAL_CREATION",
    )
  ) {
    scope = "unknown";
    aiRelated = false;
    summary =
      "Google Verify AI reports a valid C2PA manifest asserting non-generative digital creation (signer CA not independently trusted).";
  }

  return {
    finding: {
      kind: "c2pa",
      technique: "c2pa",
      detection: "detected",
      // Conservative per Google docs: VALID_MANIFEST validates the signature chain
      // without exposing the issuing CA or guaranteeing assertion truthfulness.
      validation: "valid_untrusted",
      scope,
      aiRelated,
      issuer,
      model: claimGenerator.value,
      generatedAt: signTime.value,
      fieldPath: null,
      summary,
    },
    note: null,
  };
}

/**
 * Maps a documented Verify AI `DetectContentResponse` payload into canonical findings.
 * Malformed payloads fail cleanly; unknown enum variants degrade to inconclusive.
 */
export function mapGoogleVerifyAIResponse(payload: unknown): GoogleCheckOutcome {
  if (!isRecord(payload)) {
    return mappingFailure("The provider response was not an object.");
  }

  const rawLikelihood = payload.aiGeneratedLikelihood;
  if (rawLikelihood !== undefined && typeof rawLikelihood !== "string") {
    return mappingFailure("The provider response had an invalid likelihood field.");
  }

  const modelVersion = optionalString(payload.modelVersion, MAX_MODEL_LENGTH);
  if (!modelVersion.ok) {
    return mappingFailure("The provider response had an invalid model version.");
  }

  const rawC2pa = payload.c2pa;
  if (rawC2pa !== undefined && (!Array.isArray(rawC2pa) || rawC2pa.length > MAX_C2PA_ENTRIES)) {
    return mappingFailure("The provider response had an invalid C2PA results list.");
  }

  if (rawLikelihood === undefined && (rawC2pa === undefined || rawC2pa.length === 0)) {
    return mappingFailure("The provider response did not include detection or C2PA results.");
  }

  const findings: Finding[] = [];
  const notes = new Set<string>();

  if (typeof rawLikelihood === "string") {
    const mapped = mapLikelihoodFinding(rawLikelihood, modelVersion.value);
    findings.push(mapped.finding);
    if (mapped.note) notes.add(mapped.note);
    if (!LIKELIHOOD_LEVELS.has(rawLikelihood)) {
      notes.add("An unrecognised Verify AI likelihood level was reported as inconclusive.");
    }
  }

  if (Array.isArray(rawC2pa)) {
    for (const entry of rawC2pa) {
      if (!isRecord(entry)) {
        return mappingFailure("The provider response contained an invalid C2PA entry.");
      }
      const mapped = mapC2paEntry(entry);
      if (!mapped) {
        return mappingFailure("The provider response contained an invalid C2PA manifest field.");
      }
      findings.push(mapped.finding);
      if (mapped.note) notes.add(mapped.note);
    }
  }

  return {
    ok: true,
    httpStatus: 200,
    findings,
    limitations: [...BASE_LIMITATIONS, ...notes],
  };
}

async function readBoundedJson(
  response: Response,
  limit: number,
): Promise<{ ok: true; value: unknown } | { ok: false }> {
  const body = response.body;
  if (!body) return { ok: false };

  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      total += value.byteLength;
      if (total > limit) {
        await reader.cancel();
        return { ok: false };
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return { ok: true, value: JSON.parse(new TextDecoder().decode(merged)) as unknown };
  } catch {
    return { ok: false };
  }
}

function parseRetryAfterMs(header: string | null): number | null {
  if (!header) return null;
  const seconds = Number(header.trim());
  if (!Number.isFinite(seconds) || seconds <= 0) return null;
  return Math.min(Math.round(seconds * 1000), MAX_RETRY_AFTER_MS);
}

function failure(
  errorCode: GoogleErrorCode,
  message: string,
  httpStatus: number | null,
  retryAfterMs: number | null = null,
): GoogleCheckOutcome {
  return { ok: false, httpStatus, errorCode, message, retryAfterMs };
}

function failureForStatus(status: number, retryAfter: string | null): GoogleCheckOutcome {
  if (status === 400) {
    return failure(
      "invalid_input",
      "Google Verify AI rejected the image as malformed or unsupported.",
      status,
    );
  }
  if (status === 401 || status === 403 || status === 404) {
    return failure(
      "access_denied",
      "Google Cloud denied access to Verify AI (project may not be allowlisted or credentials lack permission).",
      status,
    );
  }
  if (status === 429) {
    return failure(
      "rate_limited",
      "Google Verify AI rate limit or quota was reached; retry later with fresh consent.",
      status,
      parseRetryAfterMs(retryAfter),
    );
  }
  if (status === 504) {
    return failure("timeout", "Google Verify AI timed out while processing the image.", status);
  }
  if (status >= 500) {
    return failure("provider_error", "Google Verify AI reported a temporary server error.", status);
  }
  return failure("provider_error", "Google Verify AI returned an unexpected status.", status);
}

/** Sends one original image to Google Cloud Verify AI. Callers own consent, quota, and deadline policy. */
export async function runGoogleVerifyAICheck(
  options: GoogleVerifyAICheckOptions,
): Promise<GoogleCheckOutcome> {
  const endpointUrl = buildGoogleVerifyAIUrl(options.projectId);
  if (!endpointUrl) {
    return failure("activation_missing", "Google Cloud project configuration is invalid.", null);
  }

  const requestBody = buildGoogleVerifyAIRequestBody(options.bytes, options.mediaType);
  if (!requestBody) {
    return failure("invalid_input", "The image type is not supported by Google Verify AI.", null);
  }

  const requestedDeadline = options.deadlineMs ?? MAX_DEADLINE_MS;
  const deadlineMs = Math.min(Math.max(requestedDeadline, 1), MAX_DEADLINE_MS);
  const timeoutSignal = AbortSignal.timeout(deadlineMs);
  const signal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
  const fetchImpl: FetchLike = options.fetchImpl ?? ((input, init) => fetch(input, init));

  let bearerToken = options.accessToken?.trim() ?? "";
  if (bearerToken.length === 0) {
    const serviceAccountJson = options.serviceAccountJson?.trim() ?? "";
    if (serviceAccountJson.length === 0) {
      return failure(
        "activation_missing",
        "No Google Cloud credential is configured for Verify AI.",
        null,
      );
    }
    const tokenOutcome = await getGoogleAccessToken({
      serviceAccountJson,
      signal,
      fetchImpl,
      now: options.now,
    });
    if (!tokenOutcome.ok) {
      return failure(tokenOutcome.errorCode, tokenOutcome.message, null);
    }
    bearerToken = tokenOutcome.accessToken;
  }

  let response: Response;
  try {
    response = await fetchImpl(endpointUrl, {
      method: "POST",
      headers: {
        authorization: `Bearer ${bearerToken}`,
        "x-goog-user-project": options.projectId.trim(),
        "content-type": "application/json",
        accept: "application/json",
      },
      body: JSON.stringify(requestBody),
      redirect: "manual",
      signal,
    });
  } catch {
    if (options.signal?.aborted) {
      return failure("cancelled", "The check was cancelled.", null);
    }
    if (timeoutSignal.aborted) {
      return failure("timeout", "Google Verify AI did not respond within the deadline.", null);
    }
    return failure("network_error", "Google Verify AI could not be reached.", null);
  }

  if (response.status >= 300 && response.status < 400) {
    return failure(
      "provider_error",
      "Google Verify AI returned an unexpected redirect.",
      response.status,
    );
  }
  if (!response.ok) {
    return failureForStatus(response.status, response.headers.get("retry-after"));
  }

  const read = await readBoundedJson(response, MAX_RESPONSE_BYTES);
  if (!read.ok) {
    return failure(
      "malformed_response",
      "Google Verify AI returned an unreadable response.",
      response.status,
    );
  }

  const mapped = mapGoogleVerifyAIResponse(read.value);
  return mapped.ok
    ? { ...mapped, httpStatus: response.status }
    : { ...mapped, httpStatus: response.status };
}
