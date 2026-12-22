import type { Finding } from "../../shared/analysis";

/**
 * OpenAI Content Provenance adapter. Documentation reviewed 2026-09-14:
 * `POST https://api.openai.com/v1/content_provenance_checks`, multipart `file`,
 * synchronous, separate C2PA/SynthID result entries, nullable model/time.
 *
 * This module never logs or returns the credential or the raw provider body.
 * The adapter is inert until the activation gates in `activation.ts` pass and
 * an authorised caller invokes it.
 */

export const OPENAI_PROVENANCE_URL = "https://api.openai.com/v1/content_provenance_checks";
export const OPENAI_ADAPTER_DEADLINE_MS = 30_000;

const MAX_DEADLINE_MS = OPENAI_ADAPTER_DEADLINE_MS;
const MAX_RESPONSE_BYTES = 65_536;
const MAX_RESULTS = 16;
const MAX_ISSUER_LENGTH = 256;
const MAX_MODEL_LENGTH = 128;
const MAX_GENERATED_AT_LENGTH = 64;
const MAX_TECHNIQUE_LENGTH = 32;
const MAX_RETRY_AFTER_MS = 300_000;

const SUPPORTED_MEDIA_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

const RESULT_LIMITATIONS = [
  "The provider only reports its own signals; it does not detect other providers' provenance or watermarks.",
  "A not-detected result does not prove the image is human-made or unmodified.",
];

export type ProviderFindingKind = Finding["kind"];
export type ProviderDetection = Finding["detection"];
export type ProviderValidation = Finding["validation"];
export type ProviderScope = Finding["scope"];

export type ProviderFinding = Finding;

export type OpenAIErrorCode =
  | "activation_missing"
  | "invalid_input"
  | "access_denied"
  | "rate_limited"
  | "provider_error"
  | "malformed_response"
  | "timeout"
  | "cancelled"
  | "network_error";

export type OpenAICheckOutcome =
  | {
      ok: true;
      httpStatus: number;
      findings: ProviderFinding[];
      limitations: string[];
    }
  | {
      ok: false;
      httpStatus: number | null;
      errorCode: OpenAIErrorCode;
      message: string;
      retryAfterMs: number | null;
    };

export type FetchLike = (input: string, init: RequestInit) => Promise<Response>;

export type OpenAICheckOptions = {
  apiKey: string;
  /** Exact received image bytes; never a re-encoded preview. */
  bytes: Uint8Array;
  mediaType: string;
  signal?: AbortSignal;
  deadlineMs?: number;
  fetchImpl?: FetchLike;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

type Field<T> = { ok: true; value: T } | { ok: false };

function optionalString(value: unknown, maxLength: number): Field<string | null> {
  if (value === undefined || value === null) return { ok: true, value: null };
  if (typeof value !== "string" || value.length > maxLength) return { ok: false };
  return { ok: true, value };
}

function normaliseTechnique(value: string): string {
  const cleaned = value
    .toLowerCase()
    .replace(/[^a-z0-9_-]/g, "")
    .slice(0, MAX_TECHNIQUE_LENGTH);
  return cleaned.length > 0 ? cleaned : "unknown";
}

function readDetection(value: unknown): { detection: ProviderDetection; recognised: boolean } {
  if (value === "detected") return { detection: "detected", recognised: true };
  if (value === "not_detected") return { detection: "not_detected", recognised: true };
  return { detection: "inconclusive", recognised: false };
}

const VALIDATION_BY_STATE: Record<string, ProviderValidation> = {
  trusted: "trusted",
  valid: "valid_untrusted",
  invalid: "invalid",
  not_present: "not_present",
};

function c2paSummary(detection: ProviderDetection, validation: ProviderValidation): string {
  if (detection === "detected" && validation === "trusted") {
    return "OpenAI reports AI-generation Content Credentials (trusted).";
  }
  if (detection === "detected" && validation === "valid_untrusted") {
    return "OpenAI reports AI-generation Content Credentials (valid; signer trust not established).";
  }
  if (detection === "detected") {
    return "OpenAI reports AI-generation Content Credentials.";
  }
  if (detection === "not_detected") {
    return "OpenAI found no OpenAI-issued C2PA AI-generation credentials.";
  }
  return "OpenAI returned a C2PA result this app does not recognise.";
}

function synthidSummary(detection: ProviderDetection): string {
  if (detection === "detected") return "OpenAI's SynthID watermark was detected.";
  if (detection === "not_detected") return "OpenAI did not detect its SynthID watermark.";
  return "OpenAI returned a SynthID result this app does not recognise.";
}

type MappedEntry = { finding: ProviderFinding; note: string | null };

function mapC2paEntry(entry: Record<string, unknown>): MappedEntry | null {
  const { detection, recognised } = readDetection(entry.outcome);
  const issuer = optionalString(entry.issuer, MAX_ISSUER_LENGTH);
  const model = optionalString(entry.model, MAX_MODEL_LENGTH);
  const generatedAt = optionalString(entry.generated_at, MAX_GENERATED_AT_LENGTH);
  if (!issuer.ok || !model.ok || !generatedAt.ok) return null;

  let validation: ProviderValidation = "incomplete";
  let note: string | null = null;
  if (typeof entry.validation_state === "string") {
    validation = VALIDATION_BY_STATE[entry.validation_state] ?? "incomplete";
    if (validation === "incomplete") note = "An unrecognised C2PA validation state was reported.";
  } else if (entry.validation_state === undefined || entry.validation_state === null) {
    note = "The C2PA result did not include a validation state.";
  } else {
    return null;
  }
  if (!recognised) note = "An unrecognised result outcome was reported as inconclusive.";

  const aiRelated = detection === "detected";
  return {
    finding: {
      kind: "c2pa",
      technique: "c2pa",
      detection,
      validation,
      scope: aiRelated ? "generation" : "unknown",
      aiRelated,
      issuer: issuer.value,
      model: model.value,
      generatedAt: generatedAt.value,
      fieldPath: null,
      summary: c2paSummary(detection, validation),
    },
    note,
  };
}

function mapSynthidEntry(entry: Record<string, unknown>): MappedEntry | null {
  const { detection, recognised } = readDetection(entry.outcome);
  const issuer = optionalString(entry.issuer, MAX_ISSUER_LENGTH);
  const model = optionalString(entry.model, MAX_MODEL_LENGTH);
  const generatedAt = optionalString(entry.generated_at, MAX_GENERATED_AT_LENGTH);
  if (!issuer.ok || !model.ok || !generatedAt.ok) return null;

  const aiRelated = detection === "detected";
  return {
    finding: {
      kind: "watermark",
      technique: "synthid",
      detection,
      validation: "not_applicable",
      scope: aiRelated ? "generation" : "unknown",
      aiRelated,
      issuer: issuer.value,
      model: model.value,
      generatedAt: generatedAt.value,
      fieldPath: null,
      summary: synthidSummary(detection),
    },
    note: recognised ? null : "An unrecognised result outcome was reported as inconclusive.",
  };
}

function mapUnknownEntry(entry: Record<string, unknown>): MappedEntry {
  const { detection } = readDetection(entry.outcome);
  const rawType = typeof entry.type === "string" ? entry.type : "unknown";
  return {
    finding: {
      kind: "unknown",
      technique: normaliseTechnique(rawType),
      detection,
      validation: "incomplete",
      scope: "unknown",
      aiRelated: false,
      issuer: null,
      model: null,
      generatedAt: null,
      fieldPath: null,
      summary: "OpenAI returned a result type this app does not recognise.",
    },
    note: "An unrecognised result type was reported as inconclusive.",
  };
}

function mappingFailure(message: string): OpenAICheckOutcome {
  return {
    ok: false,
    httpStatus: 200,
    errorCode: "malformed_response",
    message,
    retryAfterMs: null,
  };
}

/**
 * Maps a documented response envelope. Unknown variants become inconclusive
 * findings, never negatives, and malformed payloads become adapter errors.
 */
export function mapOpenAIProvenanceResponse(payload: unknown): OpenAICheckOutcome {
  if (!isRecord(payload)) return mappingFailure("The provider response was not an object.");
  if (payload.object !== "content_provenance_check") {
    return mappingFailure("The provider response had an unexpected object type.");
  }
  if (typeof payload.created_at !== "number" || !Number.isFinite(payload.created_at)) {
    return mappingFailure("The provider response had an invalid creation time.");
  }
  if (!Array.isArray(payload.results) || payload.results.length > MAX_RESULTS) {
    return mappingFailure("The provider response had an invalid results list.");
  }

  const findings: ProviderFinding[] = [];
  const notes = new Set<string>();

  for (const entry of payload.results) {
    if (!isRecord(entry) || typeof entry.type !== "string") {
      return mappingFailure("The provider response contained an invalid result entry.");
    }

    const mapped =
      entry.type === "c2pa"
        ? mapC2paEntry(entry)
        : entry.type === "synthid"
          ? mapSynthidEntry(entry)
          : mapUnknownEntry(entry);
    if (mapped === null) {
      return mappingFailure("The provider response contained an invalid result field.");
    }

    findings.push(mapped.finding);
    if (mapped.note) notes.add(mapped.note);
  }

  return {
    ok: true,
    httpStatus: 200,
    findings,
    limitations: [...RESULT_LIMITATIONS, ...notes],
  };
}

/** Builds the multipart body from the exact received bytes without re-encoding. */
export function buildOpenAIFormData(bytes: Uint8Array, mediaType: string): FormData | null {
  if (!SUPPORTED_MEDIA_TYPES.has(mediaType)) return null;
  const form = new FormData();
  form.append("file", new File([bytes.slice()], "image", { type: mediaType }));
  return form;
}

type BoundedJson = { ok: true; value: unknown } | { ok: false };

async function readBoundedJson(response: Response, limit: number): Promise<BoundedJson> {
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
  errorCode: OpenAIErrorCode,
  message: string,
  httpStatus: number | null,
  retryAfterMs: number | null = null,
): OpenAICheckOutcome {
  return { ok: false, httpStatus, errorCode, message, retryAfterMs };
}

function failureForStatus(status: number, retryAfter: string | null): OpenAICheckOutcome {
  if (status === 400) {
    return failure("invalid_input", "The provider rejected the file as malformed or unsupported.", status);
  }
  if (status === 401 || status === 403) {
    return failure("access_denied", "The provider rejected the credential.", status);
  }
  if (status === 404) {
    return failure(
      "access_denied",
      "The provider reports this organisation does not have access to the content provenance API.",
      status,
    );
  }
  if (status === 429) {
    return failure(
      "rate_limited",
      "The provider rate limit was reached; retry later with fresh consent and quota.",
      status,
      parseRetryAfterMs(retryAfter),
    );
  }
  if (status >= 500) return failure("provider_error", "The provider reported a server error.", status);
  return failure("provider_error", "The provider returned an unexpected status.", status);
}

/** Sends one original image. Callers own consent, quota and deadline policy. */
export async function runOpenAICheck(options: OpenAICheckOptions): Promise<OpenAICheckOutcome> {
  const apiKey = options.apiKey.trim();
  if (apiKey.length === 0) {
    return failure("activation_missing", "No provider credential is configured.", null);
  }

  const form = buildOpenAIFormData(options.bytes, options.mediaType);
  if (!form) {
    return failure("invalid_input", "The image type is not supported by this provider.", null);
  }

  const requestedDeadline = options.deadlineMs ?? MAX_DEADLINE_MS;
  const deadlineMs = Math.min(Math.max(requestedDeadline, 1), MAX_DEADLINE_MS);
  const timeoutSignal = AbortSignal.timeout(deadlineMs);
  const signals = options.signal ? [options.signal, timeoutSignal] : [timeoutSignal];
  const signal = AbortSignal.any(signals);
  const fetchImpl: FetchLike = options.fetchImpl ?? ((input, init) => fetch(input, init));

  let response: Response;
  try {
    response = await fetchImpl(OPENAI_PROVENANCE_URL, {
      method: "POST",
      headers: { authorization: `Bearer ${apiKey}`, accept: "application/json" },
      body: form,
      // workerd rejects "error"; "manual" plus the status check below refuses
      // redirects instead of following them to an unexpected origin.
      redirect: "manual",
      signal,
    });
  } catch {
    if (options.signal?.aborted) {
      return failure("cancelled", "The check was cancelled.", null);
    }
    if (timeoutSignal.aborted) {
      return failure("timeout", "The provider did not respond within the deadline.", null);
    }
    return failure("network_error", "The provider could not be reached.", null);
  }

  if (response.status >= 300 && response.status < 400) {
    return failure("provider_error", "The provider returned an unexpected redirect.", response.status);
  }
  if (!response.ok) {
    return failureForStatus(response.status, response.headers.get("retry-after"));
  }

  const read = await readBoundedJson(response, MAX_RESPONSE_BYTES);
  if (!read.ok) {
    return failure("malformed_response", "The provider returned an unreadable response.", response.status);
  }

  const mapped = mapOpenAIProvenanceResponse(read.value);
  return mapped.ok ? { ...mapped, httpStatus: response.status } : { ...mapped, httpStatus: response.status };
}
