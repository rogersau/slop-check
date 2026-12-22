import type {
  CheckResult,
  CredentialValidation,
  Detection,
  EvidenceKind,
  Finding,
  FindingScope,
  RunStatus,
} from "../domain/analysis";
import {
  TURNSTILE_TOKEN_HEADER,
  type RemoteCapabilities,
  type RemoteEvent,
  type TurnstileCapabilities,
} from "../../shared/remote";

const CLIENT_MESSAGES: Record<string, string> = {
  remote_checks_disabled: "Additional checks are not available right now.",
  invalid_provider: "That provider is not available for this check.",
  consent_required: "Please confirm the provider disclosure before checking.",
  invalid_scan_id: "This scan is no longer valid. Please start again.",
  unsupported_media_type: "This image format is not supported by the provider.",
  payload_too_large: "This image is too large for the additional check.",
  invalid_body: "The image could not be sent for the additional check.",
  invalid_image: "The provider could not read this image.",
  forbidden_origin: "This request could not be verified from the current page.",
  rate_limited: "Too many requests right now. Please wait a moment and try again.",
  rate_limiter_unavailable: "Additional checks are temporarily unavailable.",
  turnstile_not_configured: "Additional checks are not available right now.",
  turnstile_required: "Please complete the verification check before sending.",
  turnstile_failed: "Verification failed. Please complete the check again.",
  turnstile_replayed: "That verification check was already used. Please complete a fresh check.",
  turnstile_unavailable:
    "Verification is temporarily unavailable. Your local findings are still available.",
  quota_exhausted: "Additional checks are temporarily unavailable.",
  quota_unavailable: "Additional checks are temporarily unavailable.",
  timeout: "The additional check took too long. Your local findings are still available.",
};

export const REMOTE_DEADLINE_MS = 45_000;
export const CAPABILITIES_DEADLINE_MS = 5_000;
const MAX_RESPONSE_BYTES = 1024 * 1024;
const MAX_EVENT_BYTES = 256 * 1024;
const MAX_JSON_BYTES = 64 * 1024;

function requestDeadline(parent: AbortSignal | undefined, milliseconds: number) {
  const controller = new AbortController();
  let timedOut = false;
  const onAbort = () => controller.abort();
  if (parent?.aborted) controller.abort();
  parent?.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, milliseconds);
  return {
    signal: controller.signal,
    expired: () => timedOut,
    dispose: () => {
      clearTimeout(timer);
      parent?.removeEventListener("abort", onAbort);
    },
  };
}

async function boundedJson(response: Response): Promise<unknown> {
  if (!response.body) throw new RemoteCheckProtocolError();
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let text = "";
  let bytes = 0;
  try {
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) break;
      bytes += chunk.value.byteLength;
      if (bytes > MAX_JSON_BYTES) throw new RemoteCheckProtocolError();
      text += decoder.decode(chunk.value, { stream: true });
    }
    return JSON.parse(text + decoder.decode()) as unknown;
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

const RUN_STATUSES: readonly RunStatus[] = [
  "queued",
  "running",
  "completed",
  "skipped",
  "unavailable",
  "error",
  "cancelled",
];
const EVIDENCE_KINDS: readonly EvidenceKind[] = ["c2pa", "watermark", "metadata", "unknown"];
const DETECTIONS: readonly Detection[] = ["detected", "not_detected", "inconclusive"];
const VALIDATIONS: readonly CredentialValidation[] = [
  "trusted",
  "valid_untrusted",
  "invalid",
  "not_present",
  "incomplete",
  "not_applicable",
];
const SCOPES: readonly FindingScope[] = ["generation", "edit", "ingredient", "capture", "unknown"];

type UnknownRecord = Record<string, unknown>;

function isRecord(value: unknown): value is UnknownRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasString(
  value: UnknownRecord,
  key: string,
): value is UnknownRecord & Record<string, string> {
  return typeof value[key] === "string";
}

function hasNullableString(
  value: UnknownRecord,
  key: string,
): value is UnknownRecord & Record<string, string | null> {
  return value[key] === null || typeof value[key] === "string";
}

function includes<T extends string>(values: readonly T[], value: unknown): value is T {
  return typeof value === "string" && values.includes(value as T);
}

function isFinding(value: unknown): value is Finding {
  if (!isRecord(value)) return false;
  return (
    includes(EVIDENCE_KINDS, value.kind) &&
    hasString(value, "technique") &&
    includes(DETECTIONS, value.detection) &&
    includes(VALIDATIONS, value.validation) &&
    includes(SCOPES, value.scope) &&
    typeof value.aiRelated === "boolean" &&
    hasNullableString(value, "issuer") &&
    hasNullableString(value, "model") &&
    hasNullableString(value, "generatedAt") &&
    hasNullableString(value, "fieldPath") &&
    hasString(value, "summary")
  );
}

function isCheckResult(value: unknown): value is CheckResult {
  if (!isRecord(value)) return false;
  return (
    hasString(value, "scanId") &&
    hasString(value, "checkerId") &&
    value.location === "provider" &&
    includes(RUN_STATUSES, value.status) &&
    Array.isArray(value.findings) &&
    value.findings.length <= 512 &&
    value.findings.every(isFinding) &&
    (value.status === "completed" || value.findings.length === 0) &&
    hasNullableString(value, "reasonCode") &&
    typeof value.durationMs === "number" &&
    Number.isFinite(value.durationMs) &&
    value.durationMs >= 0 &&
    Array.isArray(value.limitations) &&
    value.limitations.every((limitation): limitation is string => typeof limitation === "string")
  );
}

export class RemoteCheckProtocolError extends Error {
  readonly code = "invalid_remote_event";

  constructor(message = "The provider returned an invalid check result.") {
    super(message);
    this.name = "RemoteCheckProtocolError";
  }
}

export class RemoteCheckRequestError extends Error {
  readonly code: string;

  constructor(code: string) {
    super(CLIENT_MESSAGES[code] ?? "The additional check could not be completed.");
    this.name = "RemoteCheckRequestError";
    this.code = code;
  }
}

export function parseRemoteEventLine(line: string): RemoteEvent | null {
  if (new TextEncoder().encode(line).byteLength > MAX_EVENT_BYTES)
    throw new RemoteCheckProtocolError();
  if (line.trim() === "") return null;

  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    throw new RemoteCheckProtocolError();
  }
  if (!isRecord(value) || value.version !== 1 || typeof value.sequence !== "number") {
    throw new RemoteCheckProtocolError();
  }
  const scanId = value.scanId;
  if (!Number.isSafeInteger(value.sequence) || value.sequence < 0 || typeof scanId !== "string") {
    throw new RemoteCheckProtocolError();
  }

  if (value.type === "started") {
    return {
      type: "started",
      version: 1,
      sequence: value.sequence,
      scanId,
    };
  }
  if (value.type === "complete") {
    return {
      type: "complete",
      version: 1,
      sequence: value.sequence,
      scanId,
    };
  }
  if (value.type === "check_result" && isCheckResult(value.result)) {
    return {
      type: "check_result",
      version: 1,
      sequence: value.sequence,
      scanId,
      result: value.result,
    };
  }
  throw new RemoteCheckProtocolError();
}

async function* readRemoteEvents(
  reader: ReadableStreamDefaultReader<Uint8Array>,
): AsyncGenerator<RemoteEvent> {
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "";
  let received = 0;
  let lastSequence = -1;
  let startedSeen = false;
  let resultSeen = false;
  let completeSeen = false;

  function accept(line: string): RemoteEvent | null {
    const event = parseRemoteEventLine(line);
    if (!event) return null;
    if (event.sequence <= lastSequence || completeSeen) throw new RemoteCheckProtocolError();
    if (event.type === "started") {
      if (startedSeen) throw new RemoteCheckProtocolError();
      startedSeen = true;
    } else {
      if (!startedSeen) throw new RemoteCheckProtocolError();
      if (event.type === "check_result") resultSeen = true;
      if (event.type === "complete") {
        if (!resultSeen) throw new RemoteCheckProtocolError();
        completeSeen = true;
      }
    }
    lastSequence = event.sequence;
    return event;
  }

  try {
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) break;
      received += chunk.value.byteLength;
      if (received > MAX_RESPONSE_BYTES) throw new RemoteCheckProtocolError();
      buffer += decoder.decode(chunk.value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      if (new TextEncoder().encode(buffer).byteLength > MAX_EVENT_BYTES)
        throw new RemoteCheckProtocolError();
      for (const line of lines) {
        const event = accept(line);
        if (event) yield event;
      }
    }
    const trailing = accept(buffer + decoder.decode());
    if (trailing) yield trailing;
    if (!completeSeen) throw new RemoteCheckProtocolError();
  } catch (error) {
    if (
      error instanceof RemoteCheckProtocolError ||
      (error instanceof DOMException && error.name === "AbortError")
    )
      throw error;
    throw new RemoteCheckProtocolError();
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

function parseTurnstileCapabilities(value: unknown): TurnstileCapabilities | null {
  if (value === undefined) return { required: false, siteKey: null };
  if (!isRecord(value)) return null;
  if (typeof value.required !== "boolean") return null;
  const siteKey = value.siteKey;
  if (siteKey !== null && typeof siteKey !== "string") return null;
  return { required: value.required, siteKey };
}

function parseCapabilities(value: unknown): RemoteCapabilities | null {
  if (!isRecord(value)) return null;
  if (
    value.schemaVersion !== 1 ||
    typeof value.generatedAt !== "string" ||
    typeof value.documentationReviewedAt !== "string" ||
    !Array.isArray(value.checkers) ||
    !isRecord(value.consent) ||
    typeof value.consent.policyVersion !== "string" ||
    !Array.isArray(value.consent.providers)
  ) {
    return null;
  }
  const turnstile = parseTurnstileCapabilities(value.turnstile);
  if (!turnstile) return null;

  const checkersValid = value.checkers.every((checker) => {
    if (!isRecord(checker)) return false;
    return (
      hasString(checker, "id") &&
      (checker.kind === "local" || checker.kind === "remote") &&
      typeof checker.available === "boolean" &&
      (checker.reasonCode === null || typeof checker.reasonCode === "string") &&
      Array.isArray(checker.techniques) &&
      checker.techniques.every((technique): technique is string => typeof technique === "string")
    );
  });
  const providersValid = value.consent.providers.every((provider) => {
    if (!isRecord(provider)) return false;
    return (
      hasString(provider, "id") && hasString(provider, "label") && hasString(provider, "disclosure")
    );
  });
  if (!checkersValid || !providersValid) return null;
  return {
    schemaVersion: 1,
    generatedAt: value.generatedAt,
    documentationReviewedAt: value.documentationReviewedAt,
    checkers: value.checkers as RemoteCapabilities["checkers"],
    turnstile,
    consent: {
      policyVersion: value.consent.policyVersion,
      providers: value.consent.providers as RemoteCapabilities["consent"]["providers"],
    },
  };
}

export async function loadRemoteCapabilities(
  signal?: AbortSignal,
): Promise<RemoteCapabilities | null> {
  const deadline = requestDeadline(signal, CAPABILITIES_DEADLINE_MS);
  try {
    const response = await fetch("/api/capabilities", {
      signal: deadline.signal,
      credentials: "omit",
      cache: "no-store",
      redirect: "error",
    });
    if (!response.ok) return null;
    const value = await boundedJson(response);
    return parseCapabilities(value);
  } catch {
    return null;
  } finally {
    deadline.dispose();
  }
}

export type RemoteCheckOptions = {
  scanId: string;
  providerId: string;
  policyVersion: string;
  mime: string;
  turnstileToken?: string;
  signal?: AbortSignal;
};

export async function* runRemoteCheck(
  blob: Blob,
  options: RemoteCheckOptions,
): AsyncGenerator<RemoteEvent> {
  const deadline = requestDeadline(options.signal, REMOTE_DEADLINE_MS);
  try {
    const headers: Record<string, string> = {
      "content-type": options.mime,
      "x-provider": options.providerId,
      "x-consent-policy": options.policyVersion,
      "x-scan-id": options.scanId,
    };
    if (options.turnstileToken && options.turnstileToken.trim().length > 0) {
      headers[TURNSTILE_TOKEN_HEADER] = options.turnstileToken.trim();
    }
    const response = await fetch("/api/check", {
      method: "POST",
      credentials: "omit",
      cache: "no-store",
      redirect: "error",
      headers,
      body: blob,
      signal: deadline.signal,
    });
    if (!response.ok) {
      let code = "request_failed";
      try {
        const envelope = await boundedJson(response);
        if (isRecord(envelope) && typeof envelope.error === "string") code = envelope.error;
      } catch {
        /* Only fixed, safe messages leave this boundary. */
      }
      throw new RemoteCheckRequestError(code);
    }
    const contentType = response.headers
      .get("content-type")
      ?.split(";", 1)[0]
      ?.trim()
      .toLowerCase();
    if (!response.body || contentType !== "application/x-ndjson") {
      await response.body?.cancel().catch(() => undefined);
      throw new RemoteCheckProtocolError();
    }
    for await (const event of readRemoteEvents(response.body.getReader())) {
      if (event.scanId !== options.scanId) throw new RemoteCheckProtocolError();
      if (
        event.type === "check_result" &&
        (event.result.scanId !== options.scanId || event.result.checkerId !== options.providerId)
      )
        throw new RemoteCheckProtocolError();
      yield event;
    }
  } catch (error) {
    if (deadline.expired() && !options.signal?.aborted)
      throw new RemoteCheckRequestError("timeout");
    throw error;
  } finally {
    deadline.dispose();
  }
}
