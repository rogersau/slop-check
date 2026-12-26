/**
 * Google Cloud Service Account OAuth 2.0 JWT authentication for Cloudflare
 * Workers (`workerd` Web Crypto API, zero external dependencies).
 *
 * Signs a short-lived RS256 JWT assertion with the service account's PKCS#8
 * RSA private key and exchanges it at Google's fixed OAuth 2.0 token endpoint
 * (`https://oauth2.googleapis.com/token`) for an access token scoped to
 * `https://www.googleapis.com/auth/cloud-platform`.
 *
 * Security invariants:
 * - Strictly pins `token_uri` to `https://oauth2.googleapis.com/token`.
 * - Rejects redirects (`redirect: "manual"` + 3xx refusal).
 * - Never returns, logs, or embeds private keys or access tokens in errors.
 * - Caches access tokens in isolate memory keyed by a SHA-256 credential
 *   fingerprint, expiring 5 minutes early so rotated keys never reuse stale
 *   tokens and expired tokens are refreshed cleanly.
 */

export const GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token";
export const GOOGLE_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform";

const TOKEN_LIFETIME_SECONDS = 3_600;
const CACHE_EXPIRY_MARGIN_MS = 300_000;
const TOKEN_REQUEST_DEADLINE_MS = 10_000;
const MAX_TOKEN_RESPONSE_BYTES = 16_384;
const MAX_CACHE_ENTRIES = 4;

export type FetchLike = (input: string, init: RequestInit) => Promise<Response>;

export type ParsedServiceAccount = {
  clientEmail: string;
  privateKeyPem: string;
  privateKeyDer: ArrayBuffer;
  projectId: string | null;
  tokenUri: typeof GOOGLE_OAUTH_TOKEN_URL;
};

export type ServiceAccountParseResult =
  | { ok: true; account: ParsedServiceAccount }
  | { ok: false; reason: string };

export type AccessTokenResult =
  | { ok: true; accessToken: string; expiresAtMs: number; cached: boolean }
  | {
      ok: false;
      errorCode: "activation_missing" | "access_denied" | "timeout" | "cancelled" | "network_error";
      message: string;
    };

type CachedToken = {
  accessToken: string;
  expiresAtMs: number;
};

const tokenCache = new Map<string, CachedToken>();

/** Clears the isolate-local OAuth token cache (primarily for unit tests). */
export function clearGoogleTokenCache(): void {
  tokenCache.clear();
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function bytesToBase64(bytes: Uint8Array): string {
  const CHUNK_SIZE = 30_720; // Multiple of 3 for padding-free chunked btoa.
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

function bytesToBase64Url(bytes: Uint8Array): string {
  return bytesToBase64(bytes).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function stringToBase64Url(value: string): string {
  return bytesToBase64Url(new TextEncoder().encode(value));
}

function decodePkcs8Pem(pem: string): ArrayBuffer | null {
  const normalised = pem.replace(/\\n/g, "\n").trim();
  const match = normalised.match(
    /^-----BEGIN PRIVATE KEY-----\s*([A-Za-z0-9+/=\s]+?)\s*-----END PRIVATE KEY-----$/,
  );
  if (!match || !match[1]) return null;
  const cleaned = match[1].replace(/\s+/g, "");
  if (cleaned.length < 128) return null;
  try {
    const binary = atob(cleaned);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes.buffer;
  } catch {
    return null;
  }
}

/**
 * Validates and parses a Google Cloud service account JSON string.
 * Rejects non-service-account payloads, non-PKCS#8 keys, and any unexpected
 * `token_uri` origin.
 */
export function parseGoogleServiceAccountJson(raw: string | undefined): ServiceAccountParseResult {
  if (typeof raw !== "string" || raw.trim().length === 0) {
    return { ok: false, reason: "missing_json" };
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw) as unknown;
  } catch {
    return { ok: false, reason: "invalid_json" };
  }
  if (!isRecord(parsed)) return { ok: false, reason: "invalid_json" };

  if (parsed.type !== undefined && parsed.type !== "service_account") {
    return { ok: false, reason: "invalid_type" };
  }

  const clientEmail = typeof parsed.client_email === "string" ? parsed.client_email.trim() : "";
  if (clientEmail.length === 0 || !clientEmail.includes("@") || clientEmail.length > 256) {
    return { ok: false, reason: "invalid_client_email" };
  }

  const privateKeyPem = typeof parsed.private_key === "string" ? parsed.private_key : "";
  const privateKeyDer = decodePkcs8Pem(privateKeyPem);
  if (!privateKeyDer) {
    return { ok: false, reason: "invalid_private_key" };
  }

  const tokenUri =
    typeof parsed.token_uri === "string" ? parsed.token_uri.trim() : GOOGLE_OAUTH_TOKEN_URL;
  if (tokenUri !== GOOGLE_OAUTH_TOKEN_URL) {
    return { ok: false, reason: "invalid_token_uri" };
  }

  const projectId =
    typeof parsed.project_id === "string" && parsed.project_id.trim().length > 0
      ? parsed.project_id.trim()
      : null;

  return {
    ok: true,
    account: {
      clientEmail,
      privateKeyPem,
      privateKeyDer,
      projectId,
      tokenUri: GOOGLE_OAUTH_TOKEN_URL,
    },
  };
}

/** Signs a Google OAuth 2.0 RS256 service-account JWT assertion using Web Crypto. */
export async function createGoogleServiceAccountJwt(
  account: ParsedServiceAccount,
  nowMs: number = Date.now(),
): Promise<string> {
  const iat = Math.floor(nowMs / 1000);
  const exp = iat + TOKEN_LIFETIME_SECONDS;
  const header = stringToBase64Url(JSON.stringify({ alg: "RS256", typ: "JWT" }));
  const payload = stringToBase64Url(
    JSON.stringify({
      iss: account.clientEmail,
      scope: GOOGLE_CLOUD_PLATFORM_SCOPE,
      aud: GOOGLE_OAUTH_TOKEN_URL,
      iat,
      exp,
    }),
  );
  const signingInput = `${header}.${payload}`;

  const cryptoKey = await crypto.subtle.importKey(
    "pkcs8",
    account.privateKeyDer,
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign(
    "RSASSA-PKCS1-v1_5",
    cryptoKey,
    new TextEncoder().encode(signingInput),
  );
  return `${signingInput}.${bytesToBase64Url(new Uint8Array(signature))}`;
}

async function credentialFingerprint(account: ParsedServiceAccount): Promise<string> {
  const emailBytes = new TextEncoder().encode(account.clientEmail);
  const keyBytes = new Uint8Array(account.privateKeyDer);
  const combined = new Uint8Array(emailBytes.byteLength + 1 + keyBytes.byteLength);
  combined.set(emailBytes, 0);
  combined[emailBytes.byteLength] = 0x3a;
  combined.set(keyBytes, emailBytes.byteLength + 1);
  const digest = await crypto.subtle.digest("SHA-256", combined);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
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

/**
 * Obtains a Google Cloud OAuth 2.0 Bearer access token from a service account
 * JSON credential, reusing a valid isolate-cached token when available.
 */
export async function getGoogleAccessToken(options: {
  serviceAccountJson: string;
  signal?: AbortSignal;
  fetchImpl?: FetchLike;
  now?: () => number;
}): Promise<AccessTokenResult> {
  const parsed = parseGoogleServiceAccountJson(options.serviceAccountJson);
  if (!parsed.ok) {
    return {
      ok: false,
      errorCode: "activation_missing",
      message: "Google Cloud service account credentials are not configured.",
    };
  }

  const now = options.now ?? (() => Date.now());
  const nowMs = now();
  const fingerprint = await credentialFingerprint(parsed.account);
  const existing = tokenCache.get(fingerprint);
  if (existing && existing.expiresAtMs - CACHE_EXPIRY_MARGIN_MS > nowMs) {
    return {
      ok: true,
      accessToken: existing.accessToken,
      expiresAtMs: existing.expiresAtMs,
      cached: true,
    };
  }

  let assertion: string;
  try {
    assertion = await createGoogleServiceAccountJwt(parsed.account, nowMs);
  } catch {
    return {
      ok: false,
      errorCode: "activation_missing",
      message: "Google Cloud service account signing key could not be loaded.",
    };
  }

  const timeoutSignal = AbortSignal.timeout(TOKEN_REQUEST_DEADLINE_MS);
  const signal = options.signal ? AbortSignal.any([options.signal, timeoutSignal]) : timeoutSignal;
  const fetchImpl: FetchLike = options.fetchImpl ?? ((input, init) => fetch(input, init));

  const formBody = new URLSearchParams({
    grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
    assertion,
  });

  let response: Response;
  try {
    response = await fetchImpl(GOOGLE_OAUTH_TOKEN_URL, {
      method: "POST",
      headers: {
        "content-type": "application/x-www-form-urlencoded",
        accept: "application/json",
      },
      body: formBody.toString(),
      redirect: "manual",
      signal,
    });
  } catch {
    if (options.signal?.aborted) {
      return { ok: false, errorCode: "cancelled", message: "The check was cancelled." };
    }
    if (timeoutSignal.aborted) {
      return {
        ok: false,
        errorCode: "timeout",
        message: "Google authentication did not respond within the deadline.",
      };
    }
    return {
      ok: false,
      errorCode: "network_error",
      message: "Google authentication could not be reached.",
    };
  }

  if (response.status >= 300 && response.status < 400) {
    return {
      ok: false,
      errorCode: "access_denied",
      message: "Google authentication returned an unexpected redirect.",
    };
  }
  if (!response.ok) {
    return {
      ok: false,
      errorCode: "access_denied",
      message: "Google authentication rejected the service account credential.",
    };
  }

  const read = await readBoundedJson(response, MAX_TOKEN_RESPONSE_BYTES);
  if (!read.ok || !isRecord(read.value)) {
    return {
      ok: false,
      errorCode: "access_denied",
      message: "Google authentication returned an unreadable token response.",
    };
  }

  const accessToken =
    typeof read.value.access_token === "string" ? read.value.access_token.trim() : "";
  const expiresInSec =
    typeof read.value.expires_in === "number" &&
    Number.isFinite(read.value.expires_in) &&
    read.value.expires_in > 0
      ? Math.min(read.value.expires_in, TOKEN_LIFETIME_SECONDS)
      : TOKEN_LIFETIME_SECONDS;

  if (accessToken.length === 0) {
    return {
      ok: false,
      errorCode: "access_denied",
      message: "Google authentication did not return an access token.",
    };
  }

  const expiresAtMs = now() + Math.round(expiresInSec * 1000);
  if (tokenCache.size >= MAX_CACHE_ENTRIES) {
    const oldestKey = tokenCache.keys().next().value;
    if (oldestKey !== undefined) tokenCache.delete(oldestKey);
  }
  tokenCache.set(fingerprint, { accessToken, expiresAtMs });

  return {
    ok: true,
    accessToken,
    expiresAtMs,
    cached: false,
  };
}
