import { MAX_BYTES } from "./imageInfo";
import {
  getSocialUrlGuidance,
  URL_DOWNLOAD_FALLBACK_PHRASE,
  type SocialPlatformId,
  type SocialUrlGuidance,
} from "./urlGuidance";

export { getSocialUrlGuidance, URL_DOWNLOAD_FALLBACK_PHRASE };
export type { SocialPlatformId, SocialUrlGuidance };

export const MAX_URL_LENGTH = 2048;
export const URL_DEADLINE_MS = 15_000;

const BLOCKED_HOST_SUFFIXES = [
  ".localhost",
  ".local",
  ".internal",
  ".lan",
  ".home.arpa",
  ".test",
  ".invalid",
  ".example",
];

const IPV4_PATTERN = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;

export type UrlValidation =
  | { ok: true; url: URL; guidance?: SocialUrlGuidance }
  | { ok: false; message: string };

function isIpLiteral(hostname: string): boolean {
  if (hostname.startsWith("[") || hostname.includes(":")) return true;
  const match = IPV4_PATTERN.exec(hostname);
  if (!match) return false;
  return match.slice(1).every((part) => {
    const value = Number(part);
    return Number.isInteger(value) && value >= 0 && value <= 255;
  });
}

function isPrivateOrLocalHost(hostname: string): boolean {
  const host = hostname.toLowerCase().replace(/\.+$/, "");
  if (host === "localhost" || host === "0.0.0.0" || host === "::1") return true;
  if (BLOCKED_HOST_SUFFIXES.some((suffix) => host.endsWith(suffix))) return true;
  if (!host.includes(".")) return true;
  return false;
}

export function validateImageUrl(raw: string): UrlValidation {
  const value = raw.trim();
  if (value.length === 0) {
    return { ok: false, message: "Paste a link to an image first." };
  }
  if (value.length > MAX_URL_LENGTH) {
    return { ok: false, message: "That link is too long." };
  }

  let url: URL;
  try {
    url = new URL(value);
  } catch {
    return { ok: false, message: "That doesn't look like a web link." };
  }

  if (url.protocol !== "https:") {
    return {
      ok: false,
      message: "Please use a secure HTTPS link (one that starts with https://).",
    };
  }
  if (url.username || url.password) {
    return {
      ok: false,
      message: "That link contains a username or password, which isn't supported.",
    };
  }
  if (url.port !== "") {
    return { ok: false, message: "That link uses a non-standard port, which isn't supported." };
  }
  if (isIpLiteral(url.hostname)) {
    return { ok: false, message: "That link points to a numeric address, which isn't supported." };
  }
  if (isPrivateOrLocalHost(url.hostname)) {
    return {
      ok: false,
      message: "That link points to a local or private address, which isn't supported.",
    };
  }

  const guidance = getSocialUrlGuidance(url);
  return guidance ? { ok: true, url, guidance } : { ok: true, url };
}

export const CORS_FALLBACK_MESSAGE =
  "This site does not allow us to read the original image. Download it and drop the file here instead.";

export type UrlAcquireFailureCode =
  | "invalid_url"
  | "blocked"
  | "too_large"
  | "timeout"
  | "cancelled"
  | "read_failed";

export type UrlAcquireResult =
  | { ok: true; blob: Blob }
  | {
      ok: false;
      code: UrlAcquireFailureCode;
      message: string;
      guidance?: SocialUrlGuidance;
    };

export async function acquireImageFromUrl(
  url: URL,
  signal: AbortSignal,
): Promise<UrlAcquireResult> {
  if (signal.aborted) {
    return { ok: false, code: "cancelled", message: "The download was cancelled." };
  }

  const guidance = getSocialUrlGuidance(url);
  if (guidance) {
    return { ok: false, code: "blocked", message: guidance.message, guidance };
  }

  const controller = new AbortController();
  const onAbort = () => controller.abort(new DOMException("cancelled", "AbortError"));
  if (signal.aborted) onAbort();
  signal.addEventListener("abort", onAbort, { once: true });

  let timedOut = false;
  let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort(new DOMException("timeout", "TimeoutError"));
  }, URL_DEADLINE_MS);

  try {
    const response = await fetch(url.href, {
      mode: "cors",
      credentials: "omit",
      referrerPolicy: "no-referrer",
      cache: "no-store",
      redirect: "error",
      signal: controller.signal,
    });

    if (!response.ok || !response.body) {
      return { ok: false, code: "blocked", message: CORS_FALLBACK_MESSAGE };
    }

    const length = response.headers.get("content-length");
    if (length && /^\d+$/.test(length) && Number(length) > MAX_BYTES) {
      await response.body.cancel().catch(() => undefined);
      return {
        ok: false,
        code: "too_large",
        message: "That image is too big (over 10 MiB). Download a smaller original file instead.",
      };
    }
    reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.byteLength;
      if (received > MAX_BYTES) {
        await reader.cancel().catch(() => undefined);
        return {
          ok: false,
          code: "too_large",
          message: "That image is too big (over 10 MiB), so the download was stopped.",
        };
      }
      chunks.push(value);
    }

    const bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { ok: true, blob: new Blob([bytes]) };
  } catch {
    if (signal.aborted) {
      return { ok: false, code: "cancelled", message: "The download was cancelled." };
    }
    if (timedOut) {
      return {
        ok: false,
        code: "timeout",
        message: "That download took too long. Download the file and drop it here instead.",
      };
    }
    return { ok: false, code: "blocked", message: CORS_FALLBACK_MESSAGE };
  } finally {
    reader?.releaseLock();
    clearTimeout(timeout);
    signal.removeEventListener("abort", onAbort);
  }
}
