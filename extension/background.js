import {
  APP_URL_STORAGE_KEY,
  DEFAULT_APP_URL,
  MAX_BYTES,
  NEGATIVE_CAVEAT,
  quickInspect,
  sanitizeAppUrl,
  sanitizeResultForStorage,
} from "./lib/wasmEngine.js";

const ext = globalThis.browser ?? globalThis.chrome;

const CONTEXT_MENU_ID = "slop-check-inspect-image";
const SESSION_RESULT_KEY = "lastQuickInspectResult";
const FETCH_TIMEOUT_MS = 15_000;
const MAX_URL_LENGTH = 2048;

async function registerContextMenu() {
  if (!ext?.contextMenus) return;
  try {
    await ext.contextMenus.removeAll();
  } catch {
    // Ignore benign cleanup error before recreating our single menu item.
  }
  try {
    ext.contextMenus.create(
      {
        id: CONTEXT_MENU_ID,
        title: "Inspect image provenance with Slop Check",
        contexts: ["image"],
      },
      () => {
        void ext.runtime?.lastError;
      },
    );
  } catch {
    // Context menu API unavailable in non-extension test environments.
  }
}

if (ext?.runtime?.onInstalled) {
  ext.runtime.onInstalled.addListener(() => {
    void registerContextMenu();
  });
}

if (ext?.runtime?.onStartup) {
  ext.runtime.onStartup.addListener(() => {
    void registerContextMenu();
  });
}

function isBlockedHostname(hostname) {
  const host = hostname.toLowerCase().replace(/^\[|\]$/g, "");
  if (!host) return true;
  if (
    host === "localhost" ||
    host.endsWith(".localhost") ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    host === "0.0.0.0" ||
    host === "::1" ||
    host === "::"
  ) {
    return true;
  }
  // Reject IPv4 literals in loopback / private / link-local / CGNAT ranges.
  const ipv4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  if (ipv4) {
    const a = Number(ipv4[1]);
    const b = Number(ipv4[2]);
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
  }
  // Reject IPv6 link-local (fe80::/10), unique-local (fc00::/7), and ALL IPv4-mapped IPv6
  // forms (both dotted `::ffff:127.0.0.1` and hex-normalized `::ffff:7f00:1`).
  if (host.includes(":")) {
    const cleanV6 = host.startsWith("[") && host.endsWith("]") ? host.slice(1, -1) : host;
    if (/^(?:fe[89ab]|fc|fd|::ffff:|0:0:0:0:0:ffff:)/i.test(cleanV6)) {
      return true;
    }
  }
  return false;
}

function decodeDataUrl(rawUrl) {
  const comma = rawUrl.indexOf(",");
  if (comma < 5) {
    return {
      ok: false,
      reason: "malformed",
      message: "That embedded data URL could not be decoded.",
    };
  }
  const header = rawUrl.slice(5, comma);
  const payload = rawUrl.slice(comma + 1);
  const isBase64 = /;base64$/i.test(header);

  if (isBase64) {
    const approxBytes = Math.ceil((payload.length * 3) / 4);
    if (approxBytes > MAX_BYTES + 64) {
      return {
        ok: false,
        reason: "too_large",
        message: "That embedded image exceeds the 10 MB quick-inspect limit.",
      };
    }
    try {
      const cleaned = payload.replace(/\s+/g, "");
      if (Math.ceil((cleaned.length * 3) / 4) > MAX_BYTES + 4) {
        return {
          ok: false,
          reason: "too_large",
          message: "That embedded image exceeds the 10 MB quick-inspect limit.",
        };
      }
      const binary = atob(cleaned);
      if (binary.length > MAX_BYTES) {
        return {
          ok: false,
          reason: "too_large",
          message: "That embedded image exceeds the 10 MB quick-inspect limit.",
        };
      }
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      return { ok: true, buffer: bytes.buffer, hostLabel: "Embedded data URL" };
    } catch {
      return {
        ok: false,
        reason: "malformed",
        message: "That embedded data URL could not be decoded.",
      };
    }
  }

  // Non-base64 data: URLs — enforce pre-cap and decode percent-encoded raw bytes directly
  // (never decodeURIComponent + TextEncoder, which throws/mangles arbitrary binary bytes).
  if (payload.length > MAX_BYTES * 3) {
    return {
      ok: false,
      reason: "too_large",
      message: "That embedded image exceeds the 10 MB quick-inspect limit.",
    };
  }
  const out = [];
  for (let i = 0; i < payload.length; i += 1) {
    if (out.length > MAX_BYTES) {
      return {
        ok: false,
        reason: "too_large",
        message: "That embedded image exceeds the 10 MB quick-inspect limit.",
      };
    }
    const ch = payload.charCodeAt(i);
    if (ch === 0x25 /* '%' */) {
      if (i + 2 >= payload.length) {
        return {
          ok: false,
          reason: "malformed",
          message: "That embedded data URL could not be decoded.",
        };
      }
      const hex = payload.slice(i + 1, i + 3);
      if (!/^[0-9a-fA-F]{2}$/.test(hex)) {
        return {
          ok: false,
          reason: "malformed",
          message: "That embedded data URL could not be decoded.",
        };
      }
      out.push(Number.parseInt(hex, 16));
      i += 2;
    } else if (ch <= 0xff) {
      out.push(ch);
    } else {
      return {
        ok: false,
        reason: "malformed",
        message: "That embedded data URL could not be decoded.",
      };
    }
  }
  return { ok: true, buffer: new Uint8Array(out).buffer, hostLabel: "Embedded data URL" };
}

function decodeBase64ToArrayBuffer(base64) {
  const cleaned = String(base64 || "").replace(/\s+/g, "");
  if (Math.ceil((cleaned.length * 3) / 4) > MAX_BYTES + 4) {
    throw new Error("too_large");
  }
  const binary = atob(cleaned);
  if (binary.length > MAX_BYTES) {
    throw new Error("too_large");
  }
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    out[i] = binary.charCodeAt(i);
  }
  return out.buffer;
}

async function readBoundedResponse(response) {
  const declaredLen = Number(response.headers.get("content-length"));
  if (Number.isFinite(declaredLen) && declaredLen > MAX_BYTES) {
    return {
      ok: false,
      reason: "too_large",
      message: "That image exceeds the 10 MB quick-inspect limit.",
    };
  }
  if (!response.body) {
    const buf = await response.arrayBuffer();
    if (buf.byteLength > MAX_BYTES) {
      return {
        ok: false,
        reason: "too_large",
        message: "That image exceeds the 10 MB quick-inspect limit.",
      };
    }
    return { ok: true, buffer: buf };
  }

  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const next = await reader.read();
      if (next.done) break;
      const chunk = next.value;
      if (total + chunk.byteLength > MAX_BYTES) {
        try {
          await reader.cancel();
        } catch {
          // Ignore cancel errors.
        }
        return {
          ok: false,
          reason: "too_large",
          message: "That image exceeds the 10 MB quick-inspect limit.",
        };
      }
      chunks.push(chunk);
      total += chunk.byteLength;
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
  return { ok: true, buffer: merged.buffer };
}

async function fetchDirectBytes(urlString) {
  const MAX_REDIRECTS = 5;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    let currentUrl = urlString;
    for (let hop = 0; hop <= MAX_REDIRECTS; hop += 1) {
      const response = await fetch(currentUrl, {
        method: "GET",
        mode: "cors",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        cache: "no-store",
        redirect: "manual",
        signal: controller.signal,
      });
      if (response.type === "opaqueredirect" || (response.status >= 300 && response.status < 400)) {
        const loc = response.headers.get("location");
        if (!loc || hop === MAX_REDIRECTS) {
          return {
            ok: false,
            reason: "redirect_blocked",
            message:
              "The image link redirected in a way the extension could not safely verify. Save the image and drop it into the popup instead.",
          };
        }
        let nextUrl;
        try {
          nextUrl = new URL(loc, currentUrl);
        } catch {
          return {
            ok: false,
            reason: "redirect_blocked",
            message: "The redirect target was not a valid URL.",
          };
        }
        if (
          (nextUrl.protocol !== "https:" && nextUrl.protocol !== "http:") ||
          nextUrl.username ||
          nextUrl.password ||
          isBlockedHostname(nextUrl.hostname)
        ) {
          return {
            ok: false,
            reason: "blocked_host",
            message:
              "For safety, redirects to local/private network addresses or credentialed URLs are blocked.",
          };
        }
        currentUrl = nextUrl.href;
        continue;
      }
      if (!response.ok) {
        return {
          ok: false,
          reason: "http_error",
          message: `The image host responded with status ${response.status}. Save the image and drop it into the Slop Check popup instead.`,
        };
      }
      return await readBoundedResponse(response);
    }
    return {
      ok: false,
      reason: "redirect_blocked",
      message: "Too many redirects while reading that image.",
    };
  } catch (err) {
    if (err && typeof err === "object" && err.name === "AbortError") {
      return {
        ok: false,
        reason: "timeout",
        message:
          "Reading the image timed out after 15 seconds. Save the image and drop it into the popup instead.",
      };
    }
    return {
      ok: false,
      reason: "cors",
      message:
        "This site does not allow the extension to read the original image bytes (CORS restriction). Save the image and drop it into the Slop Check popup instead.",
    };
  } finally {
    clearTimeout(timer);
  }
}

async function trySameOriginTabFetch(tabId, srcUrl) {
  if (typeof tabId !== "number" || !ext?.tabs?.sendMessage) {
    return null;
  }
  try {
    const reply = await ext.tabs.sendMessage(tabId, {
      type: "SLOP_CHECK_FETCH_SAME_ORIGIN",
      srcUrl,
    });
    if (reply?.ok && typeof reply.base64 === "string") {
      return { ok: true, buffer: decodeBase64ToArrayBuffer(reply.base64) };
    }
    if (reply?.reason === "too_large") {
      return {
        ok: false,
        reason: "too_large",
        message: "That image exceeds the 10 MB quick-inspect limit.",
      };
    }
  } catch {
    // Content script unavailable or cross-origin image blocked.
  }
  return null;
}

function buildErrorSnapshot(headline, summary, sourceLabel, sourceKind) {
  return sanitizeResultForStorage(
    {
      ok: false,
      error: {
        code: "fetch_error",
        message: summary,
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
      bytes: 0,
      sha256: null,
      verdict: {
        kind: "error",
        tone: "caution",
        headline,
        summary,
      },
      c2pa: {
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
      },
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
    },
    { sourceLabel, sourceKind, checkedAt: new Date().toISOString() },
  );
}

async function saveSessionResult(sanitized) {
  if (!ext?.storage?.session) return;
  try {
    await ext.storage.session.set({ [SESSION_RESULT_KEY]: sanitized });
  } catch {
    // Ignore transient session storage failures.
  }
}

function updateActionBadge(sanitized) {
  if (!ext?.action?.setBadgeText) return;
  try {
    let text = "";
    let color = "#4f5d95";
    const kind = String(sanitized?.verdict?.kind ?? "");
    if (!sanitized.ok) {
      text = "!";
      color = "#d97706";
    } else if (kind === "ai-related" || kind === "ai-provenance" || sanitized.ai?.signal) {
      text = "AI";
      color = "#ea580c";
    } else if (sanitized.c2pa?.present) {
      text = "C2PA";
      color =
        sanitized.c2pa.status === "Invalid"
          ? "#dc2626"
          : sanitized.c2pa.status === "Trusted"
            ? "#4f5d95"
            : "#d97706";
    } else if (kind === "incomplete" || kind === "review" || kind === "unverified-credentials") {
      text = "!";
      color = "#d97706";
    }
    ext.action.setBadgeText({ text });
    if (text && ext.action.setBadgeBackgroundColor) {
      ext.action.setBadgeBackgroundColor({ color });
    }
  } catch {
    // Ignore badge API unavailability.
  }
}

async function inspectArrayBuffer(buffer, sourceLabel, sourceKind) {
  const rawResult = await quickInspect(new Uint8Array(buffer));
  const snap = sanitizeResultForStorage(rawResult, {
    sourceLabel,
    sourceKind,
    checkedAt: new Date().toISOString(),
  });
  await saveSessionResult(snap);
  updateActionBadge(snap);
  return snap;
}

async function inspectImageUrl(srcUrl, tabId, sourceKind) {
  if (typeof srcUrl !== "string" || srcUrl.trim().length === 0) {
    const snap = buildErrorSnapshot(
      "No image URL available",
      "Could not find a readable image source for that element. Save the image and drop it into the Slop Check popup instead.",
      "Web image",
      sourceKind,
    );
    await saveSessionResult(snap);
    updateActionBadge(snap);
    return snap;
  }

  // Handle data: URLs completely offline with zero network fetch.
  if (srcUrl.startsWith("data:")) {
    const decoded = decodeDataUrl(srcUrl);
    if (!decoded.ok) {
      const snap = buildErrorSnapshot(
        "Could not inspect embedded image",
        decoded.message,
        "Embedded data URL",
        sourceKind,
      );
      await saveSessionResult(snap);
      updateActionBadge(snap);
      return snap;
    }
    return inspectArrayBuffer(decoded.buffer, decoded.hostLabel, sourceKind);
  }

  // Handle blob: URLs via same-tab memory fetch (never canvas re-encoding).
  if (srcUrl.startsWith("blob:")) {
    const tabBytes = await trySameOriginTabFetch(tabId, srcUrl);
    if (!tabBytes || !tabBytes.ok) {
      const snap = buildErrorSnapshot(
        "Could not read temporary blob image",
        tabBytes?.message ??
          "This temporary page image could not be read directly. Save the image and drop it into the Slop Check popup instead.",
        "Page blob image",
        sourceKind,
      );
      await saveSessionResult(snap);
      updateActionBadge(snap);
      return snap;
    }
    return inspectArrayBuffer(tabBytes.buffer, "Page blob image", sourceKind);
  }

  // Validate http/https URL strictly.
  if (srcUrl.length > MAX_URL_LENGTH) {
    const snap = buildErrorSnapshot(
      "Image URL too long",
      "The image link exceeds the 2,048-character safety limit. Save the image and drop it into the Slop Check popup instead.",
      "Web image",
      sourceKind,
    );
    await saveSessionResult(snap);
    updateActionBadge(snap);
    return snap;
  }

  let parsedUrl;
  try {
    parsedUrl = new URL(srcUrl);
  } catch {
    const snap = buildErrorSnapshot(
      "Invalid image URL",
      "That image link could not be parsed. Save the image and drop it into the Slop Check popup instead.",
      "Web image",
      sourceKind,
    );
    await saveSessionResult(snap);
    updateActionBadge(snap);
    return snap;
  }

  if (parsedUrl.protocol !== "https:" && parsedUrl.protocol !== "http:") {
    const snap = buildErrorSnapshot(
      "Unsupported link scheme",
      "Only HTTPS/HTTP web images and local files dropped into the popup can be inspected.",
      "Unsupported link",
      sourceKind,
    );
    await saveSessionResult(snap);
    updateActionBadge(snap);
    return snap;
  }

  if (parsedUrl.username || parsedUrl.password || isBlockedHostname(parsedUrl.hostname)) {
    const snap = buildErrorSnapshot(
      "Private or credentialed URL blocked",
      "For safety, the extension does not fetch local/private network addresses or links with embedded credentials. Drop the local file into the popup instead.",
      "Blocked host",
      sourceKind,
    );
    await saveSessionResult(snap);
    updateActionBadge(snap);
    return snap;
  }

  const hostLabel = parsedUrl.hostname;
  let fetched = await fetchDirectBytes(parsedUrl.href);

  // If extension-origin CORS blocked a same-origin page image, ask the tab's content script
  // to fetch exact original bytes (never canvas redraw!).
  if (!fetched.ok && fetched.reason === "cors") {
    const tabAttempt = await trySameOriginTabFetch(tabId, parsedUrl.href);
    if (tabAttempt) {
      fetched = tabAttempt;
    }
  }

  if (!fetched.ok) {
    const headline =
      fetched.reason === "too_large"
        ? "Image exceeds 10 MB limit"
        : fetched.reason === "cors"
          ? "Site blocked reading original bytes"
          : "Could not read image bytes";
    const snap = buildErrorSnapshot(headline, fetched.message, hostLabel, sourceKind);
    await saveSessionResult(snap);
    updateActionBadge(snap);
    return snap;
  }

  return inspectArrayBuffer(fetched.buffer, hostLabel, sourceKind);
}

async function notifyTab(tabId, message) {
  if (typeof tabId !== "number" || !ext?.tabs?.sendMessage) return false;
  try {
    await ext.tabs.sendMessage(tabId, message);
    return true;
  } catch {
    return false;
  }
}

async function resolveAppUrl() {
  if (!ext?.storage?.local?.get) return DEFAULT_APP_URL;
  try {
    const items = await ext.storage.local.get({ [APP_URL_STORAGE_KEY]: DEFAULT_APP_URL });
    return sanitizeAppUrl(items?.[APP_URL_STORAGE_KEY]);
  } catch {
    return DEFAULT_APP_URL;
  }
}

if (ext?.contextMenus?.onClicked) {
  ext.contextMenus.onClicked.addListener((info, tab) => {
    if (info.menuItemId !== CONTEXT_MENU_ID) return;
    const tabId = tab?.id;
    const srcUrl = info.srcUrl ?? "";

    void (async () => {
      const showedLoading = await notifyTab(tabId, {
        type: "SLOP_CHECK_SHOW_LOADING",
      });
      const sanitized = await inspectImageUrl(srcUrl, tabId, "context-menu");
      const showedResult = await notifyTab(tabId, {
        type: "SLOP_CHECK_SHOW_RESULT",
        result: sanitized,
      });
      if (!showedLoading && !showedResult && ext?.action?.openPopup) {
        try {
          await ext.action.openPopup();
        } catch {
          // Badge indicator remains visible if popup cannot be opened programmatically.
        }
      }
    })();
  });
}

if (ext?.runtime?.onMessage) {
  ext.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (!message || typeof message !== "object") return undefined;

    if (message.type === "SLOP_CHECK_INSPECT_URL") {
      const tabId = sender?.tab?.id;
      void inspectImageUrl(message.srcUrl, tabId, "hover-badge").then((result) => {
        sendResponse({ ok: true, result });
      });
      return true;
    }

    if (message.type === "SLOP_CHECK_OPEN_LAB") {
      void resolveAppUrl().then((appUrl) => {
        if (ext?.tabs?.create) {
          void ext.tabs.create({ url: appUrl });
        }
        sendResponse({ ok: true });
      });
      return true;
    }

    return undefined;
  });
}
