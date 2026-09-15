const SCHEMA_VERSION = 1;

const DOCUMENTATION_REVIEWED_AT = "2026-09-14";

type CheckerCapability = {
  id: string;
  kind: "local" | "remote";
  available: boolean;
  reasonCode: string | null;
  techniques: string[];
};

/**
 * Capabilities are compiled in. Remote providers stay disabled until a dated
 * activation record exists; enablement additionally requires a credential
 * binding, a feature flag and a positive quota, none of which exist here.
 */
const CHECKERS: CheckerCapability[] = [
  {
    id: "local-c2pa",
    kind: "local",
    available: true,
    reasonCode: null,
    techniques: ["c2pa"],
  },
  {
    id: "local-metadata",
    kind: "local",
    available: true,
    reasonCode: null,
    techniques: ["exif", "xmp", "png-text"],
  },
  {
    id: "openai-provenance",
    kind: "remote",
    available: false,
    reasonCode: "activation_requirements_not_met",
    techniques: [],
  },
  {
    id: "microsoft-provenance",
    kind: "remote",
    available: false,
    reasonCode: "activation_requirements_not_met",
    techniques: [],
  },
  {
    id: "aws-watermark-detector",
    kind: "remote",
    available: false,
    reasonCode: "activation_requirements_not_met",
    techniques: [],
  },
  {
    id: "google-watermark-check",
    kind: "remote",
    available: false,
    reasonCode: "provider_deferred",
    techniques: [],
  },
  {
    id: "meta-watermark-check",
    kind: "remote",
    available: false,
    reasonCode: "provider_deferred",
    techniques: [],
  },
];

const SECURITY_HEADERS: Record<string, string> = {
  "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
  "x-content-type-options": "nosniff",
  "referrer-policy": "no-referrer",
  "cache-control": "no-store",
};

function jsonResponse(body: unknown, status: number): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", ...SECURITY_HEADERS },
  });
}

function errorEnvelope(code: string, message: string, status: number): Response {
  return jsonResponse({ error: code, message }, status);
}

function capabilities(): Response {
  return jsonResponse(
    {
      schemaVersion: SCHEMA_VERSION,
      generatedAt: new Date().toISOString(),
      documentationReviewedAt: DOCUMENTATION_REVIEWED_AT,
      checkers: CHECKERS,
    },
    200,
  );
}

export function handleRequest(request: Request): Response {
  const url = new URL(request.url);

  if (!url.pathname.startsWith("/api/")) {
    return new Response(null, { status: 404, headers: SECURITY_HEADERS });
  }

  if (url.pathname === "/api/capabilities") {
    if (request.method !== "GET") {
      return errorEnvelope("method_not_allowed", "Only GET is supported.", 405);
    }
    return capabilities();
  }

  if (url.pathname === "/api/check") {
    if (request.method !== "POST") {
      return errorEnvelope("method_not_allowed", "Only POST is supported.", 405);
    }
    const origin = request.headers.get("Origin");
    if (origin !== url.origin) {
      return errorEnvelope("forbidden_origin", "Request origin is not allowed.", 403);
    }
    // Remote checks fail closed: no provider has an approved activation record,
    // credential binding or quota, so no image bytes are read at all.
    return errorEnvelope(
      "remote_checks_disabled",
      "Remote provider checks are not enabled in this deployment.",
      503,
    );
  }

  return errorEnvelope("not_found", "Unknown API route.", 404);
}

export default {
  fetch: handleRequest,
} satisfies ExportedHandler;
