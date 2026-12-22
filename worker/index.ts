import {
  REMOTE_CONSENT_POLICY_VERSION,
  REMOTE_PROVIDERS,
  type RemoteCapabilities,
} from "../shared/remote";
import { handleCheck } from "./check";
import type { Env } from "./env";
import { errorEnvelope, jsonResponse, SECURITY_HEADERS } from "./http";
import { assessOpenAIActivation } from "./providers/activation";

const SCHEMA_VERSION = 1;

const DOCUMENTATION_REVIEWED_AT = "2026-09-14";

type CheckerCapability = RemoteCapabilities["checkers"][number];

/**
 * Capabilities are derived from the activation gates. Remote providers stay
 * disabled until an approved dated activation record exists; enablement
 * additionally requires a credential binding, a feature flag and a positive
 * quota, none of which are configured outside local development.
 */
function checkers(env: Env): CheckerCapability[] {
  const openai = assessOpenAIActivation(env);
  return [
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
      available: openai.available,
      reasonCode: openai.reasonCode,
      techniques: openai.available ? ["c2pa", "synthid"] : [],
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
}

function capabilities(env: Env): RemoteCapabilities {
  return {
    schemaVersion: SCHEMA_VERSION,
    generatedAt: new Date().toISOString(),
    documentationReviewedAt: DOCUMENTATION_REVIEWED_AT,
    checkers: checkers(env),
    consent: {
      policyVersion: REMOTE_CONSENT_POLICY_VERSION,
      providers: REMOTE_PROVIDERS.map((provider) => ({ ...provider })),
    },
  };
}

export { ProviderQuota } from "./controls/quota";

export function handleRequest(request: Request, env: Env): Response | Promise<Response> {
  const url = new URL(request.url);

  if (!url.pathname.startsWith("/api/")) {
    return new Response(null, { status: 404, headers: SECURITY_HEADERS });
  }

  if (url.pathname === "/api/capabilities") {
    if (request.method !== "GET") {
      return errorEnvelope("method_not_allowed", "Only GET is supported.", 405);
    }
    return jsonResponse(capabilities(env), 200);
  }

  if (url.pathname === "/api/check") {
    return handleCheck(request, env);
  }

  return errorEnvelope("not_found", "Unknown API route.", 404);
}

export default {
  fetch(request, env) {
    return handleRequest(request, env);
  },
} satisfies ExportedHandler<Env>;
