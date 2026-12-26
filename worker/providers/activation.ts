import { assessTurnstileConfig } from "../controls/turnstile";
import type { Env } from "../env";
import { isValidGcpProjectId } from "./google";
import { parseGoogleServiceAccountJson } from "./googleAuth";

/**
 * Owner approval for local development testing was recorded on 15 September
 * 2026. Public production activation stays strictly fail-closed unless:
 * - ENVIRONMENT === "production"
 * - <PROVIDER>_PUBLIC_APPROVED === "true"
 * - Both Turnstile keys (TURNSTILE_SITE_KEY + TURNSTILE_SECRET_KEY) are set
 * - IP_RATE_LIMITER binding is present
 * - QUOTA Durable Object binding is present
 * - Provider credential secret is present (and structurally valid)
 * - <PROVIDER>_FEATURE_FLAG === "true"
 * - <PROVIDER>_DAILY_QUOTA is a strict positive integer
 *
 * Preview deployments (unset or any other ENVIRONMENT) always fail closed.
 */
export const OPENAI_ACTIVATION = {
  approved: true,
  approvedAt: "2026-09-15",
  scope: "local-development",
} as const;

export const OPENAI_ACTIVATION_RECORD_PATH = "docs/provider-validation/openai.md";

/**
 * Google Cloud Verify AI (`ai-content-detection:detectContent`) activation metadata.
 * Official Google Cloud docs (reviewed 2026-12-26) confirm Verify AI is allowlist-only;
 * public activation stays strictly fail-closed until project allowlist approval,
 * pricing confirmation, live fixture validation, Turnstile, and Worker secrets are set.
 */
export const GOOGLE_ACTIVATION = {
  approved: true,
  approvedAt: "2026-12-26",
  scope: "local-development",
} as const;

export const GOOGLE_ACTIVATION_RECORD_PATH = "docs/provider-validation/google.md";

const POSITIVE_INT_PATTERN = /^[1-9]\d*$/;

export type SupportedRemoteProviderId = "openai-provenance" | "google-watermark-check";

export type ProviderActivation = {
  available: boolean;
  reasonCode: string | null;
  missing: string[];
};

export function parseDailyQuota(raw: string | undefined): number | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!POSITIVE_INT_PATTERN.test(trimmed)) return null;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
}

export function resolveGoogleProjectId(env: Env): string | null {
  if (isValidGcpProjectId(env.GOOGLE_PROJECT_ID)) {
    return env.GOOGLE_PROJECT_ID.trim();
  }
  const parsed = parseGoogleServiceAccountJson(env.GOOGLE_SERVICE_ACCOUNT_JSON);
  if (parsed.ok && isValidGcpProjectId(parsed.account.projectId ?? undefined)) {
    return parsed.account.projectId;
  }
  return null;
}

export function assessOpenAIActivation(env: Env): ProviderActivation {
  const missing: string[] = [];
  const environment = env.ENVIRONMENT;
  const isDev = environment === "development";
  const isProd = environment === "production";
  const turnstile = assessTurnstileConfig(env);

  if (!OPENAI_ACTIVATION.approved || (!isDev && !isProd)) {
    missing.push("public_activation_not_approved");
  }

  if (isProd) {
    if (env.OPENAI_PUBLIC_APPROVED !== "true") {
      missing.push("public_activation_not_approved");
    }
    if (!turnstile.configured) {
      missing.push("turnstile_not_configured");
    }
    if (!env.IP_RATE_LIMITER) {
      missing.push("rate_limiter_unavailable");
    }
    if (!env.QUOTA) {
      missing.push("quota_unavailable");
    }
  } else if (turnstile.partial) {
    missing.push("turnstile_not_configured");
  }

  if (typeof env.OPENAI_API_KEY !== "string" || env.OPENAI_API_KEY.trim().length === 0) {
    missing.push("credential_missing");
  }
  if (env.OPENAI_FEATURE_FLAG !== "true") {
    missing.push("feature_flag_disabled");
  }
  if (parseDailyQuota(env.OPENAI_DAILY_QUOTA) === null) {
    missing.push("quota_not_configured");
  }

  return {
    available: missing.length === 0,
    reasonCode: missing[0] ?? null,
    missing,
  };
}

export function assessGoogleActivation(env: Env): ProviderActivation {
  const missing: string[] = [];
  const environment = env.ENVIRONMENT;
  const isDev = environment === "development";
  const isProd = environment === "production";
  const turnstile = assessTurnstileConfig(env);

  if (!GOOGLE_ACTIVATION.approved || (!isDev && !isProd)) {
    missing.push("public_activation_not_approved");
  }

  if (isProd) {
    if (env.GOOGLE_PUBLIC_APPROVED !== "true") {
      missing.push("public_activation_not_approved");
    }
    if (!turnstile.configured) {
      missing.push("turnstile_not_configured");
    }
    if (!env.IP_RATE_LIMITER) {
      missing.push("rate_limiter_unavailable");
    }
    if (!env.QUOTA) {
      missing.push("quota_unavailable");
    }
  } else if (turnstile.partial) {
    missing.push("turnstile_not_configured");
  }

  const parsedSa = parseGoogleServiceAccountJson(env.GOOGLE_SERVICE_ACCOUNT_JSON);
  const hasDevBearerToken =
    isDev &&
    typeof env.GOOGLE_ACCESS_TOKEN === "string" &&
    env.GOOGLE_ACCESS_TOKEN.trim().length > 0;
  if (!parsedSa.ok && !hasDevBearerToken) {
    missing.push("credential_missing");
  }
  if (resolveGoogleProjectId(env) === null) {
    missing.push("project_not_configured");
  }
  if (env.GOOGLE_FEATURE_FLAG !== "true") {
    missing.push("feature_flag_disabled");
  }
  if (parseDailyQuota(env.GOOGLE_DAILY_QUOTA) === null) {
    missing.push("quota_not_configured");
  }

  return {
    available: missing.length === 0,
    reasonCode: missing[0] ?? null,
    missing,
  };
}

export function isSupportedRemoteProvider(id: string): id is SupportedRemoteProviderId {
  return id === "openai-provenance" || id === "google-watermark-check";
}

export function assessProviderActivation(env: Env, providerId: string): ProviderActivation {
  if (providerId === "openai-provenance") return assessOpenAIActivation(env);
  if (providerId === "google-watermark-check") return assessGoogleActivation(env);
  return {
    available: false,
    reasonCode: "invalid_provider",
    missing: ["invalid_provider"],
  };
}

export function anyRemoteProviderAvailable(env: Env): boolean {
  return assessOpenAIActivation(env).available || assessGoogleActivation(env).available;
}

export function dailyQuotaForProvider(env: Env, providerId: string): number | null {
  if (providerId === "openai-provenance") return parseDailyQuota(env.OPENAI_DAILY_QUOTA);
  if (providerId === "google-watermark-check") return parseDailyQuota(env.GOOGLE_DAILY_QUOTA);
  return null;
}
