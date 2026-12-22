import { assessTurnstileConfig } from "../controls/turnstile";
import type { Env } from "../env";

/**
 * Owner approval for local development testing was recorded on 15 September
 * 2026. Public production activation stays strictly fail-closed unless:
 * - ENVIRONMENT === "production"
 * - OPENAI_PUBLIC_APPROVED === "true"
 * - Both Turnstile keys (TURNSTILE_SITE_KEY + TURNSTILE_SECRET_KEY) are set
 * - IP_RATE_LIMITER binding is present
 * - QUOTA Durable Object binding is present
 * - OPENAI_API_KEY secret is present
 * - OPENAI_FEATURE_FLAG === "true"
 * - OPENAI_DAILY_QUOTA is a strict positive integer
 *
 * Preview deployments (unset or any other ENVIRONMENT) always fail closed.
 */
export const OPENAI_ACTIVATION = {
  approved: true,
  approvedAt: "2026-09-15",
  scope: "local-development",
} as const;

export const OPENAI_ACTIVATION_RECORD_PATH = "docs/provider-validation/openai.md";

const POSITIVE_INT_PATTERN = /^[1-9]\d*$/;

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
