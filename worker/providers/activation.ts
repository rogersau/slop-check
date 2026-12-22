import type { Env } from "../env";

/**
 * Owner approval for local development testing was recorded on 15 September
 * 2026. Public activation is still not approved: it additionally requires
 * reviewed retention/terms disclosure, a recorded cost position, a
 * known-positive live fixture and validated abuse controls. Until then the
 * environment gate below keeps every deployment except local development
 * closed, even if other bindings are present.
 */
export const OPENAI_ACTIVATION = {
  approved: true,
  approvedAt: "2026-09-15",
  scope: "local-development",
} as const;

export const OPENAI_ACTIVATION_RECORD_PATH = "docs/provider-validation/openai.md";

export type ProviderActivation = {
  available: boolean;
  reasonCode: string | null;
  missing: string[];
};

export function assessOpenAIActivation(env: Env): ProviderActivation {
  const missing: string[] = [];

  if (!OPENAI_ACTIVATION.approved || env.ENVIRONMENT !== "development") {
    missing.push("public_activation_not_approved");
  }
  if (typeof env.OPENAI_API_KEY !== "string" || env.OPENAI_API_KEY.trim().length === 0) {
    missing.push("credential_missing");
  }
  if (env.OPENAI_FEATURE_FLAG !== "true") missing.push("feature_flag_disabled");
  const quota = Number.parseInt(env.OPENAI_DAILY_QUOTA ?? "", 10);
  if (!Number.isInteger(quota) || quota <= 0) missing.push("quota_not_configured");

  return {
    available: missing.length === 0,
    reasonCode: missing[0] ?? null,
    missing,
  };
}
