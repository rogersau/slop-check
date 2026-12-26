import type { ProviderQuota } from "./controls/quota";

/**
 * Worker bindings. All optional values default closed: an absent binding means
 * the dependent provider stays unavailable.
 */
export interface Env {
  /**
   * Cloudflare secret binding. Local development reads `.dev.vars`; production
   * is set with `wrangler secret put OPENAI_API_KEY`. Never a browser variable.
   */
  OPENAI_API_KEY?: string;
  /** Explicit activation switch; only the exact string "true" enables anything. */
  OPENAI_FEATURE_FLAG?: string;
  /** Owner-approved maximum external requests per day; absent or non-positive means disabled. */
  OPENAI_DAILY_QUOTA?: string;
  /**
   * Explicit owner sign-off for public production remote checks ("true").
   * Keeps public deployments fail-closed even if other bindings are staged early.
   */
  OPENAI_PUBLIC_APPROVED?: string;
  /**
   * Google Cloud project ID allowlisted for Verify AI (`ai-content-detection:detectContent`).
   * Optional if the service account JSON already carries a valid `project_id`.
   */
  GOOGLE_PROJECT_ID?: string;
  /**
   * Cloudflare secret binding containing a Google Cloud Service Account JSON key
   * (with `client_email` and PKCS#8 `private_key`). Set via `wrangler secret put`.
   */
  GOOGLE_SERVICE_ACCOUNT_JSON?: string;
  /**
   * Short-lived Google OAuth 2.0 Bearer access token for local development only
   * (e.g. `gcloud auth print-access-token`). Ignored in production.
   */
  GOOGLE_ACCESS_TOKEN?: string;
  /** Explicit activation switch for Google Verify AI; only "true" enables anything. */
  GOOGLE_FEATURE_FLAG?: string;
  /** Owner-approved maximum Google Verify AI requests per day; absent or <=0 means disabled. */
  GOOGLE_DAILY_QUOTA?: string;
  /** Explicit owner sign-off for public production Google Verify AI checks ("true"). */
  GOOGLE_PUBLIC_APPROVED?: string;
  /**
   * Deployment environment:
   * - "development": local development (Turnstile enforced when configured)
   * - "production": public deployment (requires Turnstile, per-IP rate limit,
   *   Durable Object quota, public approval, credential, flag, and positive quota)
   * - unset, "preview", or any other value: remote checks always fail closed.
   */
  ENVIRONMENT?: string;
  /**
   * Optional comma-separated exact origin allowlist for POST /api/check
   * (e.g. "https://slop.maybalco.com"). Enforced outside local development.
   */
  ALLOWED_ORIGINS?: string;
  /** Cloudflare Turnstile public site key (safe to advertise via /api/capabilities). */
  TURNSTILE_SITE_KEY?: string;
  /** Cloudflare Turnstile secret key (Worker secret only; never exposed to clients). */
  TURNSTILE_SECRET_KEY?: string;
  /** Durable Object that atomically reserves daily provider quotas and replay IDs. */
  QUOTA?: DurableObjectNamespace<ProviderQuota>;
  /** Cloudflare Workers Rate Limiting binding for conservative per-IP short-window limits. */
  IP_RATE_LIMITER?: RateLimit;
}
