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
   * Deployment environment:
   * - "development": local development (Turnstile enforced when configured)
   * - "production": public deployment (requires Turnstile, per-IP rate limit,
   *   Durable Object quota, public approval, credential, flag, and positive quota)
   * - unset, "preview", or any other value: remote checks always fail closed.
   */
  ENVIRONMENT?: string;
  /**
   * Optional comma-separated exact origin allowlist for POST /api/check
   * (e.g. "https://provenance.maybalco.com"). Enforced outside local development.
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
