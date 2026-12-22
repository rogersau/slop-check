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
   * Only the exact string "development" permits external checks. No production
   * deployment has an approved activation record, so this stays unset there.
   */
  ENVIRONMENT?: string;
  /** Durable Object that atomically reserves the per-provider daily quota. */
  QUOTA?: DurableObjectNamespace<ProviderQuota>;
}
