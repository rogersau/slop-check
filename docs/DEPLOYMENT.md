# Public deployment and security hardening

This document records the Cloudflare Workers deployment model, plan/billing
notes, security controls, and manual steps required before activating any
remote verification provider publicly.

## Hosting & plan requirements

- **Runtime:** Cloudflare Workers with static assets (`wrangler.jsonc`),
  serving the single-page React + Vite application and `/api/*` endpoints.
- **Custom domain:** `https://provenance.maybalco.com` via Wrangler Custom
  Domains (`routes` with `custom_domain: true`). `workers_dev` and
  `preview_urls` are disabled.
- **Observability / logging:** `"observability": { "enabled": false }` keeps
  Cloudflare invocation/body/header tracing disabled per `docs/ARCHITECTURE.md`.
- **Cloudflare Free plan compatibility:**
  - SQLite-backed Durable Objects (`new_sqlite_classes: ["ProviderQuota"]`)
    are supported on the Cloudflare Workers Free plan (up to 100,000 requests/day
    and 13,000 GB-seconds/day; hitting Free limits fails closed until 00:00 UTC
    rather than auto-upgrading to a paid plan).
  - The native Workers Rate Limiting binding (`IP_RATE_LIMITER`) is supported
    on the Workers Free plan with no separate per-call fee.
  - No paid plan upgrade is required for the local-first public deployment.

## Fail-closed remote provider controls

Every remote provider is **disabled by default** in production. Local browser
C2PA and metadata checks always work with zero external requests and zero keys.

In `ENVIRONMENT="production"`, `openai-provenance` becomes available **only**
when all of the following are simultaneously true:

1. `ENVIRONMENT` is `"production"` (unset or `"preview"` always fails closed).
2. `OPENAI_PUBLIC_APPROVED` is `"true"` (owner sign-off after reviewing
   `docs/provider-validation/openai.md`, pricing, retention disclosure, and a
   known-positive live fixture).
3. **Cloudflare Turnstile** is configured with **both** `TURNSTILE_SITE_KEY`
   (public var) and `TURNSTILE_SECRET_KEY` (Worker secret).
4. **Per-IP short-window rate limiter** (`IP_RATE_LIMITER`, 5 requests / 60s
   per Cloudflare location, keyed by SHA-256 hash of `CF-Connecting-IP`) is
   bound and healthy.
5. **Global atomic daily quota & Turnstile replay store** (`QUOTA` Durable
   Object `ProviderQuota`) is bound and healthy.
6. `OPENAI_API_KEY` (Worker secret) is configured.
7. `OPENAI_FEATURE_FLAG` is `"true"`.
8. `OPENAI_DAILY_QUOTA` is a strict positive integer (`>= 1`).

If any single control is missing, misconfigured, or unavailable, `GET /api/capabilities`
reports the provider unavailable with a reason code and `POST /api/check` fails
closed (`503` / `403` / `429`) before reading image bytes or contacting OpenAI.

## Request boundary on `POST /api/check`

1. Method (`POST` only) and exact same-origin + `Sec-Fetch-Site` check.
2. Per-IP short-window rate limit (`429 rate_limited` + `Retry-After: 60`).
3. Provider activation gate (`503 remote_checks_disabled`).
4. Exact `ALLOWED_ORIGINS` allowlist check (`https://provenance.maybalco.com`).
5. Provider allowlist, consent policy version, scan ID, media type, and
   declared `Content-Length` bounds.
6. Server-side Cloudflare Turnstile verification (`x-turnstile-token`):
   - Format validation (`403 turnstile_required`).
   - Atomic short-lived SHA-256 replay claim in `ProviderQuota` DO
     (`403 turnstile_replayed`; 5-minute TTL; stores only hashed replay IDs,
     never image bytes, hashes, URLs, or results).
   - Server-side `siteverify` POST with hostname (`provenance.maybalco.com`)
     and action (`remote-check`) binding.
7. Bounded streaming body read (`<= 10 MiB`, even without or with lying
   `Content-Length`) and server-side PNG/JPEG/WebP container & dimension check.
8. Atomic global daily quota reservation in `ProviderQuota` DO (`429 quota_exhausted`
   with `Retry-After` until 00:00 UTC).
9. Bounded NDJSON streaming (`<= 1 MiB` total, `<= 256 KiB` per line) with
   45-second overall and 30-second adapter deadlines plus cancellation propagation.

## Manual steps to activate OpenAI remote checks publicly (owner only)

Do **not** enable public OpenAI checks until the remaining gates in
[docs/provider-validation/openai.md](provider-validation/openai.md) are signed
off (cost cap, retention disclosure, known-positive live fixture).

When ready:

1. **Create a Cloudflare Turnstile widget** in the Cloudflare Dashboard
   (Turnstile → Add widget) scoped strictly to `provenance.maybalco.com`.
2. **Set Worker secrets** (never commit these):
   ```bash
   wrangler secret put TURNSTILE_SECRET_KEY
   wrangler secret put OPENAI_API_KEY
   ```
3. **Update non-secret activation vars** in `wrangler.jsonc` (or Cloudflare
   Dashboard Worker Variables):
   - `TURNSTILE_SITE_KEY`: `<your Turnstile site key>`
   - `OPENAI_PUBLIC_APPROVED`: `"true"`
   - `OPENAI_FEATURE_FLAG`: `"true"`
   - `OPENAI_DAILY_QUOTA`: `"<owner-approved daily cap, e.g. 50>"`
4. **Build and deploy**, then verify `GET https://provenance.maybalco.com/api/capabilities`
   advertises `openai-provenance` with `turnstile.required: true` and your public
   `turnstile.siteKey` (and zero secret material).

## Automated GitHub Actions deployment

`.github/workflows/deploy.yml` supports manual (`workflow_dispatch`) and
`master`-branch deployments once these repository secrets are added in
`rogersau/image-provenance`:

- `CLOUDFLARE_API_TOKEN` (Workers Scripts Edit + Workers Routes Edit + Zone Read)
- `CLOUDFLARE_ACCOUNT_ID` (`b3431b81c898b4465978c2a71ced5365`)
