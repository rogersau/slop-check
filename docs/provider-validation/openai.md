# OpenAI Content Provenance — activation record

**Status: local development enabled 15 September 2026; public activation still blocked.**

- Local development (`ENVIRONMENT=development` in `.dev.vars`, plus a credential, `OPENAI_FEATURE_FLAG=true` and a positive daily quota) runs the check end to end. Owner approved this on 15 September 2026 for local testing with their key.
- Every other deployment remains closed: without `ENVIRONMENT=development` the gate reports `public_activation_not_approved`, even when a credential, flag and quota are present. No public deployment is authorised.
- Record opened: 15 September 2026. Provider register: `docs/PROVIDERS.md` (documentation reviewed 14 September 2026).

Documentation: `POST https://api.openai.com/v1/content_provenance_checks`, multipart `file`, synchronous; images PNG/JPEG/WebP; provider limit 50 MiB (this application keeps its stricter 10 MiB limit); separate C2PA and SynthID entries with nullable `model`/`generated_at`; `400` malformed/unsupported, `404` organisation without access, `429` rate limited with `Retry-After`; **not eligible for Zero Data Retention**.

## Implemented

- `worker/providers/openai.ts` — request construction from the exact received bytes (no re-encoding), bounded response reading, documented field/state mapping, fixed provider origin, `redirect: "manual"` with explicit redirect rejection, no raw upstream bodies in client errors.
- `worker/providers/activation.ts` — fail-closed activation gate: local development requires credential, feature flag, and positive daily quota; public production additionally requires `OPENAI_PUBLIC_APPROVED=true`, both Turnstile keys (`TURNSTILE_SITE_KEY` + `TURNSTILE_SECRET_KEY`), `IP_RATE_LIMITER`, and the `QUOTA` Durable Object. Preview/unset environments always fail closed.
- `worker/controls/quota.ts` — Durable Object (`ProviderQuota`) that atomically reserves the per-provider daily count (7-day cleanup) and claims short-lived SHA-256 Turnstile token replay IDs (5-minute TTL). Stores counters and hashed replay IDs only — never image bytes, hashes, URLs, or results. Missing or zero quota fails closed.
- `worker/controls/rateLimit.ts` — conservative per-IP short-window throttle (`IP_RATE_LIMITER`, 5 requests / 60s, keyed by SHA-256 hash of `CF-Connecting-IP`). Fails closed if unavailable in production.
- `worker/controls/turnstile.ts` — server-side Cloudflare Turnstile verification (`siteverify` with hostname & action binding, 10s deadline, bounded JSON read, redirect rejection) paired with atomic replay protection in `ProviderQuota`.
- `worker/check.ts` — `POST /api/check`: method, exact origin + `ALLOWED_ORIGINS` + `Sec-Fetch-Site`, per-IP rate limiting (`429` + `Retry-After`), activation gate, provider allowlist, consent-policy version, scan-id, media-type, declared/streamed size, Turnstile + replay verification before reading image bytes, server-side container re-validation, atomic quota reservation before the external call, and bounded NDJSON `started`/`check_result`/`complete` streaming with 45s overall / 30s adapter deadlines and cancellation propagation.
- Browser: capabilities-driven consent UI (unchecked by default, per-scan, disclosure shown before sending), lazy-loaded Cloudflare Turnstile widget (`TurnstileWidget.tsx`, never loaded during local-only scans, reset per attempt), provider results labelled external, failures kept as failures.
- `scripts/openai-live-check.mjs` — opt-in single-request diagnostic; requires `--confirm-send` and an environment-provided key.
- `GET /api/capabilities` advertises OpenAI only when every gate passes and reports the first missing requirement otherwise.

## Evidence — local tests (no live calls)

Commands run on 15 September 2026:

- `pnpm typecheck`, `pnpm lint` — pass.
- `pnpm test` — 70 pure-logic tests pass, including remote NDJSON parsing, reducer staleness/consent reset, coverage/headline rules and report inclusion.
- `pnpm test:workers` — 38 tests pass: adapter mapping/error taxonomy, gate combinations, request validation, quota reservation, streaming events, byte preservation, credential non-disclosure.
- `pnpm test:e2e` — 17 Chromium tests pass, including a consent test proving no `/api/check` request occurs before the checkbox and button are used.
- `pnpm build` and `pnpm test:preview` — pass; the build removes the generated `dist/<worker>/.dev.vars` so previews and distributed build output never carry local keys.

## Live evidence

- **15 September 2026 — organisation access confirmed.** `node --env-file=.dev.vars scripts/openai-live-check.mjs --confirm-send tests/fixtures/images/no-manifest.png` returned HTTP 200: `c2pa` `not_detected`/`not_present` and `synthid` `not_detected`, both `model: null`.
- **15 September 2026 — full Worker path confirmed.** A local `vp dev` server with the owner's `.dev.vars` accepted `POST /api/check` (consent policy `2026-09-15-local`, `no-manifest.png`) and streamed `started`/`check_result`/`complete`; the provider call returned HTTP 200 in ~1.3 s and mapped to the same two `not_detected` findings. Quota reservation and the Durable Object binding worked (the check would have failed closed otherwise).
- A `redirect: "error"` initial value was rejected by the Workers runtime and was corrected to `manual` with an explicit 3xx rejection; the local worker was hot-reloaded and re-verified.
- Known-negative fixture only. No genuinely OpenAI-generated (known-positive) live fixture has been tested, so a live `detected` mapping remains unproven.
- Billing/cost was not observable from the API response; price remains `unknown`.

## Missing before public activation

1. **Terms, retention and disclosure review.** The wording shown in the consent UI and privacy dialog needs owner sign-off against the provider's current data-handling terms.
2. **Cost position.** Detector price remains `unknown`; a public daily request cap must be chosen by the owner and matched to `OPENAI_DAILY_QUOTA`.
3. **Known-positive live fixture.** A `detected` result has not been observed from a known OpenAI-generated source.
4. **Manual secret & widget provisioning.** Turnstile enforcement, per-IP rate limiting, replay protection, and fail-closed production gating are implemented and tested; activating OpenAI publicly still requires creating a Cloudflare Turnstile widget for `provenance.maybalco.com`, setting `TURNSTILE_SECRET_KEY` and `OPENAI_API_KEY` via `wrangler secret put`, and enabling `TURNSTILE_SITE_KEY`, `OPENAI_PUBLIC_APPROVED=true`, `OPENAI_FEATURE_FLAG=true`, and `OPENAI_DAILY_QUOTA` (see [docs/DEPLOYMENT.md](../DEPLOYMENT.md)).

## How to test locally (owner, consumes requests)

```bash
# .dev.vars (gitignored) needs:
#   OPENAI_API_KEY=...
#   OPENAI_FEATURE_FLAG=true
#   OPENAI_DAILY_QUOTA=20
#   ENVIRONMENT=development
pnpm dev
```

Open the page, check an image, tick the OpenAI disclosure and press send. Never paste keys into issues, commits or this file. The standalone diagnostic remains available:

```bash
node --env-file=.dev.vars scripts/openai-live-check.mjs --confirm-send tests/fixtures/images/no-manifest.png
```
