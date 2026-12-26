# Google Cloud Verify AI — activation record

**Status: adapter, OAuth 2.0 Web Crypto auth, multi-provider Worker routing, UI, and unit/worker tests implemented 26 December 2026; live & public activation remain blocked pending Google Cloud allowlist approval.**

- Documentation reviewed: **26 December 2026** (Google Cloud Verify AI doc last updated **23 December 2026 UTC**):
  - Official reference: `https://docs.cloud.google.com/gemini/platform/models/safety/verify-ai`
  - Commercial allowlist request form: `https://docs.google.com/forms/d/e/1FAIpQLSebgjLrAqNQaPU9Pqx2w1ibv5xmU7yxnD4RXNUW7H-JegTEnw/viewform`
- Note on Gemini API: `generativelanguage.googleapis.com` embeds SynthID watermarks on generated images, but does **not** expose any public watermark detection endpoint. Programmatic verification on Google Cloud is exclusively through **Verify AI (`ai-content-detection:detectContent`)** on Vertex AI / Gemini platform (`aiplatform.googleapis.com`, global endpoint).

## Documented Contract (Reviewed 2026-12-26)

- **Endpoint:** `POST https://aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/global/publishers/google/models/ai-content-detection:detectContent`
- **Headers:** `Authorization: Bearer <OAuth 2.0 access token>`, `X-Goog-User-Project: <PROJECT_ID>`, `Content-Type: application/json`
- **Body:** `{ "content": { "parts": [{ "inlineData": { "mimeType": "image/jpeg|image/png|image/webp", "data": "<base64>" } }] } }`
- **Format & payload limits:** JPEG, PNG, WebP; up to 20 MiB decoded bytes (Slop Check enforces its stricter 10 MiB limit).
- **Rate limits & transient errors:** Default quota `600 requests/minute/project`; HTTP `429` (`RESOURCE_EXHAUSTED`), `503` (`UNAVAILABLE`), and `504` (`DEADLINE_EXCEEDED`).
- **Data handling & residency:** Official Google Cloud docs state media is processed **in memory and is not retained, stored, or used to train Google models**. However, only `locations/global` is supported, which does **not** provide regional data residency guarantees.
- **Pricing:** Not published on `https://cloud.google.com/model-garden/pricing` while under allowlist-only access (`unknown` until Google Cloud sales/allowlist approval confirms per-request pricing).

## Implemented

- `worker/providers/googleAuth.ts` — pure Web Crypto (`RSASSA-PKCS1-v1_5` SHA-256) Google Cloud Service Account PKCS#8 JWT signer and OAuth 2.0 token exchange (`https://oauth2.googleapis.com/token`, scope `https://www.googleapis.com/auth/cloud-platform`), strict `token_uri` pinning, redirect refusal, bounded JSON read, and isolate-local token caching keyed by SHA-256 credential fingerprint (5-minute expiry margin).
- `worker/providers/google.ts` — Verify AI `:detectContent` REST adapter sending exact received image bytes via chunk-safe base64 encoding, fixed `https://aiplatform.googleapis.com` origin + validated GCP project ID regex, `redirect: "manual"` refusal, 30 s deadline, 128 KiB response cap, and conservative mapping:
  - `aiGeneratedLikelihood` (`VERY_HIGH | HIGH | MEDIUM | LOW | VERY_LOW | AI_GENERATED_LIKELIHOOD_UNSPECIFIED`) maps as a statistical detection clue (`technique: "google-verify-ai"`, never `kind: "watermark"` or `validation: "trusted"`), so it never claims cryptographic proof or overrides verified C2PA credentials.
  - `c2pa[]` (`VALID_MANIFEST | NOT_DETECTED | INVALID_MANIFEST | UNSUPPORTED_FORMAT`) maps `VALID_MANIFEST` conservatively to `validation: "valid_untrusted"` (per Google's documentation warning that `VALID_MANIFEST` validates the signature chain without exposing the issuing CA) and never promotes `claimGenerator` to `issuer`.
- `worker/providers/activation.ts` & `worker/index.ts` & `worker/check.ts` — fail-closed `assessGoogleActivation(env)` gate mirroring OpenAI (`ENVIRONMENT`, `GOOGLE_PUBLIC_APPROVED="true"`, Turnstile, `IP_RATE_LIMITER`, `QUOTA` Durable Object per-provider isolation, valid `GOOGLE_SERVICE_ACCOUNT_JSON` in production or `GOOGLE_ACCESS_TOKEN` in local dev, valid `GOOGLE_PROJECT_ID`, `GOOGLE_FEATURE_FLAG="true"`, positive `GOOGLE_DAILY_QUOTA`).
- `shared/remote.ts`, `src/domain/localEvidence.ts`, `src/domain/signalFusion.ts`, `src/app/ResultView.tsx` — bumped `REMOTE_CONSENT_POLICY_VERSION` to `"2026-12-26-v2"`, added Google Verify AI's explicit disclosure, upgraded the remote check UI to support single or multiple enabled providers with per-provider unchecked consent, and surfaced Google Verify AI's statistical likelihood honestly in Layer 4 without ever claiming `verified-ai`.
- `scripts/google-live-check.mjs` — opt-in single-image / capped batch diagnostic CLI requiring `--confirm-send`, writing sanitized output to `.cache/validation-results/google-live.json`.

## Evidence — Automated Mock & Runtime Tests (No Live GCP Calls Yet)

- `tests/workers/google.spec.ts` — real `workerd` Web Crypto RSA-2048 keygen → PKCS#8 PEM → RS256 JWT cryptographic signature verification, OAuth token caching & rotation, invalid `token_uri` rejection, chunked base64 byte parity across arbitrary sizes, full `aiGeneratedLikelihood` + `c2pa[]` enum mapping, error taxonomy (`400/401/403/404/429/503/504/3xx/timeout`), and full `POST /api/check` NDJSON streaming + per-provider quota isolation + secret non-disclosure.
- `src/domain/signalFusion.test.ts` & `src/domain/localEvidence.test.ts` — verified Google Verify AI statistical findings map into Layer 4 cleanly, never produce `verified-ai`, and surface conflicts honestly against verified camera C2PA.
- **No live Google Cloud call has been run yet** because none of the owner's GCP projects have `aiplatform.googleapis.com` enabled or Verify AI allowlist approval.

## Remaining Gates Before Live / Public Activation

1. **Google Cloud allowlist approval:** Submit the official Verify AI access request form (`https://docs.google.com/forms/d/e/1FAIpQLSebgjLrAqNQaPU9Pqx2w1ibv5xmU7yxnD4RXNUW7H-JegTEnw/viewform`) for a chosen GCP project ID and wait for Google approval.
2. **Enable Vertex AI API & least-privilege service account on the approved project:**
   ```bash
   gcloud services enable aiplatform.googleapis.com --project=YOUR_APPROVED_PROJECT
   gcloud iam service-accounts create slop-check-verify-ai --project=YOUR_APPROVED_PROJECT
   gcloud projects add-iam-policy-binding YOUR_APPROVED_PROJECT \
     --member="serviceAccount:slop-check-verify-ai@YOUR_APPROVED_PROJECT.iam.gserviceaccount.com" \
     --role="roles/aiplatform.user"
   gcloud iam service-accounts keys create /tmp/slop-verify-ai-sa.json \
     --iam-account="slop-check-verify-ai@YOUR_APPROVED_PROJECT.iam.gserviceaccount.com"
   ```
3. **Live known-positive and known-negative validation:** Run `scripts/google-live-check.mjs --confirm-send` against a real camera photograph and a known Google/Imagen/Gemini AI image; record the redacted fixtures and latency here.
4. **Pricing & daily quota sign-off:** Confirm per-request pricing with Google Cloud once allowlisted and choose a daily cap (`GOOGLE_DAILY_QUOTA`).
5. **Cloudflare Worker secrets & Turnstile provisioning (for public `slop.maybalco.com`):**
   - Provision Cloudflare Turnstile keys (`TURNSTILE_SITE_KEY` + `wrangler secret put TURNSTILE_SECRET_KEY`).
   - Upload the service account key via `wrangler secret put GOOGLE_SERVICE_ACCOUNT_JSON < /tmp/slop-verify-ai-sa.json` (then shred/delete the local temp key file!).
   - Set `GOOGLE_PROJECT_ID`, `GOOGLE_PUBLIC_APPROVED="true"`, `GOOGLE_FEATURE_FLAG="true"`, and `GOOGLE_DAILY_QUOTA="<cap>"` in `wrangler.jsonc` and deploy.

## Local Owner Diagnostic (Once Allowlisted)

```bash
GOOGLE_PROJECT_ID=YOUR_APPROVED_PROJECT \
  node scripts/google-live-check.mjs --confirm-send --use-gcloud-token \
  tests/fixtures/images/no-manifest.png
```
