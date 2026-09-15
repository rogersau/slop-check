# Architecture and security

This document specifies a proposed implementation. No endpoint or module below is implemented by the specification package.

## 1. Stack and deployment

Use a single repository and one small application: **React, TypeScript, Vite, pnpm**, and **Cloudflare Workers with static assets**. Cloudflare documents this combination, including its Vite plugin and optional API Worker. [S9/S10](PROVIDERS.md#sources)

Do not add Next.js, server rendering, a separate Node server, a monorepo framework, a database for user data, or a queue. The browser renders one page. The Worker serves the built assets and, when enabled, proxies named verification providers. Preview deployments must have remote providers disabled unless separately authorised.

Use a supported patched Node 24 build environment; pin the precise runtime/package-manager versions and commit the lockfile during scaffolding. Runtime compatibility must be tested in Cloudflare's actual development/preview runtime, not only Node.

Proposed layout:

```text
src/
  app/                 page, input surface, results, consent details
  acquisition/         file/paste/drop/URL normalisation and size limits
  analysis/            local worker, C2PA adapter, metadata adapter
  domain/              result types, evidence rules, report generation
  api/                 capability client and streaming result reader
worker/
  index.ts             exact routes and security headers
  providers/           documented, independently gated remote adapters
  controls/            Turnstile, rate/budget gates, safe errors
shared/                schemas shared by browser and Worker
public/                self-hosted assets and versioned trust snapshot
tests/                 unit, browser, Worker and fixture tests
```

Use native Worker request routing unless a dependency clearly reduces complexity. Do not download a browser ML model or run a neural watermark detector in the Worker for the core MVP.

## 2. Browser analysis boundary

The original `Blob` is the source of truth. The main thread owns the UI and scan ID. Pass the blob to a dedicated browser worker and perform bounded parsing, hashing and C2PA validation there. Prefer `@contentauth/c2pa-web` with a locally served, version-matched WASM asset. Verify its actual APIs during Phase 0; do not paste guessed configuration properties.

Load the analysis bundle/WASM lazily on the first image. Reuse the runtime where safe, free per-image readers, and dispose or terminate it on timeout/reset. The UI must remain responsive. Keep a 10-second per-local-check deadline; on expiry terminate the affected worker and report an incomplete check without destroying other completed results.

Use a small maintained metadata parser after verifying its supported formats. For unsupported metadata fields, add only bounded, fixture-tested extraction of relevant container text chunks. Never implement custom C2PA signing or cryptography.

Limits: 1 MiB decompressed per metadata text chunk, 4 MiB cumulative decompressed metadata, 128 levels maximum for parsed nested metadata, and 256 KiB rendered technical-detail output. Apply output byte/depth limits before stringifying arbitrary JSON. A limit hit means partial analysis; it must not look like absent provenance. Validate chunk sizes/offsets against the file before reading.

Local validation must work with networking blocked. Self-host SDK/WASM assets and supply the explicit trust policy and dated anchor snapshot. Disable remote manifests, ingredient fetching, certificate discovery and online revocation fetching. Prove those settings with network interception tests. Serve the analysis worker with a restrictive policy that disallows external connections, permitting only its necessary same-origin assets. Do not claim current online revocation validation from an offline scan.

## 3. Data model

Implement the following conceptual contract as strict TypeScript types with runtime validation at network boundaries. These are application types, not claims about any provider's response schema.

```ts
type RunStatus =
  "queued" | "running" | "completed" | "skipped" | "unavailable" | "error" | "cancelled";
type EvidenceKind = "c2pa" | "watermark" | "metadata";
type Detection = "detected" | "not_detected" | "inconclusive";
type CredentialValidation =
  "trusted" | "valid_untrusted" | "invalid" | "not_present" | "incomplete" | "not_applicable";

type Finding = {
  kind: EvidenceKind;
  technique: string; // e.g. c2pa, synthid, png-text
  detection: Detection;
  validation: CredentialValidation;
  scope: "generation" | "edit" | "ingredient" | "capture" | "unknown";
  issuer: string | null;
  model: string | null;
  generatedAt: string | null;
  fieldPath: string | null; // precise assertion/tag when available
  summary: string; // escaped text; not provider HTML
};

type CheckResult = {
  scanId: string;
  checkerId: string;
  location: "browser" | "provider";
  status: RunStatus;
  findings: Finding[];
  reasonCode: string | null;
  durationMs: number;
  limitations: string[];
};
```

Enforce invariants with discriminated unions or runtime schemas: only completed checks have detection outcomes; disabled/error/cancelled entries cannot contain fabricated negative findings. Unknown response variants produce `inconclusive` or an adapter error. Explicitly map each provider's fields rather than treating any truthy value as a detection.

Keep summary interpretation a pure, unit-tested function over independent findings and coverage. Handle trusted provenance, untrusted assertions, invalid manifests, partial history and errors separately. Report trust-snapshot date, SDK/app version and verification limitations alongside the result.

## 4. Cloudflare API

### `GET /api/capabilities`

Return schema version, configured checkers, supported techniques/formats, per-check maximum bytes, availability/reason code, and dated privacy/terms references. Never return credentials, provider resource URLs, private account IDs, or a fabricated availability result. If this route fails, local analysis still runs and external availability is unknown.

Enablement requires all of: implementation exists, credential binding is present, explicit feature flag is true, activation record is approved, and a positive configured daily quota exists. Defaults are closed.

### `POST /api/check`

Send one original image as a binary body using its verified media type. Headers carry a bounded scan ID, the selected provider IDs, consent-policy version and a fresh Turnstile token. No image URL, image hash, prompt or filename is needed. Limit metadata headers and provider count; reject arbitrary provider IDs or endpoints.

Before consuming image bytes, check the exact origin, method, type, declared length where supplied, active provider configuration, Turnstile response and quota. Read a bounded stream; enforce the 10 MiB limit even without a truthful `Content-Length`. Recheck magic/dimensions server-side and each provider's stricter limits. Treat uploaded data as untrusted even when our browser performed checks.

Return ordinary JSON errors before acceptance. After acceptance return `application/x-ndjson` events: `started`, one or more `check_result` events, and `complete`. Events contain the scan ID and monotonically increasing sequence number. Limit the response to 1 MiB and every line to 256 KiB. A truncated stream becomes incomplete; do not synthesize a successful completion.

The Worker reads the image once and runs at most **two** external adapters concurrently, each at most once per accepted scan. Adapters may wrap the original bytes in the provider's required wire encoding; they must not recompress the image. Do not load three large SDKs or hold several base64 copies simultaneously. Validate memory/CPU behaviour against [Cloudflare's runtime limits, S11](PROVIDERS.md#sources).

Use an overall 45-second deadline and a 30-second adapter deadline. Bound any documented asynchronous polling within those deadlines. Do not auto-resubmit failed provider requests. A manual retry obtains a fresh Turnstile token and consumes quota again. Honour provider retry guidance rather than rapid polling.

Propagate cancellation to outstanding requests and stop work on response-stream cancellation where the runtime exposes it. Do not use `waitUntil`, queues or background jobs to retain/process images after the request. Cancellation is best effort and cannot retract a provider upload already completed.

### Secrets and remote origins

Use Cloudflare secret bindings; never browser environment variables or localStorage. Each adapter has a server-configured, validated provider base URL. Reject redirects and unexpected operation-result hosts. Never attach one provider's key to a different origin. Error messages sent to clients are bounded and redacted, not raw upstream bodies.

Local development uses mocks by default; real tests require an explicit opt-in. CI and preview builds never receive production provider keys.

## 5. Abuse controls and cost ceiling

Keep the local-only build independent of remote spending. Before public remote checks, require server-validated Turnstile, exact-origin checks, a conservative per-IP short-window limiter and a **globally enforced per-provider daily request quota**.

Use one small Durable Object quota service with atomic reservation per provider/day. Store counts and short-lived replay IDs only, never image hashes, image bytes, URLs or results. Expire replay IDs after the request window and old daily counters after seven days. No user application database is introduced.

The owner explicitly chooses the quota after verifying provider pricing. Default quota is zero; zero means disabled, never unlimited. Reserve before any external call; charge attempts conservatively even if they fail; never refund an uncertain transmitted call automatically. A missing/unavailable quota service fails closed for remote checks. Platform budget alerts are additional protection, not a substitute for a hard application request cap.

Do not describe an approximate per-location rate limiter as a global spending limit. Document Cloudflare's plan/billing requirements before enabling the quota service; do not activate a paid plan without approval.

## 6. URL and untrusted-reference handling

MVP URL input is browser-only. Use `fetch` with `mode: 'cors'`, `credentials: 'omit'`, `referrerPolicy: 'no-referrer'`, `cache: 'no-store'`, `redirect: 'error'`, a 15-second deadline and a bounded response reader. Use the received blob for preview and analysis, not a second `<img src="remote-url">` request. If even a direct browser fetch is undesirable, choosing a local file avoids it entirely.

Parse URLs with the platform URL parser; cap at 2,048 characters, reject credentials/IP literals/local hostnames/non-default ports, and require HTTPS. Literal/hostname screening is not DNS-rebinding protection. Browser CORS/private-network policies are not a justification for building a server proxy. Explain that URL acquisition contacts the source host and reveals the request to it.

Do not fetch any URL found inside metadata, C2PA manifests, remote provider output, clipboard HTML or comments. Do not allow a user-supplied URL through a provider adapter.

A future server importer needs an explicit security decision. Start with curated exact-host allowlists and endpoint restrictions, or a runtime with enforceable public-only egress and DNS/address binding. A DNS lookup followed by an ordinary unpinned fetch is not sufficient against rebinding. Validate each redirect, block private/link-local/loopback/metadata addresses in IPv4 and IPv6, cap bytes/time, and never forward cookies or credentials. If those protections cannot be proved, retain the file-download fallback.

## 7. Privacy and output safety

For file/paste local analysis, no image bytes, hashes, file metadata, extracted URLs or results leave the device. Normal static-asset requests may still be visible to hosting infrastructure. Do not promise the entire site is offline or that Cloudflare sees no connection metadata.

For additional checks, original bytes transit Cloudflare and selected providers under their policies. The app does not intentionally persist images. Do not claim no third party retains data: the OpenAI guide explicitly excludes provenance checks from Zero Data Retention. [S3](PROVIDERS.md#sources)

Disable body/header tracing and content-bearing logs. Do not log source URLs, filenames, user-agent fingerprints, images/base64, extracted metadata, credentials or raw provider results. Redact sensitive values from exceptions. Send `Cache-Control: no-store` on scan requests/results; no Cache API, KV, R2, service worker cache, or durable storage for images/results in the core release.

Use escaped text for metadata/provider output. Never inject HTML, auto-load embedded thumbnails, execute workflow JSON, or interpolate provider text into styles. Do not expose full prompts/GPS through the default UI/report. Avoid third-party analytics, fonts and session replay.

Use a restrictive CSP suitable for self-hosted scripts/WASM, required same-origin APIs and explicitly initiated URL input; no `unsafe-eval` for JavaScript and no unneeded origins. Isolate the analysis worker's network policy from the page's URL-import capability. Add `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, frame-ancestor restrictions and an appropriate permissions policy. Test browser compatibility rather than claiming security solely from headers.
