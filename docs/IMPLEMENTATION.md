# Implementation runbook

Implement this document in order. Each phase must leave an honest, useful state. A blocked remote integration must not block a working local checker or become a simulated success.

## Phase 0: prove local verification

1. Scaffold a minimal React/TypeScript/Vite application for Cloudflare Workers static assets using the current official guide [S9](PROVIDERS.md#sources). Pin a patched Node 24 release and pnpm version; commit the lockfile. Use strict TypeScript and separate browser/Worker compilation contexts.
2. Add the current maintained `@contentauth/c2pa-web` package and its matching WASM asset. Create a minimal browser-worker proof, not the final UI.
3. Establish a production trust-policy source and dated snapshot. Never put a development/test certificate into the production trust set. Do not label a signer trusted just because its display name matches a vendor.
4. Use licensed/public test fixtures or purpose-made synthetic fixtures: valid AI claim with a test-only trust root; valid non-AI/capture claim; valid signature with unknown trust; corrupted asset/signature; absent manifest; missing external material. Keep test-only trust configuration separate.
5. Disable every SDK network-dependent behaviour. Intercept/block requests and prove validation happens locally with the already loaded SDK/WASM. Confirm the chosen SDK exposes integrity, trust and assertion data separately.
6. Record actual SDK APIs, package versions, supported formats, trust behaviour and tests in `docs/local-verification.md`. If browser verification cannot be made genuine and local, stop this phase and record the blocker. Do not relabel a parse-only prototype as the required product.

**Done:** a real browser-side verifier distinguishes the fixtures while issuing no image-dependent network requests. No remote keys are needed.

## Phase 1: input and single-page shell

Build only the empty screen and input acquisition described in `MVP.md`. Use normal CSS and accessible native controls; no component framework unless already needed for a concrete accessibility feature.

Implement file selection, drop, paste, URL submission, container/dimension limits, cancellation and immutable source bytes. Use a blob preview when safe. Add the clipboard metadata warning and URL CORS fallback. Do not build an importer proxy, camera flow or batch queue.

Introduce a scan ID and a small reducer/state machine. New input invalidates all older callbacks. Avoid unnecessary global state libraries; keep state local until a specific sharing need exists.

**Tests:** chooser starts without a second click; paste never runs at page load; input-field paste is not hijacked; multiple files rejected; drag does not navigate away; malformed/MIME-spoofed/oversized/animated images rejected; URL CORS, redirect and HTML response errors; cancel/replace while reading.

## Phase 2: local checks and evidence interpretation

Connect the proven C2PA worker. Add bounded metadata extraction and a small explicit rule table with one supporting fixture per rule. File information and the optional hash are local-only.

Implement the result contract and headline rules as pure functions before polishing result cards. Preserve scope (generation/edit/ingredient/capture), signer trust, integrity and errors. Default raw details closed. Do not display prompts, personal metadata or GPS in the headline/report.

Generate the sanitised JSON report locally. Add privacy and coverage dialogs, keyboard/focus behaviour, reduced-motion support and live-region announcements.

**Tests:** all six headline paths; positive evidence with partial coverage; unsigned AI hints; valid non-AI credential; Adobe edit without AI assertion; AI ingredient rather than full-image generation; invalid signature; untrusted vendor-looking signer; incomplete external history; contradictory claims; parser timeout; worker restart; large preview skipped; hostile strings safely rendered; report redaction.

**Done:** core local-only release passes every local acceptance criterion and remains usable when all API requests fail.

## Phase 3: Cloudflare delivery and remote shell

Configure one Worker plus static assets with the official Vite plugin. Self-host the analysis bundle/WASM; configure its specific network policy. Do not apply image optimisation to inspected images.

Add `/api/capabilities` with every remote provider disabled and clear reason codes. Build per-scan provider consent, the streaming result reader, cancellation and partial-results UI using **explicitly labelled development mocks** only. Mocks are never selected in production and never advertised as coverage.

Implement `POST /api/check` request validation, bounded body reading, exact provider allowlists, safe error envelopes, Turnstile verification, deadlines and adapter boundaries. Implement quota gates before allowing real traffic. Keep request counters separate from all image/result data.

**Tests:** no credentials in browser bundle; no external image upload before consent; only selected enabled providers run; invalid/replayed token; forged origin; unknown provider; quota zero/exhausted/unavailable; missing/lying Content-Length; oversized chunked body; malformed upstream JSON; unexpected enum; truncated stream; provider timeout; client cancellation; safe logging.

**Done:** preview behaves correctly with remote checks unavailable, and the remote shell fails closed without its controls.

## Phase 4: first authoritative remote check

Implement OpenAI from [S2/S3](PROVIDERS.md#sources), not from earlier conversational examples. Use direct `fetch` with multipart encoding unless the SDK provides a demonstrated advantage. Keep the application's original image bytes intact.

Create the activation record required by `PROVIDERS.md`. Credential configuration and any billing decisions require the owner's participation/approval; never request secrets in a public issue or commit them. Without account access, mark the integration blocked and stop before enabling it.

Test the mapping for separate C2PA/SynthID entries, absent techniques, nullable model/time, validation states, access denial, rate limiting and unsupported images. Perform opt-in real checks on known-source test images. Do not invent a live result from a mock fixture. Record actual billing/access findings separately from documentation claims.

After approved activation, show OpenAI as available in capabilities and enable its coverage label. Other providers remain unavailable unless independently validated.

**Done:** one genuine, documented, privacy-disclosed external integration works through the deployed Cloudflare runtime and cannot exceed its configured request quota.

## Phase 5: optional wider coverage

Evaluate Microsoft and AWS independently using their register gates. Microsoft may require a separately approved temporary-storage architecture; AWS requires proving the preview SDK/REST path. Neither is a prerequisite for the local release or OpenAI integration.

Do not create placeholder adapters returning `not_detected`. An unsupported provider is a capability entry with an honest reason. Google/Meta remain deferred unless a suitable authoritative contract and access are actually obtained. A probabilistic classifier is out of scope even if accessible.

## Test tooling and fixture rules

Use Vitest for pure logic and adapter tests, Playwright for browser behaviour, and Cloudflare's current supported Worker test tooling for runtime integration. Pin versions together at scaffolding rather than copying unverified package versions into this document.

Target commands once the application exists:

```bash
pnpm install --frozen-lockfile
pnpm lint
pnpm typecheck
pnpm test
pnpm test:workers
pnpm test:e2e
pnpm build
```

Implement these scripts; do not imply they already exist in the specification package. CI runs without production secrets. Live provider tests use an explicit opt-in and consume quota; never run automatically for every pull request.

Maintain `tests/fixtures/README.md` with origin, licence, expected outcome, fixture hash, and whether evidence is synthetic. No identifiable user images or personal prompts. Test-only credentials cannot ship in production trust assets.

## Release checklist

- All required local/UX/privacy criteria in `MVP.md` pass; results are reviewed on narrow touch and desktop keyboard layouts.
- Chrome/Edge/Firefox/Safari and iOS/Android input fallbacks are exercised; actual browser versions are recorded. No claim of exhaustive compatibility without testing.
- Network tests establish local-only behaviour; no remote manifests, certificate lookups, thumbnails or analytics escape the analysis boundary.
- Original received byte hashes match adapter inputs before transport encoding; preview rendering never changes them.
- Missing keys, disabled integrations and provider outages produce honest coverage, not negatives.
- Resource-limit tests and real Cloudflare preview tests pass; API failures never destroy local findings.
- CSP, logging, caching, secret scanning, quota enforcement and cancellation are verified.
- Each enabled provider has a dated activation record, approved data/cost position and known-positive live evidence.
- No public deployment or paid-plan activation occurs without separate authorisation. Creating a private specification repository does not authorise launching a public service.

## Handoff reporting

For each completed phase, report changed files, actual commands and results, unresolved blockers and the next phase. Batch independent checks. Do not produce repetitive polling updates or claim background work will finish later. Keep provider limitations visible rather than repeatedly reworking the interface to hide them.
