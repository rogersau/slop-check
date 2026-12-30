# Image Provenance (`Slop Check · Image Facts`)

A **Blood Lang workspace (13 packages, 82.2% pure Blood)** implementing a local-first image provenance inspector on `master` (`archive/original-typescript-master` preserves the original TypeScript/React codebase at `11c61dc`):

- **Codebase composition (`master` @ `1f0d145`):** **82.2% pure Blood** (`122` `.blood` files / `95,281` LOC, **`242/242`** uncached passing tests, `0` lint findings), `4` C11 FFI/Wasm runtime shims (`3,063` LOC), `27` thin vanilla JS/MJS host/tooling/E2E files (`17,521` LOC), **`0` `.ts`/`.tsx`/`.jsx` files**, and **`0` React/npm runtime**.
- **Interactive Wasm SPA + PWA (`/` and `/app` alias):** `Slop Check · Image Facts` — zero-framework, zero-React, zero-TypeScript, zero-npm vanilla ES modules backed 100% by zero-import pure-Blood `prov_wasm` ABI v2 (**4.45 MiB** raw / **1.49 MiB** gzip-9, **32** `prov_wasm_*` exports, **0 host imports**, with `prov_wasm_set_clock_epoch` UTC wall-clock sync), strict `APP_CSP` (`'wasm-unsafe-eval'`, `connect-src 'self' https:`, `worker-src 'self' blob:`, zero `'unsafe-eval'`/`'unsafe-inline'`), live SSRF-hardened URL image fetch (`POST /api/fetch-url`), live Layer 4 Visual AI (`ViT-384 v10` + `SigLIP2-SRM 384 v7` + 3×3 Hotspots + non-overriding `localizedPeak`) streamed directly from Hugging Face CDN (`https://huggingface.co/Maybalco/slop-check-visual-models`, pinned commit `b0b68df69502b0f7f409888003d677690a490388`) via `PROV_MODELS_BASE_URL` with mandatory WebCrypto SHA-256 verification before ONNX Runtime Web, plus opt-in native server fallback (`POST /api/visual-check`).
- **Zero-JS Pure-Blood Workbench (`/zero-js`):** strict `script-src 'none'`, **0 bytes of JavaScript** (also linked from `<noscript>` on `/`), server-rendered PNG forensic maps, `/loupe`, `/rectify`, `/crop-screenshot`, live SSRF-hardened `/url-check`, and opt-in `/visual-check`.
- **All-10-Algorithm Pure-Blood C2PA + `c2pa.hash.boxes` + Audited OpenSSL 3:** `PureBloodCrypto` natively verifies all **10 C2PA algorithms** (`ES256`, `ES384`, **`ES512`/P-521** via `packages/prov_c2pa/p521.blood`, `PS256`, `PS384`, `PS512`, `RS256`, `RS384`, `RS512`, `Ed25519`) and C2PA 2.x **`c2pa.hash.boxes`** hard bindings (PNG/JPEG/WebP via `packages/prov_c2pa/boxes_hash.blood`; honest `Incomplete` only for `c2pa.hash.collection.data`) across both native Blood and zero-import `prov_wasm`, while native CLI (`prov_cli`) and `prov_web` continue to use audited OpenSSL 3 (`prov_openssl`) when available.
- **Native CLI (`prov_cli`), 5-tab TUI (`prov_tui`), hardened MV3 Chrome/Edge extension (`extension/`, `13/13` tests), opt-in native Layer 4 Visual AI (`prov_visual` + `prov_onnx`, `dlopen("libonnxruntime.so")`), Blood CI + GCP Cloud Run deploy workflows (`.github/workflows/{ci,deploy}.yml`), offline trust-list health script (`scripts/check-trust-list.mjs`, `30/30` certs), and Playwright E2E suite (`tests/e2e/run-e2e.mjs`, `9/9` local & live).**
- **Live deployment (GCP Cloud Run):** `https://slop-check-blood-335260070980.us-central1.run.app` (revision `slop-check-blood-00005-xlk`, `us-central1`, 1 vCPU / 1 GiB, scales to 0; `avif_decode: true`, `openssl_available: true`, `onnx_native_available: true`, `ort_web_staged: true`, `visual_models_staged: true`).

The engine evaluates still **JPEG, PNG, WebP, and AVIF** images (up to 10 MiB, 40 million pixels, 16,384 px per side) for cryptographic **C2PA Content Credentials** (hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor verification, BMFF v1/v2, `c2pa.hash.boxes`, all 10 COSE/X.509 algorithms including `ES512`/P-521), **EXIF/XMP/IPTC/PNG metadata clues**, **JPEG DQT fingerprints**, **container structure**, **open/stealth watermarks**, **24+ (up to 31) PNG Forensic Lab maps** (incl. arbitrary `[low_pct, high_pct]` Level Sweep, `Luma/R/G/B` Bit Planes, `Linear/Log` Histogram + clip stats, and browser-decoded AVIF RGBA forensics/scrubbing), **PosterQuadNet-v1** rectification, and **native AV1/AVIF pixel decoding** (`dlopen("libheif.so.1")`).

> See **[docs/BLOOD-COMPARISON.md](docs/BLOOD-COMPARISON.md)** for the head-to-head benchmark, 32-fixture parity matrix, parity closure breakdown at `1f0d145`, security audit trail, and honest tradeoffs against the archived TypeScript/React/Cloudflare codebase (`archive/original-typescript-master` @ `11c61dc`).

---

## Core Guarantees

- **Immutable original bytes:** Received image bytes are hashed (SHA-256) and passed unmodified to every container, metadata, and C2PA inspector. Decoded pixel copies never become provenance inputs.
- **Offline by default for local inspection:** Local file inspection makes zero outbound network requests. Embedded C2PA remote manifest URLs, ingredient URLs, certificates, and OCSP endpoints are never fetched; offline validation runs against the bundled 30-cert C2PA trust snapshot (`assets/trust/c2pa-trust-list.pem`, retrieved `2026-09-15`). On `/` (and `/app`), local file inspection runs entirely in the visitor's browser via zero-import `prov_wasm` (0 bytes uploaded); outbound HTTPS fetches occur only when the user explicitly requests URL inspection or opts into Layer 4 Visual AI model downloads (which are SHA-256-verified before ONNX Runtime sees any bytes). On `/zero-js`, uploaded bytes are posted only to the Blood HTTP server.
- **Epistemic honesty:** Parsing C2PA ≠ verification; a valid signature ≠ trusted identity; editing apps (Photoshop/Lightroom) ≠ AI generation; AI edits/ingredients ≠ full-image AI generation; no fabricated authorship percentages. Pure-Blood cryptography (`pkg/tls` + `p521.blood`) is unaudited compared to OpenSSL 3 (`prov_openssl`, used natively in `prov_cli`/`prov_web`). Layer 4 visual scores are learned pattern indicators, **never calibrated probabilities**, never prove authorship, and never override C2PA provenance. Every clean negative carries the mandatory caveat:
  > *"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."*
- **Privacy by default:** Default CLI output, `--json`, `--html`, `--verdict-card`, and web exports redact AI prompts/workflows, raw GPS coordinates, filenames, and container printable strings (surfacing only a boolean GPS indicator). Local-only reveal requires explicit opt-in (`--reveal-sensitive`, TUI `r`, `/` Privacy tab, or `/zero-js` `reveal_sensitive=1`) and is never written to exports.
- **Web security & script posture:**
  - **`/` (and `/app`) uses strict `APP_CSP`:** `default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self' https:; worker-src 'self' blob:; font-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'; object-src 'none'` (zero `'unsafe-eval'`, zero `'unsafe-inline'`; `challenges.cloudflare.com` is added only when remote providers and Turnstile are explicitly configured).
  - **`/zero-js` is strictly zero-JS:** every HTML response enforces `Content-Security-Policy: default-src 'none'; style-src 'self'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'; script-src 'none'` (zero `'unsafe-inline'`, zero `<script>`), with `Referrer-Policy: same-origin` on zero-JS HTML and `no-referrer` on SPA/API responses.
  - **Zero TypeScript/React/npm runtime:** `0` tracked `.ts`/`.tsx`/`.jsx` files and `0` npm dependencies. Tracked JavaScript is limited to `27` thin vanilla ES-module / host / tooling files (`18` `/app` client modules under `packages/prov_web/client/`, `public/sw.js`, `6` MV3 extension glue/test files, `scripts/check-trust-list.mjs`, and `tests/e2e/run-e2e.mjs`); all analysis, C2PA, forensics, maps, visual preprocessing/scoring, compare, scrub, and exports run in pure-Blood `prov_wasm`.

---

## Prerequisites & Build

Requires **Blood `v0.0.26`** (`https://blood-lang.org/`), **Clang 16+ / LLD**, and system `libssl-dev` (`libcrypto.so.3`). Optional runtime libraries: `libheif1` + `libheif-plugin-aomdec` for native AVIF pixel decoding, and ONNX Runtime `1.30.0` (`libonnxruntime.so.1`) plus local SHA-256-pinned model shards under `public/models` (or `PROV_MODELS_BASE_URL` for browser streaming) for opt-in Layer 4 visual clues.

```bash
export PATH="$HOME/.blood/bin:$PATH"

blood check --frozen                                                    # type & capability check
blood lint                                                              # zero lint findings
BLOOD_NO_VERDICT_CACHE=1 blood test                                     # full uncached suite (242/242 across 13 packages)
blood test prov_c2pa                                                    # positional package target (NOT --package)
blood build --release --frozen -o /tmp/image-provenance prov_cli.main   # standalone native ELF

# Offline trust-list health & Playwright browser E2E (zero repo npm lockfile)
node scripts/check-trust-list.mjs                                       # 30/30 certs, exact SHA-256 & expiry checks
node tests/e2e/run-e2e.mjs                                              # 9/9 local E2E (or TARGET_URL=https://...)
```

> Blood CLI note: `blood test <pkg>` and `blood build <entry>` take positional targets (`--package` is rejected). Multi-entry packages must name the entrypoint (e.g. `prov_cli.main`) or directory path.

### WebAssembly Builds (`packages/prov_wasm`)

`prov_wasm` wraps the 6 pure core packages (`prov_types`, `prov_formats`, `prov_c2pa`, `prov_forensics`, `prov_domain`, `prov_visual`) and compiles cleanly to both freestanding Wasm and WASI. Its `C2paCrypto` backend is `PureBloodCrypto` (verifying all 10 C2PA algorithms including native pure-Blood P-521/`ES512` from `packages/prov_c2pa/p521.blood`), and `prov_wasm_set_clock_epoch` synchronizes UTC wall-clock time without adding any host imports.

```bash
# Zero-host-import freestanding C-ABI cdylib: 32 prov_wasm_* ABI v2 exports, imports: [],
# 4,671,403 B (4.45 MiB) raw / 1,562,992 B (1.49 MiB) gzip-9. Stage at assets/wasm/prov_wasm.wasm.
blood build prov_wasm --target wasm32-unknown-unknown --emit cdylib --release -o assets/wasm/prov_wasm.wasm

# Standalone WASI CLI (`wasi_snapshot_preview1` only)
blood build prov_wasm.main --target wasm32-wasip1 --release -o /tmp/prov_wasi.wasm
```

### MV3 Browser Extension (`extension/`)

```bash
./extension/build.sh    # builds extension/wasm/prov_wasm.wasm and copies the C2PA trust list

# Live Node Wasm tests (13/13: hardened MV3 CSP, zero HTML injection, ABI v2, fixtures, privacy)
PROV_WASM_PATH="$PWD/extension/wasm/prov_wasm.wasm" node --test extension/test_extension.mjs
```

Then load `extension/` unpacked from `chrome://extensions` / `edge://extensions` with Developer mode enabled. See [extension/README.md](extension/README.md).

### Docker Container & Live Deployment

Multi-stage Ubuntu 24.04 build producing a non-root (`uid=10001`) container with a `/health` check. The builder compiles both the native ELF and `prov_wasm.wasm`; the runtime stages `packages/prov_web/client/`, `public/`, OpenSSL 3, `libheif1` + `libheif-plugin-aomdec`, trust list, PosterQuadNet weights, and examples.

```bash
docker build -t image-provenance:blood .
docker run --rm -p 127.0.0.1:8080:8080 image-provenance:blood
curl -sf http://127.0.0.1:8080/health
```

**Live GCP Cloud Run deployment:** **`https://slop-check-blood-335260070980.us-central1.run.app`** (revision `slop-check-blood-00005-xlk`, `us-central1`, 1 vCPU / 1 GiB, scales to 0):
- Interactive `Slop Check · Image Facts` Wasm SPA + PWA at `/` (and `/app`); zero-JS pure-Blood workbench at `/zero-js`.
- Live `/health` capabilities: `avif_decode: true`, `openssl_available: true`, `onnx_native_available: true`, `ort_web_staged: true`, `visual_models_staged: true`.
- CI/CD workflows: `.github/workflows/ci.yml` (Blood `v0.0.26` check/lint/test, ELF + zero-import Wasm build, `check-trust-list.mjs`, MV3 extension tests, Playwright E2E, and Docker build) and `.github/workflows/deploy.yml` (fail-closed GCP Cloud Run deploy via WIF + Artifact Registry).
- Layer 4 visual model weights (CC-BY-NC-4.0, never committed to git) stream directly from the pinned Hugging Face CDN repo (`https://huggingface.co/Maybalco/slop-check-visual-models`, commit `b0b68df69502b0f7f409888003d677690a490388`) via `PROV_MODELS_BASE_URL` with mandatory WebCrypto SHA-256 verification before ONNX Runtime Web loads them.

---

## Workspace Layout (13 Packages)

| Package | Compile-Time `caps` | Purpose |
|---|---|---|
| `packages/prov_types` | `[]` | Shared `@derive(std.Json)` domain, analysis, remote, and visual capability types |
| `packages/prov_formats` | `[]` *(tests: `[.Fs]`)* | Container validation (JPEG/PNG/WebP/AVIF), SHA-256, EXIF/XMP/IPTC/PNG-text parser, 11 curated metadata rules, container explorer, forensic context, JPEG DQT fingerprint, offline URL checks, deterministic fuzz suite |
| `packages/prov_c2pa` | `[.Fs]`\* | Pure-Blood JUMBF, CBOR claim/assertion, COSE_Sign1, hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor manifest verification, BMFF v1/v2, C2PA 2.x `c2pa.hash.boxes` (`boxes_hash.blood`, PNG/JPEG/WebP), pure-Blood NIST P-521 (`ES512`) verifier (`p521.blood`, 555 LOC), and pluggable `C2paCrypto` service (`PureBloodCrypto` covers all 10 C2PA algorithms; *pure functions use zero `Fs`/`Net`*) |
| `packages/prov_forensics` | `[]` *(tests: `[.Fs]`)* | 64-bit pHash/dHash, EXIF Orientation 1–8 + IFD1 thumbnail check, `stealth_png*` & `sd-dwtdct` watermarks, 24+ PNG Forensic Lab maps, ELA/SRM/FFT/CFA/clone/recapture/ghost, arbitrary `[low_pct, high_pct]` Level Sweep, `Luma/R/G/B` Bit Planes, validated RGBA Forensic Lab & clean re-encode scrub (enabling browser-decoded AVIF), screenshot auto-crop, Hartley DLT rectify + WOLA FFT-notch descreen, pure-CPU INT8 `PosterQuadNet-v1`, lossless & re-encode scrubbers, opt-in local GPS/prompt decoder |
| `packages/prov_domain` | `[]` | 6 headline rules + `review`, 4-layer signal fusion, credential checks, camera story, generator attribution, image journey, privacy summary, compare, batch CSV/JSON, 1200×630 Swiss SVG verdict card (incl. honest non-probability Visual AI L4 tile via `render_verdict_card_svg_with_visual`), standalone `@media print` HTML report |
| `packages/prov_visual` | `[]` | Pure-Blood visual-clue primitives: Pillow-parity bicubic 440→384 preprocessing, ImageNet NCHW tensor, sigmoid/log-odds ensemble, multi-crop and poster multi-view aggregation, 3×3 hotspot math, SHA-256-verified sharded model assembly |
| `packages/prov_onnx` | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libonnxruntime.so")` C API v30 (ONNX Runtime 1.30.0) shim with in-memory verified sessions, non-finite rejection, and graceful `Unavailable` fallback |
| `packages/prov_avif` | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libheif.so.1")` AV1/AVIF pixel decoder & clean AVIF→PNG/JPEG re-encoder (graceful runtime fallback if absent) |
| `packages/prov_openssl` | `[.Fs]`\* *(FFI: `libcrypto`)* | Zero-`std.Unsafe` OpenSSL 3 (`libcrypto.so.3`, isolated `OSSL_LIB_CTX`) audited COSE & X.509 verifier (`ES256`/`ES384`/`ES512` P-521, `PS256`/`384`/`512`, `RS256`/`384`/`512`, `Ed25519`, SHA-256/384/512) plus `OpenSslC2paCrypto` `C2paCrypto` adapter (*manifest cap ceiling only; zero `Fs` I/O*) |
| `packages/prov_tui` | `[.Env, .Fs]` *(0 C)* | 100% pure-Blood 5-tab interactive Swiss terminal inspector (`pkg/tui`) with Unicode Luma/RGB histogram canvas & opt-in sensitive reveal |
| `packages/prov_wasm` | `[.Fs, .Stdio]` | Zero-import `wasm32-unknown-unknown` C-ABI cdylib (ABI v2, 32 `prov_wasm_*` exports incl. `prov_wasm_set_clock_epoch`, `prov_wasm_bit_plane_png`, RGBA AVIF maps/scrub, Visual AI verdict card SVG, and Layer 4 visual exports; `4.45 MiB` raw / `1.49 MiB` gzip-9, `imports: []`) & `wasm32-wasip1` WASI CLI over the 6 pure core packages |
| `packages/prov_web` | `[.Clock, .Fs, .Net, .Process, .Random, .Scheduler]` | Interactive `/` (and `/app`) `Slop Check · Image Facts` Wasm SPA + PWA (`APP_CSP`) and strict zero-JS `/zero-js` workbench (`script-src 'none'`), SSRF-hardened live URL fetch (`POST /api/fetch-url`, `POST /url-check`), Layer 4 Visual AI (`PROV_MODELS_BASE_URL` HF CDN streaming + `POST /api/visual-check` / `POST /visual-check` native fallback), 24+ PNG maps, `/loupe`, `/rectify`, `/crop-screenshot`, `/batch`, `/scrub`, exports, OpenSSL 3 C2PA, fail-closed remote OpenAI/Google/Turnstile + durable quota |
| `packages/prov_cli` | `[.Clock, .Env, .Fs, .Net, .Process, .Random, .Scheduler, .Stdio]` | Unified pipeline, CLI subcommands (`inspect`, `batch`, `compare`, `scrub`, `rectify`, `crop-screenshot`, `tui`, `doctor`, `url`, `bench`, `serve`), opt-in Layer 4 flags, OpenSSL 3 C2PA, benchmark harness, and E2E parity tests |

---

## CLI Usage

```bash
# Inspect a single image (text, Markdown, standalone printable HTML, or sanitised JSON)
image-provenance inspect public/examples/signed-photo.jpg
image-provenance inspect tests/fixtures/images/jpeg-camera-leica-gps.jpg --json
image-provenance inspect tests/fixtures/images/jpeg-camera-leica-gps.jpg --html > /tmp/report.html
image-provenance inspect tests/fixtures/images/jpeg-camera-leica-gps.jpg --text --reveal-sensitive
image-provenance inspect public/examples/signed-photo.jpg --verdict-card /tmp/card.svg --maps-dir /tmp/maps
image-provenance inspect tests/fixtures/images/ai-claim-test-root.png --trust-pem tests/fixtures/trust/test-roots.pem
image-provenance inspect public/examples/unmarked-ai.webp --deep

# Opt-in Layer 4 native visual AI clues (off by default; no ONNX library loads without these flags)
image-provenance inspect public/examples/signed-photo.jpg --visual-ai
image-provenance inspect public/examples/unmarked-ai.webp --deep-visual --json
image-provenance inspect /path/poster.jpg --poster-visual --models-dir public/models --onnx-lib /path/libonnxruntime.so.1.30.0
# Missing runtime/weights return an honest Unavailable report; scores are never calibrated probabilities
# and never override C2PA provenance. CC-BY-NC-4.0 weights are never committed to this repository.

# Interactive 100% pure-Blood 5-tab Swiss terminal inspector (keys: 1-5/Tab, j/k, d, r, ?, q)
image-provenance tui public/examples/signed-photo.jpg

# Runtime health & capability diagnostics (OpenSSL 3 ES512/P-521, libheif AV1, trust PEM,
# PosterQuadNet weights, optional ONNX Runtime + visual model shard presence)
image-provenance doctor
image-provenance doctor --json

# Batch inspect multiple files (sanitised CSV or JSON)
image-provenance batch public/examples/* --csv

# Side-by-side comparison with amplified Pixel Diff Heatmap PNG (1x / 5x / 15x gain)
image-provenance compare public/examples/signed-photo.jpg public/examples/unmarked-photo.png --diff-png /tmp/diff.png --gain 5

# Strip metadata locally (lossless for JPEG/PNG/WebP; clean re-encode including coded AVIF -> PNG/JPEG)
image-provenance scrub tests/fixtures/images/jpeg-camera-leica-gps.jpg /tmp/clean.jpg --mode lossless
image-provenance scrub tests/fixtures/images/avif-coded-pixel.avif /tmp/clean.png --mode reencode --format png

# Perspective-rectify + halftone-descreen a photographed poster (PosterQuadNet-v1 + Edge/Hough fallback)
image-provenance rectify /path/to/poster-photo.jpg /tmp/rectified.png

# Auto-crop phone / social screenshot chrome into a clean PNG
image-provenance crop-screenshot /path/to/screenshot.png /tmp/cropped.png

# Validate a direct image URL offline (SSRF/IP/credential blocking + social-platform guidance)
image-provenance url https://127.0.0.1/test.jpg

# Reproducible benchmark across the 32 checked-in fixtures & examples
image-provenance bench --runs 9 --mode parity --json
image-provenance bench --runs 9 --mode c2pa --json
image-provenance bench --runs 5 --mode deep --json

# Launch the local web server (`/` & `/app` interactive Wasm SPA/PWA and `/zero-js` workbench)
image-provenance serve --host 127.0.0.1 --port 8080
```

---

## Web App (`/` & `/app`) & Zero-JS Workbench (`/zero-js`)

`image-provenance serve --host 127.0.0.1 --port 8080` serves both front ends from one Blood process. Every response uses `Cache-Control: no-store` (or bounded static-shell caching where explicitly configured), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cross-Origin-Resource-Policy: same-origin`, HSTS, and `Permissions-Policy`. Zero-JS HTML uses `Referrer-Policy: same-origin` (preserving same-origin POST `Origin`); SPA/API responses use `no-referrer`. Server head limits are raised to `65,536` bytes / `128` headers to avoid HTTP `431` behind cloud reverse proxies.

### `/` (and `/app` alias) — `Slop Check · Image Facts` Interactive Wasm SPA + PWA

Thin zero-framework/zero-React/zero-TypeScript/zero-npm vanilla ES modules (`packages/prov_web/client/`, 18 modules) hosted under strict `APP_CSP` (`script-src 'self' 'wasm-unsafe-eval'`, `connect-src 'self' https:`, `worker-src 'self' blob:`, zero `'unsafe-eval'`/`'unsafe-inline'`). All inspection, C2PA verification (all 10 algorithms incl. pure-Blood P-521/`ES512` with `prov_wasm_set_clock_epoch`), forensics, visual preprocessing/scoring, and exports run locally in the browser through zero-import `prov_wasm` ABI v2:

- 32 Forensic Lab cards (31 PNG map cards + live 256-bin Canvas histogram with `Linear | Log` scale toggle and shadow/highlight clipping stats), arbitrary `[low_pct, high_pct]` Level Sweep, `Luma | R | G | B` Bit Plane channel switcher, live ELA slider, split curtain, live Canvas 2D Loupe (pan/zoom/lock/arrow nudge with RGB + Hex + YCbCr sampling), and browser-decoded AVIF RGBA Forensic Lab + clean re-encode Scrubber fallback (preserving immutable `item.bytes`).
- Smart Screenshot & Poster capture banners with auto-CTAs (`Auto-crop & scan with AI`, `Auto-straighten & scan poster`), in-place Visual AI scan directly from the draggable 4-corner Poster Rectify and Screenshot Crop drawers, Overview contextual cards (`GeneratorAttributionCard`, `CameraStoryCard`, `EmptyDiagnostic`, smart `ActionCards`), CSP-safe SVG Container Explorer (`.container-bar-svg` + category filter legend), paginated Findings (`20/page`), Recorded History, checking skeleton, manual clipboard fallback, and Visual AI Verdict Card SVG (`prov_wasm_verdict_card_svg_with_visual`).
- Live URL image inspection via direct CORS fetch with SSRF-hardened `POST /api/fetch-url` server fallback.
- Opt-in Layer 4 Visual AI (`ViT-384 v10` + `SigLIP2-SRM 384 v7` + 3×3 Hotspots + non-overriding `localizedPeak` callout) streamed directly from Hugging Face CDN (`https://huggingface.co/Maybalco/slop-check-visual-models`, pinned commit `b0b68df69502b0f7f409888003d677690a490388`) via `PROV_MODELS_BASE_URL` (or same-origin `/models/...` if staged locally) with mandatory WebCrypto SHA-256 verification before ONNX Runtime Web (`WebGPU` → `WASM`), plus opt-in native server fallback (`POST /api/visual-check`).
- Compare mode with split/curtain/diff views and synchronized dual loupe.
- 12-item in-memory Session Queue plus Batch CSV/JSON drawer.
- Local Scrubber, Privacy tab with opt-in local sensitive reveal, Light/Dark theme (`T`), and keyboard shortcuts (`O/S/T/C/[/]/?/Esc`).
- PWA (`manifest.webmanifest`, `sw.js`, icons, `launchQueue` file handlers; static shell only — never caches `/api/*`, POSTs, images, or results) and `<noscript>` link to `/zero-js`.

The allowlisted asset routes serve `prov_wasm.wasm`, trust PEM, PosterQuadNet weights, ONNX Runtime Web assets (`/app/ort/*`), CSS, JS modules, manifest, service worker, and icons; if `prov_wasm.wasm` is not staged, `/app/prov_wasm.wasm` returns an honest `503` build hint. Build it with the `blood build prov_wasm ... -o assets/wasm/prov_wasm.wasm` command above (the Docker image stages it automatically).

### `/zero-js` — Zero-JS Pure-Blood Workbench

Strict `HTML_CSP` with `script-src 'none'` and **0 bytes of JavaScript** (also linked in `<noscript>` on `/`). Routes:

- `GET /zero-js`, `GET /styles.css`, `GET /sample?name=<allowlisted>`, `GET /sample-asset?name=<allowlisted>`.
- `POST /inspect` — bounded ≤ 12 MiB multipart upload; `deep_forensics=1` renders 24+ (up to 31) server-side PNG Forensic Lab heatmaps + 256-bin SVG histogram + coded AVIF support; ELA quality, JPEG Ghost quality, and level-sweep controls; opt-in `reveal_sensitive=1` boxes local GPS/prompts/printable strings.
- `POST /loupe` — server-rendered pixel loupe using native `<input type="image">` (no JS).
- `POST /rectify` — 4-corner rectification with `PosterQuadNet-v1` + Edge/Hough fallback, Hartley DLT homography, and WOLA FFT-notch descreen.
- `POST /crop-screenshot` — automatic phone/social screenshot chrome crop.
- `POST /compare` — A/B comparison with `1x`/`5x`/`15x` amplified Pixel Diff Heatmap PNG.
- `POST /batch` — ≤ 12 files / 24 MiB anonymized table + CSV/JSON attachments.
- `POST /scrub` — lossless, `reencode_png`, `reencode_jpeg` (including coded AVIF), plus `summary=1` breakdown.
- `GET/POST /export/{json,markdown,html,verdict-card}` — sanitised downloads incl. 1200×630 SVG Verdict Card and printable HTML.
- `POST /url-check` — live SSRF-hardened HTTPS image fetch and inspection (blocking private/loopback/IP/credentialed URLs, enforcing 4-hop redirect & 15s/10 MiB budgets, and returning social-platform guidance on blocked pages).
- `POST /visual-check` — opt-in zero-JS multipart Layer 4 visual scan backed by native `prov_onnx` when staged.

### JSON / NDJSON API (Fail-Closed)

- `GET /health` — liveness & live native capabilities (`zero_js: true`, `remote_enabled`, `avif_decode`, `openssl_available`, `openssl_version`, `visual_models_staged`, `models_base_url`, `ort_web_staged`, `onnx_native_available`).
- `GET /api/capabilities` — advertises local checkers and all 5 remote provider slots (100% disabled by default unless all 8 activation gates, credentials, Turnstile, and positive daily quota are configured).
- `POST /api/fetch-url` — same-origin SSRF-hardened public HTTPS image fetch fallback for `/` (enforces exact `Origin`/`Sec-Fetch-Site`, 5 req/60s rate limit, per-hop HTTPS/port-443/no-IP/no-private-host validation up to 4 redirects, 15s total budget, 10 MiB cap, and real image magic-byte validation, returning untouched bytes with `X-Fetched-Final-Url-Host` or structured JSON errors).
- `POST /api/visual-check` — opt-in native server Layer 4 visual fallback (`multipart/form-data` with `image`, `mode`, `hotspots`; same-origin + 5 req/60s rate limit; runs native `prov_onnx` when staged, or returns an honest `503` JSON error).
- `POST /api/check` — enforces exact `Origin` + `Sec-Fetch-Site` (`403`, reverse-proxy configurable via `PROV_ALLOWED_ORIGINS` & `PROV_TRUST_PROXY_HEADERS=true`), per-client rate limiting (5 req / 60s, `429`), fail-closed remote provider refusal (`503`) or gated Turnstile + durable daily-quota (`PROV_QUOTA_STATE_PATH`, fail-closed on unreadable/unwritable state) OpenAI/Google adapters, and local NDJSON inspection (`?mode=local`, honoring `?deep=1` / `X-Deep-Forensics: 1`).

---

## Documentation

- **[Blood vs. Incumbent Comparison & Benchmarks](docs/BLOOD-COMPARISON.md)** — full metrics, 32-fixture parity matrix, `master` (`1f0d145`) parity closure breakdown, security audit trail, and tradeoffs.
- **[Blood Language Feedback](docs/BLOOD-FEEDBACK.md)** — production pain points, pure-Blood P-521 notes, and ecosystem observations from Blood `v0.0.26`.
- **[MVP Specification](docs/MVP.md)** & **[Architecture](docs/ARCHITECTURE.md)** — core product scope, epistemic rules, and security boundaries.
- **[Provider Register](docs/PROVIDERS.md)** — remote provider activation gates and documentation review.
- **[Browser Extension](extension/README.md)** — MV3 install, permissions, and Wasm build instructions.
- **[Test Fixtures](tests/fixtures/README.md)** & **[Bundled Examples](public/examples/README.md)** — provenance and expected outcomes for checked-in images.
- **[Agent Guardrails](AGENTS.md)** — repository development constraints.
