# Image Provenance (`blood-rewrite`)

A **100% Blood workspace (13 packages)** implementing a local-first image provenance inspector with:

- **Zero-JS Pure-Blood Web (`/`)** — Swiss "Slop Check · Provenance Facts" workbench served with `script-src 'none'`, **0 bytes of JavaScript**, server-rendered PNG forensic maps, zero-JS `/loupe`, `/rectify`, and `/crop-screenshot` tools.
- **Interactive Wasm SPA + PWA (`/app`)** — zero-framework, zero-React, zero-TypeScript, zero-npm vanilla ES modules powered 100% by pure-Blood `prov_wasm` ABI v2 (**4.28 MiB** raw / **1.44 MiB** gzipped, **23** `prov_wasm_*` exports, **0 host imports**), with a strict `script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'` CSP and offline PWA shell.
- **Native CLI (`prov_cli`)** with an interactive 5-tab terminal UI (`prov_tui`), **MV3 Chrome/Edge extension** (`extension/`), **audited OpenSSL 3 C2PA** (`ES512`/P-521 COSE `-36` + RFC 3161 TSA), and opt-in **native Layer 4 visual AI models** (`prov_visual` + `prov_onnx`, `dlopen("libonnxruntime.so")`).
- **Live deployment (Azure App Service Linux Free F1):** `https://slop-check-blood.azurewebsites.net/` (zero-JS workbench) and `/app` (interactive Wasm SPA/PWA).

The engine evaluates still **JPEG, PNG, WebP, and AVIF** images (up to 10 MiB, 40 million pixels, 16,384 px per side) for cryptographic **C2PA Content Credentials** (hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor verification, BMFF v1/v2, and audited OpenSSL 3 `ES512`/P-521 support), **EXIF/XMP/IPTC/PNG metadata clues**, **JPEG DQT fingerprints**, **container structure**, **open/stealth watermarks**, **24+ (up to 31) server-rendered PNG Forensic Lab maps**, **PosterQuadNet-v1** rectification, and **native AV1/AVIF pixel decoding** (`dlopen("libheif.so.1")`).

> See **[docs/BLOOD-COMPARISON.md](docs/BLOOD-COMPARISON.md)** for the head-to-head benchmark, 32-fixture parity matrix, full-parity feature matrix at `5bf62ce`, security audit trail, and honest tradeoffs against the incumbent TypeScript/React/Cloudflare stack on `master`.

---

## Core Guarantees

- **Immutable original bytes:** Received image bytes are hashed (SHA-256) and passed unmodified to every container, metadata, and C2PA inspector. Decoded pixel copies never become provenance inputs.
- **Offline by default:** Local inspection makes zero outbound network requests. Embedded C2PA remote manifest URLs, ingredient URLs, certificates, and OCSP endpoints are never fetched; offline validation runs against the bundled 30-cert C2PA trust snapshot (`assets/trust/c2pa-trust-list.pem`, retrieved `2026-09-15`). `/app` runs the full local inspection in the visitor's browser via `prov_wasm` (no upload); `/` posts uploaded bytes only to the Blood HTTP server.
- **Epistemic honesty:** Parsing C2PA ≠ verification; a valid signature ≠ trusted identity; editing apps (Photoshop/Lightroom) ≠ AI generation; AI edits/ingredients ≠ full-image AI generation; no fabricated authorship percentages. Layer 4 visual scores are learned pattern indicators, **never calibrated probabilities**, never prove authorship, and never override C2PA provenance. Every clean negative carries the mandatory caveat:
  > *"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."*
- **Privacy by default:** Default CLI output, `--json`, `--html`, `--verdict-card`, and web exports redact AI prompts/workflows, raw GPS coordinates, filenames, and container printable strings (surfacing only a boolean GPS indicator). Local-only reveal requires explicit opt-in (`--reveal-sensitive`, TUI `r`, `/app` Privacy tab, or `/` `reveal_sensitive=1`) and is never written to exports.
- **Web security & script posture:**
  - **`/` is zero-JS:** every HTML response enforces `Content-Security-Policy: default-src 'none'; style-src 'self'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'; script-src 'none'` (zero `'unsafe-inline'`, zero `<script>`), with `Referrer-Policy: same-origin` on HTML and `no-referrer` on API responses.
  - **`/app` is strict-CSP Wasm:** `default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; worker-src 'self'; font-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'; object-src 'none'` (zero `'unsafe-eval'`, zero `unsafe-inline`; `challenges.cloudflare.com` is added only when remote providers and Turnstile are explicitly configured).
  - **Zero TypeScript/React/npm runtime:** `0` tracked `.ts`/`.tsx`/`.jsx` files and `0` npm dependencies. Tracked JavaScript is limited to thin vanilla ES modules for the `/app` host (`packages/prov_web/client/`), the PWA `public/sw.js`, and MV3 extension glue/tests; all analysis, forensics, maps, compare, scrub, and exports run in pure-Blood `prov_wasm`.

---

## Prerequisites & Build

Requires **Blood `v0.0.26`** (`https://blood-lang.org/`), **Clang 16+ / LLD**, and system `libssl-dev` (`libcrypto.so.3`). Optional runtime libraries: `libheif1` + `libheif-plugin-aomdec` for native AVIF pixel decoding, and ONNX Runtime `1.30.0` (`libonnxruntime.so.1`) plus local SHA-256-pinned model shards under `public/models` for opt-in Layer 4 visual clues.

```bash
export PATH="$HOME/.blood/bin:$PATH"

blood check --frozen                                                    # type & capability check
blood lint                                                              # zero lint findings
BLOOD_NO_VERDICT_CACHE=1 blood test                                     # full uncached suite (225/225 across 13 packages)
blood test prov_c2pa                                                    # positional package target (NOT --package)
blood build --release --frozen -o /tmp/image-provenance prov_cli.main   # standalone native ELF
```

> Blood CLI note: `blood test <pkg>` and `blood build <entry>` take positional targets (`--package` is rejected). Multi-entry packages must name the entrypoint (e.g. `prov_cli.main`) or directory path.

### WebAssembly Builds (`packages/prov_wasm`)

`prov_wasm` wraps the 5 pure core packages (`prov_types`, `prov_formats`, `prov_c2pa`, `prov_forensics`, `prov_domain`) and compiles cleanly to both freestanding Wasm and WASI. Its default `C2paCrypto` backend stays `PureBloodCrypto`, keeping the module zero-import.

```bash
# Zero-host-import freestanding C-ABI cdylib: 23 prov_wasm_* ABI v2 exports, imports: [],
# 4.28 MiB raw / 1.44 MiB gzipped. Stage at assets/wasm/prov_wasm.wasm for /app or Docker.
blood build prov_wasm --target wasm32-unknown-unknown --emit cdylib --release -o assets/wasm/prov_wasm.wasm

# Standalone WASI CLI (`wasi_snapshot_preview1` only)
blood build prov_wasm.main --target wasm32-wasip1 --release -o /tmp/prov_wasi.wasm
```

### MV3 Browser Extension (`extension/`)

```bash
./extension/build.sh    # builds extension/wasm/prov_wasm.wasm and copies the C2PA trust list

# 13/13 live Node Wasm tests (manifest/CSP, zero HTML injection, ABI v2, fixtures, privacy)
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

Live Azure App Service Linux Free F1 deployment: **`https://slop-check-blood.azurewebsites.net/`** (zero-JS workbench) and **`https://slop-check-blood.azurewebsites.net/app`** (Wasm SPA/PWA). The F1 Linux host lacks `libheif1`, so AVIF pixel decoding is container/local only there while structural AVIF metadata/C2PA still works; CC-BY-NC-4.0 ONNX weights are never committed or bundled.

---

## Workspace Layout (13 Packages)

| Package | Compile-Time `caps` | Purpose |
|---|---|---|
| `packages/prov_types` | `[]` | Shared `@derive(std.Json)` domain, analysis, and capability types |
| `packages/prov_formats` | `[]` *(tests: `[.Fs]`)* | Container validation (JPEG/PNG/WebP/AVIF), SHA-256, EXIF/XMP/IPTC/PNG-text parser, 11 curated metadata rules, container explorer, forensic context, JPEG DQT fingerprint, offline URL checks, deterministic fuzz suite |
| `packages/prov_c2pa` | `[.Fs]`\* | Pure-Blood JUMBF, CBOR claim/assertion, COSE_Sign1, hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor manifest verification, BMFF v1/v2, and pluggable `C2paCrypto` service with `PureBloodCrypto` default (*pure functions use zero `Fs`/`Net`*) |
| `packages/prov_forensics` | `[]` *(tests: `[.Fs]`)* | 64-bit pHash/dHash, EXIF Orientation 1–8 + IFD1 thumbnail check, `stealth_png*` & `sd-dwtdct` watermarks, 24+ PNG Forensic Lab maps, ELA/SRM/FFT/CFA/clone/recapture/ghost/levels, screenshot auto-crop, Hartley DLT rectify + WOLA FFT-notch descreen, pure-CPU INT8 `PosterQuadNet-v1`, lossless & re-encode scrubbers, opt-in local GPS/prompt decoder |
| `packages/prov_domain` | `[]` | 6 headline rules + `review`, 4-layer signal fusion, credential checks, camera story, generator attribution, image journey, privacy summary, compare, batch CSV/JSON, 1200×630 Swiss SVG verdict card, standalone `@media print` HTML report |
| `packages/prov_visual` | `[]` | Pure-Blood visual-clue primitives: Pillow-parity bicubic 440→384 preprocessing, ImageNet NCHW tensor, sigmoid/log-odds ensemble, multi-crop and poster multi-view aggregation, 3×3 hotspot math, SHA-256-verified sharded model assembly |
| `packages/prov_onnx` | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libonnxruntime.so")` C API v30 (ONNX Runtime 1.30.0) shim with in-memory verified sessions, non-finite rejection, and graceful `Unavailable` fallback |
| `packages/prov_avif` | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libheif.so.1")` AV1/AVIF pixel decoder & clean AVIF→PNG/JPEG re-encoder (graceful runtime fallback if absent) |
| `packages/prov_openssl` | `[.Fs]`\* *(FFI: `libcrypto`)* | Zero-`std.Unsafe` OpenSSL 3 (`libcrypto.so.3`, isolated `OSSL_LIB_CTX`) COSE & X.509 verifier (`ES256`/`ES384`/`ES512` P-521, `PS256`/`384`/`512`, `RS256`/`384`/`512`, `Ed25519`, SHA-256/384/512) plus `OpenSslC2paCrypto` `C2paCrypto` adapter (*manifest cap ceiling only; zero `Fs` I/O*) |
| `packages/prov_tui` | `[.Env, .Fs]` *(0 C)* | 100% pure-Blood 5-tab interactive Swiss terminal inspector (`pkg/tui`) with Unicode Luma/RGB histogram canvas & opt-in sensitive reveal |
| `packages/prov_wasm` | `[.Fs, .Stdio]` | Zero-import `wasm32-unknown-unknown` C-ABI cdylib (ABI v2, 23 exports) & `wasm32-wasip1` WASI CLI over the 5 pure core packages |
| `packages/prov_web` | `[.Clock, .Fs, .Net, .Process, .Random, .Scheduler]` | Zero-JS `/` workbench (`script-src 'none'`) + `/app` Wasm SPA/PWA static routes, 24+ PNG maps, `/loupe`, `/rectify`, `/crop-screenshot`, `/batch`, `/scrub`, exports, OpenSSL 3 C2PA, fail-closed remote OpenAI/Google/Turnstile + durable quota |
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

# Launch the local web server (`/` zero-JS workbench and `/app` interactive SPA/PWA)
image-provenance serve --host 127.0.0.1 --port 8080
```

---

## Web Workbench (`/`) & Interactive Wasm SPA (`/app`)

`image-provenance serve --host 127.0.0.1 --port 8080` serves two front ends from one Blood process. Every response uses `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cross-Origin-Resource-Policy: same-origin`, HSTS, and `Permissions-Policy`. HTML uses `Referrer-Policy: same-origin` (preserving same-origin POST `Origin`); JSON/API uses `no-referrer`. Server head limits are raised to `65,536` bytes / `128` headers to avoid HTTP `431` behind cloud reverse proxies.

### `/` — Zero-JS Pure-Blood Workbench

Strict `HTML_CSP` with `script-src 'none'` and **0 bytes of JavaScript**. Routes:

- `GET /`, `GET /styles.css`, `GET /sample?name=<allowlisted>`, `GET /sample-asset?name=<allowlisted>`.
- `POST /inspect` — bounded ≤ 12 MiB multipart upload; `deep_forensics=1` renders 24+ (up to 31) server-side PNG Forensic Lab heatmaps + 256-bin SVG histogram + coded AVIF support; ELA quality, JPEG Ghost quality, and level-sweep controls; opt-in `reveal_sensitive=1` boxes local GPS/prompts/printable strings.
- `POST /loupe` — server-rendered pixel loupe using native `<input type="image">` (no JS).
- `POST /rectify` — 4-corner rectification with `PosterQuadNet-v1` + Edge/Hough fallback, Hartley DLT homography, and WOLA FFT-notch descreen.
- `POST /crop-screenshot` — automatic phone/social screenshot chrome crop.
- `POST /compare` — A/B comparison with `1x`/`5x`/`15x` amplified Pixel Diff Heatmap PNG.
- `POST /batch` — ≤ 12 files / 24 MiB anonymized table + CSV/JSON attachments.
- `POST /scrub` — lossless, `reencode_png`, `reencode_jpeg` (including coded AVIF), plus `summary=1` breakdown.
- `GET/POST /export/{json,markdown,html,verdict-card}` — sanitised downloads incl. 1200×630 SVG Verdict Card and printable HTML.
- `POST /url-check` — offline URL validation and guidance.

### `/app` — Interactive Wasm SPA + PWA

Thin zero-framework/zero-React/zero-TypeScript/zero-npm vanilla ES modules (`packages/prov_web/client/`) hosted under strict `APP_CSP` (`script-src 'self' 'wasm-unsafe-eval'`, zero `'unsafe-eval'`/`unsafe-inline`, `connect-src 'self'`). All analysis runs locally in the browser through `prov_wasm` ABI v2:

- 32 Forensic Lab cards (31 PNG map cards + live 256-bin Canvas histogram), live ELA/level sliders, split curtain, and live Canvas 2D Loupe (pan/zoom/lock/arrow nudge with RGB + Hex + YCbCr sampling).
- Draggable 4-corner Poster Rectify drawer and Screenshot Crop drawer.
- Compare mode with split/curtain/diff views and synchronized dual loupe.
- 12-item in-memory Session Queue plus Batch CSV/JSON drawer.
- Local Scrubber, Privacy tab with opt-in local sensitive reveal, Light/Dark theme (`T`), and keyboard shortcuts (`O/S/T/C/[/]/?/Esc`).
- PWA (`manifest.webmanifest`, `sw.js`, icons, `launchQueue` file handlers; static shell only — never caches `/api/*`, POSTs, images, or results).

The allowlisted `/app` asset routes serve `prov_wasm.wasm`, trust PEM, PosterQuadNet weights, CSS, JS modules, manifest, service worker, and icons; if `prov_wasm.wasm` is not staged, `/app/prov_wasm.wasm` returns an honest `503` build hint. Build it with the `blood build prov_wasm ... -o assets/wasm/prov_wasm.wasm` command above (the Docker image stages it automatically).

### JSON / NDJSON API (Fail-Closed)

- `GET /health` — liveness & live native capabilities (`zero_js: true`, `remote_enabled`, `avif_decode`, `openssl_available`, `openssl_version`).
- `GET /api/capabilities` — advertises local checkers and all 5 remote provider slots (100% disabled by default unless all 8 activation gates, credentials, Turnstile, and positive daily quota are configured).
- `POST /api/check` — enforces exact `Origin` + `Sec-Fetch-Site` (`403`, reverse-proxy configurable via `PROV_ALLOWED_ORIGINS` & `PROV_TRUST_PROXY_HEADERS=true`), per-client rate limiting (5 req / 60s, `429`), fail-closed remote provider refusal (`503`) or gated Turnstile + durable daily-quota (`PROV_QUOTA_STATE_PATH`, fail-closed on unreadable/unwritable state) OpenAI/Google adapters, and local NDJSON inspection (`?mode=local`, honoring `?deep=1` / `X-Deep-Forensics: 1`).

---

## Documentation

- **[Blood vs. Incumbent Comparison & Benchmarks](docs/BLOOD-COMPARISON.md)** — full metrics, 32-fixture parity matrix, 13-package full-parity feature matrix, security audit trail, and tradeoffs.
- **[Blood Language Feedback](docs/BLOOD-FEEDBACK.md)** — production pain points and ecosystem observations from Blood `v0.0.26`.
- **[MVP Specification](docs/MVP.md)** & **[Architecture](docs/ARCHITECTURE.md)** — core product scope, epistemic rules, and security boundaries.
- **[Provider Register](docs/PROVIDERS.md)** — remote provider activation gates and documentation review.
- **[Browser Extension](extension/README.md)** — MV3 install, permissions, and Wasm build instructions.
- **[Test Fixtures](tests/fixtures/README.md)** & **[Bundled Examples](public/examples/README.md)** — provenance and expected outcomes for checked-in images.
- **[Agent Guardrails](AGENTS.md)** — repository development constraints.
