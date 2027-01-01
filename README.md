# Slop Check · Image Facts

[![CI](https://github.com/rogersau/slop-check/actions/workflows/ci.yml/badge.svg)](https://github.com/rogersau/slop-check/actions/workflows/ci.yml)

**Local-first AI image provenance and digital forensics inspector built in [Blood Lang](https://blood-lang.org/) and zero-host-import WebAssembly.**

- **Live app (GCP Cloud Run):** [slop-check-blood-335260070980.us-central1.run.app](https://slop-check-blood-335260070980.us-central1.run.app) *(custom domain: `slop.maybalco.com`)*
- **Visual AI model weights (opt-in, SHA-256 pinned):** [Maybalco/slop-check-visual-models](https://huggingface.co/Maybalco/slop-check-visual-models) (`MIT`, never committed to git)
- **Archived TypeScript/React codebase:** preserved on branch [`archive/original-typescript-master`](https://github.com/rogersau/slop-check/tree/archive/original-typescript-master)

---

## Overview

Slop Check evaluates **JPEG, PNG, WebP, and AVIF** images (up to 10 MiB, 40 MP, 16,384 px per side) directly on your device using a **13-package Blood Lang workspace** (`~82%` pure Blood, `0` TypeScript/React/npm runtime dependencies):

- **Web App (`/` and `/app`):** Interactive **Slop Check · Image Facts** PWA built with thin vanilla ES modules backed 100% by zero-host-import pure-Blood `prov_wasm` (ABI v2, `4.45 MiB` raw / `1.49 MiB` gzip-9, `32` exports, `imports: []`).
- **Zero-JS Workbench (`/zero-js`):** Strict `script-src 'none'` (0 bytes of JavaScript) server-rendered pure-Blood workbench, also linked from `<noscript>` on `/`.
- **Native CLI & TUI (`prov_cli`, `prov_tui`):** Single native binary with `inspect`, `batch`, `compare`, `scrub`, `rectify`, `crop-screenshot`, `tui` (5-tab terminal UI), `doctor`, `url`, `bench`, and `serve`.
- **MV3 Browser Extension (`extension/`):** Local-first Chrome/Edge/Brave/Firefox extension running the same zero-import Blood `prov_wasm` core with strict MV3 CSP and zero host permissions.

### What It Checks

1. **Cryptographic C2PA Content Credentials:** Hardened RFC 5280 X.509, `sigTst`/`sigTst2` RFC 3161 timestamps, embedded ancestor verification, BMFF v1/v2, C2PA 2.x `c2pa.hash.boxes` (PNG/JPEG/WebP), and **all 10 COSE/X.509 algorithms** (`ES256`, `ES384`, `ES512`/P-521, `PS256`/`384`/`512`, `RS256`/`384`/`512`, `Ed25519`) natively in pure Blood (with audited OpenSSL 3 used natively on server/CLI when available).
2. **Metadata, Container & Watermarks:** EXIF/XMP/IPTC/PNG-text parsing, 11 curated AI-generator metadata rules, JPEG DQT fingerprinting, SVG Container Explorer, and open/stealth watermarks (`stealth_png*`, `sd-dwtdct`).
3. **Forensic Lab (up to 31 visual maps + histogram + loupe):** Interactive split-curtain stage (`Original` vs map) with live ELA quality slider, SRM noise, standalone 2D FFT spectrum, Sobel, luminance gradient, RGB/YCbCr channels, `Luma | R | G | B` 8-bit planes, copy-move overlay, JPEG ghost sweep, arbitrary `[low%, high%]` Level Sweep, 256-bin `Linear | Log` histogram with clipping stats, Forensic Pixel Loupe (2×–16×, RGB/Hex/YCbCr), browser-decoded AVIF RGBA forensics/scrubbing, Compare mode (side-by-side, split curtain, pixel diff, synced loupe), Screenshot Auto-Crop, and Poster Perspective Rectify (`PosterQuadNet-v1` + Hartley DLT + WOLA FFT-notch descreen).
4. **Opt-In Visual AI Scan (`SLOP` v2.1 `ConvNeXt-Tiny F8+GRN+FPN v13c` + `32×32` Single-Pass Hotspots):** Off by default. Streams a single pinned `.slop` file (`32.79 MiB`, 100% MIT) from Hugging Face CDN (`PROV_MODELS_BASE_URL`) directly in the browser, verifies exact byte length and WebCrypto SHA-256 before zero-import pure-Blood SIMD Wasm runs (zero ONNX Runtime Web), and never overrides C2PA provenance.

---

## Core Guarantees

- **Immutable original bytes:** Received image bytes are hashed (SHA-256) and passed unmodified to every container, metadata, and C2PA inspector. Decoded pixel copies never become provenance inputs.
- **Offline by default:** Local file checks make zero outbound network requests. Embedded C2PA remote manifest URLs, ingredient URLs, certificates, and OCSP endpoints are never fetched; offline validation uses the bundled 30-cert C2PA trust snapshot (`assets/trust/c2pa-trust-list.pem`). Outbound requests happen only when you explicitly click URL Check or opt into Visual AI model downloads.
- **Epistemic honesty:** Parsing C2PA ≠ verification; a valid signature ≠ trusted identity; editing apps ≠ AI generation; Layer 4 visual scores are learned pattern indicators, **never calibrated probabilities**, and never prove authorship. Every clean negative displays:
  > *"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."*
- **Privacy by default:** Default reports and exports redact AI prompts/workflows, raw GPS coordinates, filenames, and printable strings. Local-only reveal requires explicit opt-in and is never exported.
- **Strict CSP & security headers:**
  - `/`: `default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self' https:; worker-src 'self' blob:; font-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'; object-src 'none'` (zero `'unsafe-eval'`, zero `'unsafe-inline'`).
  - `/zero-js`: `script-src 'none'` (0 bytes of JS).

---

## Quick Start

Requires **Blood `v0.0.30`** ([blood-lang.org](https://blood-lang.org/)), **Clang 16+ / LLD**, and `libheif1` + `libheif-plugin-aomdec` (optional native AVIF decode). Zero Node/npm runtime dependencies and zero ONNX Runtime dependencies.

```bash
export PATH="$HOME/.blood/bin:$PATH"

# Verify workspace (242/242 tests across 13 packages, 0 lint findings)
blood pkg fetch
blood check --frozen
blood lint
BLOOD_NO_VERDICT_CACHE=1 blood test

# Build native release CLI + zero-host-import Wasm core
blood build --frozen --release -o target/release/blood-provenance prov_cli.main
blood build --frozen --release --target wasm32-unknown-unknown --emit cdylib \
  -o assets/wasm/prov_wasm.wasm prov_wasm

# Stage same-origin ONNX Runtime Web assets (SHA-256 verified)
TMPDIR=/tmp bash scripts/stage-ort-web.sh

# Run offline trust-list check & Playwright E2E suite (zero repo npm lockfile)
node scripts/check-trust-list.mjs
BLOOD_SERVER_BIN=target/release/blood-provenance node tests/e2e/run-e2e.mjs

# Run locally on http://127.0.0.1:8080
./target/release/blood-provenance serve --host 127.0.0.1 --port 8080
```

> **Blood CLI note:** `blood test <pkg>` and `blood build <entry>` take positional targets (do not pass `--package`). Multi-entry packages name their entrypoint, e.g. `prov_cli.main` or `prov_wasm.main`.

### MV3 Browser Extension (`extension/`)

```bash
./extension/build.sh
PROV_WASM_PATH="$PWD/extension/wasm/prov_wasm.wasm" node --test extension/test_extension.mjs
```

Load `extension/` unpacked from `chrome://extensions` or `edge://extensions` (Developer mode). See [extension/README.md](extension/README.md).

### Docker & GCP Cloud Run

```bash
docker build -t slop-check:blood .
docker run --rm -p 127.0.0.1:8080:8080 \
  -e PROV_MODELS_BASE_URL=https://huggingface.co/Maybalco/slop-check-visual-models/resolve/901cdb1fcfb8f99395403f259e0e5207e128cb87 \
  slop-check:blood
curl -sf http://127.0.0.1:8080/health
```

Production deploys automatically from `master` via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) (GCP Workload Identity Federation → Artifact Registry → Cloud Run `slop-check-blood`, `us-central1`, 1 vCPU / 1 GiB, scales to 0). Live `/health` reports `avif_decode: true`, `openssl_available: true`, `ort_web_staged: true`, and `models_base_url` pinned to Hugging Face. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## Workspace Layout (13 Packages)

| Package | Compile-Time `caps` | Purpose |
|---|---|---|
| [`packages/prov_types`](packages/prov_types) | `[]` | Shared `@derive(std.Json)` domain, analysis, remote, and visual capability types |
| [`packages/prov_formats`](packages/prov_formats) | `[]` *(tests: `[.Fs]`)* | Container validation (JPEG/PNG/WebP/AVIF), SHA-256, EXIF/XMP/IPTC/PNG-text parser, 11 metadata rules, container explorer, JPEG DQT fingerprint, offline URL checks, deterministic fuzz suite |
| [`packages/prov_c2pa`](packages/prov_c2pa) | `[.Fs]`\* | Pure-Blood JUMBF, CBOR claim/assertion, COSE_Sign1, hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor verification, BMFF v1/v2, C2PA 2.x `c2pa.hash.boxes` (PNG/JPEG/WebP), pure-Blood NIST P-521 (`ES512`, `p521.blood`), and pluggable `C2paCrypto` service |
| [`packages/prov_forensics`](packages/prov_forensics) | `[]` *(tests: `[.Fs]`)* | pHash/dHash, EXIF Orientation + IFD1 check, open/stealth watermarks, 31 PNG Forensic Lab maps, arbitrary Level Sweep, `Luma/R/G/B` Bit Planes, validated RGBA Forensic Lab & scrub (browser AVIF), `PosterQuadNet-v1` + Hartley DLT rectify + WOLA descreen, screenshot auto-crop, scrubbers, opt-in local sensitive decoder |
| [`packages/prov_domain`](packages/prov_domain) | `[]` | Headline rules, 4-layer signal fusion, credential checks, camera story, generator attribution, image journey, privacy summary, compare, batch CSV/JSON, 1200×630 Swiss SVG verdict card (incl. optional Visual AI tile), printable HTML report |
| [`packages/prov_visual`](packages/prov_visual) | `[]` | Pure-Blood visual-clue primitives: Pillow-parity bicubic 440→384 preprocess, ImageNet NCHW tensor, log-odds ensemble, multi-crop/poster aggregation, 3×3 hotspot math, SHA-256 sharded weight assembly |
| [`packages/prov_onnx`](packages/prov_onnx) | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libonnxruntime.so")` C API v30 shim with verified in-memory sessions and graceful `Unavailable` fallback |
| [`packages/prov_avif`](packages/prov_avif) | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libheif.so.1")` AV1/AVIF pixel decoder & clean re-encoder |
| [`packages/prov_openssl`](packages/prov_openssl) | `[.Fs]`\* *(FFI: `libcrypto`)* | Audited OpenSSL 3 (`libcrypto.so.3`, isolated `OSSL_LIB_CTX`) COSE/X.509 verifier (`OpenSslC2paCrypto`) for all 10 C2PA algorithms + RFC 3161 TSA |
| [`packages/prov_tui`](packages/prov_tui) | `[.Env, .Fs]` | 100% pure-Blood 5-tab interactive Swiss terminal inspector (`pkg/tui`) |
| [`packages/prov_wasm`](packages/prov_wasm) | `[.Fs, .Stdio]` | Zero-import `wasm32-unknown-unknown` C-ABI cdylib (ABI v2, 32 `prov_wasm_*` exports, `imports: []`) & `wasm32-wasip1` WASI CLI |
| [`packages/prov_web`](packages/prov_web) | `[.Clock, .Fs, .Net, .Process, .Random, .Scheduler]` | Interactive `/` (& `/app`) Wasm SPA+PWA (`APP_CSP`), strict zero-JS `/zero-js` workbench, SSRF-hardened URL fetch, Layer 4 Visual AI, exports, OpenSSL 3 C2PA, and fail-closed remote provider/quota gates |
| [`packages/prov_cli`](packages/prov_cli) | `[.Clock, .Env, .Fs, .Net, .Process, .Random, .Scheduler, .Stdio]` | Unified pipeline & CLI (`inspect`, `batch`, `compare`, `scrub`, `rectify`, `crop-screenshot`, `tui`, `doctor`, `url`, `bench`, `serve`) |

\* `caps: [.Fs]` in `prov_c2pa` and `prov_openssl` is a manifest ceiling from `pkg/tls`; verification functions perform zero `Fs`/`Net` I/O.

---

## CLI & Web Routes

```bash
# Single-image inspection (text, JSON, Markdown, printable HTML, SVG verdict card, deep forensics)
blood-provenance inspect public/examples/signed-photo.jpg --json
blood-provenance inspect public/examples/unmarked-ai.webp --deep --verdict-card /tmp/card.svg
blood-provenance inspect public/examples/signed-photo.jpg --visual-ai   # opt-in Layer 4 ONNX

# Interactive 5-tab TUI, diagnostics, batch, compare, scrub, rectify, crop, benchmark, server
blood-provenance tui public/examples/signed-photo.jpg
blood-provenance doctor --json
blood-provenance batch public/examples/* --csv
blood-provenance compare public/examples/signed-photo.jpg public/examples/unmarked-photo.png --diff-png /tmp/diff.png --gain 5
blood-provenance scrub tests/fixtures/images/jpeg-camera-leica-gps.jpg /tmp/clean.jpg --mode lossless
blood-provenance rectify /path/to/poster.jpg /tmp/rectified.png
blood-provenance crop-screenshot /path/to/screenshot.png /tmp/cropped.png
blood-provenance bench --runs 9 --mode parity --json
blood-provenance serve --host 127.0.0.1 --port 8080
```

| Endpoint | Purpose |
|---|---|
| `GET /`, `GET /app` | Interactive `Slop Check · Image Facts` Wasm SPA + PWA (`APP_CSP`) |
| `GET /zero-js` | Zero-JS pure-Blood workbench (`script-src 'none'`, 0 bytes JS) |
| `GET /health` | Liveness and live server capability flags |
| `GET /api/capabilities` | Local checkers and fail-closed remote provider status |
| `POST /api/fetch-url` | Same-origin SSRF-hardened HTTPS image fetch fallback (4-hop cap, 15s, 10 MiB) |
| `POST /api/visual-check` | Opt-in native `prov_onnx` visual scan fallback (honest `503` when unstaged) |
| `POST /api/check` | Local NDJSON inspection (`?mode=local`) and fail-closed remote provider boundary |
| `POST /inspect`, `/loupe`, `/rectify`, `/crop-screenshot`, `/compare`, `/batch`, `/scrub`, `/url-check`, `/visual-check` | Zero-JS pure-Blood server workbench routes |

---

## Documentation

- **[Blood vs. Incumbent Comparison & Benchmarks](docs/BLOOD-COMPARISON.md)** — head-to-head metrics, 32-fixture parity matrix, security audit trail, and honest tradeoffs.
- **[Deployment & Hardening Guide](docs/DEPLOYMENT.md)** — GCP Cloud Run, Artifact Registry, GitHub Actions WIF, Hugging Face CDN weights, and fail-closed remote provider gates.
- **[Blood Language Feedback](docs/BLOOD-FEEDBACK.md)** — real-world language and tooling observations from Blood `v0.0.26`.
- **[Browser Extension](extension/README.md)** — MV3 build, install, CSP, and test instructions.
- **[Playwright E2E Suite](tests/e2e/README.md)** — running local and live browser E2E checks.
- **[MVP](docs/MVP.md)** · **[Architecture](docs/ARCHITECTURE.md)** · **[Provider Register](docs/PROVIDERS.md)** · **[Test Fixtures](tests/fixtures/README.md)** · **[Bundled Examples](public/examples/README.md)**
