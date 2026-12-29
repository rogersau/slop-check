# Image Provenance (`blood-rewrite`)

A **100% Blood, zero-JavaScript** local-first image provenance inspector, CLI, interactive terminal UI (`pkg/tui`), zero-import WebAssembly core (`prov_wasm`), and server-rendered HTML5/CSS3 web workbench.

Evaluates still **JPEG, PNG, WebP, and AVIF** images (up to 10 MiB, 40 million pixels, 16,384 px per side) for cryptographic **C2PA Content Credentials** (with hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor verification, BMFF v1/v2, and OpenSSL 3 `ES512`/P-521 support), **EXIF/XMP/IPTC/PNG metadata clues**, **JPEG DQT fingerprints**, **container structure**, **open/stealth watermarks**, **24 server-rendered PNG Forensic Lab maps**, **PosterQuadNet-v1** rectification, and **native AV1/AVIF pixel decoding** (`dlopen("libheif.so.1")`) — compiled to a single **6.79 MiB** native x86-64 ELF binary.

> See **[docs/BLOOD-COMPARISON.md](docs/BLOOD-COMPARISON.md)** for the head-to-head benchmark, 32-fixture parity matrix, Bucket 1 & 2 closure metrics, security audit trail, and honest tradeoffs against the incumbent TypeScript/React/Cloudflare stack on `master`.

---

## Core Guarantees

- **Immutable original bytes:** Received image bytes are hashed (SHA-256) and passed unmodified to every container, metadata, and C2PA inspector. Decoded pixel copies never become provenance inputs.
- **Offline by default:** Local inspection makes zero outbound network requests. Embedded C2PA remote manifest URLs, ingredient URLs, certificates, and OCSP endpoints are never fetched; offline validation runs against the bundled 30-cert C2PA trust snapshot (`assets/trust/c2pa-trust-list.pem`, retrieved `2026-09-15`).
- **Epistemic honesty:** Parsing C2PA ≠ verification; a valid signature ≠ trusted identity; editing apps (Photoshop/Lightroom) ≠ AI generation; AI edits/ingredients ≠ full-image AI generation; no fabricated authorship percentages. Every clean negative carries the mandatory caveat:
  > *"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."*
- **Privacy by default:** Default CLI output, `--json`, `--html`, `--verdict-card`, and web exports redact AI prompts/workflows, raw GPS coordinates, filenames, and container printable strings (surfacing only a boolean GPS indicator). Local-only reveal requires explicit opt-in (`--reveal-sensitive`, TUI `r`, or explicit POST toggle) and is never written to exports.
- **Zero JavaScript:** Zero `.js`/`.ts`/`.tsx`/`.mjs`/`.cjs` files tracked in the repository. Every HTML response from `serve` enforces strict `Content-Security-Policy: default-src 'none'; style-src 'self'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'; script-src 'none'` (zero `'unsafe-inline'`, zero `<script>`).

---

## Prerequisites & Build

Requires **Blood `v0.0.26`** (`https://blood-lang.org/`), **Clang 16+ / LLD**, and system `libssl-dev` (`libcrypto.so.3`; optional `libheif1` + `libheif-plugin-aomdec` at runtime for native AVIF pixel decoding):

```bash
export PATH="$HOME/.blood/bin:$PATH"

blood check --frozen                                                   # type & capability check
blood lint                                                             # zero-warning static lint
BLOOD_NO_VERDICT_CACHE=1 blood test                                    # full uncached suite (191/191 tests across 11 packages)
blood build --release --frozen -o /tmp/image-provenance prov_cli.main  # standalone native ELF (~6.79 MiB)
```

### WebAssembly Builds (`packages/prov_wasm` — Pure Core Only)

The 5 pure core packages (`prov_types`, `prov_formats`, `prov_c2pa`, `prov_forensics`, `prov_domain`) carry zero C FFI dependencies and compile cleanly to WebAssembly:

```bash
# Zero-host-import freestanding C-ABI cdylib (`imports: []`, ~2.86 MiB raw / 1,025.8 KiB gz)
blood build prov_wasm --target wasm32-unknown-unknown --emit cdylib --release -o /tmp/prov_core.wasm

# Standalone WASI CLI (`wasi_snapshot_preview1`, ~2.99 MiB raw / 1,072.3 KiB gz)
blood build prov_wasm.main --target wasm32-wasip1 --release -o /tmp/prov_wasi.wasm
```

### Minimal Docker Container (`Dockerfile`)

Multi-stage Ubuntu 24.04 build producing a **~107 MB** non-root (`uid=10001`) container with `/health` check, OpenSSL 3, `libheif1` + `libheif-plugin-aomdec`, trust list, PosterQuadNet weights, and bundled examples:

```bash
docker build -t image-provenance:blood .
docker run --rm -p 127.0.0.1:8080:8080 image-provenance:blood
curl -sf http://127.0.0.1:8080/health
```

---

## Workspace Layout (11 Packages)

| Package | Compile-Time `caps` | Purpose |
|---|---|---|
| `packages/prov_types` | `[]` | Shared `@derive(std.Json)` domain, analysis, and capability types |
| `packages/prov_formats` | `[]` *(tests: `[.Fs]`)* | Container validation (JPEG/PNG/WebP/AVIF), SHA-256, EXIF/XMP/IPTC/PNG-text parser, 11 curated metadata rules, container explorer, forensic context, JPEG DQT fingerprint, offline URL checks, deterministic fuzz suite |
| `packages/prov_c2pa` | `[.Fs]`\* | Pure-Blood JUMBF, CBOR claim/assertion, COSE_Sign1, hardened RFC 5280 X.509, `sigTst`/`sigTst2`, ancestor manifest verification, and BMFF v1/v2 (*pure functions use zero `Fs`/`Net`*) |
| `packages/prov_forensics` | `[]` *(tests: `[.Fs]`)* | 64-bit pHash/dHash, EXIF Orientation 1–8 + IFD1 thumbnail check, `stealth_png*` & `sd-dwtdct` watermarks, 24 PNG Forensic Lab maps, ELA/SRM/FFT/CFA/clone/recapture/ghost/levels, screenshot auto-crop, Hartley DLT rectify + WOLA FFT-notch descreen, pure-CPU INT8 `PosterQuadNet-v1`, lossless & re-encode scrubbers, opt-in local GPS/prompt decoder |
| `packages/prov_domain` | `[]` | 6 headline rules + `review`, 4-layer signal fusion, credential checks, camera story, generator attribution, image journey, privacy summary, compare, batch CSV/JSON, 1200×630 Swiss SVG verdict card, standalone `@media print` HTML report |
| `packages/prov_avif` | `[]` *(FFI: `dlopen`)* | Zero-`std.Unsafe` C11 `dlopen("libheif.so.1")` AV1/AVIF pixel decoder & clean AVIF→PNG/JPEG re-encoder (graceful runtime fallback if absent) |
| `packages/prov_openssl` | `[]` *(FFI: `libcrypto`)* | Zero-`std.Unsafe` OpenSSL 3 (`libcrypto.so.3`, isolated `OSSL_LIB_CTX`) COSE & X.509 verifier (`ES256`/`ES384`/`ES512` P-521, `PS256`/`384`/`512`, `RS256`/`384`/`512`, `Ed25519`, SHA-256/384/512) |
| `packages/prov_tui` | `[.Env, .Fs]` *(0 C)* | 100% pure-Blood 5-tab interactive Swiss terminal inspector (`pkg/tui`) with Unicode Luma/RGB histogram canvas & opt-in sensitive reveal |
| `packages/prov_wasm` | `[.Fs, .Stdio]` | Zero-import `wasm32-unknown-unknown` C-ABI cdylib & `wasm32-wasip1` WASI CLI over the 5 pure core packages |
| `packages/prov_web` | `[.Clock, .Fs, .Net, ...]` | Zero-JS Swiss HTML5/CSS3 workbench (`style-src 'self'`, `script-src 'none'`), 24 PNG visual lab, `/batch`, `/scrub`, attachment exports, fail-closed OpenAI/Google/Turnstile/daily-quota API adapters |
| `packages/prov_cli` | `[.Clock, .Env, .Fs, ...]` | Unified pipeline, CLI subcommands (`inspect`, `batch`, `compare`, `scrub`, `rectify`, `crop-screenshot`, `tui`, `doctor`, `url`, `bench`, `serve`), benchmark harness, and E2E parity tests |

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

# Interactive 100% pure-Blood 5-tab Swiss terminal inspector (keys: 1-5/Tab, j/k, d, r, ?, q)
image-provenance tui public/examples/signed-photo.jpg

# Runtime health & capability diagnostics (OpenSSL 3 ES512/P-521, libheif AV1, trust PEM, PosterQuadNet weights)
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

# Launch the local zero-JS HTML5/CSS3 web workbench
image-provenance serve --host 127.0.0.1 --port 8080
```

---

## Zero-JS Web Workbench & Fail-Closed API (`serve`)

Running `image-provenance serve --host 127.0.0.1 --port 8080` starts a single-page Swiss HTML5/CSS3 server with zero client JavaScript (`Content-Security-Policy: default-src 'none'; style-src 'self'; img-src 'self' data:; form-action 'self'; base-uri 'none'; frame-ancestors 'none'; script-src 'none'`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`):

- **HTML & download routes:** `GET /`, `GET /styles.css`, `POST /inspect` (bounded ≤ 12 MiB multipart upload, `deep_forensics=1` renders all 24 PNG Forensic Lab heatmaps + 256-bin SVG histogram + coded AVIF support; opt-in `reveal_sensitive=1` boxes local GPS/prompts/printable strings), `GET /sample?name=<allowlisted>`, `GET /sample-asset?name=<allowlisted>`, `POST /compare` (with `1x`/`5x`/`15x` amplified Pixel Diff Heatmap PNG), `POST /batch` (≤ 12 files / 24 MiB anonymized table + CSV/JSON), `POST /scrub` (lossless, `reencode_png`, `reencode_jpeg` including coded AVIF, plus `summary=1` breakdown), `GET/POST /export/{json,markdown,html,verdict-card}`, `POST /url-check`.
- **JSON / NDJSON API routes:**
  - `GET /health` — liveness & live native capabilities (`zero_js: true`, `remote_enabled`, `avif_decode`, `openssl_available`, `openssl_version`).
  - `GET /api/capabilities` — advertises local checkers and all 5 remote provider slots (100% disabled by default unless all 8 activation gates, credentials, Turnstile, and positive daily quota are configured).
  - `POST /api/check` — enforces exact `Origin` + `Sec-Fetch-Site` (`403`, reverse-proxy configurable via `PROV_ALLOWED_ORIGINS` & `PROV_TRUST_PROXY_HEADERS=true`), per-client rate limiting (5 req / 60s, `429`), fail-closed remote provider refusal (`503`) or gated Turnstile+quota OpenAI/Google adapters, and local NDJSON inspection (`?mode=local`, honoring `?deep=1` / `X-Deep-Forensics: 1`).

---

## Documentation

- **[Blood vs. Incumbent Comparison & Benchmarks](docs/BLOOD-COMPARISON.md)** — full metrics, 32-fixture parity matrix, Bucket 1 & 2 summary, security audit trail, and tradeoffs.
- **[MVP Specification](docs/MVP.md)** & **[Architecture](docs/ARCHITECTURE.md)** — core product scope, epistemic rules, and security boundaries.
- **[Provider Register](docs/PROVIDERS.md)** — remote provider activation gates and documentation review.
- **[Test Fixtures](tests/fixtures/README.md)** & **[Bundled Examples](public/examples/README.md)** — provenance and expected outcomes for checked-in images.
- **[Agent Guardrails](AGENTS.md)** — repository development constraints.
