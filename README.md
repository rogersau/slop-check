# Image Provenance (`blood-rewrite`)

A **100% Blood, zero-JavaScript** local-first image provenance inspector, CLI, and server-rendered HTML5/CSS3 web workbench.

Evaluates still **JPEG, PNG, WebP, and AVIF** images (up to 10 MiB, 40 million pixels, 16,384 px per side) for cryptographic **C2PA Content Credentials**, **EXIF/XMP/IPTC/PNG metadata clues**, **JPEG DQT fingerprints**, **container structure**, **open/stealth watermarks**, and **pixel/frequency forensics** — compiled to a single **3.96 MiB** native x86-64 binary linking only `libc.so.6`.

> See **[docs/BLOOD-COMPARISON.md](docs/BLOOD-COMPARISON.md)** for the complete head-to-head benchmark, 32-fixture parity matrix, security audit trail, and honest tradeoffs against the incumbent TypeScript/React/Cloudflare stack on `master`.

---

## Core Guarantees

- **Immutable original bytes:** Received image bytes are hashed (SHA-256) and passed unmodified to every container, metadata, and C2PA inspector. Decoded pixel copies never become provenance inputs.
- **Offline by default:** Local inspection makes zero outbound network requests. Embedded C2PA remote manifest URLs, ingredient URLs, certificates, and OCSP endpoints are never fetched; offline validation runs against the bundled 30-cert C2PA trust snapshot (`assets/trust/c2pa-trust-list.pem`, retrieved `2026-09-15`).
- **Epistemic honesty:** Parsing C2PA ≠ verification; a valid signature ≠ trusted identity; editing apps (Photoshop/Lightroom) ≠ AI generation; AI edits/ingredients ≠ full-image AI generation; no fabricated authorship percentages. Every clean negative carries the mandatory caveat:
  > *"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."*
- **Privacy by default:** Default CLI output, `--json` exports, and web responses redact AI prompts/workflows and raw GPS coordinates (surfacing only a boolean GPS indicator). Local-only reveal requires explicit opt-in (`--reveal-sensitive` or explicit POST toggle) and is never written to JSON/Markdown exports.
- **Zero JavaScript:** Zero `.js`/`.ts`/`.tsx`/`.mjs`/`.cjs` files tracked in the repository. Every HTML response from `serve` enforces `Content-Security-Policy` with `script-src 'none'`.

---

## Prerequisites & Build

Requires **Blood `v0.0.26`** (`https://blood-lang.org/`) and **Clang 16+ / LLD** on `PATH` (for example `export PATH="$HOME/.blood/bin:$PATH"`):

```bash
blood check --frozen                                                # type & capability check
blood lint                                                          # zero-warning static lint
BLOOD_NO_VERDICT_CACHE=1 blood test                                 # full uncached test suite (109 tests)
blood build --release -o /tmp/image-provenance packages/prov_cli    # standalone release ELF (~3.96 MiB)
```

---

## Workspace Layout

| Package | Compile-Time `caps` | Purpose |
|---|---|---|
| `packages/prov_types` | `[]` | Shared `@derive(std.Json)` domain, analysis, and capability types |
| `packages/prov_formats` | `[]` | Container/magic-byte validation (JPEG/PNG/WebP/AVIF), SHA-256, EXIF/XMP/IPTC/PNG-text parser, 11 curated metadata rules, container explorer, forensic context, JPEG DQT fingerprint, offline URL checks |
| `packages/prov_c2pa` | `[.Fs]`\* | Pure-Blood JUMBF, CBOR claim/assertion, COSE_Sign1, and X.509 trust-chain verifier (*pure functions use zero `Fs`/`Net`*) |
| `packages/prov_forensics` | `[]` | 64-bit pHash/dHash, EXIF IFD1 thumbnail check, `stealth_png*` & `sd-dwtdct` watermarks, ELA/SRM/2D-FFT/CFA/clone/recapture forensics, lossless & re-encode scrubbers, opt-in local GPS/prompt decoder |
| `packages/prov_domain` | `[]` | 6 headline rules + `review`, 4-layer signal fusion, credential checks, camera story, generator attribution, image journey, privacy summary, compare, batch CSV/JSON, 256 KiB-bounded technical reports |
| `packages/prov_web` | `[.Clock, .Fs, .Net, ...]` | Zero-JS HTML5/CSS3 web server (`pkg/http` + `pkg/html`), bounded RFC 7578 multipart parser, rate limiting, fail-closed `/api/*` |
| `packages/prov_cli` | `[.Clock, .Env, .Fs, ...]` | Unified pipeline, CLI subcommands, benchmark harness, and 32-fixture E2E parity suite |

---

## CLI Usage

```bash
# Inspect a single image (human-readable text, Markdown, or sanitised JSON)
image-provenance inspect public/examples/signed-photo.jpg
image-provenance inspect tests/fixtures/images/jpeg-camera-leica-gps.jpg --json
image-provenance inspect tests/fixtures/images/jpeg-camera-leica-gps.jpg --text --reveal-sensitive
image-provenance inspect tests/fixtures/images/ai-claim-test-root.png --trust-pem tests/fixtures/trust/test-roots.pem
image-provenance inspect public/examples/unmarked-ai.webp --deep

# Batch inspect multiple files (sanitised CSV or JSON)
image-provenance batch public/examples/* --csv

# Side-by-side comparison (exact hash, pHash/dHash distance, metadata & verdict diff)
image-provenance compare public/examples/signed-photo.jpg public/examples/unmarked-photo.png

# Strip metadata locally (lossless container strip for JPEG/PNG/WebP, or pixel re-encode)
image-provenance scrub tests/fixtures/images/jpeg-camera-leica-gps.jpg /tmp/clean.jpg --mode lossless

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

Running `image-provenance serve --host 127.0.0.1 --port 8080` starts a single-page HTML5/CSS3 server with zero client JavaScript (`Content-Security-Policy: ... script-src 'none'`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`):

- **HTML routes:** `GET /`, `GET /styles.css`, `POST /inspect` (bounded ≤ 12 MiB multipart upload, optional `deep_forensics=1` and opt-in `reveal_sensitive=1`), `GET /sample?name=<allowlisted>` (4 bundled examples), `POST /compare`, `POST /scrub` (verified lossless metadata strip download; honest `422` for AVIF), `POST /url-check` (offline validation & download guidance).
- **JSON / NDJSON API routes:**
  - `GET /health` — liveness status (`zero_js: true`, `remote_enabled: false`).
  - `GET /api/capabilities` — advertises `local-c2pa` and `local-metadata` as available and all 5 remote provider slots (`openai-provenance`, `google-watermark-check`, `microsoft-provenance`, `aws-watermark-detector`, `meta-watermark-check`) as fail-closed disabled.
  - `POST /api/check` — enforces exact `Origin` + `Sec-Fetch-Site` (`403`), per-client rate limiting (5 req / 60s, `429`), fail-closed remote provider refusal (`503 remote_checks_disabled`), and bounded local NDJSON inspection (`X-Check-Mode: local`).

---

## Documentation

- **[Blood vs. Incumbent Comparison & Benchmarks](docs/BLOOD-COMPARISON.md)** — full metrics, 32-fixture parity matrix, security audit trail, and tradeoffs.
- **[MVP Specification](docs/MVP.md)** & **[Architecture](docs/ARCHITECTURE.md)** — core product scope, epistemic rules, and security boundaries.
- **[Provider Register](docs/PROVIDERS.md)** — remote provider activation gates and documentation review.
- **[Test Fixtures](tests/fixtures/README.md)** & **[Bundled Examples](public/examples/README.md)** — provenance and expected outcomes for all 32 checked-in images.
- **[Agent Guardrails](AGENTS.md)** — repository development constraints.
