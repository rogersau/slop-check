# Local Validation Dashboard & Suite Runner

This document describes the **local-only developer/QA validation suite and web dashboard** for Slop Check (`image-provenance`).

## Strict Isolation from the Public App (`AGENTS.md`)

- The public application (`src/`, `public/`, `worker/`, `dist/`) stays strictly a **single-page** local-first provenance checker with **zero dashboard code, zero analytics, zero classifier weights/WASM, and zero `.dev.vars`** bundled into `dist/`.
- All dashboard server and UI code lives exclusively under `tools/validation-dashboard/` with **zero additional npm dependencies** (native Node `http` / ESM, zero-dependency HTML/CSS/SVG/JS, zero external CDN fonts or trackers).
- Every validation run includes an automated **Build Isolation** check that scans `dist/` and fails if any `validation-dashboard`, `visual-clues`/ONNX/ORT-WASM, `.dev.vars`, `test-roots.pem`, or extra HTML entry appears in the production build.
- Automated suites **never invoke live remote provider APIs**. Optional opt-in live OpenAI results are read only if `.cache/validation-results/openai-live.json` already exists.

## Commands

| Script                     | Command                                         | What it runs                                                                                                                            |
| -------------------------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `pnpm validate:trust`      | `node scripts/check-trust-list.mjs`             | Offline C2PA trust-list SHA-256, cert count, test-root, and X.509 expiry check                                                          |
| `pnpm validate:corpus`     | `node scripts/validate-corpus.mjs`              | Synthetic fixture & optional cached corpus integrity, redaction, and false-positive checks                                              |
| `pnpm validate:transforms` | `node scripts/run-transform-matrix.mjs`         | 8-transform survival matrix (`original`, `jpeg-85`, `jpeg-65`, `webp-80`, `resize-1080`, `crop-70`, `retina-png`, `tamper-1byte`)       |
| `pnpm validate:quick`      | `node scripts/run-validation-suite.mjs --quick` | Unit + Workers + Trust Health + Corpus/Manifest + Build Isolation; generates `latest.json`, history point, and offline `dashboard.html` |
| `pnpm validate:all`        | `node scripts/run-validation-suite.mjs --full`  | Everything in `--quick` plus Playwright Chromium E2E, production preview smoke, and transform survival matrix                           |
| `pnpm validate:dashboard`  | `node tools/validation-dashboard/server.mjs`    | Starts the local interactive web dashboard at `http://127.0.0.1:4177`                                                                   |

## Result Storage (`.cache/validation-results/`)

All runtime artifacts are written under `.cache/validation-results/` (never committed to Git):

```text
.cache/validation-results/
├── latest.json                 # Latest aggregated validation snapshot (schemaVersion: 1)
├── dashboard.html              # Self-contained offline static HTML snapshot (no server needed)
├── trust-health.json           # C2PA trust-list SHA-256 & X.509 expiry report
├── corpus.json                 # Fixture & optional corpus validation report (from validate-corpus.mjs)
├── transform-matrix.json       # Transformation survival matrix (from run-transform-matrix.mjs)
├── openai-live.json            # Optional opt-in live OpenAI diagnostic output (never auto-generated)
├── history/
│   └── <ISO-timestamp>.json    # Per-run trend points (pass rate, assertions, corpus, survival, duration)
└── raw/
    ├── unit.json               # Raw Vitest JSON reporter output
    ├── workers.json            # Raw Cloudflare Workers Vitest JSON reporter output
    ├── e2e.json                # Raw Playwright Chromium JSON reporter output (--full)
    └── preview.json            # Raw Playwright preview smoke JSON reporter output (--full)
```

Committed experimental pilot benchmark reports under `experiments/visual-clues/results/*.json` are read as read-only inputs and displayed with their actual measured limitations and `keep-experimental` status.

## Local Dashboard Server (`tools/validation-dashboard/server.mjs`)

- **Strict loopback binding:** binds to `127.0.0.1:4177` by default (`--port` / `VALIDATION_DASHBOARD_PORT` supported) and refuses non-loopback bind addresses.
- **Security headers:** serves `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and a strict `Content-Security-Policy` with `script-src 'self'` (no inline scripts on the live server).
- **HTTP & SSE endpoints:**
  - `GET /api/latest` — latest aggregated snapshot, history points, and active runner lock state.
  - `GET /api/history` — chronological run-over-run trend points from `.cache/validation-results/history/`.
  - `POST /api/run` (`{ "mode": "quick" | "full" }`) — lock-guarded trigger for `scripts/run-validation-suite.mjs` (returns `409 Conflict` if a run is already active; rejects cross-origin POSTs).
  - `GET /api/events` — Server-Sent Events stream delivering real-time step updates, console log lines, and completion payloads.

## Offline Viewing

Every run of `pnpm validate:quick` or `pnpm validate:all` generates `.cache/validation-results/dashboard.html` with styles, interactive JS, and the latest snapshot + history safely embedded. Open it directly in any browser without starting the local server; live run buttons are automatically disabled in offline snapshot mode.

## Dashboard Panels

1. **Executive Overview & Run Controls:** Executed assertion pass-rate ring (explicitly scoped to test assertions, never an authorship probability), 8 clickable suite cards (Unit, Workers, E2E, Preview, Fuzz, Corpus, Transform Survival, Build Isolation), and live Run Quick / Run Full controls with streaming console drawer.
2. **Run-over-Run Trend Charts (SVG):** Zero-dependency SVG charts for assertion pass rate, total verified assertions, corpus pass count, and transform survival rate across saved runs.
3. **AI Detection Coverage Matrix:** Filterable grid by Container (`PNG`, `JPEG`, `WebP`, `AVIF`), Layer (`C2PA`, `IPTC`, `EXIF/XMP/PNG Metadata`, `Watermark`, `Forensic Clues`), Status (`Verified`, `Synthetic`, `Optional Cached`, `Blocked / Deferred`), and search, with expandable evidence rows.
4. **Transformation Survival Heatmap:** 8-column matrix (`Original`, `JPEG 85`, `JPEG 65`, `WebP 80`, `1080px Resize`, `70% Crop`, `Retina PNG`, `1-Byte Tamper`) with text + color badges and click-to-inspect cell details. Unexecuted columns stay honestly marked `Not Run`.
5. **Safety, Redaction & False-Positive Guardrails:** Non-AI false-positive control counts, prompt/GPS/XSS redaction invariant checks, and parser fuzz / hard-bound status.
6. **C2PA Trust List Health, Provider Gates & Experimental Pilot:** `c2pa-trust-list.pem` SHA-256 verification, 30-cert expiry timeline, structured activation gates for OpenAI / Microsoft / AWS / Google & Meta, and the experimental Visual-Clues Chromium/Firefox benchmark results (`keep experimental`).
