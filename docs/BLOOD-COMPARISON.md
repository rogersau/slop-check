# Blood Lang Rewrite vs. Incumbent TypeScript/React/Cloudflare Comparison

**Branch:** `blood-rewrite` (merged commit `4078b31`, Blood `v0.0.26`, `0.1.0-blood`)
**Incumbent baseline:** `master` (commit `11c61dc`, Node `v24.18.0` / React 19 / Vite+ / Cloudflare Workers)
**Host measured:** Ubuntu 24.04.5 LTS (`x86_64`, Linux `6.8.0-149-generic`), Intel Core i7-8700T (6C/12T, x86-64-v3), glibc `2.39`, Clang/LLD `18.1.3`
**Measurement date:** 29 December 2026

All metrics below are directly measured on this machine from committed code. No numbers are estimated or extrapolated.

---

## 1. Executive Summary & Headline Comparison

The `blood-rewrite` branch replaces the entire TypeScript, React, Vite+, Cloudflare Worker, and WebAssembly stack with a **100% Blood, zero-JavaScript** workspace compiling to a single **3.96 MiB** standalone x86-64 ELF binary linking only `libc.so.6`.

| Dimension | Incumbent (`master` @ `11c61dc`) | Blood Rewrite (`blood-rewrite` @ `4078b31`) | Delta / Ratio |
|---|---:|---:|---|
| **Languages & Runtime** | TypeScript + React 19 + CSS + Node `24.18` / `workerd` / Browser + C2PA WASM | Pure Blood `v0.0.26` native ELF (`libc.so.6` only) + server-rendered HTML5/CSS3 | **0 bytes JavaScript** (`0` tracked `.js/.ts/.tsx/.mjs/.cjs`) |
| **Core Production Source (excl. tests)** | **135 files / 71,741 LOC** (TS 57,998; CSS 13,569; JS 152; HTML 22) | **42 `.blood` files / 33,304 LOC** (+ 8 manifests / 85 LOC) | **2.15× smaller** core source |
| **Entire Repo Code (incl. tests & aux)** | **292 files / 146,438 LOC** (incl. 85 test files / 30,230 LOC) | **57 `.blood` files / 41,635 LOC** (incl. 15 test files / 8,331 LOC) | **3.52× smaller** total codebase |
| **Dependencies** | **16** direct; **361** lockfile entries (**324** unique; **183** `node_modules/.pnpm` dirs) | **10** locked first-party Blood `pkg/*` modules (pinned BLAKE3 hashes in `package.lock`) | **36× fewer** locked packages; **zero** third-party registries |
| **Disk / Build Footprint** | `node_modules`: **1.2 GiB** · `dist`: **117 MiB** (`105.95 MiB` ONNX + `7.99 MiB` C2PA WASM + `1.87 MiB` JS + `197 KiB` CSS + `116 KiB` Worker) | Standalone release ELF: **`4,147,712` B (`3.96 MiB`)** · `package.lock`: `3.5 KiB` | **~29.5× smaller** than `dist` (**~310×** smaller than `node_modules`) |
| **Single-Image Cold CLI Wall Time** *(Leica GPS JPEG)* | **`159.60 ms`** median (Node v24, **no C2PA**) | **`1.48 ms`** median (native ELF, **with full C2PA**) | **107.6× faster** cold startup |
| **Single-Image Cold CLI Peak RSS** | **`99,824 KiB` (`97.48 MiB`)** | **`4,608 KiB` (`4.50 MiB`)** | **21.7× less RAM** |
| **32-Image Parity Bench — Cold Pass** *(904,023 B)* | **`61.803 ms`** | **`4.640 ms`** | **13.32× faster** |
| **32-Image Parity Bench — Warm Median (9 runs)** | **`10.905 ms`** (`0.341 ms`/img) | **`4.244 ms`** (`0.133 ms`/img) | **2.57× faster** |
| **32-Image Parity Bench — Peak RSS** | **`110,788 KiB` (`108.19 MiB`)** | **`5,760 KiB` (`5.63 MiB`)** | **19.2× less RAM** |
| **32-Image Full Cryptographic C2PA (9 runs)** | Requires browser + **`7.99 MiB` WASM** (`@contentauth/c2pa-web`, unavailable in plain Node) | Cold **`6.769 ms`**, Warm median **`6.539 ms`** (`0.204 ms`/img), Peak RSS **`6,016 KiB` (`5.88 MiB`)** | **1.67× faster warm** *with* C2PA than Node *without* C2PA |
| **32-Image Deep Forensics (C2PA + pHash + Watermarks + ELA/SRM/FFT/CFA/Clone/Recapture)** | Browser-only (`OffscreenCanvas` worker) | Cold **`671.137 ms`**, Warm median **`657.571 ms`** (`20.549 ms`/img), Peak RSS **`32,384 KiB` (`31.63 MiB`)** | Runs headless in CLI & server |
| **Web UI Script Policy (CSP)** | `script-src 'self' 'wasm-unsafe-eval' https://challenges.cloudflare.com` | **`script-src 'none'`** on every HTML response (`0` `<script>` tags, `0` inline handlers) | Complete JS attack-surface elimination |
| **Capability Isolation** | Runtime browser worker CSPs + code review | Compile-time Blood manifest caps (`caps: []` on 4 pure core packages; explicit `workspace.blood` grants) | Enforced by compiler |
| **Test Suite** | 85 test/spec files (793 static `test`/`it` calls; cached full suite ~119s incl. Playwright E2E) | **109/109** native Blood tests passing uncached in **`8.74s`** (`blood check` `1.76s`, `blood lint` `0.72s`, `0` findings) | Fast single-command verification |

---

## 2. Codebase, Package & Dependency Breakdown

### Blood Rewrite (`blood-rewrite` @ `4078b31`)

Seven cleanly isolated workspace packages (`workspace.blood`) enforcing least-privilege compile-time capabilities:

| Package | Compile-Time `caps` | Src Files | Src LOC | Test Files | Test LOC | `test` Count | Responsibility |
|---|---|---:|---:|---:|---:|---:|---|
| `prov_types` | `[]` | 4 | 1,017 | 1 | 49 | 3 | Shared `@derive(std.Json)` domain, analysis, and remote capability types |
| `prov_formats` | `[]` *(tests: `[.Fs]`)* | 9 | 8,959 | 2 | 1,694 | 16 | Magic-byte validation (JPEG/PNG/WebP/AVIF), SHA-256, EXIF/XMP/IPTC/PNG-text parser, 11 zero-compile metadata rules, container inspector, forensic context, JPEG DQT fingerprint, offline URL validator |
| `prov_c2pa` | `[.Fs]` *(manifest ceiling for `pkg/tls`; pure functions use zero `Fs`/`Net`)* | 4 | 4,166 | 1 | 1,023 | 21 | Pure-Blood JUMBF box parser, CBOR claim & assertion decoder, COSE_Sign1 & X.509 chain verification against bundled 30-cert trust snapshot, ingredient traversal (depth ≤ 8), offline remote-manifest handling |
| `prov_forensics` | `[]` *(tests: `[.Fs]`)* | 8 | 5,852 | 4 | 1,228 | 22 | 64-bit pHash/dHash, EXIF IFD1 thumbnail extraction & mismatch check, `stealth_png*` + `sd-dwtdct` watermarks, ELA/SRM/2D-FFT/CFA/clone/recapture pixel forensics, lossless & re-encode scrubbers, opt-in sensitive GPS/prompt inspector |
| `prov_domain` | `[]` | 7 | 8,037 | 5 | 2,188 | 27 | 6 headline rules + `review`, 4-layer deterministic signal fusion, credential checks, camera story, generator attribution, image journey, privacy summary, plain explainer, compare, batch CSV/JSON, 256 KiB-bounded technical JSON/Markdown/text reports |
| `prov_web` | `[.Clock, .Fs, .Net, .Process, .Random, .Scheduler]` | 6 | 3,464 | 1 | 841 | 10 | Zero-JS HTML5/CSS3 single-page workbench (`pkg/http` + `pkg/html`), bounded RFC 7578 multipart parser, strict `script-src 'none'` CSP, per-client 5/60s rate limiter, fail-closed `/api/capabilities` & `/api/check` |
| `prov_cli` | `[.Clock, .Env, .Fs, .Net, .Process, .Random, .Scheduler, .Stdio]` | 4 | 1,809 | 1 | 1,308 | 10 | Unified local analysis pipeline, CLI (`inspect`, `batch`, `compare`, `scrub`, `url`, `bench`, `serve`), monotonic benchmark harness, 32-fixture E2E parity tests |
| **Total Blood Code** | — | **42** | **33,304** | **15** | **8,331** | **109** | **57 `.blood` files, 41,635 LOC** (+ 8 manifest files / 85 LOC) |

- **Locked dependencies (`package.lock`):** **10** first-party Blood `v0.0.26` packages (`cbor`, `html`, `http`, `image`, `ratelimit`, `regex`, `schedule`, `tls`, `tls.io`, `xml`), all pinned by exact Git commit + BLAKE3 hash.
- **Release binary (`blood build --release -o /tmp/blood-provenance-release packages/prov_cli`):**
  - Build wall time: **`13.71s`**
  - Exact size: **`4,147,712` bytes (`3.96 MiB`)**
  - Dynamic library dependencies (`ldd`): `linux-vdso.so.1`, `libc.so.6`, `/lib64/ld-linux-x86-64.so.2` (zero OpenSSL/Node/WASM runtime libraries required).

### Incumbent Baseline (`master` @ `11c61dc`)

- **Core production app (excl. tests):** **135 files / 71,741 LOC** (`shared/` 805; `src/acquisition/` 428; `src/analysis/` 28,225; `src/domain/` 8,320; `src/api/` 442; `src/app/` 30,128 [16,766 TSX + 13,362 CSS]; `src/pwa/` 89; entry/shell 394; `worker/` 2,910).
- **Auxiliary & tooling (excl. tests):** **66 files / 44,282 LOC** (`extension/` 4,735; `experiments/visual-clues/` 27,908; `scripts/` 7,463; `tools/validation-dashboard/` 4,176) + 6 root config files (185 LOC).
- **Tests:** **85 files / 30,230 LOC** (793 static `test`/`it` calls across `src/**/*.test.ts`, `tests/unit`, `tests/workers`, `tests/e2e`, `tests/preview`, `tests/visual`, and `extension/extension.test.ts`).
- **Dependencies & disk footprint:** 16 direct (`3` runtime + `13` dev), `pnpm-lock.yaml` (`124 KiB`) lists **361** package entries (**324** unique names, **265** snapshots), `node_modules/.pnpm` has **183** directories (`1.2 GiB`), `dist/` is **117 MiB** (`105.95 MiB` ONNX model shards, `7.99 MiB` `c2pa_bg.wasm`, `1.87 MiB` JS bundles, `197 KiB` CSS, `116 KiB` compiled Worker).

---

## 3. Head-to-Head Benchmark Methodology & Measured Results

All benchmarks were executed **sequentially** (zero concurrent CPU contention) in the same session on the exact same **32 checked-in images** (`28` `tests/fixtures/images/*` + `4` `public/examples/*`, **`904,023` bytes** total) with `/usr/bin/time -v` recording process wall time and peak RSS (`Maximum resident set size`).

### 3.1 Single-Image Cold CLI Startup (`tests/fixtures/images/jpeg-camera-leica-gps.jpg`, 660 B)

Measures full end-to-end process launch, runtime initialization, file read, analysis, JSON serialization, and exit across 5 sequential invocations:

- **Blood command:** `/tmp/blood-provenance-release inspect tests/fixtures/images/jpeg-camera-leica-gps.jpg --json` *(runs full local pipeline **including** C2PA trust-list load & inspection)*
- **Incumbent command:** `node /tmp/bench-compare/incumbent_single.mjs` *(imports incumbent TS modules via Node `v24.18.0` native type stripping from `/tmp/image-provenance-incumbent`; **excludes** browser-only C2PA WASM)*

| Implementation | 5 Sequential Cold Wall Times (ms) | Median Cold Wall (ms) | Peak RSS (`/usr/bin/time -v`) |
|---|---:|---:|---:|
| **Blood (`0.1.0-blood`, +C2PA)** | `1.76, 1.56, 1.43, 1.48, 1.47` | **`1.48 ms`** | **`4,608 KiB` (`4.50 MiB`)** |
| **Incumbent (Node `v24.18.0`, no C2PA)** | `164.30, 159.60, 157.16, 155.07, 164.65` | **`159.60 ms`** | **`99,824 KiB` (`97.48 MiB`)** |
| **Ratio** | — | **107.6× faster** | **21.7× less peak RAM** |

### 3.2 32-Image Corpus Benchmark (Pre-Loaded In-Memory Buffers, `904,023` B Total)

Both harnesses pre-load all 32 image byte buffers into memory before starting timers, then execute **1 cold pass** followed by **9 warm passes** (`5` warm passes for Blood `deep` pixel forensics).

- **Parity workload (identical across Blood `--mode parity` and Incumbent Node):** SHA-256 + magic-byte/dimension validation + metadata parsing + 11 metadata rules + forensic context + container structure + JPEG DQT fingerprint + EXIF IFD1 thumbnail check + sensitive local GPS/prompt scan + domain headline + 4-layer signal fusion + camera story + generator attribution + privacy summary.
- **Blood `--mode c2pa`:** adds real pure-Blood JUMBF/CBOR/COSE_Sign1/X.509 C2PA cryptographic verification against the bundled 30-cert trust list (`assets/trust/c2pa-trust-list.pem`).
- **Blood `--mode deep`:** adds 64-bit pHash/dHash, `stealth_png*` & `sd-dwtdct` watermark decoders, and pixel/frequency forensics (ELA, SRM noise residual, 2D FFT, Bayer CFA, clone, recapture).

| Benchmark Mode | Cold Total (ms) | Warm Runs (ms) | Warm Median Total (ms) | Avg / Image (ms) | Process Wall (`/usr/bin/time -v`) | Peak RSS (`/usr/bin/time -v`) |
|---|---:|---|---:|---:|---:|---:|
| **Incumbent Node Parity** *(9 runs, no C2PA)* | `61.803` | `[15.175, 12.613, 11.321, 10.905, 10.655, 10.485, 11.323, 10.085, 10.386]` | **`10.905`** | `0.341` | `0.30 s` | `110,788 KiB` (`108.19 MiB`) |
| **Blood `--mode parity`** *(9 runs, no C2PA)* | **`4.640`** | `[4.373, 4.314, 4.244, 4.153, 4.157, 4.225, 5.140, 4.199, 4.502]` | **`4.244`** | **`0.133`** | **`0.04 s`** | **`5,760 KiB` (`5.63 MiB`)** |
| **Blood `--mode c2pa`** *(9 runs, +real C2PA)* | **`6.769`** | `[6.539, 6.388, 7.132, 6.416, 6.402, 7.145, 7.398, 7.723, 6.511]` | **`6.539`** | **`0.204`** | **`0.07 s`** | **`6,016 KiB` (`5.88 MiB`)** |
| **Blood `--mode deep`** *(5 runs, +C2PA +pixels)* | `671.137` | `[661.356, 657.571, 655.950, 662.237, 654.336]` | **`657.571`** | `20.549` | `3.96 s` | `32,384 KiB` (`31.63 MiB`) |

**Key speedup takeaways:**
- **Apples-to-apples Parity:** Blood is **`13.32×` faster cold** (`4.640 ms` vs. `61.803 ms`, avoiding V8 JIT warmup), **`2.57×` faster warm median** (`4.244 ms` vs. `10.905 ms`), and uses **`19.2×` less peak RSS** (`5.63 MiB` vs. `108.19 MiB`).
- **Cryptographic C2PA included:** Blood's full C2PA pipeline (`6.539 ms` warm median, `5.88 MiB` RSS) is still **`1.67×` faster** and uses **`18.4×` less RAM** than the incumbent Node pipeline running *without* C2PA. Cryptographic verification adds only `~0.35 ms` per signed 64×64 PNG and `~0.86 ms` on the real 178.7 KiB dual-APP11 `signed-photo.jpg`.
- **Impact of `d304fd0` optimization:** Replacing per-call Unicode regex compilation in `prov_formats/rules.blood` with zero-compile exact matchers (verified 1:1 equivalent across 126 differential edge cases) cut Blood's parity warm median from `98.320 ms` to **`4.244 ms`** (**23.2× faster**).

---

## 4. Exact 32-Fixture Parity Matrix vs. `golden_oracle.json`

Every checked-in image (`28` synthetic fixtures + `4` real public examples) was compared field-by-field between `/tmp/blood-provenance-release inspect <file> --json` (using bundled production anchors, plus `--trust-pem tests/fixtures/trust/test-roots.pem` for test-root C2PA fixtures) and the incumbent oracle (`master` @ `11c61dc`).

### Aggregate Parity Scores
- **Exact SHA-256 digest:** **`32 / 32`**
- **Container format & dimensions:** **`32 / 32`**
- **Zero redaction leaks (prompt secrets, XSS payloads, raw GPS coordinates):** **`32 / 32`**
- **GPS privacy flag (`has_gps`):** **`32 / 32`**
- **Production-anchor C2PA + metadata headline:** **`32 / 32`**
- **Test-root C2PA headline (`ai-provenance`, `credentials`, `unverified-credentials`, `review`):** **`4 / 4`**
- **Camera story detection & title (`LEICA M11-P`):** **`32 / 32`**
- **JPEG DQT fingerprint (quality, subsampling, encoder hint):** **`10 / 10`**

### Three Transparent Mode Nuances (Not Regressions)
1. **`remote-manifest.png` in C2PA-disabled `parity` mode (`31/32` parity headline/fusion):** In `parity` mode (C2PA off), Blood's metadata parser already flags the un-fetched XMP `dcterms:provenance` remote-manifest attribute as `incomplete`, whereas Node's `parseMetadata` leaves it to browser C2PA WASM and returns `no-signals`. In real `c2pa` mode (`inspect`), **both agree 100% (`32/32`)** → `unverified-credentials` (`Incomplete`).
2. **`privacy_risk` on the 5 C2PA-signed files (`27/32` vs. Node-no-C2PA):** Because Blood `inspect` actually parses and verifies the C2PA manifests (populating `claim_generators` such as `c2patool/0.9.12` / Adobe), Blood surfaces the embedded `software` privacy item (`low` risk) rather than `clear` (which the Node oracle reported only because `c2pa` was `null` without WASM).
3. **`generator_attribution` on the 3 AI-claim C2PA PNGs (`29/32` vs. Node-no-C2PA):** For the same reason, Blood `inspect` extracts the C2PA AI claim generator (`image-provenance-fixtures`) and marks it honestly as `attributed-clue` (`trust_level: Clue`, noting untrusted signer or invalid signature), whereas the Node oracle had `c2pa: null`.

### Full 32-Image Matrix

| # | Image | Format & Size | Parity Headline (Node / Blood) | Prod C2PA Headline (Expected / Blood) | Blood C2PA Trust | Test-Root Headline | Privacy (Node→Blood) | Warm ms (Node / B-Par / B-C2PA / B-Deep) |
|---:|---|---|---:|---|---|---|---:|---:|
| 1 | `no-manifest.png` | PNG 64×64 (12.4K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `clear`→`clear` | `0.122` / `0.056` / `0.060` / `11.299` |
| 2 | `ai-claim-test-root.png` | PNG 64×64 (29.9K) | `no-signals` / `no-signals` | `ai-related` / `ai-related` | `ValidUntrusted` | `ai-provenance` (`Trusted`) | `clear`→`low`\* | `0.155` / `0.090` / `0.442` / `11.942` |
| 3 | `capture-claim-test-root.png` | PNG 64×64 (29.8K) | `no-signals` / `no-signals` | `credentials` / `credentials` | `ValidUntrusted` | `credentials` (`Trusted`) | `clear`→`low`\* | `0.152` / `0.087` / `0.434` / `11.715` |
| 4 | `corrupted-asset.png` | PNG 64×64 (29.9K) | `no-signals` / `no-signals` | `unverified-credentials` / `unverified-credentials` | `Invalid` | `unverified-credentials` (`Invalid`) | `clear`→`low`\* | `0.150` / `0.086` / `0.427` / `0.448` |
| 5 | `contradictory-claim-test-root.png` | PNG 64×64 (30.0K) | `no-signals` / `no-signals` | `ai-related` / `ai-related` | `ValidUntrusted` | `review` (`Trusted`) | `clear`→`low`\* | `0.147` / `0.087` / `0.439` / `11.703` |
| 6 | `remote-manifest.png` | PNG 64×64 (12.8K) | `no-signals` / `incomplete`† | `unverified-credentials` / `unverified-credentials` | `Incomplete` | — | `clear`→`clear` | `0.167` / `0.079` / `0.085` / `11.450` |
| 7 | `metadata-ai-tool.png` | PNG 64×64 (12.5K) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `low`→`low` | `0.157` / `0.074` / `0.082` / `11.274` |
| 8 | `metadata-edit-tool.png` | PNG 64×64 (12.5K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `low`→`low` | `0.179` / `0.081` / `0.088` / `11.309` |
| 9 | `metadata-params.png` | PNG 64×64 (12.5K) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `medium`→`medium` | `0.157` / `0.066` / `0.071` / `11.273` |
| 10 | `metadata-workflow.png` | PNG 64×64 (12.5K) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `medium`→`medium` | `0.148` / `0.062` / `0.066` / `11.241` |
| 11 | `metadata-unsigned-software.png` | PNG 64×64 (12.5K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `low`→`low` | `0.171` / `0.085` / `0.091` / `11.424` |
| 12 | `large-dimensions.png` | PNG 6000×3000 (65B) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `clear`→`clear` | `0.095` / `0.026` / `0.031` / `0.042` |
| 13 | `jpeg-exif-a1111.jpg` | JPEG 64×64 (556B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `medium`→`medium` | `0.437` / `0.082` / `0.085` / `10.386` |
| 14 | `jpeg-exif-comfyui-unicode.jpg` | JPEG 64×64 (757B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `medium`→`medium` | `0.461` / `0.078` / `0.080` / `10.369` |
| 15 | `jpeg-iptc-ai.jpg` | JPEG 64×64 (703B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `clear`→`clear` | `0.462` / `0.111` / `0.105` / `10.571` |
| 16 | `jpeg-iptc-capture.jpg` | JPEG 64×64 (694B) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `clear`→`clear` | `0.455` / `0.106` / `0.103` / `10.539` |
| 17 | `webp-exif-flux.webp` | WebP 64×64 (98B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `low`→`low` | `0.140` / `0.050` / `0.054` / `9.565` |
| 18 | `webp-xmp-iptc-ai-edit.webp` | WebP 64×64 (430B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `clear`→`clear` | `0.202` / `0.076` / `0.073` / `9.401` |
| 19 | `avif-exif-midjourney.avif` | AVIF 64×64 (335B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `low`→`low` | `0.227` / `0.054` / `0.059` / `0.071` |
| 20 | `avif-xmp-iptc-ai.avif` | AVIF 64×64 (663B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `clear`→`clear` | `0.267` / `0.082` / `0.079` / `0.087` |
| 21 | `png-invokeai-metadata.png` | PNG 64×64 (12.6K) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `medium`→`medium` | `0.171` / `0.070` / `0.072` / `11.240` |
| 22 | `png-sui-params.png` | PNG 64×64 (12.6K) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `medium`→`medium` | `0.156` / `0.065` / `0.068` / `11.358` |
| 23 | `jpeg-camera-leica-gps.jpg` | JPEG 64×64 (660B) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `high`→`high` | `0.525` / `0.089` / `0.091` / `10.584` |
| 24 | `jpeg-edit-photoshop-lightroom.jpg` | JPEG 64×64 (689B) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `low`→`low` | `0.505` / `0.145` / `0.140` / `10.404` |
| 25 | `png-retina-screenshot.png` | PNG 128×96 (37.1K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `clear`→`clear` | `0.191` / `0.118` / `0.121` / `11.697` |
| 26 | `jpeg-stripped-1080.jpg` | JPEG 1080×720 (28.6K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `clear`→`clear` | `0.542` / `0.148` / `0.149` / `92.088` |
| 27 | `jpeg-iptc-ai-credit.jpg` | JPEG 64×64 (368B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `clear`→`clear` | `0.387` / `0.074` / `0.078` / `10.364` |
| 28 | `jpeg-iptc-ai-credit-edit.jpg` | JPEG 64×64 (373B) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `clear`→`clear` | `0.383` / `0.071` / `0.076` / `10.275` |
| 29 | `example:signed-photo.jpg` | JPEG 1024×683 (178.7K) | `no-signals` / `no-signals` | `credentials` / `credentials` | `ValidUntrusted` | — | `clear`→`low`\* | `1.336` / `0.576` / `1.437` / `74.816` |
| 30 | `example:ai-metadata.webp` | WebP 512×512 (44.3K) | `ai-related` / `ai-related` | `ai-related` / `ai-related` | `NotPresent` | — | `low`→`low` | `0.311` / `0.203` / `0.196` / `50.806` |
| 31 | `example:unmarked-ai.webp` | WebP 1024×1024 (136.1K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `clear`→`clear` | `0.401` / `0.320` / `0.325` / `155.101` |
| 32 | `example:unmarked-photo.png` | PNG 451×300 (240.5K) | `no-signals` / `no-signals` | `no-signals` / `no-signals` | `NotPresent` | — | `low`→`low` | `1.017` / `0.802` / `0.724` / `28.558` |

*\* C2PA `claim_generators` decoded by Blood `inspect` (unavailable in Node oracle without browser WASM).*
*† Blood `parse_metadata` flags un-fetched XMP `dcterms:provenance` even when C2PA is disabled; both return `unverified-credentials` in C2PA mode.*

---

## 5. Security & Architecture Comparison

1. **Compile-Time Capability Isolation (`caps: []`):** Four of the seven Blood packages (`prov_types`, `prov_formats`, `prov_forensics`, `prov_domain`) declare `caps: []`, making filesystem, network, clock, and environment access a compile-time error in the parsing, metadata, forensics, and verdict layers. In `prov_c2pa`, `caps: [.Fs]` is declared strictly as a manifest ceiling for `pkg/tls`, while every verification function is pure (zero `needs { Fs | Net }`), guaranteeing offline C2PA verification cannot make outbound network requests.
2. **Zero-JavaScript Web Surface (`script-src 'none'`):** `prov_web` renders semantic HTML5 + CSS3 using Blood's context-aware `pkg/html` (`html.strict`), using native `<details>`/`<summary>` disclosures instead of client scripts. Every response carries `Content-Security-Policy` with `script-src 'none'`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cross-Origin-Resource-Policy: same-origin`, and HSTS.
3. **Pure-Blood C2PA vs. 8 MiB WASM:** Rather than shipping an `8.38 MB` (`7.99 MiB`) browser WebAssembly binary (`@contentauth/c2pa-web`), `prov_c2pa` parses JUMBF boxes, CBOR claims/assertions, COSE_Sign1 envelopes, and X.509 certificate chains natively in Blood (`4,166 LOC`), verifying real C2PA fixtures and `signed-photo.jpg` in sub-millisecond to ~1.4 ms time offline in both CLI and HTTP server contexts.
4. **Independent Adversarial Audit Trail:** Every package underwent an independent security/correctness audit before merge, resulting in concrete hardened fixes verified by regression tests:
   - `prov_formats` (`8db9d28`): partial-coverage finding preservation, SSRF IP bypass blocking (decimal/octal/IPv6/trailing-dot forms), AVIF `iloc` overflow protection, XMP/IPTC parity.
   - `prov_c2pa` (`18d1096`): assertion hash verification hardening, container truncation handling, X.509 KeyUsage & validation codes, BMFF exclusion range checking.
   - `prov_forensics` (`6ec51d7`): local watermark kind semantics, ELA alpha flattening, pixel-diff bounds, XMP/4 MiB cap enforcement, EXIF thumbnail MAD/JSON/VP8X verification.
   - `prov_domain` (`540c88a`): privacy redaction hardening, strict 256 KiB technical-details cap, generator tool matchers, timestamp informational framing, local check filtering.
   - `prov_web` (`7932b2a`): default-closed rate-limit key (`trust_proxy_headers: false`, removing caller-controlled `X-Client-Key` rotation DoS), fail-closed trust PEM loading with honest snapshot reporting, cross-site `Origin`/`Sec-Fetch-Site` guards on all HTML POST routes, `POST /scrub` container validation, and RFC 2046 §5.1.1 multipart boundary disambiguation.

---

## 6. Honest Tradeoffs & Where the Incumbent Still Wins

A fair engineering comparison must record where the TypeScript/React/Cloudflare incumbent remains stronger today:

1. **True Browser-Only Zero-Server Execution:** In the incumbent web app, local file inspection runs entirely inside the visitor's browser worker—no image bytes ever leave the device over HTTP even on a public website (`https://slop.maybalco.com`). In `prov_web` (zero JS), the browser must `POST` uploaded image bytes to the Blood HTTP server; local-only zero-egress privacy therefore requires running `image-provenance` locally (`inspect` CLI or `serve --host 127.0.0.1`).
2. **Interactive Browser UX & Visual Forensics Lab:** Zero-JS HTML5/CSS3 intentionally trades away drag-and-drop overlays, clipboard `Ctrl+V` image pasting, browser-side direct-URL CORS fetching, interactive Canvas zoom/pan forensic loupes, live ELA/noise/FFT slider sweeps, poster perspective-rectification handles, screenshot crop drawers, PWA offline service worker caching, and in-memory 12-item session queues.
3. **Opt-In On-Device Neural Visual AI Scan (`106 MiB` ONNX):** The incumbent ships opt-in WebGPU/WASM neural detectors (`ViT-384 v10` + `SigLIP2-SRM 384 v7`) for unmarked AI images lacking C2PA/metadata/watermarks. The Blood rewrite omits neural ONNX inference (keeping scope focused on deterministic provenance, metadata, watermarks, and classical pixel forensics).
4. **Standalone Browser Extension:** The incumbent includes an unpacked MV3 Chrome/Firefox extension (`extension/`) for right-click inspection on arbitrary web pages; Blood targets native CLI and HTTP server deployments instead.
5. **Cloudflare Edge Deployment & Remote Provider Adapters:** The incumbent deploys directly to Cloudflare Workers + Durable Objects (`ProviderQuota`) + Turnstile with implemented (fail-closed) OpenAI Content Provenance and Google Cloud Verify AI adapters. Blood compiles to a native Linux/POSIX ELF binary (deployed on VPS/container/Fly/bare-metal rather than Workers) and keeps all 5 remote provider slots fail-closed without live upstream HTTP provider transport.
6. **Blood Toolchain & Pure-Blood Crypto Maturity:** Blood `v0.0.26` is pre-alpha (no pre-1.0 stability guarantee). Blood's first-party `pkg/tls` pure-Blood cryptography is explicitly marked **unaudited** and does not yet implement ECDSA **P-521 (`ES512`)** (supporting P-256/`ES256`, P-384/`ES384`, RSA PKCS#1/PSS, and Ed25519). Production cryptographic assurance for high-stakes verification should either wait for an audited Blood crypto release or wire `prov_c2pa` through an OpenSSL 3 FFI verification backend.
7. **AVIF Pixel Decoding in Deep Forensics:** Blood's `prov_formats` fully validates AVIF headers/dimensions and extracts AVIF EXIF/XMP metadata, and `prov_c2pa` inspects BMFF boxes, but Blood's `pkg/image` does not yet decode AVIF pixel bitstreams—so Layer-3 deep pixel forensics and pixel watermarks skip AVIF pixels cleanly (`0.07–0.09 ms`) while running fully on JPEG, PNG, and WebP.

---

## 7. Bucket 1 & Bucket 2 Parity Update (29 December 2026)

Following the baseline `4078b31` measurement above, two focused closure waves (**Bucket 1** pure-Blood parity + **Bucket 2** native/Wasm/TUI/container ecosystem packages) expanded the `blood-rewrite` workspace from 7 packages (`109` tests) to **11 Blood packages (`191/191` uncached passing tests, `0` lint findings, `0` JS/TS files)** while keeping the 5 pure core packages (`prov_types`, `prov_formats`, `prov_c2pa`, `prov_forensics`, `prov_domain`) 100% pure Blood with zero C FFI dependencies.

### Measured Final Workspace Footprint (All 11 Packages)

| Package | Compile-Time `caps` | Blood Src (files / LOC) | C11 Shim (LOC) | Tests (files / count) | Bucket 1 & 2 Highlights |
|---|---|---:|---:|---:|---|
| `prov_types` | `[]` | 4 / 1,017 | — | 1 / 3 | Shared `@derive(std.Json)` domain, forensics & capability types |
| `prov_formats` | `[]` *(tests: `[.Fs]`)* | 9 / 9,025 | — | 3 / 28 | + deterministic fuzz suite (`1,050+` PRNG mutations, `3,660+` truncations, zip-bomb/XMP/cyclic-TIFF), `classify_safe_entry_redaction` |
| `prov_c2pa` | `[.Fs]` *(pure verify)* | 4 / 5,610 | — | 2 / 30 | + RFC 5280 cert validity / `pathLenConstraint` / critical ext checks, cryptographic `sigTst`/`sigTst2`, ancestor manifest verification, BMFF v1/v2 hardening |
| `prov_forensics` | `[]` *(tests: `[.Fs]`)* | 14 / 14,836 | — | 6 / 30 | + 24 PNG Forensic Lab maps (ELA Inferno, SRM noise, 2D FFT, 256-bin histogram, 6 channels, 8 bit planes, Sobel, 360° HSV gradient, Copy-Move overlay, Q45–Q95 JPEG Ghost, Level Sweep, amplified Diff heatmap), EXIF Orientation 1–8, multi-patch recapture, screenshot auto-crop, Hartley DLT rectify + WOLA FFT-notch descreen, pure-CPU INT8 `PosterQuadNet-v1` (`120,816 B`) |
| `prov_domain` | `[]` | 9 / 9,612 | — | 6 / 33 | + 1200×630 Swiss shareable SVG Verdict Card (`render_verdict_card_svg`), standalone `@media print` zero-JS HTML report (`export_printable_html`) |
| `prov_web` | `[.Clock, .Fs, .Net, ...]` | 9 / 11,693 | — | 2 / 22 | + Swiss Provenance Facts UI (pure-CSS `:has()` theme toggle & 5-tab workbench), **strict `style-src 'self'` CSP** (zero `'unsafe-inline'`, zero `<style>`, zero JS), 24 PNG Forensic Lab gallery, EXIF thumb side-by-side, Compare heatmap (`1x/5x/15x`), attachment downloads (`/export/{json,markdown,html,verdict-card}`), `/batch` (≤12 files), upgraded `/scrub` (lossless + re-encode + summary + coded AVIF), opt-in local printable strings, reverse-proxy env config, fail-closed OpenAI/Google/Turnstile/daily-quota adapters |
| `prov_cli` | `[.Clock, .Env, .Fs, ...]` | 4 / 2,882 | — | 1 / 15 | + default `inspect` pHash/watermarks parity, `--html`, `--verdict-card`, `--maps-dir`, `compare --diff-png --gain`, `rectify`, `crop-screenshot`, `tui`, `doctor`, coded AVIF deep forensics & re-encode scrub |
| `prov_avif` | `[]` *(FFI: `dlopen`)* | 1 / 638 | 365 | 1 / 7 | Zero-`std.Unsafe` C11 `dlopen("libheif.so.1")` AV1 pixel decoder + clean AVIF→PNG/JPEG re-encoder (graceful fallback if absent; coded AVIF fixture verified) |
| `prov_openssl` | `[]` *(FFI: `libcrypto`)* | 1 / 250 | 1,143 | 1 / 8 | Zero-`std.Unsafe` OpenSSL 3 (`libcrypto.so.3`, isolated `OSSL_LIB_CTX`) COSE & X.509 verifier covering `ES256`, `ES384`, **`ES512` (P-521)**, `PS256`/`384`/`512`, `RS256`/`384`/`512`, `Ed25519`, SHA-256/384/512 |
| `prov_tui` | `[.Env, .Fs]` *(0 C)* | 3 / 2,460 | — | 1 / 8 | 100% pure-Blood 5-tab interactive Swiss terminal inspector (`pkg/tui`) with direct `terminal.Grid` Unicode block-char (`▁▂▃▄▅▆▇█`) Luma/RGB histogram canvas & opt-in `r` sensitive reveal |
| `prov_wasm` | `[.Fs, .Stdio]` | 2 / 744 | 526 | 1 / 7 | Pure core compiled to freestanding `wasm32-unknown-unknown --emit cdylib` (**`imports: []`**, zero host imports) AND standalone `wasm32-wasip1` WASI CLI |
| **Total** | **16 locked Blood deps** | **60 / 58,767** | **3 / 2,034** | **25 / 191** | **85 `.blood` files (`76,098` LOC) + 3 C11 shims (`2,034` LOC) = `78,132` LOC; `0` JS/TS files** |

### Key Measured Bucket 2 Artifacts
- **Native Release ELF (`blood build --release --frozen -o ... prov_cli.main`):** **`7,121,032` B (`6.79 MiB`)**, dynamically linking only `libc.so.6`, `libm.so.6`, and `libcrypto.so.3` (plus optional runtime `dlopen("libheif.so.1")` for AV1/AVIF pixel decoding).
- **Zero-Import WebAssembly Core (`prov_wasm`, `--target wasm32-unknown-unknown --emit cdylib --release`):** **`2,994,838` B (`2.86 MiB`) raw / `1,050,383` B (`1,025.8 KiB`) gzipped** with **`imports: []`** (zero host imports) — **7.98× smaller gzipped** (2.79× smaller raw) than the incumbent's **`7.99 MiB` (`8.38 MB`) `c2pa_bg.wasm`** while bundling format validation, EXIF/XMP/IPTC/PNG metadata, 11 rules, C2PA verification, lossless scrubbing, domain fusion, JSON export, and 1200×630 SVG verdict cards.
- **Standalone WASI CLI (`prov_wasm.main`, `--target wasm32-wasip1 --release`):** **`3,133,552` B (`2.99 MiB`) raw / `1,098,041` B (`1,072.3 KiB`) gzipped** (`wasi_snapshot_preview1` only).
- **Minimal Multi-Stage Docker Container (`Dockerfile`, Ubuntu 24.04, non-root `uid=10001`):** **`107 MB`** total image bundling `/app/blood-provenance`, `assets/trust/c2pa-trust-list.pem`, `assets/weights/poster-quad-v1.bin`, `public/examples/*`, `libssl3t64`, `libheif1`, and `libheif-plugin-aomdec` with live `HEALTHCHECK /health`.
- **Verification (`blood-rewrite`):** `blood check --frozen` (`ok: check`), `blood lint` (`0 lint findings`), `BLOOD_NO_VERDICT_CACHE=1 blood test` (**`191/191` passed**, 0 failed/skipped/refused), `doctor` healthy (OpenSSL `3.0.13` ES512/P-521 selftest + `libheif.so.1` AV1 decode + 30 trust certs + `PosterQuadNet-v1` weights), live `127.0.0.1:8080` `/health` & strict `style-src 'self'; script-src 'none'` verified.

### Honest Remaining Boundaries (Architectural / Zero-JS Tradeoffs)
1. **Opt-In On-Device Neural Visual Models (`~106 MiB` ONNX):** `ViT-384 v10` FP16 (`43.8 MB`) + `SigLIP2-SRM 384 v7` Q4 (`67.3 MB`) remain `NotRun` in Blood (no native ONNX/WebGPU stack bundled; note that the 120.8 KiB geometry-only INT8 `PosterQuadNet-v1` IS ported and running in pure Blood).
2. **MV3 Browser Extension & PWA:** Right-click Chrome/Firefox extension (`extension/`) and browser Service Worker / OS file-handler PWA remain browser-JS platform capabilities.
3. **Client-Side Browser-Only Interactivity & Zero-Upload Public Hosting:** Zero-JS HTML5/CSS3 forms (`script-src 'none'`) require submitting image bytes to the Blood server (ideal on `127.0.0.1` or self-hosted private instances; public zero-upload execution requires browser JS/WASM, for which `prov_wasm` now compiles cleanly with `imports: []`), and omit JS drag-and-drop, clipboard paste, interactive canvas pan/zoom loupes, and client-side direct-URL CORS fetches.
4. **Cloudflare Workers + Durable Objects Edge Runtime:** Blood targets native Linux/POSIX servers, containers (`Dockerfile`), CLI, interactive TUI, and WASI/Wasm rather than Cloudflare Durable Objects.
