# Blood Language (`v0.0.26`) — Production Pain Points & Feedback Report

**Prepared from:** Full production rewrite of `image-provenance` (*Slop Check · Provenance Facts*) on branch `blood-rewrite` (commit `343e248` + live Azure App Service deployment)  
**Blood toolchain tested:** `blood 0.0.26` (`#9278c48e`, store vintage `#33f2e756`, `pkg/*` commit `5e39bf1df33b6f948a10ad29dc8060682bf0233d`)  
**Build host:** Ubuntu 24.04.5 LTS (`x86_64`, Linux `6.8.0-149-generic`), glibc `2.39`, user-space `Ubuntu clang 18.1.3` / `LLD 18.1.3`, Docker `29.1.4`  
**Date:** 29 December 2026

> Every issue, error message, file path, line number, and workaround in this report was directly encountered and verified during construction, independent security auditing, containerization, and cloud deployment of this codebase. Nothing is speculative.

---

## 1. Executive Context

### What We Built in Blood `v0.0.26`

We replaced an incumbent TypeScript / React 19 / Vite+ / Cloudflare Workers / 8 MiB C2PA-WASM application (`146,438` LOC total, `1.2 GiB` `node_modules`) with a **zero-JavaScript, 11-package Blood workspace**:

- **Scale:** **76,098 LOC** of Blood across **85 `.blood` files** (`58,767` src + `17,331` tests) plus **3 audited C11 FFI shims** (`2,034` LOC) = **78,132 LOC total** (`0` tracked `.js/.ts/.tsx/.mjs/.cjs` files; **16** locked first-party Blood `pkg/*` packages pinned by BLAKE3 hash in `package.lock`).
- **Verification:** `blood check --frozen` (`ok`), `blood lint` (`0 lint findings`), `BLOOD_NO_VERDICT_CACHE=1 blood test` (**`191/191` passing**, `0` failed/skipped/refused).
- **Shipped targets from one workspace:**
  1. **Native CLI (`prov_cli`):** `inspect`, `batch`, `compare`, `scrub`, `url`, `rectify`, `crop-screenshot`, `bench`, `tui`, `doctor`, `serve` — **`6.79 MiB` (`7,121,032 B`)** release ELF (`3.96 MiB` before adding Bucket 2 TUI/AVIF/OpenSSL/24-map forensics).
  2. **Zero-JS HTTP Server & Swiss Web UI (`prov_web`):** Built on `pkg/http` + `pkg/html` + CSS3 with strict `Content-Security-Policy: default-src 'none'; style-src 'self'; ...; script-src 'none'`, 24 server-side PNG Forensic Lab maps (ELA, SRM noise, 2D FFT, Copy-Move, JPEG Ghost, Level Sweep, bit planes, channels, Sobel, 360° HSV gradient), pure-CPU INT8 `PosterQuadNet-v1`, 1200×630 SVG verdict cards, multi-file `/batch`, `/scrub`, and fail-closed remote provider adapters (OpenAI + Google Verify AI + Turnstile).
  3. **Interactive 5-Tab Terminal UI (`prov_tui`):** 100% pure Blood (`0` C, `0` JS) built on `pkg/tui`, including direct `terminal.Grid` Unicode block-character (`▁▂▃▄▅▆▇█`) histograms and opt-in sensitive reveal.
  4. **Zero-Import WebAssembly Core (`prov_wasm`):** All 5 pure core packages compiled to `wasm32-unknown-unknown --emit cdylib --release` (**`2.86 MiB` raw / `1,025.8 KiB` gzipped**, **`imports: []`** — **7.98× smaller gzipped** than the incumbent's `7.99 MiB` `c2pa_bg.wasm`) AND standalone `wasm32-wasip1` WASI CLI (`1,072.3 KiB` gzipped).
  5. **Container & Cloud Deployment:** **`107 MB`** multi-stage Ubuntu 24.04 Docker image (`Dockerfile`, non-root `uid=10001`) plus live deployment to **Azure App Service Linux** (`https://slop-check-blood.azurewebsites.net`).

### What Worked Exceptionally Well (Credit Where Due)

Before detailing friction, several parts of Blood `v0.0.26` materially outperformed mainstream toolchains and made this rewrite compelling:

- **Compile-time authority isolation (`caps: []` + `workspace.blood` grants + BLAKE3 lockfile):** Making filesystem, network, clock, and environment access a compile-time error in `prov_types`, `prov_formats`, `prov_forensics`, and `prov_domain` turned security invariants ("local checks never phone home") from code-review promises into compiler-enforced facts.
- **Fast check / lint / test iteration:** Full workspace `blood check --frozen` ran in **`1.76s`**, `blood lint` in **`0.72s`** (`0` findings), uncached `109`-test suite in **`8.74s`**, and baseline `--release` ELF builds in **`13.71s`** (`0.07s` cold / `0.00s` warm on small packages).
- **Runtime speed & memory efficiency (measured head-to-head vs. Node `v24.18.0`, 32 images / `904,023 B`):**
  - Single-image cold CLI startup: **`1.48 ms`** (with full C2PA) vs. **`159.60 ms`** (Node without C2PA) — **107.6× faster**; peak RSS **`4.50 MiB`** vs. **`97.48 MiB`** (**21.7× less RAM**).
  - 32-image corpus parity: **`4.640 ms`** cold / **`4.244 ms`** warm median (**13.32× faster cold**, **2.57× faster warm** than Node's `61.803 ms` / `10.905 ms`) at **`5.63 MiB`** peak RSS vs. **`108.19 MiB`** (**19.2× less RAM**).
- **`pkg/html` (`html.strict`):** Context-aware escaping eliminated XSS bugs across adversarial metadata/filename fixtures with zero client JavaScript.
- **`pkg/tui` + `tui.TestApp`:** Headless Elm-architecture testing with `tui.lint_layout`, `tui.audit_frame`, and wire-level VT100 `feed_bytes` let us CI-test an interactive 5-tab TUI across `80×24`, `120×36`, and `120×40` with no TTY and zero C code.
- **Zero-import `wasm32` cdylib:** All 5 pure core packages (formats, metadata, C2PA, forensics, domain) compiled cleanly to `wasm32-unknown-unknown --emit cdylib` with **`imports: []`** and zero source changes.
- **Zero-`std.Unsafe` `extern service` C FFI:** Typed `[u8]` / `mut [u8]` `(ptr, size_t)` marshaling, explicit `ffi.symbols` allowlists, and `allow_ffi: true` dependency edges let us wrap OpenSSL 3 (`libcrypto.so.3`) and `dlopen("libheif.so.1")` without a single line of `std.Unsafe` in production Blood.
- **`http.call` loopback & `http.Client.Stub`:** First-class sans-I/O HTTP testing let us test every web route, CSP header, multipart upload, rate limiter, and fail-closed OpenAI/Google OAuth2 adapter completely offline.

---

## 2. Toolchain, Packaging & Build Pain Points

### 2.1 Linux Hard Requirement on Clang 16+ / LLD (No `gcc` Fallback, Friction Without `sudo`)

- **Observed issue:** On a standard Ubuntu 24.04 Linux host with `gcc 13.3.0` and GNU `ld 2.42` installed (and no passwordless `sudo`), native `blood test`, `blood run`, and `blood build` failed immediately because Blood passes Clang-specific flags (`-faddrsig`, `-gline-tables-only`, `--target`) that `gcc` rejects.
- **Workaround we had to apply:** Manually downloaded and unpacked 7 Ubuntu 24.04 `.deb` packages (`3.83 MB` total: `clang-18`, `lld-18`, `libclang-common-18-dev`, `llvm-18-linker-tools`, `libgc1`, `libobjc4`, `libobjc-13-dev`) into `~/.blood/llvm` and wrote wrapper scripts in `~/.blood/bin/{clang,lld,ld.lld,wasm-ld}`, requiring `export PATH="$HOME/.blood/bin:$PATH"` on every command.
- **Recommendation:** Either bundle a minimal LLD/toolchain driver (or optional `blood toolchain install-cc`) for Linux users without root, document the exact `clang >= 16` + `lld` requirement prominently in `install.sh` preflight output, or support a portable GCC/GNU-ld fallback flag profile.

### 2.2 Bug: External `.Blood` Package `c_sources` Header Check Rejects User-Space Clang Headers

- **Observed bug:** When probing first-party external packages that compile C sources (`pkg/crypto/openssl`, `pkg/tls/openssl`), native linking failed because Blood's external-package header inclusion guard flagged Clang's own compiler resource headers (`~/.blood/llvm/.../clang/18/include/*.h`, e.g. `stddef.h`/`stdint.h`) as residing outside the external package root.
- **Asymmetry:** In-workspace packages declaring `ffi.linux.c_sources` (`packages/prov_openssl`, `packages/prov_avif`, `packages/prov_wasm`) did **not** trigger this refusal on the exact same Clang toolchain.
- **Real impact / workaround:** Even for primitives that external C-backed packages could provide, we could not consume external `.Blood` packages with `c_sources` on a user-space Clang setup and had to place all C11 shims inside workspace packages (`packages/prov_openssl/openssl_shim.c`, `packages/prov_avif/avif_shim.c`).
- **Recommendation:** Whitelist the active compiler's own resource include directory (`clang -print-resource-dir`/include and system include search paths returned by `-E -v`) in the external-package header-confinement check, rather than assuming compiler headers always live under `/usr/lib/llvm-*`.

### 2.3 Strict Manifest `caps` Ceiling Inheritance Contaminates Pure Consumers (`pkg/tls`)

- **Observed issue:** `pkg/tls/package.blood` itself documents the root cause:
  ```blood
  /// Declares `caps: [.Fs]` solely because `TrustStore.system()`
  /// requests `std.sys.TlsRoots` (which currently widens from `.Fs`);
  /// no non-test function requests `std.sys.Fs` or any other host service...
  Package {
      name: "tls"
      caps: [.Fs]
  }
  ```
- Because Blood enforces dependency `caps` ceilings strictly at `blood pkg lock` / `blood check` time regardless of whether any effectful function is called, `packages/prov_c2pa/package.blood` was forced to declare `caps: [.Fs]` — and every downstream package (`prov_cli`, `prov_web`, `prov_tui`, `prov_wasm`) had to repeat `Dep { name: "prov_c2pa", caps: [.Fs] }` — even though `prov_c2pa` performs **100% pure, offline, in-memory** PEM/DER parsing and signature verification with zero `needs { std.sys.Fs }` or `std.sys.Net`.
- We saw the same coarse-grained cap bleed in `pkg/http`, which requires `[.Clock, .Fs, .Net, .Process, .Random, .Scheduler]` on `prov_web` and `prov_cli` even if a package only builds pure `http.Router` / `http.Response` values.
- **Recommendation:**
  1. **Stdlib split:** Split `pkg/tls` into a pure `caps: []` `tls.crypto` / `tls.x509` / `tls.der` sub-package separate from `TrustStore.system()` (`tls.roots` or `tls.io`). Similarly, consider keeping pure HTTP data/router types (`caps: []`) separate from socket/filesystem serving (`http.server`).
  2. **Longer term:** Consider allowing `Dep { name: "tls", caps: [] }` when the compiler verifies that no reachable function imported from `tls` requires `std.sys.Fs` / `std.sys.TlsRoots`.

### 2.4 Transitive-to-Direct Dependency Promotion Friction (`workspace.blood` / `package.lock`)

- **Observed issue (hit in `packages/prov_tui/`):**
  1. `pkg/tui` does **not** re-export core types required to actually run a TUI or paint a canvas (`terminal.HostSys`, `terminal.WakeChannel`, `terminal.Event`, `terminal.Grid`, `terminal.put_char`, `ui.tokens.Theme`, `ui.tokens.PackedColor`, `ui.tokens.Area`), and Blood's `undeclared_dep` check strictly forbids referencing them unless `terminal` and `ui.tokens` are added as direct `Dep`s in `packages/prov_tui/package.blood`.
  2. Promoting those already-locked transitive dependencies to direct `Dep`s immediately broke `blood check --frozen` with two errors:
     - **`workspace.blood` Grant vs. Dep conflict:**
       ```text
       terminal exceeds its package.blood edge: a direct dependency's authority stays on its Dep edge, not a grant; remove Grant { via: ["tui", "terminal"], caps: [.Env], allow_ffi: true } from grants
       ```
     - **`package.lock` missing `ref` pin on transitively locked entries:**
       ```text
       ui.tokens exceeds its package.blood edge: the ref pin (expected refs/tags/v0.0.26 for toolchain 0.0.26; run blood pkg update)
       ```
       Both `terminal` and `ui.tokens` were *already* locked in `package.lock` at the exact same commit (`5e39bf1df33b6f948a10ad29dc8060682bf0233d`) and identical BLAKE3 hashes (`d9593624...` and `63966795...`), differing solely by the absence of `ref: "refs/tags/v0.0.26"` because `blood pkg lock` omits `ref` on transitive entries (`ansi`, `fuzzy`, `schedule`, `tls.io`, `ui.doc` still lack `ref` in `package.lock`).
- **Recommendation:**
  1. Re-export the required runtime/canvas/theme surface from `pkg/tui` (or document direct `terminal` + `ui.tokens` deps up front).
  2. Record `ref` consistently on transitive `source: .Blood` lock entries so promoting a transitive dep to a direct dep doesn't look like a version/pin mismatch under `--frozen`.
  3. Add a `blood pkg promote <dep>` or let `blood pkg lock` automatically reconcile redundant `Grant` entries when a transitive dep becomes direct.

### 2.5 Linux GLIBC Portability (`GLIBC_2.38` vs. `2.36` on Cloud Hosts)

- **Observed issue:** Release binaries compiled on Ubuntu 24.04 (glibc `2.39`) dynamically link host glibc symbols up to **`GLIBC_2.38`** (confirmed via `objdump -T` on our release ELF). When deploying directly to **Azure App Service Linux** (which runs Debian Bookworm / glibc `2.36`), the host-built ELF fails to start with a glibc version mismatch.
- **Workaround we had to apply:** Built inside a matching Debian Bookworm / container build stage rather than copying a host-built Linux ELF binary.
- **Recommendation:** Provide a first-class static Linux target (e.g., `x86_64-unknown-linux-musl` / `aarch64-unknown-linux-musl`) or Zig/glibc-versioned cross-linking (`--target x86_64-unknown-linux-gnu.2.31`) so Blood's single-binary story carries cleanly across Linux cloud runtimes without container matching.

---

## 3. Language, Syntax & Lint Ergonomics

### 3.1 No `import` / Module Aliasing
- Blood's `namespace` model with no `import` or `use` aliasing required writing full dot-qualified paths everywhere across 76K LOC (`prov_types.*`, `prov_formats.*`, `std.bytes.*`, `std.text.*`, `std.f64.*`, `ui.tokens.*`).
- While explicit paths help grep-ability and reduce ambiguity for tools/agents, module-local aliases (e.g., `alias types = prov_types` or file-scoped `use prov_types.{Headline, CheckResult}`) would dramatically reduce visual noise in dense domain and rendering modules without sacrificing static resolvability.

### 3.2 No `/* ... */` Block Comments
- Supporting only `//` and `///` made temporarily disabling multi-line blocks during debugging/refactoring tedious and added friction when porting structured comments/tables from TypeScript and C. Nestable `/* ... */` block comments would be a welcome quality-of-life addition.

### 3.3 No `dyn` / Trait Objects or Associated Types
- Without dynamic dispatch (`dyn Trait`) or associated types, designing clean swappable backend interfaces — specifically a swappable `CryptoBackend` (pure-Blood `pkg/tls` vs. native OpenSSL 3 `prov_openssl` with `ES512`) and `AvifDecoder` (pure `pkg/image` vs. `prov_avif` `dlopen("libheif.so.1")`) while keeping the 5 core packages Wasm-portable — required wiring concrete wrapper/dispatch functions at the outer `prov_cli` / `prov_web` boundary rather than injecting a trait object or generic provider cleanly into `prov_c2pa` / `prov_forensics`.

### 3.4 Labeled Arguments Only Fill Trailing Struct Parameters
- Positional parameters cannot be labeled at call sites; labeled argument syntax only fills fields of a trailing struct parameter.
- In functions with multiple same-typed parameters (e.g. `max_pixels: u64, max_side: u32`, width/height/gain/threshold in `prov_forensics`, or `spki_der: [u8], message: [u8], sig: [u8]` in `prov_openssl`), callers either risk parameter transposition or must define one-off `*Options` / `*Input` wrapper structs solely to get named arguments.

### 3.5 Block Strings (`"""`) Strict Newline Rule
- Requiring an immediate newline after the opening `"""` delimiter tripped up both authors and test fixtures repeatedly when writing compact multiline HTML/SVG/PEM/JSON snippets. Allowing single-line raw/triple-quoted strings (or giving a clearer fix-it diagnostic) would smooth out authoring.

### 3.6 `Map` / `Set` Unseeded by Default (`std.SecureMap` Is Opt-In)
- Built-in `Map` / `Set` use unseeded hashing by default, requiring developers to remember to opt into `std.SecureMap` (SipHash) whenever keys come from untrusted input (HTTP headers, form fields, EXIF/XMP tags, CBOR maps).
- In practice across a 76K-LOC multi-package codebase (and verified via `grep -rn "SecureMap" packages/` returning 0 matches!), it is very easy to miss switching from default maps to `std.SecureMap` under time pressure. Making HashDoS-resistant keyed hashing the default for `Map`/`Set` (with an explicit opt-in `FastMap` for trusted/benchmarked hot paths) would align with Blood's otherwise strong security-by-default philosophy.

### 3.7 `f64` Missing `Eq` Cascades Through `@derive`
- Because `f64` does not implement `Eq`, any struct containing an `f64` or `Option<f64>` — such as `ExifThumbnailReport`, `WatermarkReport`, `PixelSignalSummary`, `ElaMetrics`, `NoiseMetrics`, `FftMetrics`, `CfaMetrics`, and `GpsLocation` in `packages/prov_types/analysis.blood` — can `@derive(std.Json, Copy, Show)` but **cannot** derive `Eq`.
- That restriction cascades upward: any parent struct embedding those types cannot derive `Eq` either, forcing manual field-by-field assertions in tests. Providing either an opt-in total-ordering/bitwise float derive (e.g., `@derive(Eq(float: .TotalOrder))` or a `std.f64.Total` wrapper) would remove a lot of test boilerplate.

### 3.8 `lint[silent_catch]` vs. Legitimate Fallback Paths (and `unmarked_copy`)
- `lint[silent_catch]` is genuinely valuable for catching accidentally swallowed errors (and helped us keep `0 lint findings` across all 11 packages), but it fires on legitimate parser/decoder fallback paths where any malformed-input error variant should cleanly map to `Option.None` or an `.Incomplete` status. Supporting an explicit, scoped annotation or explicit error-pattern syntax for intentional fallback conversions would reduce boilerplate without weakening the lint.
- Similarly, `unmarked_copy` surfaced frequently on small value structs; adding a quick-fix suggestion (or `blood lint --fix`) would speed up cleanups.

### 3.9 No Lazy/Static Compiled Regex (`OnceLock` / Compile-Time `pkg/regex`) — 23× Perf Cliff
- **Observed bottleneck:** `packages/prov_formats/rules.blood` originally used `pkg/regex` to evaluate our 11 curated metadata rules (`evaluate_metadata_rules`). Because Blood `v0.0.26` has no `OnceLock`/lazy-static global state or compile-time (`const`) regex DFA compilation, calling `evaluate_metadata_rules` recompiled all 11 Unicode regexes on every image invocation.
- **Measured impact:** In our 32-image benchmark (`#39`), per-call regex compilation accounted for **~93 ms of the 98.320 ms** warm parity runtime (`~2.9 ms/image`), making Blood ~9× *slower* than Node before we fixed it.
- **Workaround we had to write (`d304fd0`):** Replaced hot-path `pkg/regex` compilation with **1,469 LOC** of hand-rolled zero-compile pure-Blood matchers (`packages/prov_formats/rules.blood`, using `regex.is_word_scalar` and `std.text.is_whitespace` for exact Unicode `\b`/`\w`/`\s` semantics, differentially verified 1:1 against the regex oracle across 126 edge cases). Warm 32-image parity dropped from **`98.320 ms` → `4.244 ms`** (**23.2× faster**).
- **Recommendation:** Provide either compile-time regex compilation (`const RE = regex.compile_static("...")` or `@regex("...")` macro) or a thread-safe `std.sync.OnceLock<T>` / lazy static primitive (without requiring callers to thread a mutable cache/context through pure `caps: []` APIs).

---

## 4. `pkg/http`, `pkg/tls`, `pkg/image`, `pkg/cbor`, `pkg/ui` & Testing Production Gaps

### 4.1 `pkg/http` — Live `431 Request Header Fields Too Large` Behind Cloud Reverse Proxies

This was our single sharpest real-world production failure when going from localhost to cloud deployment.

- **Exact Blood `v0.0.26` defaults (verified in cached `pkg/http` source & `pkg.sig`):**
  - `pkg/http/http.blood:10` (`pkg.sig:6119`): `pub const http.MAX_HEAD: u64 = 8192;` (8 KiB)
  - `pkg/http/http.blood:14` (`pkg.sig:6120`): `pub const http.MAX_HEADERS: u64 = 32;` (**32 header lines!**)
  - `pkg/http/h1/conn.blood:38,43`: `Config.max_head = MAX_HEAD`, `Config.max_headers = MAX_HEADERS`
- **What broke live in production:** When we deployed `prov_web` to **Azure App Service Linux** (`https://slop-check-blood.azurewebsites.net`):
  - `curl` health/smoke checks succeeded (~3 client headers + ~18 Azure ARR/WAWS/forwarded headers ≈ **21 headers** ≤ 32).
  - Opening the site in any **real desktop/mobile browser** (~16–20 `Sec-CH-UA*`, `Sec-Fetch-*`, `Accept*`, `Upgrade-Insecure-Requests`, `Cookie` headers + ~18 Azure proxy headers = **34–38 headers**) **immediately failed with HTTP `431 Request Header Fields Too Large`**!
- **Workaround we applied:** Explicitly overrode both limits in `packages/prov_web/lib.blood:740-748`:
  ```blood
  pub const MAX_SERVER_HEAD_BYTES: u64 = 65_536u64
  pub const MAX_SERVER_HEADERS: u64 = 128u64
  ```
- **Recommendation:** Raise Blood's defaults to **`http.MAX_HEADERS = 100`–`128`** and **`http.MAX_HEAD = 16_384`–`32_768`** so Blood HTTP servers work out of the box behind standard cloud reverse proxies (Azure App Service, Cloudflare, AWS ALB, Nginx, Envoy).

### 4.2 `pkg/http` — Missing `multipart/form-data`, 1 MiB `max_body` Default, and Streaming NDJSON Ergonomics

- **No RFC 7578 `multipart/form-data` parser:** `pkg/http/form.blood:44` (`http.Form.parse`) parses `application/x-www-form-urlencoded` only. Supporting file uploads in a zero-JS HTML app forced us to write a **582 LOC** bounded RFC 7578/RFC 2046 multipart parser (`packages/prov_web/multipart.blood`), including RFC 2046 §5.1.1 delimiter-tail disambiguation so binary image bytes containing coincidental `\r\n--<boundary>X` sequences are not corrupted.
- **Default `max_body = 1_048_576` (1 MiB, `pkg/http/h1/conn.blood:30`):** Sensible as a DoS-safe default for JSON APIs, though easy to hit on image/file uploads (`prov_web` overrides to `12 MiB` single / `24 MiB` batch). Clear documentation alongside `max_head` / `max_headers` in a "Deploying Behind Reverse Proxies & Uploads" guide would help.
- **Streaming NDJSON ergonomics:** `pkg/http` provides `http.SseWriter` (`sse_writer.blood`, `pkg.sig:6688-6695`) for `text/event-stream` and low-level `http.write_chunk` (`pkg.sig:5665`), but router handlers returning `http.Response` lack a high-level streaming/chunked body writer for `application/x-ndjson`. As a result, `packages/prov_web/api.blood:619-693,844-900` buffers all `started` / `check_result` / `complete` NDJSON lines in memory (`std.bytes.Bytes`) and emits a single `http.Response.text(200u16, ...)` rather than flushing each check result as it completes.

### 4.3 `pkg/tls` & Crypto Gaps for Non-TLS PKI (C2PA, CMS / RFC 3161, OAuth2 JWT)

`pkg/tls` is well-engineered for TLS 1.3 client handshakes, but non-TLS cryptographic applications (C2PA content credentials, RFC 3161 timestamps, OAuth2 service-account JWTs) hit four concrete gaps:

1. **WebPKI-only X.509 parsing (`pkg/tls/x509/verify.blood:364-378`, `types.blood:422`):** `tls.Cert.parse` / path verification enforces a TLS-only profile (`serverAuth` / `clientAuth`), rejects C2PA Extended Key Usages (`id-kp-emailProtection`, `id-kp-documentSigning`, RFC 3161 `id-kp-timeStamping`), rejects unknown critical extensions, and does not expose Subject `CN`/`O`. We had to write **2,148 LOC** (`packages/prov_c2pa/verify.blood`) of custom X.509, RFC 5280 (`KeyUsage`, `BasicConstraints.pathLenConstraint`, `UTCTime`/`GeneralizedTime`), and RFC 3161 CMS `SignedData`/`TSTInfo` parsing directly on `tls.DerReader` + `tls.verify_signature`.
2. **Missing ECDSA P-521 (`ES512`):** `pkg/tls/ecdsa.blood:20` defines `pub enum Curve { P256, P384 }` only. Production C2PA trust roots shipped in `c2pa-org/conformance-public` (specifically the vivo Root CA in `assets/trust/c2pa-trust-list.pem`) use **P-521 (`ES512`)**. Pure-Blood `prov_c2pa` had to honestly report `Incomplete` (`claimSignature.algorithm.unknown`) for `ES512` until we built our OpenSSL 3 FFI package.
3. **Missing RSA / PKCS#8 private-key signing:** `pkg/tls` verifies RSA PKCS#1 v1.5 and RSA-PSS signatures, but offers no PKCS#8 private-key parsing or `RS256` signing API. To support Google Cloud Verify AI OAuth2 service-account JWT minting without external tools, we had to write **~475 LOC** of pure-Blood PKCS#8 PEM/DER parsing + base-2³² unsigned BigInt modular exponentiation + CRT `RS256` signing (`packages/prov_web/remote.blood:774-1248`).
4. **Pre-alpha unaudited pure-Blood crypto & incomplete `pkg/crypto/openssl`:** `pkg/tls/package.blood:1` explicitly warns `EARLY PRE-ALPHA and UNAUDITED. Do not use in production.` Meanwhile, Blood's first-party `pkg/crypto/openssl` (`caps: []`, 9 `blood_crypto_*` symbols) only exposes HMAC, PBKDF2, Ed25519, and AES-GCM — **no ECDSA (P-256/P-384/P-521), no RSA-PSS, no RSA PKCS#1, and no SHA-2** — and `pkg/tls/openssl` wraps TLS 1.3 handshakes only. Together with the §2.2 external `c_sources` bug, this forced us to write our own **1,143 LOC** C11 OpenSSL 3 shim (`packages/prov_openssl/openssl_shim.c`) with an isolated `OSSL_LIB_CTX`.

### 4.4 `pkg/cbor`
- `pkg/cbor` (`caps: []`) worked smoothly for bounded RFC 8949 decoding/encoding in C2PA. It intentionally does not include a COSE (`RFC 9052`) or JUMBF (`ISO 19566-5`) layer, which we implemented cleanly on top of `pkg/cbor` + `std.bytes.Reader` in `packages/prov_c2pa/`. (Low priority, but a small first-party `pkg/cose` would benefit provenance/attestation/WebAuthn workloads.)

### 4.5 `pkg/image` — Missing AVIF/AV1 (and HEIC) Decode & EXIF Orientation Metadata
- `pkg/image` (`caps: []`) was genuinely great for PNG, JPEG, WebP, GIF, BMP, QOI, PPM, TGA, and TIFF with safe `Caps { max_pixels, max_chunks }` limits.
- **Two production gaps for modern photo pipelines:**
  1. **No AVIF/AV1 (or HEIC) pixel decoding:** We parsed AVIF ISOBMFF containers/EXIF/XMP in pure Blood (`prov_formats`), but pixel forensics and AVIF→PNG/JPEG re-encode scrubbing required writing a **365 LOC** C11 shim (`packages/prov_avif/avif_shim.c`) that dynamically loads `libheif.so.1` via `dlopen` (calling `heif_init(NULL)` for libheif 1.17's dynamic `libheif-aomdec` plugin) on native Linux, while leaving Wasm builds without AVIF pixel decode.
  2. **No EXIF orientation (`0x0112`) or metadata hooks:** `image.decode` ignores EXIF orientation tags and exposes no metadata/ICC hooks, so phone camera photos require manual IFD0 `0x0112` parsing and all-8 rotation/mirror transforms (`packages/prov_forensics/exif_thumb.blood`).

### 4.6 `pkg/ui` & `pkg/ui.web` — Steep Native Requirements & No Zero-JS Web Path
- **`pkg/ui` (native desktop GPU UI):** Requires **Clang 19+**, `wgpu-native v29`, a display server, and 6 desktop `-dev` packages (`libwayland`, `libxcb1`, `libxkbcommon`, `libfreetype`, `libharfbuzz`, `libfontconfig-dev`). On standard Ubuntu 24.04 (`clang-18`) or headless CI/dev hosts, it could not be built or evaluated.
- **`pkg/ui.web`:** Ships 6 JavaScript bridge/runtime files (`pkg/ui/web/js/{abi,window,host,render,editor,trap}.js`), so it cannot satisfy `script-src 'none'` zero-JS deployments. (Building directly on `pkg/html` + CSS3 worked great as an alternative, and `pkg/tui` gave us an awesome 100% pure-Blood interactive UI.)

### 4.7 Testing Engine & Cache Discoverability
- **`--engine vm` refuses host-effect tests:** `blood test --engine vm` works nicely on pure `caps: []` unit tests (`0.17s` on hello), but refuses tests using `http` / `Net` / host effects, preventing uniform VM execution across workspace suites.
- **`BLOOD_NO_VERDICT_CACHE=1` discoverability:** Blood's test verdict cache is aggressive enough that security auditors and CI verification scripts must disable it to guarantee fresh execution (especially when external fixtures, C shims, or environment variables are involved). Discovering `BLOOD_NO_VERDICT_CACHE=1` was non-obvious; exposing a first-class **`blood test --no-cache`** flag (and printing clearly when verdicts are replayed from cache) would prevent false confidence during verification.

---

## 5. Top 10 Highest-Leverage Requests for Blood `v0.1+`

Prioritized by real-world production impact observed during this 76K-LOC build vs. estimated implementation effort:

| Priority | Request | Area | Observed Production Impact | Est. Effort |
|---:|---|---|---|---|
| **1** | **Raise `pkg/http` defaults to `MAX_HEADERS = 128`, `MAX_HEAD = 16_384`–`32_768`** (`pkg/http/http.blood:10,14`) | `pkg/http` | Prevents immediate **`431`** outages for every browser behind Azure App Service, Cloudflare, ALB, or Nginx. | **Tiny** (1-line const + tests) |
| **2** | **Fix external `.Blood` pkg `c_sources` header check to allow active Clang resource headers** | Toolchain / FFI | Unblocks external C-backed packages (`crypto.openssl`, `tls.openssl`) on user-space Clang/non-root Linux installs. | **Small** |
| **3** | **Split `pkg/tls` into pure `caps: []` `tls.crypto` / `tls.x509` + separate `TrustStore.system()` (`tls.roots`)** | `pkg/tls` / Caps | Stops `.Fs` capability contamination of offline pure-crypto packages (`prov_c2pa`, `prov_wasm`, downstream callers). | **Small–Medium** |
| **4** | **Add `blood test --no-cache` CLI flag** (alongside `BLOOD_NO_VERDICT_CACHE=1`) & clear cache summary | CLI / Testing | Makes uncached verification & security auditing discoverable and unambiguous in CI. | **Tiny** |
| **5** | **Fix transitive → direct dep promotion (`package.lock` `ref` pins + `Grant` reconciliation) & re-export `terminal`/`ui.tokens` from `pkg/tui`** | Pkg Manager / `pkg/tui` | Eliminates `--frozen` breakage and manual lockfile/grant surgery when adopting `pkg/tui` or promoting transitive deps. | **Small–Medium** |
| **6** | **Add compile-time (`const`) regex or `std.sync.OnceLock<T>` lazy initialization** | Lang / `pkg/regex` | Eliminates **23× performance cliffs** (`98 ms` → `4.2 ms`) without forcing 1,400+ LOC of hand-rolled matchers. | **Medium** |
| **7** | **Add bounded RFC 7578 `multipart/form-data` parser & streaming chunked/NDJSON `Response` helper** | `pkg/http` | Eliminates 580+ LOC of bespoke RFC 2046/7578 parsing in every file-upload web app and enables true incremental NDJSON streaming. | **Medium** |
| **8** | **Expand crypto/X.509 beyond TLS 1.3:** P-521 (`ES512`), general-purpose X.509 profile (non-TLS EKUs + Subject CN/O), PKCS#8 RSA signing, and ECDSA/RSA-PSS/SHA-2 in `pkg/crypto/openssl` | `pkg/tls` / `crypto` | Eliminates ~3,700+ LOC of custom X.509, BigInt RS256, and OpenSSL C11 shims needed for C2PA, CMS/RFC 3161, and OAuth2 JWTs. | **Medium–Large** |
| **9** | **Provide static Linux (`musl`) or glibc-versioned cross-linking + smoother Linux Clang/LLD bootstrap** | Toolchain / Deploy | Removes Ubuntu 24.04 (`GLIBC_2.38`) vs. cloud Linux (`glibc 2.36`) deployment mismatches and rootless setup friction. | **Medium–Large** |
| **10** | **Language ergonomics bundle:** file-scoped `alias`/`use`, `/* */` comments, `std.SecureMap` as default `Map`/`Set`, optional `f64` total-order `Eq` derive, and trait objects (`dyn`) / associated types | Language / Stdlib | Reduces boilerplate across large multi-package workspaces, strengthens HashDoS safety by default, and enables clean swappable backends (`CryptoBackend`, `AvifDecoder`). | **Large** (staged across `v0.1`–`v0.2`) |
