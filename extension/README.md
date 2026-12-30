# Slop Check — Local-First Browser Extension (MV3, Blood `prov_wasm`)

Inspect web and local images right in your browser with the pure-Blood `prov_wasm` core (ABI v2, **zero host imports**): local C2PA cryptographic verification, Content Credentials status and signer attribution, AI-generator metadata clues, sensitive-metadata privacy flags, SHA-256 identity, and the mandatory negative caveat — with **zero silent uploads**, **zero telemetry**, and **zero third-party runtime dependencies**.

## Build the bundled Wasm core

The compiled `prov_wasm.wasm` and bundled C2PA trust list are build artifacts and are intentionally ignored by git.

```bash
./extension/build.sh
```

This runs the Blood build from the repo root:

```bash
blood build prov_wasm --target wasm32-unknown-unknown --emit cdylib --release -o extension/wasm/prov_wasm.wasm
```

and copies `assets/trust/c2pa-trust-list.pem` to `extension/wasm/c2pa-trust-list.pem`.

The extension checks the exported ABI version (`prov_wasm_abi_version() === 2`) and rejects any Wasm module with host imports. If `extension/wasm/prov_wasm.wasm` has not been built yet, the popup and in-page cards show a clear message directing you to `./extension/build.sh`.

## Install in 3 Steps (Chrome, Edge, Brave, Arc)

1. Run `./extension/build.sh` from the repository root.
2. Open your browser's extensions page: `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
3. Turn on **Developer mode**, click **Load unpacked**, and select this `extension/` directory.

### Firefox (Manifest V3) Note

- Open `about:debugging#/runtime/this-firefox`.
- Click **Load Temporary Add-on…** and select `extension/manifest.json`.
- Firefox 128+ supports `background.service_worker` with ES modules. For older Firefox versions or signed AMO packaging, replace `"service_worker": "background.js"` with `"scripts": ["background.js"]` in `manifest.json` and add a `browser_specific_settings.gecko` ID.

## How to Use

- **Right-click any web image → "Inspect image provenance with Slop Check"**: reads exact image bytes locally (`credentials: "omit"`, no canvas re-encoding), runs `wasmEngine.quickInspect(bytes)` in Blood Wasm, and shows an inline editorial toast card with C2PA status/signer, AI/metadata signals, SHA-256, and the mandatory caveat.
- **Extension popup**: click the toolbar icon to view the latest check, drag/drop/paste/choose a local image file, or toggle the opt-in hover pill. Local files are read as exact bytes via `File.arrayBuffer()`; pasted images show the metadata-loss warning.
- **Optional Hover Check pill (OFF by default)**: enable **Hover Check pill on images** to show a small `Slop Check` pill when hovering images ≥ 180×180px. Clicking opens a dismissible Shadow DOM verdict popover beside the image.
- **Open in Slop Check** links point to the configurable app URL (default `https://slop.maybalco.com`). Opening the link never sends image bytes, metadata, hashes, or embedded references to the service. The URL can be overridden for local development by setting the `slopCheckAppUrl` key in `chrome.storage.local` (HTTPS only).

## What Quick Inspect Checks (and Its Honest Limits)

`extension/lib/wasmEngine.js` loads `wasm/prov_wasm.wasm` (via `WebAssembly.instantiateStreaming` with an `ArrayBuffer` fallback and `{}` empty imports) plus `wasm/c2pa-trust-list.pem`. It exposes:

- `initWasm()` — loads and verifies the zero-import Wasm ABI v2 runtime and trust list.
- `probeBytes(bytes)` — calls `prov_wasm_probe_bytes` (bit 0 valid container, bit 1 C2PA manifest present, bit 2 dimensions).
- `quickInspect(bytes)` — calls `prov_wasm_quick_inspect_json`: image format/dimensions, SHA-256, full pure-Blood C2PA verification status and signer metadata, AI-generator attribution clues, privacy risk, and mandatory negative caveat.
- `fullInspect(bytes, { deep, skipC2pa })` — calls `prov_wasm_inspect_json` with `PROV_WASM_FLAG_*` flags for the full analysis report.

Every input/output buffer is allocated with `prov_wasm_alloc` and released with `prov_wasm_free` in `try/finally`, and all views of `memory.buffer` are recreated after allocations/calls because Wasm memory may grow.

### Honest provenance boundaries

- **A valid C2PA signature is not a trusted identity.** The UI distinguishes `Trusted`, `Valid (untrusted signer)`, `Invalid`, `Incomplete`, and `Not present`. `ValidUntrusted` means the signature/record verified against the bundled trust snapshot but the signer is not in that trust list.
- **No detection does not prove an image is human-made.** Every result shows: *"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."*
- **Quick inspect is not full forensics.** It runs metadata + C2PA verification and honestly labels watermark/deep pixel forensics as not run.
- **Privacy redaction by default.** Quick inspect never returns raw GPS coordinates, AI prompts/workflows, filenames, or personal metadata fields; only a privacy-risk flag and sanitized labels. Stored session snapshots are strictly whitelisted text fields (max 10 MB input cap, never raw bytes or URLs with query strings).
- **Offline-only verification.** No remote manifest URLs, certificate chains, OCSP endpoints, archives, or telemetry are fetched. The only network request is the user-initiated fetch of an image's original bytes from the page/image host (or same-origin content-script fallback), which uses `credentials: "omit"`, `referrerPolicy: "no-referrer"`, `cache: "no-store"`, a 10 MiB streaming cap, a 15-second timeout, and private-address/credential URL blocking. If a site blocks reading bytes via CORS, the extension reports that honestly instead of redrawing via canvas.

## Privacy & Security Architecture

- **Minimal permissions**: `contextMenus`, `storage`, and `activeTab` only. No host permissions, no `<all_urls>`, no `tabs`, no `webRequest`, and no page scraping.
- **Strict MV3 CSP**: `"script-src 'self' 'wasm-unsafe-eval'; object-src 'none'; base-uri 'none'; form-action 'none'; style-src 'self'"`. No `'unsafe-eval'`, no `'unsafe-inline'`, no remote scripts, and no inline event handlers.
- **Safe DOM rendering**: all dynamic text is inserted with `textContent` / `createElement` (zero HTML-string injection); in-page overlays use an isolated Shadow DOM.
- **Session-only state**: `chrome.storage.session` stores only the sanitized text snapshot of the latest check; `chrome.storage.local` stores only `hoverBadgeEnabled` (default `false`) and the optional `slopCheckAppUrl` override.
- **Unavailable/error states stay honest**: unsupported formats, empty/corrupt files, CORS blocks, timeouts, and missing Wasm builds are reported as errors/unsupported, never mapped to "no provenance signals".

## Tests

Run the zero-dependency Node test suite with a freshly built Wasm artifact:

```bash
export PATH="$HOME/.blood/bin:$PATH"
blood build prov_wasm --target wasm32-unknown-unknown --emit cdylib --release -o /tmp/prov_wasm_ext_test.wasm
PROV_WASM_PATH=/tmp/prov_wasm_ext_test.wasm node --test extension/test_extension.mjs
```

The suite verifies the MV3 manifest/CSP/permissions, static XSS guardrails (zero HTML-string DOM injection), zero host imports and ABI v2 through `extension/lib/wasmEngine.js`, `probeBytes`/`quickInspect`/`fullInspect` on repository fixtures, privacy redaction (GPS coordinates and InvokeAI prompt/XSS tokens never appear), byte immutability, and clean error handling for corrupt/empty bytes.
