# Browser E2E Test Suite (`tests/e2e/`)

Zero-npm-lockfile Playwright end-to-end tests for the **Slop Check · Image Facts** Blood WebAssembly SPA (`/`) and the pure-Blood zero-JavaScript workbench (`/zero-js`).

## Coverage

`tests/e2e/run-e2e.mjs` verifies:

1. **Home `/` shell**: page title `Slop Check · Image Facts`, zero console/page/HTTP errors, `What we check` and `Privacy` dialogs, and `Auto | Light | Dark` theme toggle.
2. **All 4 bundled samples** (`signed-photo.jpg`, `ai-metadata.webp`, `unmarked-ai.webp`, `unmarked-photo.png`): exact verdicts, mandatory negative caveat, and `Plain | Full label` toggle.
3. **P-521 / ES512 C2PA JPEG** (`packages/prov_openssl/fixtures/p521-es512-c2pa.jpg`): cryptographic verification directly in browser Blood Wasm while keeping valid signature distinct from trusted identity.
4. **Spot AI Guide**: 6 interactive checkboxes, live spotted count, takeaway text, and `Clear ticks`.
5. **Privacy & Clean** (`tests/fixtures/images/jpeg-camera-leica-gps.jpg`): GPS hidden by default, lossless metadata scrub via `prov_wasm_scrub_lossless`, and opt-in local-only GPS reveal via `prov_wasm_inspect_sensitive_json`.
6. **Technical Forensic Lab**: 20+ derived forensic maps, 256-bin RGB/luma histogram canvas, live ELA quality slider (`prov_wasm_ela_png`), and Forensic Pixel Loupe click readout (`X`, `Y`, `RGB`, `HEX`, `YCbCr`).
7. **Compare mode**: multi-image session queue, A/B comparison summary, pHash/dHash badges, grouped diff table, Split curtain, Pixel diff, and synchronized A/B loupe.
8. **Screenshot Crop & Poster Rectify drawers**: local Blood Wasm detection, preview generation, and clean open/close lifecycle.
9. **`/zero-js` route**: HTTP 200, `Content-Security-Policy` containing `script-src 'none'`, `0` `<script>` tags, and zero inline event handlers.

## Running locally

Build the Blood release server and zero-import Wasm module:

```bash
mkdir -p target/release assets/wasm
blood build --frozen --release -o target/release/blood-provenance prov_cli.main
blood build --frozen --release --target wasm32-unknown-unknown --emit cdylib -o assets/wasm/prov_wasm.wasm prov_wasm
```

Then run the E2E suite (auto-starts the Blood server on an ephemeral `127.0.0.1` port):

```bash
node tests/e2e/run-e2e.mjs
```

### Environment variables

- `TARGET_URL` — test an already-running server (e.g. `TARGET_URL=http://127.0.0.1:8080`) instead of spawning a local binary.
- `BLOOD_SERVER_BIN` — path to the compiled `prov_cli.main` binary (defaults to `target/release/blood-provenance`).
- `PLAYWRIGHT_MODULE` — explicit path or specifier for `playwright-core` / `playwright` when not installed in `NODE_PATH`.
- `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` (or `CHROME_PATH`) — explicit Chromium binary path.
