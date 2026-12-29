# Slop Check — Local-First Browser Extension (MV3)

Inspect web and local images right in your browser for **Content Credentials (C2PA)** presence, **AI generator metadata clues**, **camera EXIF**, and **GPS privacy flags** — with **zero silent uploads**, **zero tracking**, and **zero third-party dependencies**.

## Install in 3 Steps (Chrome, Edge, Brave, Arc)

1. Open your browser's extensions page: `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
2. Turn on **Developer mode** using the toggle in the top-right corner.
3. Click **Load unpacked** and select this `extension/` directory.

### Firefox (Manifest V3) Note

- Open `about:debugging#/runtime/this-firefox`.
- Click **Load Temporary Add-on…** and select `extension/manifest.json`.
- Firefox 128+ supports `background.service_worker` with ES modules. For older Firefox versions or signed AMO packaging, replace `"service_worker": "background.js"` with `"scripts": ["background.js"]` in `manifest.json` and add a `browser_specific_settings.gecko` ID.

## How to Use

- **Right-click any web image → "Check image with Slop Check"**: reads the image bytes locally in the extension context (`credentials: "omit"`), runs `extension/lib/quickInspect.js`, and displays a clean inline editorial toast card on the page (with a 1-click link to open the full lab at [slop.maybalco.com](https://slop.maybalco.com)).
- **Extension popup**: click the Slop Check toolbar icon to view your latest quick-check summary, drag/drop/paste/choose a local image file directly inside the popup, or open the full Slop Check web app.
- **Optional Hover Check pill (OFF by default)**: enable **Hover Check pill on images** in the popup to show a small `Slop Check` pill when hovering images `≥ 180×180px`. Clicking the pill runs a local inspection and opens a dismissible Shadow DOM verdict popover right beside the image.

## What Quick Inspect Checks (and Its Honest Limits)

`extension/lib/quickInspect.js` is a standalone, zero-dependency binary parser inspecting raw `ArrayBuffer` bytes locally:

- **Container & dimensions**: verifies magic bytes and still-image dimensions for **JPEG, PNG, WebP, and AVIF**, flagging unsupported formats (HEIC/HEIF, GIF, SVG, PDF, video, TIFF, BMP) and animated files cleanly.
- **Content Credentials (C2PA) presence**: checks JPEG APP11 JUMBF (`jumb`/`c2pa`), PNG `caBX`, WebP `C2PA`/`JUMB`, and AVIF `uuid`/`jumb` boxes. Quick inspect only detects **presence** (_"Content Credentials detected (signature check requires full Slop Check app)"_) — it **never** claims cryptographic verification or trusted identity. Use the full Slop Check web app for full WASM signature and trust-list verification.
- **Unsigned metadata clues**: inspects PNG text chunks (`parameters`, `prompt`, `workflow`, `Comment`, `Description`, `sui_image_params`, `invokeai_metadata`, `Software`, `Generator`), EXIF camera `Make`/`Model`/`Software`/`UserComment`/`ImageDescription`, XMP `xmp:CreatorTool` & IPTC `DigitalSourceType` AI tags, and JPEG APP13 IPTC Credit/Source.
- **Privacy redaction by default**: detects EXIF/XMP GPS presence as a **boolean flag only** (coordinates are never decoded or displayed) and keeps embedded AI prompts/workflows redacted.
- **No fake certainty**: never outputs percentages or "100% human/authentic" labels. Every result includes the mandatory caveat: _"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."_

## Privacy & Security Architecture

- **Minimal permissions**: requests only `contextMenus`, `storage`, and `activeTab`. No `<all_urls>` host permission, no `tabs` permission, no `webRequest`, and no silent page scraping.
- **Zero silent uploads & zero telemetry**: no analytics, no accounts, no cloud API calls, and no fetching of embedded manifest URLs or certificate chains.
- **Exact original bytes preserved**: web image fetches use `credentials: "omit"`, `referrerPolicy: "no-referrer"`, `cache: "no-store"`, a 10 MiB streaming cap, a 15-second timeout, and block localhost/private IP literals. If a site blocks reading image bytes via CORS, the extension reports the block honestly instead of redrawing pixels via `<canvas>`.
- **Text-only session state**: `chrome.storage.session` stores only the sanitized text summary of the latest check (never raw image bytes, never URL query strings, never GPS coordinates, and never prompt payloads). `chrome.storage.local` stores only the boolean `hoverBadgeEnabled` toggle (default `false`).
- **Strict CSP & DOM isolation**: Manifest V3 CSP enforces `script-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; style-src 'self';`. All dynamic UI text is rendered with `textContent` (zero `innerHTML`, zero `eval`), and in-page overlays render inside an isolated Shadow DOM.
