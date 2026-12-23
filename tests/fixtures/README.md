# Test fixtures

All checked-in images in `images/` are **purpose-made synthetic fixtures**, not
user photos or third-party assets. They contain no personal or identifying
content and cover all four supported containers (`png`, `jpeg`, `webp`, `avif`),
all C2PA structural outcomes, all nine rules in `src/analysis/metadataRules.ts`,
prompt/GPS/XSS redaction invariants, and non-AI false-positive controls.

## Checked-in synthetic fixtures (`manifest.json`)

### C2PA & baseline PNG fixtures (original 12, preserved untouched in `--metadata-only` mode)

| File                                       | Format | Category          | Expected headline        | Origin / purpose                                                                                                                 |
| ------------------------------------------ | ------ | ----------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `images/no-manifest.png`                   | PNG    | `negative`        | `no-signals`             | Generated 64×64 PNG, no C2PA or metadata                                                                                         |
| `images/ai-claim-test-root.png`            | PNG    | `c2pa-ai`         | `ai-provenance`\*        | Signed with c2patool test-only cert; `digitalSourceType` = `trainedAlgorithmicMedia` (\*`Trusted` only with test roots)          |
| `images/capture-claim-test-root.png`       | PNG    | `c2pa-capture`    | `credentials`\*          | Signed with c2patool test-only cert; `digitalSourceType` = `digitalCapture` (\*`Trusted` only with test roots)                   |
| `images/corrupted-asset.png`               | PNG    | `c2pa-invalid`    | `unverified-credentials` | `ai-claim-test-root.png` with one byte flipped in PNG `IDAT` after signing (`Invalid`, `assertion.dataHash.mismatch`)            |
| `images/contradictory-claim-test-root.png` | PNG    | `c2pa-conflict`   | `review`\*               | Signed with c2patool; single claim asserts both `digitalCapture` and `trainedAlgorithmicMedia`                                   |
| `images/remote-manifest.png`               | PNG    | `c2pa-incomplete` | `unverified-credentials` | Signed with c2patool `-s -r https://example.invalid/remote.c2pa`; manifest removed, only remote reference remains (`incomplete`) |
| `images/metadata-ai-tool.png`              | PNG    | `metadata-ai`     | `ai-related`             | PNG `tEXt` `Software` = `DALL·E 3 (synthetic fixture)` (`generator-tool`)                                                        |
| `images/metadata-edit-tool.png`            | PNG    | `metadata-edit`   | `no-signals`             | PNG `tEXt` `Software` = `Adobe Photoshop 25.0 (synthetic fixture)` (`edit-tool`; never an AI finding)                            |
| `images/metadata-params.png`               | PNG    | `metadata-ai`     | `ai-related`             | PNG `tEXt` `parameters` containing hostile `<script>` string (`png-parameters`; value redacted)                                  |
| `images/metadata-workflow.png`             | PNG    | `metadata-ai`     | `ai-related`             | PNG `tEXt` `workflow` JSON (`png-workflow`; value redacted)                                                                      |
| `images/metadata-unsigned-software.png`    | PNG    | `negative`        | `no-signals`             | PNG `tEXt` `Software` containing hostile `<img onerror=...>` string (`unsigned-software`; rendered as escaped text)              |
| `images/large-dimensions.png`              | PNG    | `negative`        | `no-signals`             | PNG header claiming 6000×3000 (18 MP); preview skipped, byte-level checks still run                                              |

### Expanded multi-container metadata, IPTC, redaction & false-positive controls

| File                                       | Format | Category        | Expected headline | Origin / purpose                                                                                               |
| ------------------------------------------ | ------ | --------------- | ----------------- | -------------------------------------------------------------------------------------------------------------- |
| `images/jpeg-exif-a1111.jpg`               | JPEG   | `metadata-ai`   | `ai-related`      | Valid 64×64 JPEG with EXIF ASCII `UserComment` Automatic1111 parameters + secret/XSS sentinel (redacted)       |
| `images/jpeg-exif-comfyui-unicode.jpg`     | JPEG   | `metadata-ai`   | `ai-related`      | Valid 64×64 JPEG with EXIF UTF-16 `UNICODE` ComfyUI `UserComment` + hostile/secret prompt sentinel (redacted)  |
| `images/jpeg-iptc-ai.jpg`                  | JPEG   | `metadata-ai`   | `ai-related`      | Valid 64×64 JPEG with XMP `iptcExt:DigitalSourceType` = `trainedAlgorithmicMedia` (`iptc-ai-generation`)       |
| `images/jpeg-iptc-capture.jpg`             | JPEG   | `negative`      | `no-signals`      | Valid 64×64 JPEG with XMP `iptcExt:DigitalSourceType` = `digitalCapture` (`iptc-capture`; non-AI control)      |
| `images/webp-exif-flux.webp`               | WebP   | `metadata-ai`   | `ai-related`      | Valid 64×64 extended WebP (`VP8X` + `VP8L` + `EXIF`) with TIFF `Software` = `FLUX.1 Dev` (`generator-tool`)    |
| `images/webp-xmp-iptc-ai-edit.webp`        | WebP   | `metadata-ai`   | `ai-related`      | Valid 64×64 extended WebP with `XMP ` IPTC `compositeWithTrainedAlgorithmicMedia` (`iptc-ai-edit`)             |
| `images/avif-exif-midjourney.avif`         | AVIF   | `metadata-ai`   | `ai-related`      | Valid minimal BMFF AVIF (`ftyp`/`meta`/`ispe`/`iinf`/`iloc`) with `Exif` `Software` = `Midjourney`             |
| `images/avif-xmp-iptc-ai.avif`             | AVIF   | `metadata-ai`   | `ai-related`      | Valid minimal BMFF AVIF with `application/rdf+xml` XMP IPTC `trainedAlgorithmicMedia` (`iptc-ai-generation`)   |
| `images/png-invokeai-metadata.png`         | PNG    | `metadata-ai`   | `ai-related`      | Valid 64×64 PNG with `invokeai_metadata` chunk + secret/XSS prompt sentinel (`ai-generator-chunk`; redacted)   |
| `images/png-sui-params.png`                | PNG    | `metadata-ai`   | `ai-related`      | Valid 64×64 PNG with `sui_image_params` chunk + secret/XSS prompt sentinel (`ai-generator-chunk`; redacted)    |
| `images/jpeg-camera-leica-gps.jpg`         | JPEG   | `negative`      | `no-signals`      | Non-AI control: Leica M11-P EXIF (`Make`/`Model`/`DateTimeOriginal`/`ISO`/exposure) + GPS flag (coords hidden) |
| `images/jpeg-edit-photoshop-lightroom.jpg` | JPEG   | `metadata-edit` | `no-signals`      | Non-AI control: EXIF Lightroom Classic + XMP Photoshop `CreatorTool` (`edit-tool`; never an AI signal)         |
| `images/png-retina-screenshot.png`         | PNG    | `negative`      | `no-signals`      | Non-AI control: 128×96 PNG with `Display P3` `iCCP` + 144 DPI `pHYs` (`retina-screenshot` delivery clue)       |
| `images/jpeg-stripped-1080.jpg`            | JPEG   | `negative`      | `no-signals`      | Non-AI control: stripped 1080×720 JPEG with zero EXIF/XMP/C2PA (`stripped-reencode` delivery clue, `1080px`)   |

`manifest.json` records `file`, `format`, `category`, `expectedHeadline`,
`expected`, `synthetic: true`, exact `sha256`, and byte length for each fixture.

## Optional real-world corpus (`corpus-manifest.json`)

`corpus-manifest.json` documents optional public, source-documented real-world
images (from `c2pa-org/public-testfiles`, Wikimedia Commons AI samples, and
CC0/public-domain photography/artwork controls) cleanly separated from checked-in
synthetic fixtures.

- Optional real-world files are **never committed** and **never auto-fetched**
  during automated tests or CI.
- When manually fetched by a developer into `.cache/provenance-corpus/<path>`,
  `scripts/validate-corpus.mjs` verifies their SHA-256 (when pinned) and includes
  them in `.cache/validation-results/corpus.json`. Missing optional entries are
  reported as `skipped`.

## Regenerating and validating

### Standalone / metadata-only regeneration (no `c2patool` required)

Preserves all 12 existing PNG fixtures untouched and deterministically rebuilds
the 14 multi-container metadata, IPTC, redaction, and false-positive control
fixtures plus `manifest.json`:

```bash
node scripts/generate-test-fixtures.mjs --metadata-only
```

### Full regeneration including C2PA-signed PNGs

Requires a local c2patool 0.9.12 distribution whose `sample/` directory holds
the public test-only certificates and keys (not committed to this repository):

```bash
C2PATOOL_DIR=/path/to/extracted/c2patool-v0.9.12-x86_64-unknown-linux-gnu \
  node scripts/generate-test-fixtures.mjs
```

Full regeneration updates `trust/test-roots.pem` (test-only user anchors, never
bundled in `src/analysis/trust/`) and changes signed fixture hashes because
manifest instance IDs and timestamps differ. Commit `manifest.json` together
with the images.

### Running corpus validation and transformation survival matrix

```bash
# Fast offline Node validation of all checked-in fixtures + any cached real corpus files
node scripts/validate-corpus.mjs

# Full browser validation including real WASM C2PA verification in headless Chromium
node scripts/validate-corpus.mjs --with-browser

# Transformation survival matrix (original, JPEG 85/65, WebP 80, 1080px resize, 70% crop, Retina PNG, 1-byte tamper)
node scripts/run-transform-matrix.mjs
```

Outputs are written to `.cache/validation-results/corpus.json` and
`.cache/validation-results/transform-matrix.json`.

Licence: c2patool is MIT/Apache-2.0; checked-in images in `images/` are
deterministic synthetic outputs of `scripts/generate-test-fixtures.mjs`.
