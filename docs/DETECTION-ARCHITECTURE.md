# Multi-Layer AI Detection Architecture

Slop Check evaluates an image through a **4-layer, local-first detection stack** and combines independent findings via a pure, deterministic signal-fusion engine (`src/domain/signalFusion.ts`).

The architecture preserves strict cryptographic precedence, keeps original received bytes untouched, surfaces conflicts transparently, and never converts statistical heuristics into fabricated authorship percentages.

## 1. The 4-Layer Detection Stack

| Layer       | ID                      | What It Checks                                                                                                                                                                                                                                                                                                              | Execution Boundary                                                                                     |
| ----------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| **Layer 1** | `provenance-watermarks` | Offline C2PA Content Credentials (`@contentauth/c2pa-web` WASM + embedded ingredient chain traversal), optional consented authoritative vendor APIs (e.g. OpenAI C2PA + SynthID), and local client-side open/stealth watermark decoders (`sd-dwtdct` Haar DWT+DCT, `stealth_pnginfo` / `stealth_pngcomp` / `stealth_rgb*`). | Browser worker (zero network by default; remote providers strictly opt-in per scan).                   |
| **Layer 2** | `metadata-container`    | Bounded EXIF, XMP, IPTC DigitalSourceType, JPEG IPTC IIM (`APP13`), PNG text chunks (A1111, ComfyUI graph, NovelAI, InvokeAI, SwarmUI, Midjourney Job ID), and JPEG DQT quantization table / encoder fingerprinting.                                                                                                        | Browser worker (strict prompt, GPS, and XSS redaction).                                                |
| **Layer 3** | `pixel-forensics`       | Error Level Analysis (ELA) splice map, 3×3 high-pass / SRM noise-residual variance map, 2D Radix-2 FFT periodic spectrum & rolloff analysis, and Bayer CFA demosaicing periodicity check.                                                                                                                                   | Dedicated browser worker on a decoded copy; original received bytes remain immutable.                  |
| **Layer 4** | `visual-model`          | Opt-in in-browser ONNX neural visual detector (WebGPU with automatic WASM fallback), exact PIL-parity separable resampling, and empirically calibrated abstention thresholds.                                                                                                                                               | Dedicated browser worker; weights download only after explicit user click ("Run Deep Visual AI Scan"). |

## 2. Multi-Layer Signal Fusion (`src/domain/signalFusion.ts`)

`fuseDetectionSignals(input)` is a pure function over structured outputs from all 4 layers (`outcomes`, `watermarks`, `jpegFingerprint`, `pixelMetrics`, `visualResult`, plus explicit optional layer error strings). It outputs a `SignalFusionSummary` containing:

- A top-level `tier`, `title`, `subtitle`, `strengthLabel`, and `caveat`.
- An ordered 4-element `layers` array (`provenance-watermarks`, `metadata-container`, `pixel-forensics`, `visual-model`), each carrying an explicit `status` (`ai-verified`, `ai-clue`, `authentic-signal`, `anomaly`, `clean`, `not-run`, `inconclusive`, or `error`), accessible `badge`, plain-English `summary`, `details[]`, and layer-specific `caveat`.

### Precedence & Tier Rules (Evaluated in Strict Order)

1. **Direct Cryptographic Conflict (`conflicting`)**: Trusted camera capture C2PA coexisting with trusted C2PA AI generation or an authoritative vendor AI watermark. Both records are surfaced without guessing.
2. **Authoritative / Verified AI Provenance (`verified-ai`)**: Trusted C2PA AI generation, AI edit, or AI source ingredient, OR an authoritative vendor watermark. Scope is preserved accurately (AI edit / AI ingredient never claims full-image AI generation; camera capture + AI edit reports verified AI editing on a camera photo).
3. **Camera Capture vs. Non-Cryptographic Conflict (`conflicting`)**: Trusted camera capture C2PA coexisting with a strong visual AI model signal, notable pixel-forensic splice anomaly, strong open AI watermark, stealth AI parameters, or unsigned AI metadata. Both the verified camera record and the conflicting layer stay visible — neither silently erases the other.
4. **Verified Camera Capture (`verified-camera`)**: Trusted camera capture C2PA with no conflicting signals. Weak/mild heuristic context (such as mild pixel variation or moderate visual score) is displayed on its layer card without overriding cryptographic capture provenance.
5. **Strong Non-Cryptographic AI Signals (`strong-ai-signals`)**: Strong open watermark (`sd-dwtdct` with strong confidence) OR 2+ corroborating independent non-cryptographic AI layers (for example, unsigned AI metadata + visual AI model, or stealth PNG info + visual AI model, or unsigned AI metadata + notable pixel anomaly). Never labeled cryptographically verified.
6. **Possible AI Signals (`possible-ai-signals`)**: A single non-cryptographic AI indicator (unsigned AI metadata alone, single stealth PNG info, moderate open watermark, untrusted C2PA AI claim, strong/moderate visual model clue alone, or notable pixel-forensic anomaly alone). Explicitly names what triggered it and lists unrun layers.
7. **Incomplete / Unverified (`incomplete`)**: Invalid or incomplete C2PA manifests without stronger positive evidence, active/running checks, or layer errors/safety-limit hits when no positive findings exist. Failures never collapse into clean negative results.
8. **No Supported Signals (`no-signals`)**: Completed checks found no AI signals (including clean non-AI edit credentials, non-AI software metadata, routine double JPEG compression, mild pixel variations, or abstaining visual model scores). Always preserves the mandatory negative-result caveat.

## 3. Honesty, Privacy & Security Guarantees

- **Immutable input bytes**: Original received `Blob`/`ArrayBuffer` bytes are hashed and passed unchanged to provenance and metadata analyzers. Preview rendering, ELA re-encoding, and ML resampling always run on derived copies.
- **No cryptographic override**: Pixel forensics and neural visual classifiers can surface corroboration or flag conflicts, but never erase or override a trusted Content Credential.
- **No fabricated authorship probabilities**: The fusion engine and 4-layer UI (`src/app/SignalBreakdown.tsx`) never output claims such as `"99.9% human"` or `"100% authentic"`. Raw neural model scores are labelled as uncalibrated scores alongside measured benchmark recall and non-AI false-positive rates.
- **Mandatory negative caveat**: Every `no-signals` result preserves: _"No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools."_
- **Zero prompt/GPS/XSS leakage**: Prompt-bearing metadata fields and stealth PNG parameters remain redacted; GPS coordinates are never surfaced beyond a boolean privacy indicator; all rendered text is escaped.
- **Accessible by default**: Every layer card and status pill uses color + icon + explicit text (never color alone), honors light and dark design tokens in `src/index.css`, supports keyboard navigation and native `<details>` disclosure, and respects `prefers-reduced-motion`.

## 4. Local QA Tracking Dashboard & Real-World Accuracy Benchmarking

Real-world detection quality is measured locally via `scripts/run-validation-suite.mjs` and visualized in `tools/validation-dashboard/` (**strictly excluded from `dist/`** — verified by 6 automated build-isolation assertions on every run).

### Benchmark Ingestion (`Panel 07 — Real-World AI Detection Leaderboard & Generator Breakdown`)

`scripts/run-validation-suite.mjs` ingests multi-model benchmark snapshots from:

1. `.cache/validation-results/ai-detection-benchmark.json` (primary local run output)
2. `experiments/visual-clues/results/latest-benchmark.json` (committed sanitized fallback)

Expected canonical JSON structure (rates expressed as `0..1` fractions):

```json
{
  "evaluatedAt": "2026-09-20T00:00:00.000Z",
  "corpus": {
    "total": 32,
    "generated": 18,
    "nonGenerated": 14,
    "byGenerator": { "FLUX": 4, "Midjourney": 4, "SD 3.5": 4, "SDXL": 3, "OpenAI": 3 },
    "byNegativeCategory": { "photo": 6, "artwork": 4, "screenshot": 4 }
  },
  "recommendedModelId": "candidate-model-id",
  "models": [
    {
      "id": "candidate-model-id",
      "label": "Candidate Model",
      "repoId": "org/model-onnx",
      "revision": "pinned-commit-sha",
      "license": "apache-2.0",
      "sizeBytes": 42000000,
      "backend": "webgpu / wasm",
      "preprocessing": "pil-bilinear",
      "status": "recommended",
      "overall": {
        "aiRecall": 0.88,
        "nonAiFpr": 0.04,
        "worstSubgroupFpr": 0.1,
        "tprAt5Fpr": 0.83,
        "rocAuc": 0.94,
        "threshold": 0.55,
        "abstentionBand": [0.35, 0.65],
        "loadMs": 1100,
        "medianInferenceMs": 95
      },
      "variants": {
        "original": { "aiRecall": 0.88, "nonAiFpr": 0.04 },
        "jpeg-65": { "aiRecall": 0.81, "nonAiFpr": 0.05 }
      },
      "byGenerator": {
        "FLUX": { "tpr": 0.9, "detected": 9, "total": 10 }
      },
      "byNegativeCategory": {
        "photo": { "fpr": 0.0, "falsePositives": 0, "total": 6 },
        "artwork": { "fpr": 0.1, "falsePositives": 1, "total": 4 },
        "screenshot": { "fpr": 0.0, "falsePositives": 0, "total": 4 }
      }
    }
  ],
  "localDetectors": [
    {
      "id": "sd-dwtdct",
      "label": "SD DwtDct Open Watermark",
      "layer": "Layer 1 · Watermark",
      "recall": 1.0,
      "fpr": 0.0,
      "medianMs": 15,
      "summary": "Haar DWT+DCT round-trip recovery on synthetic test corpus."
    }
  ],
  "limitations": [
    "Measured against the documented local corpus; raw scores are not calibrated probabilities."
  ]
}
```

When no benchmark file exists yet, Panel 07 renders a clear, honest pending state without fabricating any numbers. The moment a benchmark snapshot lands, Panel 07 displays the interactive model comparison leaderboard, per-generator AI detection bar chart (SVG), non-AI false-positive breakdown (Photos, Artwork, Screenshots, Recompressed JPEG-65 with a ≤5% target line), and optional deterministic local watermark/pixel-forensic rates in both live server mode (`pnpm validate:dashboard`) and offline snapshot mode (`.cache/validation-results/dashboard.html`).
