# Browser visual-clues pilot: keep experimental

Evaluated on 19 September 2026. **The browser integration works, but this candidate has not
earned a place in the public checker.** The selected q8 artifact missed all six source-described
generated originals at its ordinary two-class cutoff and flagged a historical painting. The
prototype's more cautious, preselected result bands returned inconclusive for every example.

This is a decision about the tested artifact and browser pipeline on a small selected corpus,
not a general accuracy estimate or a conclusion about all small models. No public feature was
enabled, and no classifier output changes the main site's provenance findings.

## What ran

- Model: `onnx-community/ai-image-detect-distilled-ONNX`, revision
  `7f067e23521eeb6d6525221af82c613fb746aaff`, q8 weights. Exact sizes and hashes are in the
  [model manifest](../experiments/visual-clues/model.json).
- Runtime: Transformers.js 4.3.0, ONNX Runtime Web, WASM CPU, one thread in a browser worker.
  The pinned processor rescales RGB bytes by 1/255 and normalizes with mean/std 0.5 before
  inference. Browser canvas resizing is not verified against Python/Pillow preprocessing.
- Browsers: Chromium 153.0.8010.12 and Firefox 155.0, headless Linux, Intel Core i7-8700T.
  This is not a physical phone or retail Safari performance test.
- Data: [12 source-documented images](visual-clues-evaluation-data.md): six generated examples,
  four photographs/photographic textures, one historical painting, one browser-rendered chart.
  Source descriptions establish labels; generated status was not inferred from appearance.
- Each source was checked as received, JPEG quality 0.65, resized to at most 128 pixels on its
  longest side, and a central crop retaining 70% of each dimension. These are 48 observations
  per browser, **not 48 independent images**.
- Model/input hashes were checked before evaluation. Original-byte hashes matched in the browser.
  Both runs recorded zero external requests or upload attempts and zero inference errors.

Complete observations, browser versions, timestamps, hashes and request paths are retained in
the [Chromium report](../experiments/visual-clues/results/2026-09-19-chromium.json) and
[Firefox report](../experiments/visual-clues/results/2026-09-19-firefox.json). These contain public
fixture identifiers and measurements; image files stay in the ignored local cache.

## Observed detection behavior

At a `fake` score of at least 0.5, the two-class model selects its `fake` class. This diagnostic
cutoff is not a production threshold and the score is not a calibrated authorship probability.
Chromium and Firefox returned identical scores for all 48 observations in these runs.

| Variant | Generated selected as `fake` | Generated missed | Non-generated selected as `fake` | Non-generated selected as `real` |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 / 6 | 6 / 6 | 1 / 6 | 5 / 6 |
| JPEG quality 0.65 | 0 / 6 | 6 / 6 | 1 / 6 | 5 / 6 |
| Resize to 128 pixels | 0 / 6 | 6 / 6 | 1 / 6 | 5 / 6 |
| Central 70% crop | 1 / 6 | 5 / 6 | 1 / 6 | 5 / 6 |

The Van Gogh painting scored 0.613 as received and 0.408 after cropping. The cropped brick
photograph scored 0.504, crossing the ordinary class cutoff. The Stable Diffusion 1.5 valley
scored 0.485 as received and 0.505 after cropping. These examples illustrate the fragility of
turning a class score close to 0.5 into an authorship verdict.

The prototype uses fixed illustrative bands selected before evaluation: at least 0.9 for a
visual clue, at most 0.1 for no strong clue, and inconclusive in between. **All 48 observations
were inconclusive in each browser.** We did not change those bands to improve these results.
No strong-clue false positives on this tiny set does not establish a safe false-positive rate;
the same bands provided no decisive results at all.

## Observed cost and responsiveness

| Measurement | Chromium | Firefox |
| --- | ---: | ---: |
| First model initialization, served from loopback | 1,109 ms | 622 ms |
| Median original-image decode/preprocess/inference | 201 ms | 225 ms |
| Median JPEG variant | 211 ms | 222 ms |
| Median resized variant | 182 ms | 206 ms |
| Median crop variant | 203 ms | 219 ms |

Each timing comes from one local run. Initialization includes local asset loading; it does not
measure downloading over a user's internet connection. Later checks reused the initialized
model. Inference timing includes decoding and preprocessing but excludes the separate
original-byte hash step. Medians use the mean of the middle two observations for even groups.

The weights are 15,258,532 bytes. The selected WASM is 28,352,885 bytes, its loader is 46,851 bytes,
and model configs total 1,067 bytes: **43,659,335 bytes before the remaining JavaScript**. File
sizes do not establish compressed transfer size or peak browser memory. The main production
build contains none of these experimental model/runtime assets.

## Validation and remaining questions

The focused browser tests exercise real inference, local-only requests, lazy loading, model
reuse, unchanged original hashes, cancellation, model failure/retry, pre-decode rejection and
320-pixel layout. Procedural test images establish runtime behavior only; they are excluded from
the detection corpus. Commands and the repeatable setup are in the
[experiment README](../experiments/visual-clues/README.md).

Recorded checks after implementation:

| Command | Result |
| --- | --- |
| `pnpm visual:prepare` | Pinned model files verified; matching local runtime prepared |
| `pnpm visual:data` | All 12 cached files verified; screenshot also independently reproduced with the same hash |
| `pnpm visual:benchmark` | Chromium: 48 observations, zero inference errors |
| `pnpm visual:benchmark firefox` | Firefox: 48 observations, zero inference errors |
| `pnpm test:visual` | 6 / 6 browser tests passed across Chromium and Firefox |
| `pnpm exec playwright test --config playwright.visual.config.ts --project=webkit` | 3 / 3 passed with the isolated Linux WebKit runtime described in [browser compatibility](browser-compatibility.md) |
| `pnpm typecheck` and `pnpm lint` | Passed |
| `pnpm test` | 173 / 173 tests passed across 17 files |
| `pnpm test:preview` | Main production build and 1 / 1 preview smoke test passed |
| `git diff --check` | Passed |

The production output was inspected for experimental model/runtime files and `.dev.vars`;
none were present. No public deployment or provider activation was performed.

The corpus is small and deliberately selected, with generated samples biased toward scenes
and sourced from Commons. Some source files were resized or otherwise processed before this
evaluation. Training overlap is unknown. This pilot does not isolate quantization, conversion
or preprocessing effects from model quality. A reference-processor/full-precision comparison
would be needed before attributing all failures to the underlying trained checkpoint.

A source review found the intended q8 file selection, RGB-to-CHW preprocessing, rescaling,
normalization, softmax and `fake`/`real` label mapping aligned with the pinned configuration.
That rules out an obvious class reversal; it is not numerical parity evidence.

Public use would need a better-performing candidate or a demonstrated correction, a larger
held-out corpus covering current generators, ordinary photographs, artwork, screenshots,
partial edits and common transformations, justified result bands, and physical mobile testing.
The current benchmark provides a repeatable way to compare candidates; it does not calibrate
confidence or establish universal AI-detection coverage.
