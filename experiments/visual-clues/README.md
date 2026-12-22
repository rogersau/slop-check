# Local visual-clues experiment

This is a working browser prototype and evaluation harness, authorized on 19 September 2026.
It is separate from the public app. Its model does not supply provenance, verify a watermark,
establish human authorship, or change the site's existing findings.

**Pilot decision: keep experimental.** The selected model missed all six generated originals
at its ordinary class cutoff and flagged the historical painting. All 48 observations per browser
were inconclusive under the prototype's cautious bands. Read the
[measured results and limitations](../../docs/visual-clues-evaluation.md) before interpreting it.

## Run locally

```sh
pnpm install --frozen-lockfile
pnpm visual:prepare
pnpm visual:dev
```

Open **http://127.0.0.1:4176**. Choose one JPEG, PNG or WebP and press **Run local visual check**.
The page supports cancellation and fails without a verdict if loading or inference fails.
Images are limited to 10 MiB and 12 megapixels before decoding. It uses one WASM CPU thread in a
dedicated browser worker; a 60-second deadline terminates stalled work. Idle model reuse avoids
loading the weights for each image. Navigating away disposes the worker.

`visual:prepare` downloads three model files from one pinned Hugging Face revision and checks
their exact lengths and SHA-256 hashes. It copies the matching ONNX runtime from the pinned npm
dependency. The cache lives in ignored `.cache/visual-clues-model/`; no weights or images are
committed or added to the main app's build. The Node inference and protobuf postinstall scripts
are explicitly disabled because the experiment runs in a browser.

The weights are **15,258,532 bytes**. This runtime's WASM adds **28,352,885 bytes**, plus a 46,851-byte
loader, JavaScript and small config files. Model size alone is not the total first-use download.
This experiment has not optimized that download for mobile use.

## Interpretation and privacy

- The model's `fake` score is a softmax class score, not a calibrated probability of AI authorship.
- The illustrative bands are fixed before evaluation: at least 0.9 gives a visual clue, at most
  0.1 gives no strong clue, and values between them are inconclusive. None proves authenticity.
- Original bytes are hashed and retained as the input source. A separate RGB view is resized by
  the model processor. It never becomes a Content Credentials, metadata or provider input.
- The browser requests only local model/runtime assets. Remote model loading and cross-origin
  storage are disabled; the evaluation server's CSP limits connections to its own origin.
- No user images, filenames or scan history are stored. Benchmark images and results are local
  development fixtures, separate from user input.
- The model metadata declares MIT; the upstream repositories lack a standalone license file.
  Source and attribution details are recorded in [the research note](../../docs/visual-clues-model-research.md).
- The browser processor uses canvas resizing, so Python/Pillow numerical parity is unproven.

## Verification and evaluation

With prepared assets:

```sh
pnpm exec playwright install chromium firefox # once, for the automated browser checks
pnpm test:visual
pnpm test
pnpm lint
pnpm typecheck
```

The focused suite runs real inference in Chromium and Firefox. It verifies lazy loading,
original-byte hashes, model reuse, same-origin-only requests, cancellation, failure/retry,
pre-decode size/type rejection and a narrow layout. It does not treat the procedural test fixture
as an AI-generation ground-truth example. Linux WebKit was also exercised with the isolated
runtime documented in [browser compatibility](../../docs/browser-compatibility.md):

```sh
pnpm exec playwright test --config playwright.visual.config.ts --project=webkit
```

Run `pnpm visual:data` to prepare the [source-documented corpus](../../docs/visual-clues-evaluation-data.md)
in `.cache/visual-clues-eval/manifest.json`, then keep
`visual:dev` running and run:

```sh
pnpm visual:benchmark
pnpm visual:benchmark firefox
```

The benchmark rechecks model and input hashes, runs original images plus JPEG quality 0.65,
128-pixel resizing and a 70% centre crop, and records errors rather than treating them as negatives.
It blocks external requests and uploads. Results go to ignored `.cache/visual-clues-results/`.
The variants are correlated and do not increase the number of independent source images.

This small selected corpus is a pilot, not an accuracy guarantee, calibration exercise or release
approval. New generators, partial edits, diverse artwork and physical mobile devices need broader
evaluation before any public feature is enabled.
