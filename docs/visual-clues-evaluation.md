# In-Browser Neural AI Image Detection: Multi-Model Evaluation

Evaluated on **23 December 2026** (`2026-12-23T02:56:52.345Z`) using real ONNX Runtime Web WASM
execution inside headless Chromium `156.0.8078.4` (`Intel(R) Core(TM) i7-8700T CPU @ 2.40GHz`,
`@huggingface/transformers` 4.3.0 / `onnxruntime-web`, single-threaded WASM, zero external requests
during evaluation).

**Decision: adopt `commfor-lowq-2026-fp16` (`Thermostatic/community-forensics-low-quality-detector-2026-08`,
MIT, 41.8 MiB FP16 ONNX, exact Pillow-parity bicubic preprocessing) as the opt-in Layer 4 in-browser
visual AI detector.** Visual model scores remain a separately labelled heuristic layer — they never
override cryptographic C2PA provenance and never prove human authorship when negative.

## Benchmark Design

- **Frozen corpus ([36 independent public images](visual-clues-evaluation-data.md))**:
  - **18 AI-generated images** across **9 generator families**: FLUX (3), Midjourney (3), OpenAI
    DALL·E 3 / GPT-Image 1.5 (3), Stable Diffusion 3.5 (2), SDXL (2), Stable Diffusion 1.5/base (2),
    Adobe Firefly (1), Google Imagen 3.0 (1), and Ideogram 2.0 (1).
  - **18 non-AI negatives** across **3 hard negative categories**: DSLR/camera/scientific photos
    (11), Metropolitan Museum Open Access historical paintings/woodblocks (4), and purpose-made
    headless browser UI screenshots (3).
- **4 image variants per source**: `original`, `jpeg-65` (JPEG quality 0.65), `resize-128`
  (downscaled to <=128 px longest side), and `center-crop-70` (70% central crop) = **144
  observations per model** across **11 model configurations** (**1,584 real ONNX browser
  inferences** + ensemble evaluation). Transformed variants are correlated derivatives and are never
  counted as independent samples.
- **Exact Pillow-parity preprocessing (`src/analysis/imageResample.ts`)**: pure TypeScript separable
  2-pass `bilinear`, `bicubic` (Keys `a = -0.5`), and `lanczos` (`a = 3`) resampling verified
  against Pillow 13.0.0 (`max_abs_diff <= 1/255`, `100.00%` exact match on `bicubic` 64×48 and
  224×224).
- **Zero-leakage enforcement**: Playwright network interception verified `0` external requests and
  exact original-byte SHA-256 preservation inside the worker for all 36 images.

Sanitized full benchmark JSON is committed at
[`experiments/visual-clues/results/latest-benchmark.json`](../experiments/visual-clues/results/latest-benchmark.json)
and mirrored to `.cache/validation-results/ai-detection-benchmark.json` for Panel 07 of the local
validation dashboard.

## Multi-Model Leaderboard (36 Independent Public Images × 4 Variants)

| Model                                  |         Size | License         | Preprocessing        | Orig ROC-AUC | TPR @ <=5% FPR |  Orig Recall / FPR (@ cal. t) | Worst Sub-FPR |  JPEG-65 AUC (Rec / FPR) |   Resize-128 AUC (Rec / FPR) | Crop-70 AUC | Load ms | Med Inf ms | Status          |
| -------------------------------------- | -----------: | --------------- | -------------------- | -----------: | -------------: | ----------------------------: | ------------: | -----------------------: | ---------------------------: | ----------: | ------: | ---------: | --------------- |
| **`commfor-lowq-2026-fp16`**           | **41.8 MiB** | MIT             | PIL bicubic 440→384  |    **1.000** |     **100.0%** | **100.0% / 0.0%** (`t=0.821`) |      **0.0%** | **0.982** (94% / **0%**) | **0.966** (**78%** / **0%**) |   **1.000** |   2,116 |      1,612 | **Recommended** |
| `commfor-frontier-2026-fp16`           |     41.8 MiB | MIT             | PIL bicubic 440→384  |        1.000 |         100.0% |     100.0% / 0.0% (`t=0.866`) |          0.0% |        0.985 (94% / 11%) |             0.824 (28% / 0%) |       1.000 |   1,881 |      1,612 | Experimental    |
| `ensemble` (0.65 frontier + 0.35 lowq) |     83.5 MiB | MIT             | PIL bicubic 440→384  |        1.000 |         100.0% |     100.0% / 0.0% (`t=0.850`) |          0.0% |         0.985 (94% / 6%) |             0.938 (28% / 0%) |       1.000 |   3,996 |      3,223 | Experimental    |
| `ai-vs-deepfake-q4f16`                 |     47.4 MiB | Apache-2.0      | PIL bilinear 224     |        0.938 |          38.9% |      77.8% / 5.6% (`t=0.795`) |         25.0% |         0.932 (56% / 6%) |             0.883 (50% / 0%) |       0.815 |   1,668 |      1,765 | Experimental    |
| `commfor-vit-fp32`                     |     83.4 MiB | MIT (`LICENSE`) | PIL bicubic 440→384  |        0.907 |          44.4% |      55.6% / 5.6% (`t=0.150`) |          9.1% |         0.830 (44% / 6%) |              0.586 (6% / 6%) |       0.932 |   1,919 |      1,497 | Experimental    |
| `commfor-vit-int8`                     |     22.0 MiB | MIT (`LICENSE`) | PIL bicubic 440→384  |        0.861 |          50.0% |      50.0% / 0.0% (`t=0.546`) |          0.0% |         0.793 (28% / 6%) |              0.469 (6% / 0%) |       0.917 |   1,510 |      1,118 | Experimental    |
| `ai-image-detection-q4f16`             |     47.4 MiB | Apache-2.0      | PIL bilinear 224     |        0.858 |          11.1% |     77.8% / 22.2% (`t=0.950`) |         27.3% |        0.852 (72% / 17%) |            0.833 (67% / 28%) |       0.815 |   1,569 |      1,751 | Experimental    |
| `distilled-q8-canvas` _(old baseline)_ |     14.6 MiB | MIT             | Canvas drawImage 224 |        0.725 |           0.0% |      22.2% / 5.6% (`t=0.544`) |         25.0% |         0.738 (22% / 6%) |            0.707 (28% / 11%) |       0.716 |   1,847 |        214 | Deprecated      |
| `distilled-fp32-pil`                   |     55.7 MiB | MIT             | PIL bilinear 224     |        0.713 |           0.0% |       5.6% / 5.6% (`t=0.566`) |         25.0% |         0.710 (0% / 11%) |            0.698 (17% / 11%) |       0.701 |   2,328 |        323 | Experimental    |
| `distilled-fp16-pil`                   |     27.9 MiB | MIT             | PIL bilinear 224     |        0.713 |           0.0% |       5.6% / 5.6% (`t=0.565`) |         25.0% |         0.710 (6% / 11%) |            0.698 (17% / 11%) |       0.701 |   2,241 |        326 | Experimental    |
| `distilled-q8-pil`                     |     14.6 MiB | MIT             | PIL bilinear 224     |        0.710 |           0.0% |       0.0% / 0.0% (`t=0.810`) |          0.0% |          0.707 (0% / 0%) |              0.701 (0% / 0%) |       0.704 |   1,823 |        210 | Experimental    |
| `deepfake-v2-q4f16`                    |     47.4 MiB | Apache-2.0      | PIL bilinear 224     |        0.500 |           5.6% |      16.7% / 5.6% (`t=0.710`) |         25.0% |         0.509 (11% / 6%) |            0.515 (11% / 11%) |       0.469 |   1,668 |      1,783 | Experimental    |

## Key Empirical Findings

### 1. Why the Old Distilled Baseline Failed (Preprocessing & Quantization Ablation)

Testing `onnx-community/ai-image-detect-distilled-ONNX` across four controlled configurations
(`q8 + canvas`, `q8 + PIL`, `fp16 + PIL`, `fp32 + PIL`) settles the root-cause question:

- **All four variants scored `0.0%` TPR @ <=5% FPR** (`0.710–0.725` ROC-AUC).
- Switching from `OffscreenCanvas.drawImage` to exact Pillow-parity bilinear resampling and upgrading
  from INT8 (`q8`) to FP16 (`27.9 MiB`) or FP32 (`55.7 MiB`) did **not** rescue the distilled
  checkpoint — the underlying small ViT trained on older Midjourney/SD splits lacks separation
  between modern generators and paintings/artwork.
- By contrast, on `buildborderless/CommunityForensics-DeepfakeDet-ViT`, upgrading from INT8
  (`commfor-vit-int8`, `22.0 MiB`) to FP32 (`commfor-vit-fp32`, `83.4 MiB`) lifted original ROC-AUC
  from `0.861` to `0.907` and `resize-128` ROC-AUC from `0.469` to `0.586`, demonstrating that
  quantization error materially impacts higher-capacity forensic ViTs on degraded inputs.

### 2. Why `commfor-lowq-2026-fp16` Wins Over Both `commfor-frontier-2026-fp16` and the Ensemble

Both 41.8 MiB FP16 Community Forensics 2026 models (`Thermostatic/community-forensics-*-2026-08`,
MIT, based on `OwensLab/commfor-model-384`) achieved **1.000 ROC-AUC (18/18 AI recall, 0/18 non-AI
FPR)** on original images, but diverged dramatically under realistic web degradation:

- **JPEG-65 recompression**: `commfor-lowq-2026-fp16` kept **0.0% FPR (0/18)** and **94.4% recall
  (17/18)**, whereas `commfor-frontier-2026-fp16` produced **11.1% FPR (2/18)** (`skimage-hubble` =
  `0.942`, `commons-photo-pontiac-car` = `0.876`).
- **Extreme downscaling (`resize-128`)**: `commfor-lowq-2026-fp16` retained **0.966 ROC-AUC (77.8%
  recall, 0.0% FPR)**, compared to `0.824` ROC-AUC (`27.8%` recall) for `commfor-frontier-2026-fp16`.
- **Single model vs. 2-model ensemble**: Blending `frontier + lowq` doubled download size (`83.5 MiB`)
  and latency (`3.2s`) while _worsening_ JPEG-65 FPR (`6%` vs `0%`) and `resize-128` recall (`28%`
  vs `78%`). Shipping `commfor-lowq-2026-fp16` alone is strictly smaller, faster, and more robust.

### 3. Per-Generator Recall & Per-Category False-Positive Breakdown (Originals)

| Subgroup                            | `commfor-lowq-2026-fp16` | `commfor-frontier-2026-fp16` | `ai-vs-deepfake-q4f16` | `commfor-vit-fp32` | `distilled-q8-canvas` (old) |
| ----------------------------------- | -----------------------: | ---------------------------: | ---------------------: | -----------------: | --------------------------: |
| **FLUX** (3)                        |         **3 / 3 (100%)** |                 3 / 3 (100%) |           3 / 3 (100%) |        2 / 3 (67%) |                 2 / 3 (67%) |
| **Midjourney** (3)                  |         **3 / 3 (100%)** |                 3 / 3 (100%) |           3 / 3 (100%) |       3 / 3 (100%) |                  0 / 3 (0%) |
| **OpenAI DALL·E 3 / GPT-Image** (3) |         **3 / 3 (100%)** |                 3 / 3 (100%) |            2 / 3 (67%) |        1 / 3 (33%) |                 1 / 3 (33%) |
| **Stable Diffusion 3.5** (2)        |         **2 / 2 (100%)** |                 2 / 2 (100%) |            1 / 2 (50%) |         0 / 2 (0%) |                 1 / 2 (50%) |
| **SDXL** (2)                        |         **2 / 2 (100%)** |                 2 / 2 (100%) |            1 / 2 (50%) |       2 / 2 (100%) |                  0 / 2 (0%) |
| **Stable Diffusion 1.5** (2)        |         **2 / 2 (100%)** |                 2 / 2 (100%) |           2 / 2 (100%) |       2 / 2 (100%) |                  0 / 2 (0%) |
| **Adobe Firefly** (1)               |         **1 / 1 (100%)** |                 1 / 1 (100%) |           1 / 1 (100%) |         0 / 1 (0%) |                  0 / 1 (0%) |
| **Imagen 3.0** (1)                  |         **1 / 1 (100%)** |                 1 / 1 (100%) |           1 / 1 (100%) |         0 / 1 (0%) |                  0 / 1 (0%) |
| **Ideogram 2.0** (1)                |         **1 / 1 (100%)** |                 1 / 1 (100%) |             0 / 1 (0%) |         0 / 1 (0%) |                  0 / 1 (0%) |
| _Non-AI Photos FPR_ (11)            |          **0 / 11 (0%)** |                  0 / 11 (0%) |            0 / 11 (0%) |        1 / 11 (9%) |                 0 / 11 (0%) |
| _Non-AI Artwork FPR_ (4)            |           **0 / 4 (0%)** |                   0 / 4 (0%) |            1 / 4 (25%) |         0 / 4 (0%) |                 1 / 4 (25%) |
| _Non-AI Screenshots FPR_ (3)        |           **0 / 3 (0%)** |                   0 / 3 (0%) |             0 / 3 (0%) |         0 / 3 (0%) |                  0 / 3 (0%) |

## Calibrated Operating Thresholds & Abstention Band (`commfor-lowq-2026-fp16`)

Observed Platt-calibrated score ranges (`sigmoid(0.6352260751077209 * x - 0.2643220522904507)`):

- **Original AI (18)**: `0.929 – 1.000` (median `0.999`)
- **Original Non-AI (18)**: `0.006 – 0.714` (median `0.074`, p90 `0.494`)
- **All 72 Non-AI observations (original + JPEG-65 + resize-128 + crop-70)**: maximum score was
  **`0.757`** (`commons-photo-pontiac-car` at JPEG-65).

Production qualitative verdict bands configured in `src/analysis/visualModel.ts`:

| Score Band     | Verdict               | Intended Meaning                                                                                             |
| -------------- | --------------------- | ------------------------------------------------------------------------------------------------------------ |
| `<= 0.35`      | `no-strong-ai-visual` | No strong visual AI pattern observed (preserves negative-result caveat)                                      |
| `(0.35, 0.78)` | `inconclusive`        | **Calibrated abstention band** — absorbs hard non-AI outliers (`0.44–0.76`) and degraded ambiguous inputs    |
| `[0.78, 0.85)` | `moderate-ai-visual`  | Moderate visual AI pattern — above all 72 measured non-AI variants (`max = 0.757`)                           |
| `>= 0.85`      | `strong-ai-visual`    | Strong visual AI pattern — captures 18/18 original AI, 17/18 JPEG-65 AI, 17/18 crop-70 AI at 0/72 non-AI FPR |

## Runtime Architecture, Licensing & Limitations

- **Pinned artifact**: `Thermostatic/community-forensics-low-quality-detector-2026-08`, revision
  `6fca3e7f4365363ee5c0fdb1a17d73917d54413d`, file `community_forensics_low_quality_fp16.onnx`
  (`43,778,110` bytes, SHA-256 `88ca8e90e5ab33e6e13887124614e14ba96d7c8cc9ecb21505b63cdc6549ff17`).
- **License provenance**: Declared `MIT` in repository YAML metadata and `config.json`, fine-tuned
  from MIT-licensed `OwensLab/commfor-model-384`; note the upstream repository does not include a
  separate standalone `LICENSE` text file. Attribution is preserved in `src/analysis/visualModel.ts`.
- **Browser execution (`src/analysis/visualModel.worker.ts`)**:
  - Opt-in only: zero network requests and zero ML bundle loading until the user clicks **Run Deep
    Visual AI Scan (local in browser)**.
  - WebGPU auto-detection with automatic WebAssembly fallback.
  - Same-origin `/models/<slug>/` first, pinned Hugging Face Hub revision fallback, real-time
    `ReadableStream` download progress, mandatory SHA-256 verification prior to ONNX Runtime load,
    and Cache API (`slop-check-visual-models-v1`) persistence for instant subsequent scans.
  - Exact original image bytes are never modified or uploaded; preprocessing runs on an isolated
    decoded RGBA buffer via `src/analysis/imageResample.ts`.
- **Honest limitations**:
  - 36 independent public images do not constitute a population-level false-positive guarantee;
    confidence intervals at `n = 18` per class remain wide.
  - Severe downscaling (128px), multi-hop social-media re-encoding, small localized AI inpainting or
    compositing, and future unseen generator architectures can evade whole-image classifiers.
  - Heavy camera post-processing, digital painting, and unusual compression pipelines can still
    produce false positives outside this corpus.
  - Latency (~1.6s WASM CPU on desktop i7-8700T) has not yet been measured on low-end mobile phones;
    WebGPU acceleration is automatically used where supported.
