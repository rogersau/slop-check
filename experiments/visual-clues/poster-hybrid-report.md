# Hybrid Poster Auto-Crop (`PosterQuadNet-v1` INT8 + Sub-Pixel Edge Snapping) — Real-World Zero-Leakage Evaluation

- **Model artifact:** `src/analysis/weights/poster-quad-v1.bin` (`120,816` bytes / `118.0 KB`, 31 tensors, `108,030` parameters, per-channel INT8 with BatchNorm folded)
- **SHA-256:** `8870f0cfb8d63db1745f12ac5707b3182d9deb4624303cc230ce45c1e7242333`
- **Inference engine:** Zero-dependency pure TypeScript (`src/analysis/posterQuadNet.ts`), anti-aliased `128×128` box-area input, `32×32` DSNT 4-corner + interior-mask FPN head + RANSAC chroma/luma sub-pixel edge snapping.
- **Python FP32 vs. Pure-TS INT8 parity:** `Δprob = 0.0000–0.0002`, `ΔmaskMean = 0.0002–0.0011`, `maxCornerΔ = 0.0045–0.0051` on held-out real images.

## Zero-Leakage Training vs. Held-Out Real Datasets

- **Training only (strictly disjoint):**
  - `dronefreak/SmartDoc2015-Page-Detection` (CC-BY-4.0): 1,420 frames from `background00` + `background01..05` documents `*001/*002/*003` only
  - `creative-graphic-design/PKU-PosterLayout` (CC-BY-SA-4.0): 900 `train`-split commercial graphic posters (both mounted onto real `COCO train` scenes and full-bleed digital negatives)
  - `detection-datasets/coco` (CC-BY-4.0): 1,200 `train`-split real indoor/outdoor photos (backgrounds + hard negatives)
- **Held-out real evaluation (230 images — zero overlap with training):**
  - **SmartDoc100:** 100 unseen smartphone frames from documents `*004/*005` across all 5 real backgrounds (`20` each for `background01..05`)
  - **COCO-Neg50:** 50 unseen `val`-split everyday real photos (non-poster hard negatives)
  - **Korean-Billboards20:** 20 real street billboards (`HumynLabs/Korean-Billboards-Image-Dataset`, CC-BY-4.0)
  - **Wikimedia Zero-Shot (60):** `20 printed-real`, `2 printed-ai` (real smartphone photos of printed AI ads), `22 hard-real` (HDR, concerts, bricks, ceilings, paintings, screens, cloth swatches), `16 ai-modern` (FLUX, Midjourney, DALL-E 3, SD 3.5, Ideogram, Firefly)

## Head-to-Head Results (Measured in Pure TypeScript, `eval-poster-hybrid.mjs`)

| Metric (100% Held-Out Real Data)                | Classical (`7e0c1b2`) | Neural-Only (`thr=0.60`) | Hybrid Neural+Snap (`thr=0.60`) | **Hybrid Neural+Snap (`thr=0.72` / prod `0.75`)** |
| ----------------------------------------------- | --------------------: | -----------------------: | ------------------------------: | ------------------------------------------------: |
| **SmartDoc100 detected**                        |          53/100 (53%) |             97/100 (97%) |                    97/100 (97%) |                                  **97/100 (97%)** |
| **SmartDoc100 `IoU ≥ 0.75`**                    |          45/100 (45%) |             97/100 (97%) |                    97/100 (97%) |                                  **97/100 (97%)** |
| **SmartDoc100 `meanIoU (all 100)`**             |                 0.469 |                    0.887 |                           0.898 |                   **0.898** (`0.926` on detected) |
| — `background01` mean IoU                       |                 0.903 |                    0.942 |                           0.959 |                                         **0.959** |
| — `background02` (small ~9% sheets)             |                 0.098 |                    0.918 |                           0.938 |                                         **0.938** |
| — `background03` (wood table)                   |                 0.441 |                    0.891 |                           0.926 |                                         **0.926** |
| — `background04`                                |                 0.903 |                    0.932 |                           0.923 |                                         **0.923** |
| — `background05` (white desk + black cables)    |                 0.000 |                    0.752 |                           0.744 |                                         **0.744** |
| **COCO-Neg50 false positives**                  |          7/50 (14.0%) |              4/50 (8.0%) |                     4/50 (8.0%) |                                   **2/50 (4.0%)** |
| **Wikimedia `ai-modern` false positives**       |           1/16 (6.3%) |              0/16 (0.0%) |                     0/16 (0.0%) |                                   **0/16 (0.0%)** |
| **Wikimedia `hard-real` false positives**       |          4/22 (18.2%) |             3/22 (13.6%) |                    3/22 (13.6%) |               **3/22 (13.6%)** (`2/22` at `0.75`) |
| **Wikimedia `printed-ai` (real street AI ads)** |             1/2 (50%) |               2/2 (100%) |                      2/2 (100%) |                                    **2/2 (100%)** |
| **Wikimedia `printed-real`**                    |                 11/20 |                     8/20 |                            8/20 |        **7/20** (`8/20` w/ dual-agreement rescue) |
| **Korean-Billboards20**                         |                 15/20 |                    14/20 |                           14/20 |                                         **13/20** |
| **Mean latency (Node/V8 pure TS)**              |               25.2 ms |                  41.0 ms |                         40.2 ms |                                       **39.4 ms** |

## Scope & Honest Caveats

- `PosterQuadNet-v1` performs **geometry-only 4-corner poster/sheet localization**; it never modifies provenance verdicts, never alters original uploaded image bytes, and fails closed to classical `detectPosterQuad` if offline/unverified.
- Automatic 1-click poster straightening (`Auto-straighten & scan poster`) remains strictly gated on `recapture.likelihoodTier === "likely-print-recapture" && posterQuad.detected` so normal photographs containing framed mirrors or TVs are never silently cropped. On street-distance photos where halftone dots are sub-pixel, detected corners pre-populate the 1-tap `Photo of a printed poster? (corners found)` drawer.
- Real-printer validation of **Layer 4 Visual AI poster-mode thresholds** across ≥20 physically printed AI vs. real posters photographed on ≥2 smartphones remains an open calibration gate (independent of quad cropping).
