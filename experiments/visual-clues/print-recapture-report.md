# Print-and-Recapture (Analog-Hole) Visual AI Benchmark Report

- **Evaluated at:** 2026-12-24T01:14:03.780Z
- **Runtime:** Node v24.18.0; onnxruntime-node (CPU, exact production Pillow-parity src/analysis/imageResample.ts + src/analysis/visualModel.ts); sharp libjpeg Q80 4:2:0
- **Hardware:** Intel(R) Core(TM) i7-8700T CPU @ 2.40GHz (linux, ORT threads=8)
- **Corpus:** 36 SHA-256-verified public images (18 AI across 9 generator families; 18 non-AI: 11 photos, 4 historical artworks, 3 UI/editorial screenshots).
- **Experimental fairness:** Strict **matched-pair design** — AI sample $k$ and Non-AI sample $k$ ($k \in [0,17]$) pass through the **exact same** physical print gamut, CMYK halftone pitch/angles, lighting/sheen, 3D keystone tilt (12°–22°), textured wall/table background, camera defocus blur, CMOS sensor grain, and real JPEG Q80 (4:2:0) re-encoding. Zero synthetic-artifact class shortcuts.
- **Preprocessing parity:** Exact production Pillow-parity separable resampling (`src/analysis/imageResample.ts`) and logit calibration (`src/analysis/visualModel.ts`).

## Executive Summary & Honest Recommendations

### What Empirically Survived vs. What Failed

1. **Active browser model (`commfor-lowq-2026-fp16`, 41.8 MiB) retains strong ranking across the analog hole, BUT digital thresholds (`0.78 / 0.85`) suffer severe false-positive drift:**
   - Digital originals: **AUC 1.0000**, @0.78 **100.0% recall / 0.0% FPR**, Non-AI median **0.056**.
   - Raw analog-hole photo (Cond A): **AUC 0.9444**, Non-AI median shifts up to **0.212**, @0.78 FPR jumps to **16.7%** (3/18). At strict 0% FPR (0/18, strict ≤5%), recall is **44.4%** (vs **83.3%** at ≤5.6% FPR / ≤1/18).
   - Straightened without de-screening (Cond B): **AUC 0.9414**, straightening makes halftone dots sharper & more uniform, pushing Non-AI median up to **0.394** and @0.78 FPR to **22.2%** (4/18, including **25.0%** historical artwork FPR). At strict 0% FPR (0/18), recall is **77.8%** (t=0.991); at ≤5.6% FPR (≤1/18), recall is **83.3%** (t=0.968).
   - **Rectified + Selective 2D FFT Notch (Cond C1 — best overall AUC & median separation):** **AUC 0.9475** (Natural-Poster AUC **0.9519**), **TPR @ ≤5.6% FPR (≤1/18) = 88.9%** (t=0.965). Non-AI median drops from **0.394 → 0.111** (photos 0.329 → 0.057, artwork 0.066 → 0.036, artwork FPR@0.78 **25.0% → 0.0%**). *Honest trade-off at strict 0% FPR (0/18, strict ≤5%):* Cond C1 recall is **61.1%** (below Cond B's **77.8%**) because the single repeating-brick outlier `skimage-brick` rises slightly from `0.987 → 0.993` after FFT notching.
   - **FM / Stochastic inkjet prints (no AM rosettes):** Rectified **AUC 0.9630** (Natural-Poster AUC **0.9704**), Non-AI median **0.051**, holding **83.3%** recall at BOTH strict 0% FPR (0/18) and ≤5.6% FPR (≤1/18) — confirming `commfor-lowq-2026-fp16` holds up on inkjet/giclée posters too.
2. **Selective 2D FFT Notch beats Blanket Gaussian Blur (Cond C2):** Blanket blur (`σ=0.9`) drops AUC from **0.9475 → 0.9167** and leaves Non-AI median higher (0.253 vs 0.111).
3. **DO NOT ship blind 5-crop multi-crop averaging (Cond D / E):** Zooming 1.56× into interior quadrants magnifies halftone dots and CMOS grain relative to ViT 16×16 patches while losing global scene context — AUC drops **0.9414 → 0.8920** and **TPR @ ≤5.6% FPR (≤1/18) collapses 83.3% → 38.9%** (strict 0% FPR: **77.8% → 38.9%**, 5× slower for worse accuracy!).
4. **CRITICAL UX FINDING — Crisp Vector Poster Typography & Borders Cause 50.0% FPR Unless Cropped to the Artwork:**
   - On full rectified exhibition posters containing identical borders + crisp vector text (`cond-poster-rectified`), Non-AI median explodes to **0.805** and **9/18 (50.0%)** of real printed posters trigger Strong AI (≥0.85)! Even at `t = 0.965`, uncropped full-sheet posters still incur **5/18 (27.8%)** FPR [4/11 photo, 1/4 artwork].
   - Cropping tightly onto the inner artwork (`cond-poster-artwork-crop`) cuts Non-AI median **0.805 → 0.498** and @0.85 FPR **50.0% → 16.7%** (Natural-Poster AUC **0.9556**). Adding selective FFT notch (`cond-poster-artwork-fft`) drops Non-AI median all the way down to **0.083** (0/4 artwork FPs; strict 0% FPR recall **55.6%**, ≤5.6% FPR recall **77.8%**).
   - **Product implication:** The 4-corner Straighten UI must explicitly instruct users to drag corners around **the artwork area (excluding text/borders)** when possible.
5. **De-screening Implementation Parity Note (Phase 2 Integration Requirement):**
   - Cond C1 & `cond-poster-artwork-fft` evaluated this script's inline 256×256 WOLA selective FFT notch filter (**no** chroma Gaussian blur and **no** planar illumination flattening), NOT `src/analysis/perspectiveRectify.ts`'s `descreenHalftone()` (128×128 COLA; default `method="auto"` adds `sigma=0.65` chroma blur and `flattenIllumination=true`). Because Cond C2 showed Gaussian blur + illumination flattening hurt `commfor-lowq-2026-fp16` (`AUC 0.9475 → 0.9167`), Phase 2 should call `descreenHalftone(rectified, { method: "fft-notch", flattenIllumination: false })` and run a direct parity check against `perspectiveRectify.ts` once both branches merge.
6. **Cross-Architecture & Ensemble Findings:**
   - **Keep single-model `commfor-lowq-2026-fp16` (41.8 MiB) as browser default.** Best browser-sized ensemble (`0.70× commfor-lowq + 0.30× ai-vs-deepfake`, 89.2 MiB) adds only ~+0.9 AUC pts (Cond C1 **0.9475 → 0.9568**) while doubling download size (+47.4 MiB).
   - **Generic SigLIP2 without low-quality augmentation (`siglip-ai-vs-human-fp32`, 327.5 MiB) collapses on prints:** Cond B AUC drops to **0.7315** (TPR @ ≤5.6% FPR **22.2%**, strict 0% FPR **22.2%**) as Non-AI median explodes from **0.001 → 0.998**.
   - **SwinV2 (`swinv2-ai-detector-uint8`, 189.7 MiB, non-browser ref) is surprisingly resistant to print FP drift:** Cond C1 AUC **0.9722**, FM Rectified AUC **0.9784**, Non-AI median **0.0001** (0/18 FPR @0.50). Its 50/50 reference blend with `commfor-lowq-2026-fp16` hits **Cond B AUC 0.9877** and **Cond C1 AUC 0.9846 / 94.4% TPR @ ≤5.6% FPR** (strict 0% FPR **88.9%**) — too large at 189.7 MiB UINT8 for default browser delivery today, but a strong Phase 3 quantization lead.
   - **Heavy dual-backbone `siglip2-dinov2-int8` (761.0 MiB MIT, `kilianssl/ai-picture-detector`):** Verified runnable on `onnxruntime-node` (~4.9–5.3 s/image on 12-thread desktop CPU; smoke check on Cond A raw scored AI `midjourney-galaxy-pool` = `0.9945`, real `coffee` = `0.7021`). Excluded from the 144-image sweep to avoid stalling Phase 2; completely impractical for browser delivery (~18× payload budget), reproducible via `--models=siglip2-dinov2-int8`.

### Verdict: Separate Printed-Poster Score Band (Provisional GO — Gated on Physical Print Validation)

Reusing digital thresholds (`0.78 / 0.85`) on photographed prints causes **16.7%–50.0% FPR**. When Print/Poster Mode is active (rectified artwork + selective FFT notch when halftone is detected), use a **stricter printed-poster score band** with a wider abstention zone (all counts below computed directly from `rowsByModel`):

- **`noStrongMax = 0.35`** (unchanged — keeps `<=0.35` clean for most real prints)
- **Abstention / Inconclusive: `0.35 < score < 0.94`** (absorbs print halftone, grain, and border/typography upward drift)
- **`moderateMin = 0.94`:** Cond C1 FFT: 16/18 (88.9%) recall, 2/18 (11.1%) FPR [2/11 photo, 0/4 artwork, 0/3 screenshot]; Poster Artwork+FFT: 14/18 (77.8%) recall, 2/18 (11.1%) FPR [2/11 photo, 0/4 artwork, 0/3 screenshot].
- **`strongMin = 0.965`:**
  - Cond C1 (Rectified + FFT Notch): 16/18 (88.9%) recall, 1/18 (5.6%) FPR [1/11 photo, 0/4 artwork, 0/3 screenshot]
  - Cond B (Rectified, no FFT): 15/18 (83.3%) recall, 1/18 (5.6%) FPR [1/11 photo, 0/4 artwork, 0/3 screenshot]
  - FM/Inkjet Rectified: 15/18 (83.3%) recall, 0/18 (0.0%) FPR [0/11 photo, 0/4 artwork, 0/3 screenshot]
  - Poster Artwork+FFT: 14/18 (77.8%) recall, 1/18 (5.6%) FPR [1/11 photo, 0/4 artwork, 0/3 screenshot]
  - Poster Artwork Crop (no FFT): 14/18 (77.8%) recall, 1/18 (5.6%) FPR [0/11 photo, 0/4 artwork, 1/3 screenshot] *(1 screenshot FP: `browser-chart` = 0.973)*
  - *Contrast — Uncropped Poster Full Sheet (+Vector Text):* 16/18 (88.9%) recall, 5/18 (27.8%) FPR [4/11 photo, 1/4 artwork, 0/3 screenshot] *(proving artwork-interior framing is mandatory)*
- **Mandatory Release Gate:** These thresholds are empirically calibrated on synthetic print-and-recapture only. Before shipping publicly as calibrated poster bands, validate on **>=20 real physical printed posters (10 AI + 10 real photos/human graphic posters) photographed across >=2 real smartphones**.

## 1. Active Production Model (`commfor-lowq-2026-fp16`) Across All Conditions

Active production thresholds: `noStrongMax = 0.35`, `moderateMin = 0.78`, `strongMin = 0.85`. On `N = 18` non-AI samples, strict `≤5%` FPR requires `0/18 (0.0%)` FP (`TPR @ 0% FPR`), while `1/18` FP equals `5.56%` (`TPR @ ≤5.6% FPR`); both operating points are shown side-by-side.

| Condition | ROC-AUC (95% CI) | Natural-Poster AUC (No Screenshots) | TPR @ 0% FPR (0/18, strict ≤5%) | TPR @ ≤5.6% FPR (≤1/18) | @0.78 Recall / FPR | @0.85 Recall / FPR | @0.50 Recall / FPR | Artwork FPR @0.78 | AI Median [p10–p90] | Non-AI Median [p10–p90] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline: Digital Original** | **1.0000** (1.000–1.000) | 1.0000 | 100.0% (t=0.824) | 100.0% (t=0.824) | 100.0% / 0.0% | 100.0% / 0.0% | 100.0% / 5.6% | 0.0% | 0.999 [0.98–1.00] | 0.056 [0.01–0.46] |
| **Cond A: Raw Analog-Hole Photo** | **0.9444** (0.852–1.000) | 0.9444 | 44.4% (t=0.997) | 83.3% (t=0.941) | 94.4% / 16.7% | 94.4% / 16.7% | 94.4% / 33.3% | 0.0% | 0.996 [0.93–1.00] | 0.212 [0.02–0.88] |
| **Cond B: Perspective-Rectified Poster** | **0.9414** (0.849–1.000) | 0.9444 | 77.8% (t=0.991) | 83.3% (t=0.968) | 88.9% / 22.2% | 88.9% / 22.2% | 94.4% / 44.4% | 25.0% | 0.997 [0.89–1.00] | 0.394 [0.01–0.95] |
| **Cond C1: Rectified + Selective 2D FFT Notch** | **0.9475** (0.864–1.000) | 0.9519 | 61.1% (t=0.994) | 88.9% (t=0.965) | 88.9% / 22.2% | 88.9% / 16.7% | 94.4% / 33.3% | 0.0% | 0.995 [0.91–1.00] | 0.111 [0.01–0.93] |
| **Cond C2: Rectified + Gaussian Blur (σ=0.9) + Light Flatten** | **0.9167** (0.806–0.997) | 0.9222 | 55.6% (t=0.997) | 83.3% (t=0.965) | 88.9% / 16.7% | 83.3% / 11.1% | 88.9% / 38.9% | 0.0% | 0.998 [0.65–1.00] | 0.253 [0.01–0.85] |
| **Cond C3: Rectified + Lanczos-3 AA Downscale (480px)** | **0.9352** (0.836–1.000) | 0.9444 | 77.8% (t=0.991) | 83.3% (t=0.965) | 88.9% / 27.8% | 83.3% / 11.1% | 94.4% / 38.9% | 25.0% | 0.997 [0.77–1.00] | 0.309 [0.01–0.86] |
| **Cond D: Multi-Crop Rectified (5-Crop Mean)** | **0.8920** (0.772–0.982) | 0.9148 | 38.9% (t=0.952) | 38.9% (t=0.952) | 83.3% / 16.7% | 61.1% / 11.1% | 94.4% / 50.0% | 0.0% | 0.883 [0.74–0.99] | 0.525 [0.02–0.83] |
| **Cond D (Logit): Multi-Crop Rectified (5-Crop Logit Mean)** | **0.9043** (0.796–0.982) | 0.9185 | 55.6% (t=0.954) | 61.1% (t=0.941) | 88.9% / 27.8% | 83.3% / 11.1% | 94.4% / 50.0% | 0.0% | 0.961 [0.77–1.00] | 0.532 [0.01–0.87] |
| **Cond D (Max): Multi-Crop Rectified (5-Crop Max)** | **0.9259** (0.833–0.994) | 0.9222 | 77.8% (t=0.991) | 77.8% (t=0.991) | 100.0% / 50.0% | 100.0% / 44.4% | 100.0% / 77.8% | 25.0% | 0.998 [0.93–1.00] | 0.773 [0.07–0.98] |
| **Cond E: Rectified + FFT Notch + 5-Crop Mean** | **0.8426** (0.682–0.960) | 0.8667 | 22.2% (t=0.986) | 27.8% (t=0.971) | 61.1% / 16.7% | 44.4% / 16.7% | 83.3% / 22.2% | 0.0% | 0.843 [0.46–0.99] | 0.098 [0.01–0.92] |
| **FM/Inkjet Print: Raw Analog-Hole Photo** | **0.9660** (0.895–1.000) | 0.9667 | 55.6% (t=0.994) | 88.9% (t=0.967) | 94.4% / 16.7% | 94.4% / 16.7% | 100.0% / 22.2% | 0.0% | 0.995 [0.95–1.00] | 0.171 [0.00–0.91] |
| **FM/Inkjet Print: Perspective-Rectified** | **0.9630** (0.895–1.000) | 0.9704 | 83.3% (t=0.960) | 83.3% (t=0.960) | 94.4% / 22.2% | 88.9% / 22.2% | 94.4% / 27.8% | 0.0% | 0.995 [0.91–1.00] | 0.051 [0.01–0.94] |
| **Poster Layout (+Vector Text): Raw Recapture** | **0.9383** (0.833–1.000) | 0.9333 | 33.3% (t=0.997) | 88.9% (t=0.987) | 100.0% / 55.6% | 100.0% / 44.4% | 100.0% / 77.8% | 25.0% | 0.996 [0.97–1.00] | 0.820 [0.29–0.97] |
| **Poster Layout (+Vector Text): Rectified Full Sheet** | **0.9352** (0.833–1.000) | 0.9370 | 72.2% (t=0.990) | 88.9% (t=0.986) | 94.4% / 50.0% | 94.4% / 50.0% | 100.0% / 66.7% | 25.0% | 0.996 [0.97–1.00] | 0.805 [0.10–0.98] |
| **Poster Layout (+Vector Text): Rectified Artwork Crop** | **0.9444** (0.849–1.000) | 0.9556 | 77.8% (t=0.978) | 83.3% (t=0.961) | 94.4% / 27.8% | 94.4% / 16.7% | 94.4% / 50.0% | 25.0% | 0.997 [0.94–1.00] | 0.498 [0.01–0.94] |
| **Poster Layout (+Vector Text): Artwork Crop + FFT Notch** | **0.9352** (0.846–0.994) | 0.9407 | 55.6% (t=0.993) | 77.8% (t=0.960) | 94.4% / 22.2% | 88.9% / 22.2% | 94.4% / 33.3% | 0.0% | 0.994 [0.86–1.00] | 0.083 [0.01–0.94] |
| **Poster Layout (+Vector Text): Artwork 5-Crop Mean** | **0.8056** (0.651–0.932) | 0.8148 | 27.8% (t=0.930) | 44.4% (t=0.867) | 66.7% / 33.3% | 44.4% / 11.1% | 83.3% / 44.4% | 25.0% | 0.844 [0.42–0.99] | 0.449 [0.06–0.83] |

### Active Model Production Band Distribution (18 AI vs 18 Non-AI)

| Condition | AI: Strong (≥0.85) | AI: Mod (0.78–0.85) | AI: Inconcl (0.35–0.78) | AI: NoStrong (≤0.35) | Non-AI: Strong | Non-AI: Mod | Non-AI: Inconcl | Non-AI: NoStrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: Digital Original | 18/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 5/18 | 13/18 |
| Cond A: Raw Analog-Hole Photo | 17/18 | 0/18 | 0/18 | 1/18 | 3/18 | 0/18 | 4/18 | 11/18 |
| Cond B: Perspective-Rectified Poster | 16/18 | 0/18 | 1/18 | 1/18 | 4/18 | 0/18 | 5/18 | 9/18 |
| Cond C1: Rectified + Selective 2D FFT Notch | 16/18 | 0/18 | 1/18 | 1/18 | 3/18 | 1/18 | 2/18 | 12/18 |
| Cond C2: Rectified + Gaussian Blur (σ=0.9) + Light Flatten | 15/18 | 1/18 | 0/18 | 2/18 | 2/18 | 1/18 | 5/18 | 10/18 |
| Cond C3: Rectified + Lanczos-3 AA Downscale (480px) | 15/18 | 1/18 | 1/18 | 1/18 | 2/18 | 3/18 | 4/18 | 9/18 |
| Cond D: Multi-Crop Rectified (5-Crop Mean) | 11/18 | 4/18 | 3/18 | 0/18 | 2/18 | 1/18 | 8/18 | 7/18 |
| Cond E: Rectified + FFT Notch + 5-Crop Mean | 8/18 | 3/18 | 6/18 | 1/18 | 3/18 | 0/18 | 2/18 | 13/18 |
| FM/Inkjet Print: Perspective-Rectified | 16/18 | 1/18 | 1/18 | 0/18 | 4/18 | 0/18 | 3/18 | 11/18 |
| Poster Layout (+Vector Text): Raw Recapture | 18/18 | 0/18 | 0/18 | 0/18 | 8/18 | 2/18 | 6/18 | 2/18 |
| Poster Layout (+Vector Text): Rectified Full Sheet | 17/18 | 0/18 | 1/18 | 0/18 | 9/18 | 0/18 | 4/18 | 5/18 |
| Poster Layout (+Vector Text): Rectified Artwork Crop | 17/18 | 0/18 | 0/18 | 1/18 | 3/18 | 2/18 | 5/18 | 8/18 |
| Poster Layout (+Vector Text): Artwork Crop + FFT Notch | 16/18 | 1/18 | 0/18 | 1/18 | 4/18 | 0/18 | 2/18 | 12/18 |
| Poster Layout (+Vector Text): Artwork 5-Crop Mean | 8/18 | 4/18 | 5/18 | 1/18 | 2/18 | 4/18 | 5/18 | 7/18 |

## 2. Multi-Model Comparison Across Core Print-and-Recapture Conditions

| Model | Size | Browser? | Baseline AUC | Cond A Raw AUC | Cond B Rectified AUC | Cond C1 FFT Notch AUC | Cond C2 Blur+Flat AUC | Cond D 5-Crop Mean AUC | FM Rectified AUC | Poster (+Text) Rectified AUC | Poster Artwork Crop AUC | Cond B TPR @ 0% FPR (0/18) | Cond B TPR @ ≤5.6% FPR (≤1/18) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **commfor-lowq-2026-fp16** (ViT-Small/384 (DINOv2-init, Low-Quality Augmented)) | 41.8 MiB | Yes | 1.0000 | 0.9444 | 0.9414 | 0.9475 | 0.9167 | 0.8920 | 0.9630 | 0.9352 | 0.9444 | 77.8% | 83.3% |
| **commfor-frontier-2026-fp16** (ViT-Small/384 (Frontier 2026)) | 41.8 MiB | Yes | 1.0000 | 0.9321 | 0.9475 | 0.9352 | 0.9105 | 0.8673 | 0.9568 | 0.9259 | 0.9321 | 83.3% | 88.9% |
| **commfor-vit-int8** (ViT-Small/384 (CLIP-normalized OwensLab)) | 22.0 MiB | Yes | 0.8673 | 0.7562 | 0.6698 | 0.8148 | 0.7253 | 0.7469 | 0.8380 | 0.7253 | 0.8056 | 5.6% | 5.6% |
| **ai-vs-deepfake-q4f16** (ViT-Base/32 224 (3-class)) | 47.4 MiB | Yes | 0.9383 | 0.8241 | 0.9074 | 0.9012 | 0.8796 | 0.8272 | 0.8765 | 0.8426 | 0.8889 | 27.8% | 77.8% |
| **ai-image-detection-q4f16** (ViT-Base/16 224) | 47.4 MiB | Yes | 0.8580 | 0.7963 | 0.8796 | 0.8827 | 0.8395 | 0.8796 | 0.8364 | 0.7870 | 0.7562 | 5.6% | 55.6% |
| **distilled-q8-pil** (Distilled ViT 224) | 14.6 MiB | Yes | 0.7130 | 0.8488 | 0.8580 | 0.8580 | 0.8086 | 0.7068 | 0.8704 | 0.6944 | 0.6883 | 38.9% | 61.1% |
| **siglip-ai-vs-human-fp32** (SigLIP2-Base Vision Tower 224 (FP32)) | 327.5 MiB | No (Ref) | 0.8210 | 0.7623 | 0.7315 | 0.7377 | 0.7222 | 0.6728 | 0.7593 | 0.8364 | 0.7901 | 22.2% | 22.2% |
| **swinv2-ai-detector-uint8** (SwinV2 Hierarchical Transformer 256 (UINT8)) | 189.7 MiB | No (Ref) | 0.9537 | 0.9321 | 0.9691 | 0.9722 | 0.9691 | 0.9537 | 0.9784 | 0.9475 | 0.9228 | 83.3% | 83.3% |

## 3. Ensemble Evaluation

| Ensemble | Browser? | Baseline AUC | Cond A Raw AUC | Cond B Rectified AUC | Cond C1 FFT AUC | Cond D 5-Crop AUC | Poster Artwork Crop AUC | Cond B TPR @ 0% FPR (0/18) | Cond B TPR @ ≤5.6% FPR (≤1/18) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Browser Ensemble: 0.65× commfor-lowq-2026 + 0.35× commfor-frontier-2026 (83.5 MiB)** | Yes | 1.0000 | 0.9506 | 0.9383 | 0.9475 | 0.8827 | 0.9444 | 77.8% | 83.3% |
| **Browser Ensemble: 0.70× commfor-lowq-2026 + 0.30× ai-vs-deepfake-q4f16 (89.2 MiB)** | Yes | 1.0000 | 0.9660 | 0.9506 | 0.9568 | 0.8951 | 0.9537 | 83.3% | 88.9% |
| **Cross-Backbone Reference: 0.50× commfor-lowq-2026 + 0.50× siglip-ai-vs-human-fp32** | No (Ref) | 0.9537 | 0.9506 | 0.9105 | 0.9105 | 0.9074 | 0.9105 | 72.2% | 77.8% |
| **Cross-Backbone Reference: 0.50× commfor-lowq-2026 + 0.50× swinv2-ai-detector-uint8** | No (Ref) | 0.9907 | 0.9691 | 0.9877 | 0.9846 | 0.9784 | 0.9815 | 94.4% | 94.4% |

## 4. Per-Generator Survival (`commfor-lowq-2026-fp16`)

| Generator Family | n | Baseline Median | Cond A Raw Median | Cond B Rectified Median | Cond C1 FFT Median | Cond D 5-Crop Median | Poster Artwork Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Midjourney | 3 | 0.995 | 0.993 | 0.997 | 0.995 | 0.835 | 0.955 |
| Stable Diffusion 1.5 | 2 | 0.994 | 0.964 | 0.990 | 0.987 | 0.933 | 0.982 |
| Stable Diffusion 3.5 | 2 | 0.999 | 0.972 | 0.880 | 0.879 | 0.820 | 0.952 |
| FLUX | 3 | 1.000 | 0.999 | 0.999 | 1.000 | 0.967 | 0.999 |
| SDXL | 2 | 0.999 | 0.994 | 0.998 | 0.997 | 0.916 | 0.997 |
| OpenAI (DALL-E 3 / GPT-Image) | 3 | 0.997 | 0.996 | 0.994 | 0.987 | 0.798 | 0.986 |
| Adobe Firefly | 1 | 0.989 | 0.988 | 0.995 | 0.998 | 0.891 | 0.997 |
| Imagen 3 | 1 | 0.998 | 0.999 | 0.999 | 0.999 | 0.851 | 1.000 |
| Ideogram | 1 | 0.929 | 0.998 | 0.996 | 0.969 | 0.904 | 0.997 |

## 5. Non-AI Subgroup False-Positive Profile (`commfor-lowq-2026-fp16`)

| Condition | Photos (n=11) Median / Max | Artwork (n=4) Median / Max | Screenshots (n=3) Median / Max |
|---|---:|---:|---:|
| Baseline: Digital Original | 0.074 / 0.718 | 0.034 / 0.355 | 0.156 / 0.297 |
| Cond A: Raw Analog-Hole Photo | 0.372 / 0.996 | 0.174 / 0.283 | 0.233 / 0.938 |
| Cond B: Perspective-Rectified Poster | 0.329 / 0.987 | 0.066 / 0.949 | 0.727 / 0.900 |
| Cond C1: Rectified + Selective 2D FFT Notch | 0.057 / 0.993 | 0.036 / 0.599 | 0.704 / 0.922 |
| Cond C2: Rectified + Gaussian Blur (σ=0.9) + Light Flatten | 0.199 / 0.997 | 0.024 / 0.501 | 0.619 / 0.802 |
| Cond D: Multi-Crop Rectified (5-Crop Mean) | 0.637 / 0.912 | 0.133 / 0.692 | 0.564 / 0.945 |
| Poster Layout (+Vector Text): Rectified Full Sheet | 0.881 / 0.988 | 0.394 / 0.968 | 0.864 / 0.965 |
| Poster Layout (+Vector Text): Rectified Artwork Crop | 0.458 / 0.957 | 0.009 / 0.807 | 0.771 / 0.973 |
| Poster Layout (+Vector Text): Artwork Crop + FFT Notch | 0.081 / 0.992 | 0.008 / 0.744 | 0.738 / 0.933 |

## 6. Threshold Calibration Sweep (`commfor-lowq-2026-fp16`)

| Condition | t=0.78 (Prod Mod) Rec / FPR | t=0.85 (Prod Strong) Rec / FPR | t=0.92 Rec / FPR | t=0.94 (Print Mod) Rec / FPR | t=0.965 (Print Strong) Rec / FPR | t=0.98 Rec / FPR |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: Digital Original | 100.0% / 0.0% (0/18) | 100.0% / 0.0% (0/18) | 100.0% / 0.0% (0/18) | 94.4% / 0.0% (0/18) | 88.9% / 0.0% (0/18) | 88.9% / 0.0% (0/18) |
| Cond A: Raw Analog-Hole Photo | 94.4% / 16.7% (3/18) | 94.4% / 16.7% (3/18) | 94.4% / 11.1% (2/18) | 83.3% / 5.6% (1/18) | 77.8% / 5.6% (1/18) | 77.8% / 5.6% (1/18) |
| Cond B: Perspective-Rectified Poster | 88.9% / 22.2% (4/18) | 88.9% / 22.2% (4/18) | 88.9% / 16.7% (3/18) | 88.9% / 16.7% (3/18) | 83.3% / 5.6% (1/18) | 83.3% / 5.6% (1/18) |
| Cond C1: Rectified + Selective 2D FFT Notch | 88.9% / 22.2% (4/18) | 88.9% / 16.7% (3/18) | 88.9% / 16.7% (3/18) | 88.9% / 11.1% (2/18) | 88.9% / 5.6% (1/18) | 72.2% / 5.6% (1/18) |
| FM/Inkjet Print: Perspective-Rectified | 94.4% / 22.2% (4/18) | 88.9% / 22.2% (4/18) | 88.9% / 16.7% (3/18) | 83.3% / 11.1% (2/18) | 83.3% / 0.0% (0/18) | 66.7% / 0.0% (0/18) |
| Poster Layout (+Vector Text): Rectified Full Sheet | 94.4% / 50.0% (9/18) | 94.4% / 50.0% (9/18) | 88.9% / 33.3% (6/18) | 88.9% / 33.3% (6/18) | 88.9% / 27.8% (5/18) | 88.9% / 11.1% (2/18) |
| Poster Layout (+Vector Text): Rectified Artwork Crop | 94.4% / 27.8% (5/18) | 94.4% / 16.7% (3/18) | 88.9% / 16.7% (3/18) | 88.9% / 11.1% (2/18) | 77.8% / 5.6% (1/18) | 77.8% / 0.0% (0/18) |
| Poster Layout (+Vector Text): Artwork Crop + FFT Notch | 94.4% / 22.2% (4/18) | 88.9% / 22.2% (4/18) | 83.3% / 16.7% (3/18) | 77.8% / 11.1% (2/18) | 77.8% / 5.6% (1/18) | 66.7% / 5.6% (1/18) |

### Recurring Per-Sample Failure Cases (`commfor-lowq-2026-fp16`)

- **Cond B: Perspective-Rectified Poster** — Non-AI ≥ 0.78: `skimage-brick` (photo, 0.987), `skimage-grass` (photo, 0.955), `met-poussin-sabine-women` (artwork, 0.949), `browser-chart` (screenshot, 0.900) | AI < 0.94: `generated-midjourney-abandoned-windmill` (Midjourney, 0.130), `generated-sd35-astronaut-horse` (Stable Diffusion 3.5, 0.763)
- **Cond C1: Rectified + Selective 2D FFT Notch** — Non-AI ≥ 0.78: `skimage-brick` (photo, 0.993), `skimage-grass` (photo, 0.961), `browser-chart` (screenshot, 0.922), `skimage-hubble` (photo, 0.793) | AI < 0.94: `generated-midjourney-abandoned-windmill` (Midjourney, 0.196), `generated-sd35-astronaut-horse` (Stable Diffusion 3.5, 0.767)
- **Poster Layout (+Vector Text): Artwork Crop + FFT Notch** — Non-AI ≥ 0.78: `skimage-brick` (photo, 0.992), `skimage-grass` (photo, 0.954), `browser-chart` (screenshot, 0.933), `skimage-hubble` (photo, 0.909) | AI < 0.94: `generated-midjourney-abandoned-windmill` (Midjourney, 0.234), `generated-ideogram-2-scenic-valley` (Ideogram, 0.801), `generated-sd35-astronaut-horse` (Stable Diffusion 3.5, 0.885), `generated-midjourney-galaxy-pool` (Midjourney, 0.937)

## 7. Physical Simulation Parameters & Limitations

- This benchmark uses a physically grounded synthetic print-and-recapture pipeline (CMYK ink gamut compression, 15/75/0/45° halftone screening, stochastic FM inkjet screening, room lighting/sheen, 12–22° 3D keystone on textured walls, lens defocus, CMOS grain, and real JPEG Q80 4:2:0). Synthetic simulation is an essential controlled stress test, NOT a substitute for physical validation with real printed posters photographed on real smartphones (which add real Bayer demosaicing, lens chromatic aberration, curved/wrinkled paper, glare reflections, and printer RIP profiles).
- Evaluated on 36 independent public source images (18 AI across 9 generator families, 18 non-AI across 11 photos, 4 Met museum paintings, and 3 browser-rendered UI/editorial layouts). Bootstrap 95% confidence intervals reflect finite-sample uncertainty at N=36.
- Condition B/C/D/E rectify from exact ground-truth poster corners; real-world automatic quadrilateral detection or manual user corner dragging will introduce ~1–3% alignment jitter.
- Non-AI negative subgroups include only 4 historical artworks and 3 UI screenshots, so subgroup FPR increments are coarse (25% per image for artwork, 33% per image for screenshots).
- Visual model scores across the analog hole remain learned pattern indicators — never calibrated authorship probabilities and never replacements for cryptographic C2PA provenance.
- **Inline FFT Notch vs. `perspectiveRectify.ts` `descreenHalftone` Parity Gap:** Cond C1 and `cond-poster-artwork-fft` ran this benchmark's standalone 256×256 WOLA selective FFT notch filter (no chroma Gaussian blur, no illumination flattening), NOT `src/analysis/perspectiveRectify.ts`'s `descreenHalftone()` (128×128 COLA, where default `method="auto"` adds `sigma=0.65` chroma blur and `flattenIllumination=true`). Phase 2 integration must pass `{ method: "fft-notch", flattenIllumination: false }` and verify direct parity against `perspectiveRectify.ts` once branches merge.
