# Real Physical-Print Calibration Benchmark (21 Printed-AI vs. 30 Pre-2022 Printed-Real)

- Generated: `2026-12-27T01:58:15.013Z`
- **Printed-AI photos:** 21 distinct physically printed AI posters, exhibition panels, billboards, banners, signs, and sticker sheets across 8+ real cameras/smartphones (Google Pixel 8 Pro, Samsung Galaxy S23/A52s/A21/A15, Nothing A063, Canon 5D Mark IV, street smartphones).
- **Printed-Real controls:** 30 pre-2022 (`2012–2021` EXIF) physically printed human-made posters, menus, exhibition prints, and transit ads across 28 distinct cameras (20 smartphones + 10 dedicated cameras).
- **Auto-crop coverage (`PosterQuadNet-v1` + inner trim):** 14/21 (66.7%) printed-AI, 17/30 (56.7%) printed-real.

## Model Comparison (Auto-Rectified + Resolution-Gated Multi-View on All 51 Real Physical Prints)

| Model                                               | Full Photo AUC | Single-View Rect AUC | Multi-View AUC (No Notch) | Multi-View + FFT Notch AUC | AI Med / Real Med | @0.94 Rec (FPR) | @0.965 Rec (FPR) |
| --------------------------------------------------- | -------------: | -------------------: | ------------------------: | -------------------------: | :---------------: | --------------: | ---------------: |
| Legacy `commfor-lowq-2026-fp16`                     |         0.5762 |               0.6778 |                **0.6905** |                     0.6794 |   0.765 / 0.337   |    33.3% (3.3%) |     28.6% (0.0%) |
| LIVE Standard `ViT-384 v3` (Print-Invariant)        |         0.6333 |               0.7333 |                **0.7429** |                     0.7444 |   0.846 / 0.361   |    42.9% (3.3%) |     33.3% (0.0%) |
| DINOv2-Base 336 v2 Q4 (solo)                        |         0.7143 |               0.7349 |                **0.7302** |                     0.7286 |   0.591 / 0.201   |    23.8% (0.0%) |     19.1% (0.0%) |
| LIVE Deep Scan (`0.65 ViT-384 v3 + 0.35 DINOv2 v2`) |         0.6571 |               0.7492 |                **0.7762** |                     0.7714 |   0.785 / 0.318   |    28.6% (0.0%) |     23.8% (0.0%) |

## Auto-Rectified Subset Only (`PosterQuadNet-v1` detected: 14 AI vs. 17 Pre-2022 Real)

| Model                                               | Multi-View ROC-AUC | AI Med / Real Med | @0.78 Rec (FPR) | @0.85 Rec (FPR) | @0.94 Rec (FPR) | @0.965 Rec (FPR) |
| --------------------------------------------------- | -----------------: | :---------------: | --------------: | --------------: | --------------: | ---------------: |
| Legacy `commfor-lowq-2026-fp16`                     |         **0.7059** |   0.693 / 0.341   |   42.9% (11.8%) |   35.7% (11.8%) |    35.7% (0.0%) |     28.6% (0.0%) |
| LIVE Standard `ViT-384 v3` (Print-Invariant)        |         **0.7605** |   0.844 / 0.498   |   57.1% (11.8%) |   42.9% (11.8%) |    35.7% (0.0%) |     28.6% (0.0%) |
| DINOv2-Base 336 v2 Q4 (solo)                        |         **0.7605** |   0.423 / 0.182   |    28.6% (5.9%) |    28.6% (0.0%) |    14.3% (0.0%) |      7.1% (0.0%) |
| LIVE Deep Scan (`0.65 ViT-384 v3 + 0.35 DINOv2 v2`) |         **0.8151** |   0.697 / 0.295   |    42.9% (5.9%) |    28.6% (5.9%) |    21.4% (0.0%) |     21.4% (0.0%) |

- Current live `PRINT_POSTER_THRESHOLDS`: `noStrongMax=0.35`, `moderateMin=0.94`, `strongMin=0.965`.
