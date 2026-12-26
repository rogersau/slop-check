# Real Physical-Print Calibration Benchmark (21 Printed-AI vs. 30 Pre-2022 Printed-Real)

- Generated: `2026-12-26T14:32:15.362Z`
- **Printed-AI photos:** 21 distinct physically printed AI posters, exhibition panels, billboards, banners, signs, and sticker sheets across 8+ real cameras/smartphones (Google Pixel 8 Pro, Samsung Galaxy S23/A52s/A21/A15, Nothing A063, Canon 5D Mark IV, street smartphones).
- **Printed-Real controls:** 30 pre-2022 (`2012–2021` EXIF) physically printed human-made posters, menus, exhibition prints, and transit ads across 28 distinct cameras (20 smartphones + 10 dedicated cameras).
- **Auto-crop coverage (`PosterQuadNet-v1` + inner trim):** 14/21 (66.7%) printed-AI, 17/30 (56.7%) printed-real.

## Model Comparison (Auto-Rectified + 2D FFT Notch on All 51 Real Physical Prints)

| Model                                            | Full Photo AUC | Auto-Rect + Notch AUC | AI Med / Real Med | @0.78 Rec (FPR) | @0.85 Rec (FPR) | @0.94 Rec (FPR) | @0.965 Rec (FPR) |
| ------------------------------------------------ | -------------: | --------------------: | :---------------: | --------------: | --------------: | --------------: | ---------------: |
| Legacy `commfor-lowq-2026-fp16`                  |         0.5762 |            **0.6746** |   0.742 / 0.358   |   47.6% (13.3%) |    47.6% (6.7%) |    38.1% (6.7%) |     33.3% (3.3%) |
| LIVE Standard `ViT-384 v2` (WiSE-FT)             |         0.5540 |            **0.6556** |   0.664 / 0.373   |    42.9% (6.7%) |    38.1% (6.7%) |    33.3% (6.7%) |     19.1% (3.3%) |
| DINOv2-Base 336 Q4 (solo)                        |         0.5524 |            **0.5619** |   0.603 / 0.361   |   38.1% (13.3%) |   38.1% (13.3%) |    28.6% (3.3%) |     19.1% (0.0%) |
| LIVE Deep Scan (`0.65 ViT-384 v2 + 0.35 DINOv2`) |         0.5603 |            **0.6381** |   0.719 / 0.373   |    38.1% (6.7%) |    38.1% (6.7%) |    28.6% (6.7%) |     23.8% (3.3%) |

## Auto-Rectified Subset Only (`PosterQuadNet-v1` detected: 14 AI vs. 17 Pre-2022 Real)

| Model                                            |    ROC-AUC | AI Med / Real Med | @0.78 Rec (FPR) | @0.85 Rec (FPR) | @0.94 Rec (FPR) | @0.965 Rec (FPR) |
| ------------------------------------------------ | ---------: | :---------------: | --------------: | --------------: | --------------: | ---------------: |
| Legacy `commfor-lowq-2026-fp16`                  | **0.6639** |   0.736 / 0.449   |   42.9% (17.6%) |    42.9% (5.9%) |    28.6% (5.9%) |     28.6% (0.0%) |
| LIVE Standard `ViT-384 v2` (WiSE-FT)             | **0.6261** |   0.651 / 0.409   |    35.7% (5.9%) |    28.6% (5.9%) |    28.6% (5.9%) |     14.3% (0.0%) |
| DINOv2-Base 336 Q4 (solo)                        | **0.4454** |   0.447 / 0.500   |   28.6% (17.6%) |   28.6% (17.6%) |    14.3% (0.0%) |      7.1% (0.0%) |
| LIVE Deep Scan (`0.65 ViT-384 v2 + 0.35 DINOv2`) | **0.5462** |   0.432 / 0.457   |    28.6% (5.9%) |    28.6% (5.9%) |    21.4% (5.9%) |     21.4% (0.0%) |

- Current live `PRINT_POSTER_THRESHOLDS`: `noStrongMax=0.35`, `moderateMin=0.94`, `strongMin=0.965`.
