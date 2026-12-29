# Real Physical-Print Calibration Benchmark (21 Printed-AI vs. 30 Pre-2022 Printed-Real)

- Generated: `2026-12-29T05:10:56.741Z`
- **Printed-AI photos:** 21 distinct physically printed AI posters, exhibition panels, billboards, banners, signs, and sticker sheets across 8+ real cameras/smartphones (Google Pixel 8 Pro, Samsung Galaxy S23/A52s/A21/A15, Nothing A063, Canon 5D Mark IV, street smartphones).
- **Printed-Real controls:** 30 pre-2022 (`2012–2021` EXIF) physically printed human-made posters, menus, exhibition prints, and transit ads across 28 distinct cameras (20 smartphones + 10 dedicated cameras).
- **Auto-crop coverage (`PosterQuadNet-v1` + inner trim):** 14/21 (66.7%) printed-AI, 17/30 (56.7%) printed-real.

## Model Comparison (Auto-Rectified + Resolution-Gated Multi-View on All 51 Real Physical Prints)

| Model                                                                                  | Full Photo AUC | Single-View Rect AUC | Multi-View AUC (No Notch) | Multi-View + FFT Notch AUC | AI Med / Real Med | @0.94 Rec (FPR) | @0.965 Rec (FPR) |
| -------------------------------------------------------------------------------------- | -------------: | -------------------: | ------------------------: | -------------------------: | :---------------: | --------------: | ---------------: |
| Legacy `commfor-lowq-2026-fp16`                                                        |         0.5683 |               0.6683 |                **0.6897** |                     0.6786 |   0.995 / 0.081   |   52.4% (16.7%) |    52.4% (16.7%) |
| LIVE Standard `Slop Check ViT-384 v10 (Spatial-Distilled · FP16)`                      |         0.7627 |               0.7937 |                **0.8230** |                     0.8206 |   0.506 / 0.043   |    23.8% (0.0%) |     19.1% (0.0%) |
| Slop Check SigLIP2-SRM 384 v7 (High-Pass Forensic · Q4) (solo)                         |         0.8444 |               0.8460 |                **0.8714** |                     0.8762 |   0.589 / 0.062   |    19.1% (0.0%) |      9.5% (0.0%) |
| LIVE Deep Scan (`0.30 slop-check-vit384-v10-fp16 + 0.70 slop-check-siglip2-srm-v7-q4`) |         0.8508 |               0.8381 |                **0.8746** |                     0.8698 |   0.671 / 0.057   |    28.6% (0.0%) |      4.8% (0.0%) |

## Auto-Rectified Subset Only (`PosterQuadNet-v1` detected: 14 AI vs. 17 Pre-2022 Real)

| Model                                                                                  | Multi-View ROC-AUC | AI Med / Real Med | @0.78 Rec (FPR) | @0.85 Rec (FPR) | @0.94 Rec (FPR) | @0.965 Rec (FPR) |
| -------------------------------------------------------------------------------------- | -----------------: | :---------------: | --------------: | --------------: | --------------: | ---------------: |
| Legacy `commfor-lowq-2026-fp16`                                                        |         **0.7017** |   0.933 / 0.087   |   64.3% (41.2%) |   64.3% (35.3%) |   50.0% (23.5%) |    50.0% (23.5%) |
| LIVE Standard `Slop Check ViT-384 v10 (Spatial-Distilled · FP16)`                      |         **0.8151** |   0.349 / 0.032   |    28.6% (5.9%) |    28.6% (0.0%) |    21.4% (0.0%) |     21.4% (0.0%) |
| Slop Check SigLIP2-SRM 384 v7 (High-Pass Forensic · Q4) (solo)                         |         **0.8571** |   0.549 / 0.032   |    21.4% (0.0%) |    21.4% (0.0%) |     7.1% (0.0%) |      0.0% (0.0%) |
| LIVE Deep Scan (`0.30 slop-check-vit384-v10-fp16 + 0.70 slop-check-siglip2-srm-v7-q4`) |         **0.8529** |   0.540 / 0.045   |    21.4% (0.0%) |    21.4% (0.0%) |    21.4% (0.0%) |      0.0% (0.0%) |

- Current live `PRINT_POSTER_THRESHOLDS`: `noStrongMax=0.35`, `moderateMin=0.88`, `strongMin=0.94`.
