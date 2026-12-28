# Real Physical-Print Calibration Benchmark (21 Printed-AI vs. 30 Pre-2022 Printed-Real)

- Generated: `2026-12-28T02:52:47.377Z`
- **Printed-AI photos:** 21 distinct physically printed AI posters, exhibition panels, billboards, banners, signs, and sticker sheets across 8+ real cameras/smartphones.
- **Printed-Real controls:** 30 pre-2022 (`2012–2021` EXIF) physically printed human-made posters, menus, exhibition prints, and transit ads across 28 distinct cameras.
- **Auto-crop coverage (`PosterQuadNet-v1` + inner trim):** 14/21 (66.7%) printed-AI, 17/30 (56.7%) printed-real.

## Model Comparison (Auto-Rectified + Resolution-Gated Multi-View on All 51 Real Physical Prints)

| Model                                                                                  | Full Photo AUC | Single-View Rect AUC | Multi-View AUC (No Notch) | Multi-View + FFT Notch AUC | AI Med / Real Med | @0.88 Rec (FPR) | @0.94 Rec (FPR) |
| -------------------------------------------------------------------------------------- | -------------: | -------------------: | ------------------------: | -------------------------: | :---------------: | --------------: | --------------: |
| Legacy `commfor-lowq-2026-fp16`                                                        |         0.5762 |               0.6778 |                **0.6905** |                     0.6794 |   0.861 / 0.201   |   47.6% (10.0%) |   42.9% (10.0%) |
| LIVE Standard `Slop Check ViT-384 v8 (Distilled · FP16)`                               |         0.7175 |               0.7794 |                **0.8079** |                     0.8000 |   0.483 / 0.044   |    28.6% (0.0%) |    28.6% (0.0%) |
| Slop Check SigLIP-Base 384 v6b (Orthogonal · Q4) (solo)                                |         0.7714 |               0.8151 |                **0.8206** |                     0.8143 |   0.356 / 0.038   |    38.1% (0.0%) |    19.1% (0.0%) |
| LIVE Deep Scan (`0.55 slop-check-vit384-v8-fp16 + 0.45 slop-check-siglip-b384-v6b-q4`) |         0.7524 |               0.7968 |                **0.8286** |                     0.8286 |   0.425 / 0.055   |    38.1% (0.0%) |    28.6% (0.0%) |

## Auto-Rectified Subset Only (`PosterQuadNet-v1` detected: 14 AI vs. 17 Pre-2022 Real)

| Model                                                                                  | Multi-View ROC-AUC | AI Med / Real Med | @0.78 Rec (FPR) | @0.85 Rec (FPR) | @0.88 Rec (FPR) | @0.94 Rec (FPR) |
| -------------------------------------------------------------------------------------- | -----------------: | :---------------: | --------------: | --------------: | --------------: | --------------: |
| Legacy `commfor-lowq-2026-fp16`                                                        |         **0.7059** |   0.757 / 0.206   |   50.0% (23.5%) |   50.0% (11.8%) |   42.9% (11.8%) |   35.7% (11.8%) |
| LIVE Standard `Slop Check ViT-384 v8 (Distilled · FP16)`                               |         **0.8319** |   0.410 / 0.059   |    35.7% (0.0%) |    28.6% (0.0%) |    28.6% (0.0%) |    28.6% (0.0%) |
| Slop Check SigLIP-Base 384 v6b (Orthogonal · Q4) (solo)                                |         **0.7857** |   0.328 / 0.027   |    28.6% (5.9%) |    28.6% (0.0%) |    28.6% (0.0%) |     7.1% (0.0%) |
| LIVE Deep Scan (`0.55 slop-check-vit384-v8-fp16 + 0.45 slop-check-siglip-b384-v6b-q4`) |         **0.8235** |   0.418 / 0.059   |    28.6% (0.0%) |    28.6% (0.0%) |    28.6% (0.0%) |    28.6% (0.0%) |

- Current live `PRINT_POSTER_THRESHOLDS`: `noStrongMax=0.35`, `moderateMin=0.88`, `strongMin=0.94`.
