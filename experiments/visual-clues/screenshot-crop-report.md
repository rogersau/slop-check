# Phone Screenshot Auto-Crop Empirical Benchmark

- Generated: `2026-12-25T12:55:24.792Z`
- Model: `commfor-lowq-2026-fp16` (SHA-256 verified local ONNX)
- Negative-control audit (non-screenshot real-world corpus): **0/58** false detections
- Phone screenshot corpus: **120** screenshots (10 AI + 10 real camera photos × 6 mobile UI archetypes, PNG & JPEG Q80)
- Auto-crop detection rate: **89.2%** (107/120) · Mean Crop IoU: **0.947**

## Overall Before vs. After Auto-Crop (`commfor-lowq-2026-fp16`)

| Condition                     | ROC-AUC | AI Recall @ 0.78 | AI Recall @ 0.85 | Real FPR @ 0.78 | Real FPR @ 0.85 |
| ----------------------------- | ------: | ---------------: | ---------------: | --------------: | --------------: |
| Uncropped phone screenshot    |  0.9908 |            93.3% |            91.7% |            0.0% |            0.0% |
| Auto-cropped phone screenshot |  1.0000 |           100.0% |           100.0% |            0.0% |            0.0% |

## Per-Archetype Breakdown

| Archetype               | Detected | Mean IoU | Detect ms | Uncropped AUC | Uncropped R@85 / FPR@85 | Auto-Cropped AUC | Auto-Cropped R@85 / FPR@85 |
| ----------------------- | -------: | -------: | --------: | ------------: | ----------------------: | ---------------: | -------------------------: |
| `ig-light-png`          |    19/20 |    0.983 |      15.8 |        1.0000 |               100% / 0% |           1.0000 |                  100% / 0% |
| `ig-dark-jpg80`         |    17/20 |    0.973 |      12.9 |        1.0000 |               100% / 0% |           1.0000 |                  100% / 0% |
| `x-dim-card-jpg80`      |    19/20 |    0.914 |      11.8 |        1.0000 |                70% / 0% |           1.0000 |                  100% / 0% |
| `reddit-mixed-jpg80`    |    16/20 |    0.945 |      13.1 |        1.0000 |               100% / 0% |           1.0000 |                  100% / 0% |
| `letterbox-black-jpg80` |    17/20 |    0.984 |      11.0 |        0.9900 |                80% / 0% |           1.0000 |                  100% / 0% |
| `tiktok-bars-jpg80`     |    19/20 |    0.889 |      11.9 |        1.0000 |               100% / 0% |           1.0000 |                  100% / 0% |
