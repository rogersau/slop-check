# Real-World Poster Auto-Crop & Phone Screenshot Evaluation

- Generated: `2026-12-25T13:21:11.439Z`
- Inner-artwork stripper active: `true`
- Datasets (100% real open-licensed corpora, cached in gitignored `.cache/poster-real-eval/`):
  - `dronefreak/SmartDoc2015-Page-Detection` (CC-BY-4.0) — 30 real smartphone photos of physical printed sheets across 5 real backgrounds with exact ground-truth 4-corner quads
  - `creative-graphic-design/CGL-Dataset` (CC-BY-NC-SA-4.0) — 20 real commercial graphic posters with text/logo annotations
  - Wikimedia Commons real-world corpus (CC0/CC-BY/PD) — 18 `printed-real`, 2 `printed-ai`, 22 `hard-real`, 16 `ai-modern`
  - `UI-MOPD/Uni-GUI-Mobile` (Apache-2.0) — 20 real `1080×2400` Android screenshots

## Summary

| Benchmark                                              | Metric                                     | Result                                                                   |
| ------------------------------------------------------ | ------------------------------------------ | ------------------------------------------------------------------------ |
| SmartDoc2015 Real Printed Sheets (n=30)                | Quad detected / IoU≥0.75 / Mean IoU        | **21/30** (70.0%) · **19/30** · **0.921**                                |
| Wikimedia Real Street Posters (`printed-real`, n=18)   | Quad detected                              | **9/18**                                                                 |
| Wikimedia Hard Non-Poster Controls (`hard-real`, n=22) | False quad rate                            | **4/22** (18.2%)                                                         |
| Wikimedia Modern AI Non-Posters (`ai-modern`, n=16)    | False quad rate                            | **1/16** (6.3%)                                                          |
| CGL Real Commercial Posters (n=20)                     | Full vs Inner-Cropped FPR @ 0.85 / @ 0.965 | Full: **5/20** / **3/20** → Cropped: **3/20** / **2/20** (trimmed 15/20) |
| Uni-GUI-Mobile Real Screenshots (n=20)                 | Auto-crop detected                         | **5/20**                                                                 |
