# Real-World Open-Dataset Evaluation

- Generated: `2026-12-24T09:38:35.036Z`
- Mode: `manifest`
- Model: `commfor-lowq-2026-fp16` (CommunityForensics Low-Quality 2026 ViT-384 (FP16)); revision `6fca3e7f4365363ee5c0fdb1a17d73917d54413d`; status: **available**
- Model artifact: expected SHA-256 `88ca8e90e5ab33e6e13887124614e14ba96d7c8cc9ecb21505b63cdc6549ff17` (43778110 bytes); local path `.cache/visual-clues-eval/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx`
- Corpus: **58/60** completed (18 AI-labeled, 42 Non-AI-labeled; 2 failed)
- Manifest: `experiments/visual-clues/realworld-manifest.json`
- Cache directory: `.cache/realworld-eval`
- Cache activity: 58 downloaded, 0 cache hits, 0 local files

## Summary Metrics

| Metric                                       |         Value |
| -------------------------------------------- | ------------: |
| Overall ROC-AUC (standard scores)            |        0.9181 |
| Print-mode ROC-AUC (print-mode scores)       |        0.7368 |
| Standard AI recall @ 0.78 / 0.85             | 88.9% / 88.9% |
| Standard Non-AI FPR @ 0.78 / 0.85            | 15.0% / 12.5% |
| Print-mode AI recall @ 0.94 / 0.965          |   0.0% / 0.0% |
| Print-mode Non-AI FPR @ 0.94 / 0.965         |   0.0% / 0.0% |
| Recapture detected on `printed-real`         |   0.0% (0/18) |
| Recapture false-positive rate on `hard-real` |   4.5% (1/22) |
| Recapture false-positive rate on `ai-modern` |   0.0% (0/16) |

## Threshold Breakdown

| Mode           | Band                      | Threshold | AI n | AI recall (TP/FP) | Non-AI n | Non-AI FPR (FP/TN) |
| -------------- | ------------------------- | --------: | ---: | ----------------- | -------: | ------------------ |
| standard       | moderate (abstain > 0.35) |      0.78 |   18 | 88.9% (16/18)     |       40 | 15.0% (6/40)       |
| standard       | strong (abstain > 0.35)   |      0.85 |   18 | 88.9% (16/18)     |       40 | 12.5% (5/40)       |
| printed-poster | moderate (abstain > 0.35) |      0.94 |    2 | 0.0% (0/2)        |       19 | 0.0% (0/19)        |
| printed-poster | strong (abstain > 0.35)   |     0.965 |    2 | 0.0% (0/2)        |       19 | 0.0% (0/19)        |

## Bucket Breakdown

| Bucket         | Labels | Total | Completed | Standard n (min / median / max) | Print-mode n (min / median / max) | Recapture flagged |
| -------------- | ------ | ----: | --------: | ------------------------------- | --------------------------------- | ----------------- |
| `ai-modern`    | ai     |    16 |        16 | 16 (0.973 / 1.000 / 1.000)      | —                                 | 0.0% (0/16)       |
| `printed-ai`   | ai     |     2 |         2 | 2 (0.014 / 0.058 / 0.102)       | 2 (0.088 / 0.092 / 0.097)         | 0.0% (0/2)        |
| `printed-real` | real   |    20 |        18 | 18 (0.003 / 0.029 / 0.985)      | 18 (0.001 / 0.021 / 0.891)        | 0.0% (0/18)       |
| `hard-real`    | real   |    22 |        22 | 22 (0.006 / 0.153 / 0.995)      | 1 (0.145 / 0.145 / 0.145)         | 4.5% (1/22)       |

## Recapture Detection

Detection definition: `recapture.likelihoodTier !== 'none'`.

| Bucket / group |   n | Flagged | Rate | likely-print-recapture | possible-print-or-screen | none |
| -------------- | --: | ------: | ---: | ---------------------: | -----------------------: | ---: |
| `printed-real` |  18 |       0 | 0.0% |                      0 |                        0 |   18 |
| `hard-real`    |  22 |       1 | 4.5% |                      0 |                        1 |   21 |
| `ai-modern`    |  16 |       0 | 0.0% |                      0 |                        0 |   16 |
| `printed-ai`   |   2 |       0 | 0.0% |                      0 |                        0 |    2 |

## Standard-Mode Error Callouts

Bounds: moderate/min threshold `0.78`, strong threshold `0.85`.

### Worst false positives (highest Non-AI scores)

- **`hard-real-met-death-of-socrates`** (`hard-real`): **0.9947** — at/above moderate threshold / at/above strong threshold. standard 0.9947 (Strong visual AI pattern); print-mode pipeline not triggered; recapture none (none; halftone 0.00, moire 0.00, tonal 0.29); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Jacques Louis David, The Death of Socrates, 1787 (Met object 436105); public-domain painting, human-made artwork stress test. Attribution: The Metropolitan Museum of Art, Catharine Lorillard Wolfe Collection, Wolfe Fund, 1931.
- **`hard-real-digital-illustrated-avatar`** (`hard-real`): **0.9922** — at/above moderate threshold / at/above strong threshold. standard 0.9922 (Strong visual AI pattern); print-mode pipeline not triggered; recapture none (none; halftone 0.00, moire 0.00, tonal 0.60); poster quad full-frame (Fewer than four straight boundary edges were detected.); notes: Digital illustrated avatar by Maryeli Becerra, created in Adobe Illustrator; human-made vector-style digital art stress test. Author: Maryeli Becerra.
- **`printed-real-capitol-theatre-poster-cases`** (`printed-real`): **0.9851** — at/above moderate threshold / at/above strong threshold. standard 0.9851 (Strong visual AI pattern); print 0.0181 (No strong AI pattern); rectified 888x387 via detected; FFT notch 2 (luma 2, chroma 0); recapture none (none; halftone 0.00, moire 0.06, tonal 0.32); poster quad detected conf 0.81 area 0.33; notes: Photo of a couple viewing printed show posters in outdoor display cases at the Capitol Theatre, Windsor, Ontario; physical posters behind glass. Photo: Chris Woodrich.
- **`printed-real-turkish-street-poster-closeup`** (`printed-real`): **0.9112** — at/above moderate threshold / at/above strong threshold. standard 0.9112 (Strong visual AI pattern); print 0.8912 (Inconclusive (poster scan)); rectified 971x1280 via detected; FFT notch 7 (luma 7, chroma 0); recapture none (none; halftone 0.00, moire 0.49, tonal 0.64); poster quad detected conf 0.99 area 0.68; notes: Close-up photo of a printed event poster pasted on a wall in Turkey; physical poster. Photo: Cevdetcabbar.
- **`hard-real-met-the-oxbow`** (`hard-real`): **0.8800** — at/above moderate threshold / at/above strong threshold. standard 0.8800 (Strong visual AI pattern); print-mode pipeline not triggered; recapture none (none; halftone 0.00, moire 0.00, tonal 0.80); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Thomas Cole, View from Mount Holyoke, Northampton, Massachusetts, after a Thunderstorm—The Oxbow, 1836 (Met object 10497); public-domain landscape painting stress test. Attribution: The Metropolitan Museum of Art, Gift of Mrs. Russell Sage, 1908.

### Worst false negatives (lowest AI scores)

- **`printed-ai-shanghai-stall-aigc-menu`** (`printed-ai`): **0.0137**. standard 0.0137 (No strong AI pattern); print 0.0881 (No strong AI pattern); rectified 973x787 via center-artwork-12pct-inset; FFT notch 28 (luma 28, chroma 0); recapture none (none; halftone 0.00, moire 0.00, tonal 0.28); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Real photo of a printed food-stall menu board in Shanghai using AIGC food images; physical printed menu, not a wall poster. Photo: 4084470 0.smil, 2026-09-12; Commons Public domain (PD-algorithm).
- **`printed-ai-truck-side-rice-ad`** (`printed-ai`): **0.1015**. standard 0.1015 (No strong AI pattern); print 0.0967 (No strong AI pattern); rectified 434x964 via detected; FFT notch 11 (luma 11, chroma 0); recapture none (none; halftone 0.00, moire 0.00, tonal 0.76); poster quad detected conf 0.80 area 0.17; notes: Real photo of a physically printed rice advertisement on the back/side of a truck in the Philippines; uploader states the family does not exist and the ad is partially AI-generated. Physical printed ad, not a wall poster; license plate censored. Photo: Kpubkalanami, 2026-01-15.
- **`ai-modern-firefly-realistic-portrait`** (`ai-modern`): **0.9728** — at/above moderate threshold / at/above strong threshold. standard 0.9728 (Strong visual AI pattern); print-mode pipeline not triggered; recapture none (none; halftone 0.00, moire 0.00, tonal 0.40); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Hyperrealistic portrait generated with Adobe Firefly Image 3, prompted by Jiří Vedral, 2024-06-15; Commons Public domain (PD-algorithm).
- **`ai-modern-flux-sunset-valley-raw`** (`ai-modern`): **0.9748** — at/above moderate threshold / at/above strong threshold. standard 0.9748 (Strong visual AI pattern); print-mode pipeline not triggered; recapture none (none; halftone 0.00, moire 0.00, tonal 0.49); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Synthography sunset valley created with FLUX 1.1 Pro Raw by VulcanSphere, 2024-11-14; Commons Public domain (PD-algorithm).
- **`ai-modern-ideogram3-simulated-universe`** (`ai-modern`): **0.9855** — at/above moderate threshold / at/above strong threshold. standard 0.9855 (Strong visual AI pattern); print-mode pipeline not triggered; recapture none (none; halftone 0.00, moire 0.20, tonal 0.00); poster quad detected conf 0.59 area 0.13; notes: Futuristic text-graphics artwork created with Ideogram 3.0 by VulcanSphere, 2025-03-27; Commons Public domain (PD-algorithm).

## Printed-Poster-Mode Error Callouts

Bounds: moderate/min threshold `0.94`, strong threshold `0.965`.

### Worst false positives (highest Non-AI scores)

- **`printed-real-turkish-street-poster-closeup`** (`printed-real`): **0.8912**. standard 0.9112 (Strong visual AI pattern); print 0.8912 (Inconclusive (poster scan)); rectified 971x1280 via detected; FFT notch 7 (luma 7, chroma 0); recapture none (none; halftone 0.00, moire 0.49, tonal 0.64); poster quad detected conf 0.99 area 0.68; notes: Close-up photo of a printed event poster pasted on a wall in Turkey; physical poster. Photo: Cevdetcabbar.
- **`printed-real-nara-taped-poster`** (`printed-real`): **0.1581**. standard 0.0364 (No strong AI pattern); print 0.1581 (No strong AI pattern); rectified 403x398 via detected; FFT notch 0 (luma 0, chroma 0); recapture none (none; halftone 0.00, moire 0.00, tonal 0.00); poster quad detected conf 0.89 area 0.14; notes: Historical NARA photograph of a paper poster taped to a padlocked wooden door advertising a motorcycle race in Henry, Illinois; real physical print, not a flat scan. Photo: Arthur Greenberg / U.S. National Archives and Records Administration.
- **`hard-real-plaid-homespun-cloth`** (`hard-real`): **0.1447**. standard 0.8039 (Moderate visual AI pattern); print 0.1447 (No strong AI pattern); rectified 467x466 via detected; FFT notch 30 (luma 28, chroma 2); recapture possible-print-or-screen (likely-print; halftone 0.40, moire 0.13, tonal 0.41); poster quad detected conf 0.89 area 0.17; notes: Plaid homespun cloth sample on paper with ruler markings; fine woven grid stress test. Artist: Clyde L. Cheney (Index of American Design).
- **`printed-real-cusco-illuminated-billboard`** (`printed-real`): **0.1278**. standard 0.2021 (No strong AI pattern); print 0.1278 (No strong AI pattern); rectified 960x1280 via center-artwork-12pct-inset; FFT notch 0 (luma 0, chroma 0); recapture none (none; halftone 0.00, moire 0.00, tonal 0.15); poster quad full-frame (Fewer than four straight boundary edges were detected.); notes: Night photo of an illuminated outdoor billboard in Cusco, Peru; dark, noisy physical billboard capture. Photo: Grandmaster Huon.
- **`printed-real-hong-kong-flyer-wall`** (`printed-real`): **0.1126**. standard 0.3025 (No strong AI pattern); print 0.1126 (No strong AI pattern); rectified 960x1280 via center-artwork-12pct-inset; FFT notch 15 (luma 15, chroma 0); recapture none (none; halftone 0.00, moire 0.09, tonal 0.69); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Street photo of a wall densely covered with printed real-estate flyers in Hong Kong (2012); physical flyers/posters. Photo: tenobre (Flickr, via Commons).

### Worst false negatives (lowest AI scores)

- **`printed-ai-shanghai-stall-aigc-menu`** (`printed-ai`): **0.0881**. standard 0.0137 (No strong AI pattern); print 0.0881 (No strong AI pattern); rectified 973x787 via center-artwork-12pct-inset; FFT notch 28 (luma 28, chroma 0); recapture none (none; halftone 0.00, moire 0.00, tonal 0.28); poster quad full-frame (No clean four-sided poster boundary stood out from the scene; using full frame.); notes: Real photo of a printed food-stall menu board in Shanghai using AIGC food images; physical printed menu, not a wall poster. Photo: 4084470 0.smil, 2026-09-12; Commons Public domain (PD-algorithm).
- **`printed-ai-truck-side-rice-ad`** (`printed-ai`): **0.0967**. standard 0.1015 (No strong AI pattern); print 0.0967 (No strong AI pattern); rectified 434x964 via detected; FFT notch 11 (luma 11, chroma 0); recapture none (none; halftone 0.00, moire 0.00, tonal 0.76); poster quad detected conf 0.80 area 0.17; notes: Real photo of a physically printed rice advertisement on the back/side of a truck in the Philippines; uploader states the family does not exist and the ad is partially AI-generated. Physical printed ad, not a wall poster; license plate censored. Photo: Kpubkalanami, 2026-01-15.

## Failures

| ID                                        | Bucket         | Stage    | Error                |
| ----------------------------------------- | -------------- | -------- | -------------------- |
| `printed-real-cloverfield-wheatpaste`     | `printed-real` | download | HTTP 429 from source |
| `printed-real-purple-robot-street-poster` | `printed-real` | download | HTTP 429 from source |

## Limitations

- Downloaded third-party evaluation images remain in the ignored local cache and are never committed to git.
- Visual model scores are learned pattern indicators, never calibrated probabilities of AI authorship or cryptographic proof; absence of a signal does not prove human authorship.
- Recapture forensics detects physical print/screen surface cues (halftone rosette, moire, tonal/illumination cues) and never proves whether the artwork itself is AI-generated or human-made.
- A manifest describes source provenance; this harness verifies local byte hashes and integrity but does not independently establish third-party license truth or prevent dataset overlap with upstream training corpora.
- Small per-bucket counts make subgroup recall/FPR and printed real-world accuracy provisional; report confidence intervals or raw counts when interpreting claims.
- Printed-poster thresholds are provisional pending broad physical real-printer and real-smartphone validation.

Runtime: Node v24.18.0; linux; Intel(R) Core(TM) i7-8700T CPU @ 2.40GHz; ONNX threads 8.
