# Visual clues evaluation data

This is a frozen, license-verified, SHA-256-pinned local benchmark corpus for evaluating
in-browser neural AI image detection models. Image files stay in ignored local cache
(`.cache/visual-clues-eval/`) and are never uploaded to external providers or committed to git.

The frozen [manifest](../experiments/visual-clues/evaluation-manifest.json) contains **36
independent public images**:

- **18 AI-generated images** across **9 generator families**: FLUX (3), Midjourney (3), OpenAI
  DALL·E 3 / GPT-Image 1.5 (3), Stable Diffusion 3.5 (2), SDXL (2), Stable Diffusion 1.5 / base (2),
  Adobe Firefly (1), Google Imagen 3.0 (1), and Ideogram 2.0 (1).
- **18 non-AI negatives** across **3 hard negative categories**: natural DSLR/camera & scientific
  photographs (11), Metropolitan Museum Open Access historical artwork/woodblocks (4), and
  purpose-made headless browser UI screenshots (3).

Every sample records its source page, stated license, exact byte length, dimensions, format, and
SHA-256 hash. Ground-truth labels come strictly from source metadata — never inferred from visual
appearance. Faces and identifiable people are excluded, and procedural C2PA/metadata test fixtures
are excluded.

## Generated samples (18 images · 9 generator families)

| ID                                             | Generator Family              | Generator Recorded         | Dimensions | License                        | SHA-256 (prefix) | Source                                                                                                                             |
| ---------------------------------------------- | ----------------------------- | -------------------------- | ---------- | ------------------------------ | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `generated-flux-astronaut-horse`               | FLUX                          | FLUX 1.1 Pro               | 1024×768   | Public domain (`PD-algorithm`) | `1fa9e7ec2a54`   | [Commons](<https://commons.wikimedia.org/wiki/File:Astronaut_Riding_a_Horse_(FLUX_1.1_Pro).webp>)                                  |
| `generated-flux-wikidragon`                    | FLUX                          | FLUX                       | 1024×1024  | Public domain (`PD-algorithm`) | `1f1834c5ed2b`   | [Commons](https://commons.wikimedia.org/wiki/File:A_WikiDragon_conducting_serious_business_editing_Wikipedia.png)                  |
| `generated-flux-p2-2`                          | FLUX                          | FLUX                       | 1024×768   | Public domain (`PD-algorithm`) | `4ac851913c8e`   | [Commons](https://commons.wikimedia.org/wiki/File:FLUX_P2-2.png)                                                                   |
| `generated-midjourney-galaxy-pool`             | Midjourney                    | Midjourney                 | 994×994    | Public domain (`PD-algorithm`) | `2a72376a3fe2`   | [Commons](https://commons.wikimedia.org/wiki/File:Midjourney_artificial_intelligence_art.png)                                      |
| `generated-midjourney-dream-machine`           | Midjourney                    | Midjourney                 | 1024×1024  | Public domain (`PD-algorithm`) | `6d5cafcb4042`   | [Commons](https://commons.wikimedia.org/wiki/File:A_machine_that_reads_dreams_and_translates_them_into_images_-_by_Midjourney.png) |
| `generated-midjourney-abandoned-windmill`      | Midjourney                    | Midjourney                 | 1024×1024  | Public domain (`PD-algorithm`) | `9be2b7754438`   | [Commons](https://commons.wikimedia.org/wiki/File:Abandoned_windmill_field.png)                                                    |
| `generated-dalle3-mars-dome`                   | OpenAI (DALL-E 3 / GPT-Image) | DALL-E 3                   | 1024×1024  | Public domain (`PD-algorithm`) | `a37c9a107f5c`   | [Commons](https://commons.wikimedia.org/wiki/File:A_city_on_Mars_under_a_glass_dome_with_forests,_fields,_lakes,_houses.jpg)       |
| `generated-gpt-image-1-5-moonlit-forest`       | OpenAI (DALL-E 3 / GPT-Image) | GPT Image 1.5              | 800×1200   | Public domain (`PD-algorithm`) | `4e732f2aa21d`   | [Commons](https://commons.wikimedia.org/wiki/File:ChatGPT_image_of_a_moonlit_forest.jpg)                                           |
| `generated-gpt-image-1-5-stop-sign`            | OpenAI (DALL-E 3 / GPT-Image) | GPT Image 1.5              | 1024×1024  | Public domain (`PD-algorithm`) | `fee099e3b0f5`   | [Commons](<https://commons.wikimedia.org/wiki/File:A_stop_sign_is_flying_in_blue_skies_(GPT_Image_1.5).png>)                       |
| `generated-stable-diffusion-3-5-cloudy-valley` | Stable Diffusion 3.5          | Stable Diffusion 3.5 Large | 1024×1024  | Public domain (`PD-algorithm`) | `5cedd932471a`   | [Commons](<https://commons.wikimedia.org/wiki/File:Late_Afternoon_Cloudy_Valley_(SD3.5).webp>)                                     |
| `generated-sd35-astronaut-horse`               | Stable Diffusion 3.5          | Stable Diffusion 3.5       | 1024×1024  | Public domain (`PD-algorithm`) | `0426c90afa64`   | [Commons](<https://commons.wikimedia.org/wiki/File:Astronaut_Riding_a_Horse_(SD3.5).webp>)                                         |
| `generated-sdxl-underwater`                    | SDXL                          | SDXL                       | 1024×1024  | Public domain (`PD-algorithm`) | `62f3432c54c0`   | [Commons](https://commons.wikimedia.org/wiki/File:SDXL_-_Underwater.jpg)                                                           |
| `generated-sdxl-p1-1`                          | SDXL                          | SDXL                       | 1024×1024  | Public domain (`PD-algorithm`) | `92159b04b7a2`   | [Commons](https://commons.wikimedia.org/wiki/File:SDXL_P1-1.png)                                                                   |
| `generated-stable-diffusion-cyberpunk-city`    | Stable Diffusion 1.5          | Stable Diffusion           | 512×512    | CC0                            | `ff70969a9166`   | [Commons](https://commons.wikimedia.org/wiki/File:Cyberpunk_city_created_by_Stable_Diffusion.webp)                                 |
| `generated-stable-diffusion-1-5-scenic-valley` | Stable Diffusion 1.5          | Stable Diffusion 1.5       | 1280×747   | Public domain (`PD-algorithm`) | `9c5c5fadbd89`   | [Commons](<https://commons.wikimedia.org/wiki/File:Scenic_Valley_in_the_Afternoon_(SD1.5).jpg>)                                    |
| `generated-firefly-landscape`                  | Adobe Firefly                 | Adobe Firefly              | 2048×2048  | Public domain (`PD-algorithm`) | `441373927538`   | [Commons](https://commons.wikimedia.org/wiki/File:Adobe_Firefly_generated_landscape_photography.jpg)                               |
| `generated-imagen-3-scenic-valley`             | Imagen 3                      | Imagen 3.0                 | 1408×768   | Public domain (`PD-algorithm`) | `ac5d01511f94`   | [Commons](<https://commons.wikimedia.org/wiki/File:Scenic_Valley_in_the_Afternoon_(Imagen_3.0_002_model).webp>)                    |
| `generated-ideogram-2-scenic-valley`           | Ideogram                      | Ideogram 2.0               | 1312×736   | Public domain (`PD-algorithm`) | `058760f4eca5`   | [Commons](<https://commons.wikimedia.org/wiki/File:Scenic_Valley_in_the_Afternoon_(Ideogram_2.0).webp>)                            |

## Non-AI negative samples (18 images · 3 categories)

### Photographs (`photo`, 11 images)

| ID                                | Dimensions | License             | SHA-256 (prefix) | Source & Notes                                                                                                                                                                           |
| --------------------------------- | ---------- | ------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skimage-coffee`                  | 600×400    | CC0-1.0             | `cc02f8ca188b`   | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) — natural coffee cup photograph                                                           |
| `skimage-chelsea`                 | 451×300    | CC0-1.0             | `596aa1e7cb87`   | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) — natural cat photograph                                                                 |
| `skimage-grass`                   | 512×512    | CC0-1.0             | `b6b6022426b3`   | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.grass) — grayscale photographic grass texture                                                     |
| `skimage-brick`                   | 512×512    | CC0-1.0             | `7966caf324f6`   | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.brick) — grayscale photographic brick texture                                                     |
| `skimage-rocket`                  | 640×427    | Public domain / CC0 | `c2dd0de7c538`   | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket) — NASA launch photograph                                                                  |
| `skimage-hubble`                  | 1000×872   | Public domain       | `3a19c5dd8a92`   | [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.hubble_deep_field) — NASA/ESA Hubble Deep Field photograph                                        |
| `commons-photo-dresden-church`    | 1280×960   | CC0                 | `2d92d7104290`   | [Commons](<https://commons.wikimedia.org/wiki/File:!_Russisch-Orthodoxe_Kirche_(Dresden)_Zwiebelt%C3%BCrme.JPG>) — DSLR architecture photograph                                          |
| `commons-photo-lincoln-coupe`     | 1280×853   | CC0                 | `ac81a0e42b89`   | [Commons](https://commons.wikimedia.org/wiki/File:!941_Lincoln_Continental_Coupe,_Series_57_-_Automobile_Driving_Museum_-_El_Segundo,_CA_-_DSC01970.jpg) — indoor DSLR museum photograph |
| `commons-photo-pontiac-car`       | 1280×960   | CC0                 | `89feee150aca`   | [Commons](https://commons.wikimedia.org/wiki/File:1998_Pontiac_Grand_Prix,_front_left,_4-5-2021.jpg) — daylight outdoor vehicle photograph                                               |
| `commons-photo-romania-mountains` | 1280×853   | CC BY 3.0           | `0bffd7c55ba1`   | [Commons](https://commons.wikimedia.org/wiki/File:01_Magura,_Romania_-_Piatra_Craiului_mountains.jpg) — Quality Image mountain landscape DSLR photo                                      |
| `commons-photo-santorini-arch`    | 1280×1933  | CC BY-SA 3.0        | `254e8419c23b`   | [Commons](https://commons.wikimedia.org/wiki/File:07-17-2012_-_Emborio_-_Emporio_-_Santorini_-_Greece_-_11.jpg) — Featured Picture architectural photograph                              |

### Historical artwork (`artwork`, 4 images — Met Open Access CC0)

| ID                         | Dimensions | License             | SHA-256 (prefix) | Source & Notes                                                                                                                                                                                     |
| -------------------------- | ---------- | ------------------- | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `van-gogh-wheat-field`     | 599×477    | Met Open Access CC0 | `e29bf264fef2`   | [Met 436535](https://collectionapi.metmuseum.org/public/collection/v1/objects/436535) — Vincent van Gogh, _Wheat Field with Cypresses_ (updated Met CDN JPEG re-encoding from earlier 221 KB copy) |
| `met-hokusai-great-wave`   | 600×403    | Met Open Access CC0 | `95d62c7d6a2a`   | [Met 45434](https://collectionapi.metmuseum.org/public/collection/v1/objects/45434) — Katsushika Hokusai, _Under the Wave off Kanagawa_ (woodblock print)                                          |
| `met-van-gogh-irises`      | 599×475    | Met Open Access CC0 | `b0e73b63a5d2`   | [Met 436528](https://collectionapi.metmuseum.org/public/collection/v1/objects/436528) — Vincent van Gogh, _Irises_ (oil on canvas)                                                                 |
| `met-poussin-sabine-women` | 599×445    | Met Open Access CC0 | `a8963cd7fb6e`   | [Met 437329](https://collectionapi.metmuseum.org/public/collection/v1/objects/437329) — Nicolas Poussin, _The Abduction of the Sabine Women_ (classical oil painting)                              |

### Browser UI screenshots (`screenshot`, 3 images — local HTML fixtures)

| ID                  | Dimensions | License                    | SHA-256 (prefix) | Fixture                                                                                     |
| ------------------- | ---------- | -------------------------- | ---------------- | ------------------------------------------------------------------------------------------- |
| `browser-chart`     | 800×600    | Purpose-made local fixture | `a73e5df38e95`   | [screenshot.html](../experiments/visual-clues/fixtures/screenshot.html)                     |
| `browser-article`   | 800×600    | Purpose-made local fixture | `0cbd29468ee9`   | [screenshot-article.html](../experiments/visual-clues/fixtures/screenshot-article.html)     |
| `browser-dashboard` | 800×600    | Purpose-made local fixture | `27189d28145a`   | [screenshot-dashboard.html](../experiments/visual-clues/fixtures/screenshot-dashboard.html) |

## Reproducibility & Integrity

Run `pnpm visual:data` to fetch all public samples and render local HTML screenshots into
`.cache/visual-clues-eval/`, checking every file against its exact byte length and SHA-256 hash
in `experiments/visual-clues/evaluation-manifest.json`. Access limits are respected with a
descriptive User-Agent and gentle request pacing.

## Corpus Limitations

- 36 independent images provide a transparent, reproducible multi-generator comparison harness,
  not an exhaustive population-level accuracy benchmark.
- Transformed variants (`jpeg-65`, `resize-128`, `center-crop-70`) are correlated derivatives of
  the same 36 sources (144 observations per model) and must not be counted as 144 independent
  samples.
- Possible training-set overlap between public museum/Wikimedia images and upstream model training
  corpora is unknown; independent held-out testing remains necessary before claiming broad
  real-world false-positive guarantees.
