# Visual clues evaluation data

This is a small, local smoke corpus for evaluating the optional in-browser visual-clues classifier. It is evidence for wiring and qualitative inspection, not a published accuracy benchmark, training set, or claim about detector performance.

The frozen [manifest](../experiments/visual-clues/evaluation-manifest.json) contains 12 images (5,271,870 bytes): six source-described generated images, four photographs or photographic textures, one historical painting, and one purpose-made browser screenshot. The actual image files remain in ignored local cache. Every manifest path is relative to `.cache/visual-clues-eval/`. The manifest records source, label basis, license and exact file identity:

```json
{"samples":[{"id":"…","path":"images/generated/…","label":"generated","sourceUrl":"…","license":"…","generator":"…","sha256":"…"}]}
```

The six generated files were retrieved from Wikimedia Commons after checking each file page's description, generator attribution, and license metadata. Wikimedia's bounded thumbnail endpoint was used so the local corpus stays small; the source page remains the provenance record. The first five items are at or below the requested thumbnail size; the Scenic Valley item is a 1280-pixel derivative returned by Commons for its requested size. Hashes cover the bytes stored locally and are only integrity checks; they are never sent to a provider.

| ID | Label | Source description | License shown on source page | Generator recorded |
| --- | --- | --- | --- | --- |
| `generated-midjourney-galaxy-pool` | generated | [Midjourney artificial intelligence art](https://commons.wikimedia.org/wiki/File:Midjourney_artificial_intelligence_art.png), described as an AI-generated Midjourney image with a swimming-pool/galaxy prompt | Public domain; page categorises it under `PD-algorithm` | Midjourney |
| `generated-midjourney-dream-machine` | generated | [A machine that reads dreams and translates them into images](https://commons.wikimedia.org/wiki/File:A_machine_that_reads_dreams_and_translates_them_into_images_-_by_Midjourney.png), credited to Midjourney | Public domain; page categorises it under `PD-algorithm` | Midjourney |
| `generated-midjourney-abandoned-windmill` | generated | [Abandoned windmill field](https://commons.wikimedia.org/wiki/File:Abandoned_windmill_field.png), described as a Midjourney AI-generated image | Public domain; page categorises it under `PD-algorithm` | Midjourney |
| `generated-stable-diffusion-cyberpunk-city` | generated | [Cyberpunk city created by Stable Diffusion](https://commons.wikimedia.org/wiki/File:Cyberpunk_city_created_by_Stable_Diffusion.webp), with prompt and Stable Diffusion credit | CC0 | Stable Diffusion |
| `generated-stable-diffusion-3-5-cloudy-valley` | generated | [Late Afternoon Cloudy Valley](https://commons.wikimedia.org/wiki/File:Late_Afternoon_Cloudy_Valley_(SD3.5).webp), described as a synthograph made with Stable Diffusion 3.5 Large | Public domain; page categorises it under `PD-algorithm` | Stable Diffusion 3.5 Large |
| `generated-stable-diffusion-1-5-scenic-valley` | generated | [Scenic Valley in the Afternoon](https://commons.wikimedia.org/wiki/File:Scenic_Valley_in_the_Afternoon_(SD1.5).jpg), described as a Stable Diffusion 1.5 text-to-image work | Public domain; page categorises it under `PD-algorithm` | Stable Diffusion 1.5 |

The Commons [AI-generated media guidance](https://commons.wikimedia.org/wiki/Commons:AI-generated_media/en) and [PD-algorithm template](https://commons.wikimedia.org/wiki/Template:PD-algorithm) explain the source site's treatment of algorithmically generated works. “Public domain” here reports the source page's stated status; it is not a legal opinion for every jurisdiction. The source pages also document prompts and credits where available. A source description is the reason for the `generated` label; the label is not inferred from visual appearance.

This batch deliberately excludes the repository's procedural and signed provenance fixtures. Those files demonstrate metadata/C2PA plumbing and do not establish AI-generation ground truth. It also excludes faces and identifiable people from the selected visual examples. Wikimedia returned HTTP 429 during collection, so the non-generated examples were obtained from independent primary hosts below. Access limits were respected and no image was uploaded. These selected examples do not support a representative accuracy estimate, calibrated confidence, or a production threshold.

The generated images are source examples from a single hosting ecosystem and are visually biased toward landscapes, objects, and stylised scenes. The generators, prompts, post-processing, thumbnail resizing, and Commons curation can all create shortcuts for a visual classifier. Any future comparison should keep source, resize policy, and label provenance visible and should report per-source results rather than presenting a single number.

To verify the local files without contacting any service, run:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('.cache/visual-clues-eval')
for sample in json.loads((root / 'manifest.json').read_text())['samples']:
    actual = hashlib.sha256((root / sample['path']).read_bytes()).hexdigest()
    assert actual == sample['sha256'], sample['id']
print('verified', len(json.loads((root / 'manifest.json').read_text())['samples']), 'samples')
PY
```

## Non-generated additions

| IDs | Source and license | Label basis and limitations |
| --- | --- | --- |
| `skimage-coffee`, `skimage-chelsea` | [scikit-image data](https://scikit-image.org/docs/stable/api/skimage.data.html), CC0 photographs by Rachel Michetti and Stefan van der Walt | Source-described photographs. The downloaded bytes match the upstream v0.25.2 registry hashes; possible detector training overlap is unknown. |
| `skimage-grass`, `skimage-brick` | [scikit-image source and processing descriptions](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py), CC0 | Historical photographic texture sources cropped/transformed and converted to grayscale by scikit-image. These are not modern untouched camera originals. |
| `van-gogh-wheat-field` | [Met collection record 436535](https://collectionapi.metmuseum.org/public/collection/v1/objects/436535), public domain / Open Access CC0 | Vincent van Gogh, Wheat Field with Cypresses. The museum API marks it public domain. A single historical painting does not represent all artwork. |
| `browser-chart` | [Local HTML fixture](../experiments/visual-clues/fixtures/screenshot.html), purpose-made with no third-party imagery | Chromium screenshot of assistant-authored HTML/CSS. It is a non-image-model rasterization, not evidence of human authorship. |

The [Met API documentation](https://metmuseum.github.io/) describes its Open Access data and public-domain images. Museum-hosted image access was used only for this one available work. The screenshot source is reproducible, but its byte hash can change with browser/font versions; the data preparation script fails rather than silently relabelling a different file.

Run `pnpm visual:data` to retrieve the pinned public sample bytes and render the local screenshot; each is checked against the frozen manifest. This downloads public evaluation data only. It never sends a user image to a service.
