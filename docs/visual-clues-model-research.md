# Visual AI clues model research

Research snapshot: 19 September 2026. This note covers an optional browser experiment only. The model output must remain a separately labelled visual clue; it cannot replace Content Credentials, metadata, or provider evidence and must not be presented as authorship proof.

## Candidate and reproducibility

The requested candidate is [`onnx-community/ai-image-detect-distilled-ONNX`](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/tree/7f067e23521eeb6d6525221af82c613fb746aaff), pinned to revision [`7f067e23521eeb6d6525221af82c613fb746aaff`](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/commit/7f067e23521eeb6d6525221af82c613fb746aaff). Its card says that it is an automatically converted ONNX copy of [`jacoballessio/ai-image-detect-distilled`](https://huggingface.co/jacoballessio/ai-image-detect-distilled/tree/4098d40c873a2e38404ea378a8284f33125bd90c), whose current referenced revision is `4098d40c873a2e38404ea378a8284f33125bd90c`. The ONNX card provides the intended Transformers.js entry point and lists full-precision, half-precision, integer, and 4-bit files.

The model card and YAML metadata say `mit`, but neither the pinned ONNX repository nor the pinned original repository has a `LICENSE` file in its file listing. Record this upstream MIT declaration and attribution when preparing distribution; this review has not verified a separate license notice. The experiment keeps the downloaded weights in an ignored local cache instead of bundling them in the product. The exact revision and selected weight-file hash must be retained with any experiment; the local prototype currently pins `onnx/model_quantized.onnx` at SHA-256 `2851ac1386acd399576a205efce6d9e10e4167363317b74fa8259065a9ee7540` (15,258,532 bytes). The expected hash matches the upstream Hugging Face LFS metadata and is checked against the downloaded bytes; it is not a signed publisher attestation.

## Model contract

The pinned [`config.json`](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/raw/7f067e23521eeb6d6525221af82c613fb746aaff/config.json) describes a `ViTForImageClassification` with three input channels and a 224 by 224 image. Its semantic output mapping is `0 = fake` and `1 = real`. The [`preprocessor_config.json`](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/raw/7f067e23521eeb6d6525221af82c613fb746aaff/preprocessor_config.json) requests resize, rescale by `1/255`, and per-channel normalization with mean and standard deviation `0.5`; `resample: 2` is the reference Transformers/PIL bilinear setting. `do_convert_rgb` is `null`, so the browser path should explicitly make a three-channel RGB copy and record that assumption.

The JSON config exposes labels and image dimensions, but it does not document the ONNX graph's tensor names. The prototype should use the Transformers.js image-classification pipeline or inspect `session.inputNames` and `session.outputNames` at load time rather than hard-code names. The pipeline abstraction is the supported path shown by the model card.

There is a preprocessing parity risk. The repository uses `@huggingface/transformers` 4.3.0, whose browser image utility resizes with canvas `drawImage` and currently leaves a `TODO` for honoring the requested `resample` method; its non-browser path can honor the reference resampling setting. A browser score therefore must be benchmarked using the exact shipped runtime. It must not be described as Python preprocessing parity until that comparison is measured.

## What the model card supports, and what it does not

The original card says the distilled ViT was trained from three comparisons: Midjourney versus real images, Stable Diffusion versus real images, and Stable Diffusion fine-tunings versus real images. It reports 74% accuracy on a held-out validation set and 72% on a custom set of self-captured and online-sourced images. These are self-reported aggregate accuracy figures, with no published calibration, class-conditional results, sample counts, confidence intervals, or independent replication in the card. The card also contains an internal inconsistency: its evaluation metadata and performance section say 74%, its key-insight section says 75%, and the claimed five-point advantage conflicts with the listed comparison values of 89% and 79%.

The training description does not establish coverage for current generators, image-to-image edits, compositing, photographs with heavy recompression, screenshots, crops, social-media transformations, or images outside those data sources. The card itself lists broader real-world data, error analysis, new generators, and domain-specific evaluation as future work. The safe interpretation is therefore “a small classifier trained on a narrow real/fake benchmark,” not “an AI image detector that has been validated for this site.”

## Browser runtime

The official [Transformers.js documentation](https://huggingface.co/docs/transformers.js) says that Transformers.js runs ONNX models in the browser, uses WASM/CPU by default, and can request WebGPU. Its [pipeline documentation](https://huggingface.co/docs/transformers.js/pipelines) says that the pipeline performs preprocessing and postprocessing and supports models with ONNX weights. [ONNX Runtime Web's WebGPU guide](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) describes WebGPU as available in current Chrome and Edge and notes that WASM remains the fallback for lightweight models; the Transformers.js guide also calls WebGPU experimental in some browsers.

This establishes a plausible browser runtime, not compatibility with every target browser or every quantized variant of this checkpoint. The experiment should:

- run inference in a worker and keep the original received bytes unchanged;
- use a pinned, self-hosted model artifact with its upstream license declaration and attribution recorded;
- smoke-test the selected artifact on the supported Chromium, WebKit, and mobile targets, with a WASM fallback when WebGPU is absent;
- record model-load time, inference time, memory failures, and first-run asset size; and
- treat a runtime or model-load failure as an unavailable visual clue, never as a negative detection.

## Score and UI interpretation

The labels `fake` and `real` are the model's learned classes, not “AI-generated” and “human-made.” Hugging Face documents image-classifier `logits` as scores before softmax, while the Transformers.js pipeline exposes a class `score`. That output is a relative classifier output for this training distribution. It is not a calibrated probability that an image was AI-generated, and it is not evidence of who made or signed the image.

The UI should call the result a **visual model clue** and use qualitative language such as “the visual model leans toward its synthetic-image training class” or “the visual model did not find a strong clue.” Do not show a percentage, confidence badge, authenticity verdict, or a headline that outranks signed provenance. A threshold must not be chosen from the model card's accuracy numbers. First benchmark the exact browser artifact against a held-out set representing the site's supported formats, generators, edits, crops, recompression, and ordinary photographs; then document the threshold, abstention range, false-positive/false-negative tradeoff, and calibration method. Until that exists, expose the experiment only behind an explicit “experimental visual clue” label and preserve an unavailable/uncertain state.

Do not combine this score with C2PA, EXIF, XMP, or provider findings into one number. A visual clue can be absent while signed AI provenance is present, or can conflict with a credential; show both facts and explain the different evidence types.

## Open gates

1. Record upstream license provenance and the required attribution/notice before bundling weights.
2. Verify the selected ONNX file's hash at build time and inspect graph input/output metadata during the prototype.
3. Measure browser preprocessing against the reference processor; the current canvas path does not prove bilinear parity.
4. Build a site-specific, held-out benchmark and choose qualitative result bands only after measuring calibration and abstention.
5. Test browser/runtime limits and model-load failures without sending image bytes to a remote service.

No second model was compared: the requested checkpoint is the only candidate with an immediately published ONNX/Transformers.js path in this review, and a meaningful comparison would require the same revision, license, preprocessing, browser, and independent benchmark evidence.

## Sources

- [Pinned ONNX model card and files](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/tree/7f067e23521eeb6d6525221af82c613fb746aaff)
- [Pinned ONNX README](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/blob/7f067e23521eeb6d6525221af82c613fb746aaff/README.md)
- [Pinned ONNX config](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/raw/7f067e23521eeb6d6525221af82c613fb746aaff/config.json)
- [Pinned ONNX preprocessing config](https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/raw/7f067e23521eeb6d6525221af82c613fb746aaff/preprocessor_config.json)
- [Original model card and training/performance claims](https://huggingface.co/jacoballessio/ai-image-detect-distilled/blob/4098d40c873a2e38404ea378a8284f33125bd90c/README.md)
- [Original pinned file listing](https://huggingface.co/jacoballessio/ai-image-detect-distilled/tree/4098d40c873a2e38404ea378a8284f33125bd90c)
- [ONNX repository API file listing and metadata](https://huggingface.co/api/models/onnx-community/ai-image-detect-distilled-ONNX?revision=7f067e23521eeb6d6525221af82c613fb746aaff)
- [Transformers.js browser runtime](https://huggingface.co/docs/transformers.js)
- [Transformers.js pipeline API](https://huggingface.co/docs/transformers.js/pipelines)
- [Hugging Face model output semantics](https://huggingface.co/docs/transformers/main_classes/output)
- [ONNX Runtime Web WebGPU guide](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
