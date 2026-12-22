# Image check experience and evidence guidance

Updated 19 September 2026. This is an implemented local UI update; it does not activate a provider or deploy the site.

The page now pairs the file/link input with a short explanation of signed records, editable AI clues and coverage limits. File selection works through a native keyboard-accessible button. After a scan, focus moves to the result; resetting clears the link and returns focus to file selection. Pasted images retain the metadata-loss warning.

Results show a qualitative evidence description and a practical next step. These descriptions derive from the same completed findings as the headline, and distinguish trusted provenance, provider-reported signals, unsigned hints, unknown signers, failed validation and missing evidence. They are not estimates of the probability that an image was AI-generated. Each finding has expandable method, validation, scope and source-field details; coverage remains visible independently of the verdict. The local file fingerprint and technical output are available on demand.

The update preserves original-byte inspection, local report downloads, per-image provider consent and production activation gates. No new dependency, classifier, analytics, image storage or public deployment was added. The existing OpenAI development integration was not exercised against a live provider during this work.

## New features

- Two bundled synthetic examples run through the real local detectors. Their results clearly identify them as demonstrations rather than known-source AI images.
- Copy a concise result summary with its caveats, or download a standalone printable HTML report. Manual copy is available if clipboard access fails. The original JSON export remains under Report options. Reports include scan time, coverage, evidence guidance, credential verification and recorded history, without an embedded image, filename, source URL or prompt.
- Credential verification separately explains image binding, signature integrity, signer trust and supported timestamp evidence. Rows require the corresponding validation codes; an overall trust state cannot automatically mark every check passed. A valid signature can coexist with a failed image binding, while the failed overall verification stays explicit.
- Recorded image history translates supported action names into plain language. It keeps declared generation, editing and source ingredients distinct, retains unverified-record warnings, and does not infer chronology from array order.
- Completed local findings appear while the remaining check runs. A stalled check retains those findings, and Retry local checks reuses the exact received file in a fresh scan. A failed SHA-256 calculation does not discard evidence.
- Drop a file anywhere on the page, including over a previous result. A page overlay shows where to drop; multi-file rejection and normal editable-field behaviour are preserved.
- Open a larger image preview by keyboard or touch. It uses the same local image URL, fits narrow screens, and closes when the selected image changes.
- Copy the original file's SHA-256 fingerprint or compare it locally with a fingerprint in a saved report. Comparison accepts upper/lowercase hex, validates the full 64-character value, and explains that matching bytes do not establish authorship or authenticate a report. Clipboard denial offers selected text for manual copying.
- Long evidence lists show 20 findings per page with keyboard focus moved to the evidence heading. Changing images resets the page; exports retain all findings.
- Refresh unavailable service information without uploading an image or replacing the local scan. Provider selection stays unchecked after recovery.

## Reliability and interpretation

Metadata readers bound container traversal, malformed or skipped fields produce incomplete coverage, and tool matching avoids accidental substring matches. URL acquisition rejects oversized declared responses early and releases stream readers. Image size is checked before reading a local Blob.

Preview media types come from the verified container; detector input bytes and file fingerprints are unchanged even when the browser declares the wrong type. A preview decode failure displays a useful fallback and leaves the scan intact. Technical output is bounded before JSON serialization to 256 KiB and 128 nesting levels, with an explicit omission notice. This display limit does not alter detector findings.

Local analysis receives the original File/Blob. Preview data is never used as detector input. A WebKit test initially blocked same-origin Blob URLs and incorrectly made original File reads appear broken; correcting the test interception restored both metadata reads and previews without changing the app's byte handling.

Optional provider requests have a separate cancellation signal. They remain available only after local verification finishes; cancelling or retrying one cannot prevent a pending fingerprint from completing. Replacing the image or resetting aborts both local work and provider requests, and late responses from an old attempt are ignored.

Parser and SDK exceptions use fixed, descriptive error messages instead of echoing embedded file information into the result or technical output. Optional-check completion and cancellation have live status announcements, and metadata limits use plain-language explanations.

Light-theme placeholder text was darkened from `#6d807a` to `#63766f`. Its calculated contrast against the white input background increased from 4.18:1 to 4.83:1, above the [WCAG normal-text minimum](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html). This targeted check is not a complete accessibility conformance assessment.

PNG `eXIf` and WebP `EXIF` chunks now use the same bounded, privacy-conscious TIFF reader as JPEG. Their Software fields can contribute unsigned tool hints; private DateTime values remain redacted. This adds metadata coverage without changing or converting the received image.

PNG XMP in the exact `XML:com.adobe.xmp` iTXt field is now supported, including bounded deflate packets. The curated reader accepts CreatorTool as an element or compact RDF attribute in a supported image description. It checks namespace bindings and resource scope, ignores comment/CDATA lookalikes, and bounds element count and nesting. Malformed supported declarations and unresolved resource identities produce partial coverage. It does not load external XML references or retain the full packet; this is a deliberately limited XMP reader, not a general XML validator.

The remote client bounds response size and duration, validates provider and scan identity, and rejects invalid event sequences. It buffers provider findings until the complete response passes validation. A truncated or stalled response cannot appear as a completed positive finding. Automated remote transport tests are mocks, not evidence of provider access or detector accuracy.

The C2PA mapper handles supported v2 source-type templates, keeps validation scoped to the active manifest, and does not use a signing timestamp as an image generation time. See [the interpretation rules and primary references](c2pa-interpretation.md).

## Scope interpretation

The scope mapper now distinguishes generated media from AI composites and enhancement. A camera capture record can coexist with an AI edit or AI ingredient without automatically producing a conflict. A trusted generation claim alongside a trusted capture claim still requires review. Scope and validation are retained in the individual findings and report.

References checked for these mappings: [C2PA actions and digital source types](https://spec.c2pa.org/specifications/specifications/2.1/specs/C2PA_Specification.html), [IPTC digital source type definitions](https://iptc.org/news/newscodes-2024-q3-release-including-media-topic-and-digital-source-type-updates/), and [C2PA AI editing guidance](https://spec.c2pa.org/specifications/specifications/2.2/guidance/Guidance.html).

## Validation

Commands run successfully for this update:

- `pnpm lint` — passed.
- `pnpm typecheck` — passed.
- `pnpm test` — 170 tests passed across 16 files.
- `pnpm test:workers` — 39 tests passed across 4 files; provider transport is mocked.
- `pnpm test:e2e` — 51 tests passed in the integrated run, including fingerprint comparison, paged evidence, preview recovery, cancellation recovery, and SDK error redaction checks.
- `pnpm test:preview` — production build succeeded and the built Worker browser test passed. This verifies local scans, security headers, absence of external scan requests and disabled production providers.
- Focused compatibility suite over local HTTPS — 4/4 Firefox and 4/4 Linux WebKit checks passed. Setup and limitations are in [browser compatibility](browser-compatibility.md).
- `git diff --check` — passed.

The browser checks cover evidence-strength wording, keyboard file selection, result/reset focus, expandable evidence, dialog Escape/focus restoration, samples, report exports, partial progress and recovery, consent and interrupted remote responses, credential panels, page-wide drops, and 320px layouts in both colour schemes. Automated provider checks do not send live image data.

The full browser suite uses Chromium 153.0.8010.12. Additional Firefox and Linux WebKit checks are recorded in [browser compatibility](browser-compatibility.md). Narrow viewport checks are desktop browser emulation, not tests on physical iOS/Android devices or Apple's Safari application.

## Remaining release gates

Public remote checks remain subject to the [existing activation record](provider-validation/openai.md): known-positive live evidence, price/quota decisions, terms and retention review, abuse controls and deployment approval. This UI work does not change those gates or establish universal AI detection coverage.
