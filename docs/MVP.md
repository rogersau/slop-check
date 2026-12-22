# MVP specification

**Working name:** Image Provenance  
**Owner:** James Rogers / `rogersau`  
**Hosting target:** Cloudflare  
**Specification date:** 14 September 2026  
**Status:** proposed implementation; not shipped

## 1. Purpose and boundary

Build the simplest useful image-provenance checker: acquire one image, inspect every supported local signal, optionally ask available authoritative providers, and explain what was and was not found.

“Check as much as possible” means all applicable, implemented checks that are available and authorised for this scan. It does not mean silently uploading to every vendor or claiming universal coverage.

The core release must work without provider credentials. Launch it as a **Content Credentials and metadata checker** until a real watermark integration has passed its activation gates. Only then advertise that particular watermark coverage.

No accounts, subscriptions, saved scans, batch processing, public result URLs, browser extension, camera capture flow, reverse-image search, video/audio support, or generic “looks AI-generated” classifier. No mandatory setup for the person checking an image.

**Evaluation exception approved 19 September 2026:** an isolated local visual-classifier prototype
and benchmark is permitted under `experiments/visual-clues`. It is not part of the public checker
or its provenance verdict. See [model research](visual-clues-model-research.md) and the experiment's
README for its measured results and release decision.

## 2. The page

### Empty state

Use a single responsive page with an input area occupying the available viewport (`min-height: 100dvh`, not a fixed-height scroll trap). The page has:

- A small product name; the main instruction **“Drop an image or paste one here.”**
- A large drop target with a normal **Choose image** button and accessible file input.
- A compact URL field labelled **“Or paste a direct image link”**, with a **Check** button and Enter submission.
- Small supporting text: **“Local checks run in your browser. Additional provider checks are optional.”**
- Discreet **Coverage** and **Privacy** controls opening inline details or accessible dialogs.

No marketing hero, pricing cards, testimonials, login button, sidebar, or large explanation before the input. Do not autofocus an editable field on mobile and force the keyboard open.

### Input behaviour

| Input         | Required behaviour                                                                                                                                                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| File chooser  | Selecting one valid image starts local checks without a second submit action.                                                                                                   |
| Drag and drop | Highlight the page on file drag; prevent accidental navigation; accept one image.                                                                                               |
| Paste image   | Handle the user's paste event. Prefer actual image bytes over clipboard HTML or text. Start local checks immediately.                                                           |
| Paste URL     | Into the URL field: preserve normal editing; Check/Enter starts acquisition. Outside editable controls: populate the field and focus Check, without a surprise network request. |
| Mobile        | The chooser remains the guaranteed fallback when clipboard APIs are unavailable.                                                                                                |

Never read the clipboard on page load or continuously. Do not execute clipboard HTML or discover/fetch URLs from it. Do not hijack paste inside an unrelated text input. If several images are provided, ask for one through an inline error rather than choosing one silently.

The file chooser means **select**, not necessarily upload. Product copy must reflect that distinction.

### Supported inputs and limits

MVP supports still JPEG, PNG, and WebP images. Application limits are **10 MiB**, **40 million pixels**, and **16,384 pixels on either side**. These are product safety limits, not claimed provider limits. Reject animation, SVG, GIF, HEIC/HEIF, AVIF, PDFs, archives, empty files, and unsupported or malformed containers with a useful message. Do not convert them invisibly to gain compatibility.

Verify container signatures and bounded dimension headers; do not trust filenames, browser MIME declarations, or URL extensions. Skip the decoded preview above 16 million pixels while retaining eligible byte-level checks. A missing preview is not a failed provenance check.

Keep the exact received `File`/`Blob` immutable. An optional preview is separate and never used as evidence input. Hash the received bytes locally with SHA-256 for report identity; do not transmit the hash by default.

For clipboard input show: **“Pasting can remove original metadata. Checking the original downloaded file may find more information.”** Do not claim the app can recover metadata already removed before receipt.

### URL acquisition: deliberate MVP limitation

Support direct public HTTPS image URLs through a browser `fetch`, without credentials or referrer. Submit only after Check/Enter. Reject embedded credentials, non-HTTPS schemes, non-default ports, obvious local/private destinations and all IP-literal hosts. Do not follow redirects automatically.

A browser can display an image while still being unable to read its bytes because of CORS. On a CORS failure, redirect, blocked request, or non-image response, explain: **“This site does not allow us to read the original image. Download it and drop the file here instead.”**

The core MVP **does not include an arbitrary server-side fetch proxy**. Consequently not every pasted image URL will work. Social-post and webpage links are not scraped. Broader URL import is a later, explicitly secured feature, not a hidden promise. See [architecture](ARCHITECTURE.md#6-url-and-untrusted-reference-handling).

## 3. Scan flow

1. Acquire and validate the received bytes. Show a preview when safe.
2. Start local metadata inspection and C2PA verification in a dedicated browser worker. Update each result independently.
3. Present local findings immediately. Do not wait for remote configuration or hide local results behind a spinner.
4. Show **Run additional checks** with the currently available providers. Do not suggest unavailable integrations have run.
5. Before the first external check, show which named providers will receive the original image, including embedded metadata, via our Cloudflare Worker. Require deliberate provider selection and confirmation. All providers start unchecked.
6. Run the selected, available checks, with bounded concurrency. Keep local results visible and add remote findings as they arrive.
7. Offer **Check another image** and **Download report**. The page remains the same page throughout.

Consent applies only to the current scan and exact provider set. Replacing the image or adding a provider requires new consent. Do not persist consent across visits. Cancelling a request cannot recall bytes already sent; explain this in the privacy details.

A new image aborts the previous scan, revokes preview URLs, disposes old readers and clears consent. Every asynchronous update carries a scan ID; stale updates cannot overwrite the new image's results.

## 4. Local checks

### File and metadata inspection

Show format, dimensions, byte size, input method, and optional local hash. Inspect supported EXIF/XMP and bounded PNG text fields for documented creation/editing tools and common generation metadata. Record the exact field that supports a finding.

Unsigned software names, prompts, workflow JSON, model names, and timestamps are **editable hints**, never verified authorship. Absence of camera information is not an AI signal. Presence of camera information does not prove a natural photograph.

Avoid a speculative metadata rules engine. Start with a small, explicit, fixture-tested rule table. Do not infer a specific model from a filename or match arbitrary prompt text against provider names. Do not display GPS, personal fields, or full prompts by default.

### C2PA / Content Credentials

Use the maintained Content Authenticity Initiative browser SDK and WebAssembly, not a hand-written cryptographic verifier. Its browser implementation is documented in [S1](PROVIDERS.md#sources).

Distinguish separately:

- Manifest presence and whether supported assertions could be read.
- Asset binding, assertion integrity and signature validation.
- Whether the signer chains to the configured trust policy.
- What the signed actions actually assert: generation, editing, capture, or use of an ingredient.

A parseable manifest is not automatically valid. A cryptographically valid signature is not automatically a trusted identity. A trusted camera/capture credential is not an AI-generation finding. Adobe software appearing in an edit history is not, by itself, evidence of generative AI.

Inspect the active claim and available validated history. Attribute an AI-marked ingredient to that ingredient/history, rather than labelling the entire final image fully AI-generated. Never infer “entire image generated” where the assertion only establishes an AI edit or component.

Local mode must not fetch embedded manifest URLs, ingredient assets, thumbnails, certificate URLs, or revocation endpoints. Bundle the selected trust snapshot with the build; disclose its date and verification limitations. Mark missing external material or unsupported assertions **incomplete**, not cleanly absent. No claim of C2PA certification/conformance is made merely by using the SDK.

## 5. Provider scope

The [provider register](PROVIDERS.md) is the source of truth. Core local checks are required; remote integrations are independently gated:

| Priority              | Integration                    | Release decision                                                                                     |
| --------------------- | ------------------------------ | ---------------------------------------------------------------------------------------------------- |
| Required              | Local C2PA plus metadata       | Must operate without keys or image upload.                                                           |
| First remote target   | OpenAI provenance              | Implement after credentials, actual access, acceptable data handling, and cost/rate verification.    |
| Conditional extension | Microsoft provenance           | Keep disabled until its asynchronous, URI-based workflow fits an explicitly approved design.         |
| Conditional extension | AWS watermark detector         | Keep disabled until the preview request/SDK contract and account access are tested.                  |
| Deferred              | Google / Meta watermark checks | Do not invent an authoritative integration from a research model, consumer interface, or classifier. |

Do not stop all checks after the first positive: other applicable checks can reveal editing history or conflicting provenance. Do not treat a provider's failure to recognise a third-party C2PA issuer as invalidating a locally valid credential.

## 6. Results and interpretation

### Layout

Replace the empty state with a compact preview and headline. Under it show an evidence list with expandable technical details and a separate coverage summary. Each row identifies the checker, technique, result and whether processing was local or external.

States must include: **queued, running, completed, skipped, unavailable, error, cancelled**. A completed check can report detected, not detected, inconclusive, or a credential validation state. Unavailable, unsupported input, timeout and error must never be mapped to “not detected.”

Group rows by provider, but retain separate C2PA and watermark findings from the same response. Preserve explicit nulls for unknown model or generation time. Do not guess those fields.

### Headline rules, evaluated in order

1. **“AI provenance found”** when a supported provider explicitly reports its watermark, or a validated claim with an accepted signer explicitly establishes AI generation/modification. Say which mechanism and what scope it establishes. This is evidence of provenance, not a guarantee that the depicted event is true or false.
2. **“AI-related information found”** for unsigned AI metadata or an AI claim whose signer is not trusted. Explain that it is not verified origin.
3. **“Content Credentials found”** for validated credentials without sufficient AI-generation evidence. Do not equate this with “AI detected” or “real.”
4. **“Credentials could not be verified”** for invalid or incompletely validated credentials without stronger positive evidence. Do not accuse the uploader of tampering.
5. **“No supported provenance signals found”** when completed checks found none. Always append the coverage limitation.
6. **“Checks incomplete”** when no meaningful check completed. Explain errors and available recovery actions.

Coverage is independent of the headline. A positive finding can coexist with unavailable providers or failed checks; show both. Where evidence appears inconsistent, show **“Findings need review”** and the underlying claims instead of overriding one silently or producing an overall confidence score.

Always show: **“No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.”** [S2/S3](PROVIDERS.md#sources)

Never use a generic percentage, a “100% authentic” badge, or a single green tick implying universal verification.

### Report

Generate a JSON report in the browser, on request. Include schema version, app version, UTC scan time, local SHA-256, input method, supported check results, skipped/error reasons, provider IDs, trust-policy snapshot date, and caveats. No original image, full source URL, GPS, prompts, filename, or arbitrary raw provider payload by default. No upload is needed to download the report.

## 7. Accessibility and responsiveness

All actions work by keyboard and touch. The file input has a visible label; focus remains visible; dialogs have correct focus management; status changes use a polite live region. Colour is never the only signal. Respect reduced motion and support narrow screens without horizontal scrolling. Drag-and-drop and clipboard shortcuts are enhancements, not the only input methods.

Show real stage progress, not a fabricated percent-complete animation. Give cancellation and per-check retry where useful. A failure in one parser or provider must not erase other evidence.

## 8. MVP acceptance criteria

- A local file or pasted image starts checks immediately and needs no account or key.
- Original received bytes reach every applicable checker unchanged.
- File-based local scans produce **no image-dependent network requests**, including indirect manifest/certificate fetches.
- Direct URL input works when byte access is allowed; CORS and unsupported webpage links have a clear download-and-drop fallback.
- Valid AI credentials, valid non-AI credentials, untrusted signers, corrupt credentials, missing credentials and unsigned metadata each produce distinct tested results.
- The app still works locally when the API, capability endpoint or any external provider is unavailable.
- Remote providers receive nothing before per-scan consent; only selected enabled providers run.
- All check failures remain failures, never negative detector results.
- Replacing/cancelling an image prevents stale updates and releases app-held image resources.
- Coverage and the negative-result caveat remain visible in every completed report.
- External coverage is advertised only after a recorded real integration test and activation review.
- No claim that the GitHub repository or deployed website exists is made solely because this specification exists.
