# Provider register and activation gates

Documentation reviewed **26 December 2026** (Google Verify AI re-verified against `2026-12-23 UTC` docs; OpenAI, Microsoft, AWS, and Meta last reviewed **14 September 2026**). This is a documentation review, **not** a live credential, billing or integration test. All remote adapters start disabled by default.

## Decisions

| Checker        | Documented capability                                                                                                                                                                                                         | MVP decision                          | Cost/access position                                                                                                              |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Local C2PA     | Browser SDK for reading/validating supported Content Credentials [S1]                                                                                                                                                         | Required                              | Local execution; no remote verification API required. Hosting/build costs remain.                                                 |
| Local metadata | Inspect supported fields in received bytes                                                                                                                                                                                    | Required                              | Local execution; no detector API required.                                                                                        |
| OpenAI         | Content Provenance API; image C2PA and SynthID results [S2, S3]                                                                                                                                                               | First remote target                   | Organisation access and strict limits apply. A detector price has not been established in this review.                            |
| Microsoft      | Microsoft-issued C2PA and imperceptible watermark detection [S4, S5]                                                                                                                                                          | Conditional extension                 | Microsoft describes free verification tools, including an API [S6]. Confirm account eligibility and related infrastructure costs. |
| AWS            | Titan Image Generator G1 / Nova Canvas watermark API, public preview [S7]                                                                                                                                                     | Conditional extension                 | Preview access/SDK path needs testing; price not established.                                                                     |
| Google         | Allowlist-only Verify AI API (`ai-content-detection:detectContent`): statistical AI likelihood (`VERY_LOW`–`VERY_HIGH`) + C2PA manifest verification; in-memory processing with no retention/training on global endpoint [S8] | Adapter implemented; activation gated | Allowlist approval required via Google Cloud form; pricing not publicly published; Gemini API has no SynthID detection endpoint.  |
| Meta           | No production detector integration independently verified in this review                                                                                                                                                      | Deferred                              | Do not equate a research implementation with production coverage.                                                                 |

**Unknown price is not zero price.** Do not substitute image-generation or generic moderation pricing for verification pricing. Do not activate paid services, change account plans, or accept material new terms just to complete a coding task.

## OpenAI adapter

The documented synchronous endpoint is `POST https://api.openai.com/v1/content_provenance_checks`, taking a multipart `file`. Images produce separate C2PA/SynthID results. The guide lists JPEG/PNG/WebP, a 50 MiB file maximum, access-related 404s and rate-related 429s. Crucially, this endpoint is **not eligible for Zero Data Retention**. [S2, S3]

Implementation decisions: send directly from the Worker with a secret bearer key; retain our stricter application size limit; preserve unknown model/time as null; do not upload to the Files API or invent polling. Normalise each returned technique separately. An omitted technique is not a negative result.

Treat untrusted/invalid C2PA states conservatively even when other entries are positive. Never assume the API checks Google's own images merely because its watermark technique is called SynthID.

**Gate:** real account access, provider terms/retention reviewed, cost position recorded, quota configured, known-positive and negative fixture tests, schema/error tests. Failure keeps the adapter unavailable, not a mock.

## Microsoft adapter

The documented request is `POST {endpoint}/contentsafety/provenance:detect?api-version=2026-07-01-preview`. It accepts a media `content.uri`, returns `202` and an `Operation-Location`, and checks Microsoft-issued signals. This is not the same upload/synchronous contract as OpenAI. [S4, S5]

**Gate:** test the exact resource/region, authentication, polling contract and permitted media-URI storage. Do not assume an R2 URL is accepted merely because it is HTTPS. If temporary storage is required, obtain owner approval for that architecture and privacy change before activation. Define restricted access, expiry, deletion and failure cleanup; no public bucket or permanent image URL.

An asynchronous adapter must validate the operation URL against its configured provider origin and path, honour polling guidance, enforce a deadline, and avoid duplicate submission. Polling status is not repeatedly resubmitting the image.

Microsoft describes its provenance verification tools as free [S6]; that does not establish free storage, egress, Worker execution, unlimited volume, or permanent commercial terms.

## AWS adapter

AWS documents a public-preview watermark detector for Titan Image Generator G1 and Nova Canvas in `us-east-1` and `us-west-2`. Its guide warns that the detector APIs are not available in the latest SDKs and describes a preview SDK arrangement. The console section accepts JPG/PNG up to 18 MB; do not assume that console limit alone defines the complete API contract. [S7]

**Gate:** obtain and record the actual preview API/SDK request schema, account permission, limits, response fields, pricing and retention terms. Demonstrate a signed request from the Cloudflare runtime. Do not invent a REST route or assume the current JavaScript Bedrock package exports the preview method.

A documented, tested raw REST integration may avoid a large SDK, but only once its contract and AWS request signing are verified. Otherwise ship without this adapter. Do not run a Python service solely to pretend an unverified preview API is a finished MVP feature.

## Google and Meta

Google's Gemini API (`generativelanguage.googleapis.com`) embeds SynthID watermarks on generated images but exposes no public watermark-detection endpoint. Google's documented programmatic service is **Google Cloud Verify AI** (`POST https://aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/global/publishers/google/models/ai-content-detection:detectContent`), which is **allowlist-only** [S8] and returns both a statistical `aiGeneratedLikelihood` level (`VERY_LOW`–`VERY_HIGH`) and `c2pa[]` manifest verification (processing media in memory without storage, retention, or training on the global endpoint).

The Cloudflare Worker adapter (`worker/providers/google.ts`, `worker/providers/googleAuth.ts`) and opt-in diagnostic CLI (`scripts/google-live-check.mjs`) are implemented and fail-closed. Because `aiGeneratedLikelihood` is probabilistic/statistical and `VALID_MANIFEST` does not expose the issuing CA, the adapter maps `aiGeneratedLikelihood` as an external statistical clue (never authoritative cryptographic proof or a C2PA override) and maps `VALID_MANIFEST` conservatively as `valid_untrusted`. See [docs/provider-validation/google.md](provider-validation/google.md) for the exact allowlist, pricing, live-fixture, and secret-provisioning gates required before activation.

A consumer web verifier, access application, or open research model is not an approved production API. Do not scrape logged-in verification pages, ask a general vision model to guess whether a watermark is present, or use a research checkpoint to assert a vendor watermark without evidence of compatibility. Meta remains unverified/deferred in this register.

## Activation record required for every remote provider

Create a dated entry under `docs/provider-validation/<provider>.md` only when the work has actually happened. It must record:

1. Official documentation and exact API version/SDK; account/region eligibility without exposing secrets.
2. Tested image formats, byte/dimension restrictions, response mapping, rate limits and timeout behaviour.
3. Cost evidence or a documented account/provider confirmation; owner-approved maximum daily request count. Missing price remains `unknown` and disabled.
4. Provider data handling, training/retention terms and the exact disclosure shown to uploaders.
5. Real positive/negative tests, separately labelled mock tests, date, and a redacted result fixture.
6. An explicit enable decision, owner approval where needed, and a working disable switch.

Use a known source file for positive tests; a transformed image is a robustness test, not guaranteed positive ground truth. Do not use users' private photos as fixtures. Do not commit keys, raw service logs, prompts or identifiable image content.

## Sources

- **S1 — Content Authenticity Initiative, browser SDK:** https://opensource.contentauthenticity.org/docs/sdk-repos/c2pa-js/packages/c2pa-web/
- **S2 — OpenAI, endpoint reference:** https://developers.openai.com/api/reference/cli/resources/content_provenance_checks/methods/create
- **S3 — OpenAI, content provenance guide:** https://developers.openai.com/api/docs/guides/content-provenance
- **S4 — Microsoft, provenance overview:** https://learn.microsoft.com/en-us/azure/ai-services/content-safety/concepts/provenance-detection
- **S5 — Microsoft, REST contract:** https://learn.microsoft.com/en-us/rest/api/contentsafety/content-provenance-operations/detect?view=rest-contentsafety-2026-07-01-preview
- **S6 — Microsoft, provenance disclosure and free tools:** https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/content-safety/provenance-disclosure
- **S7 — AWS, Titan guide / watermark detection section:** https://docs.aws.amazon.com/bedrock/latest/userguide/titan-image-models.html
- **S8 — Google Cloud, Verify AI (`ai-content-detection:detectContent`):** https://docs.cloud.google.com/gemini/platform/models/safety/verify-ai
- **S9 — Cloudflare, React + Vite:** https://developers.cloudflare.com/workers/framework-guides/web-apps/react/
- **S10 — Cloudflare, static assets:** https://developers.cloudflare.com/workers/static-assets/
- **S11 — Cloudflare, runtime limits:** https://developers.cloudflare.com/workers/platform/limits/
- **S12 — GitHub CLI, repository creation:** https://cli.github.com/manual/gh_repo_create

These pages establish documented capabilities, not access to James's accounts. Recheck them when implementing and enabling each feature.
