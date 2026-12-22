# Local verification record (Phases 0–3)

Recorded **15 September 2026** on Linux x86-64. This document records what was
actually executed, not a plan.

## Toolchain

| Component                                    | Version                                      |
| -------------------------------------------- | -------------------------------------------- |
| Vite+ (`vp`)                                 | 0.3.2                                        |
| Vite (bundled)                               | 8.3.0 (`@voidzero-dev/vite-plus-core@0.3.2`) |
| Rolldown                                     | 1.2.8                                        |
| Vitest (bundled / pinned)                    | 4.1.11                                       |
| Node.js (pinned in `devEngines.runtime`)     | 24.18.0                                      |
| pnpm (pinned in `devEngines.packageManager`) | 12.4.1                                       |
| `@contentauth/c2pa-web`                      | 0.14.6                                       |
| `@contentauth/c2pa-wasm` (transitive)        | 0.11.6                                       |
| `@cloudflare/vite-plugin`                    | 1.54.9                                       |
| Playwright                                   | 1.63.0 (Chromium 153)                        |

The Cloudflare Vite plugin declares `vite ^6.1.0 || ^7.0.0 || ^8.0.0` and builds
through Vite+ (Vite 8 + Rolldown). `vp build` emits the Worker plus hashed client
assets; the SDK WASM and the SDK's worker script are self-hosted from the same
origin.

## SDK behaviour established by experiment

- `createC2pa({ wasmSrc, workerSrc?, settings })` returns `{ reader, builder, dispose }`.
  `reader.fromBlob(mime, blob)` resolves to `null` when no manifest is found.
- `reader.manifestStore()` exposes, separately:
  - `validation_state` (`Invalid` | `Valid` | `Trusted`) and
    `validation_results.activeManifest.{success,informational,failure}` codes
    (integrity and trust, e.g. `claimSignature.validated`,
    `signingCredential.trusted`, `signingCredential.untrusted`,
    `assertion.dataHash.mismatch`),
  - `signature_info` (issuer, algorithm, certificate serial; attestation, not
    identity),
  - assertions/actions and ingredients (what the claim actually says).
- A referenced remote manifest makes `fromBlob` reject with
  `C2pa(RemoteManifestUrl(...))` when remote fetching is disabled. The app maps
  that to `incomplete`, and the URL is not surfaced in the UI or report.
- `workerSrc` is only accepted when its URL uses `https:`. In local HTTP
  development the SDK's own default worker loading is used; the self-hosted
  script is exercised in production builds.

## Network policy proven in tests

Settings passed to `createC2pa`:

```ts
verify: {
  verifyTrust: true,
  verifyAfterReading: true,
  remoteManifestFetch: false,
  ocspFetch: false,
  verifyTimestampTrust: true,
}
trust: { trustAnchors: <bundled production snapshot PEM> }
```

Trust anchors are passed as **PEM text**, not URLs. `resolveTrustSettings` only
fetches values that start with `http`, so bundled anchors cause no requests.

`tests/e2e/c2pa-local.spec.ts`:

1. Records every request from the page and browser context, including worker
   requests, and asserts none is cross-origin and none mentions the
   `example.invalid` remote-manifest host.
2. Warms up the SDK/WASM with one check, then calls `context.setOffline(true)`
   and completes the capture, corrupted, remote-reference and absent-manifest
   checks. No further requests occur.
3. Verifies the untrusted-signer path separately with production anchors only.

## Fixture outcomes observed

| Fixture                                            | Validation state | Finding                                                               |
| -------------------------------------------------- | ---------------- | --------------------------------------------------------------------- |
| `ai-claim-test-root.png` + test anchors            | `Trusted`        | AI generation scope, `trusted`                                        |
| `ai-claim-test-root.png` + production anchors only | `Valid`          | AI generation scope, `valid_untrusted`; `signingCredential.untrusted` |
| `capture-claim-test-root.png` + test anchors       | `Trusted`        | capture scope, no AI finding                                          |
| `corrupted-asset.png`                              | `Invalid`        | `assertion.dataHash.mismatch`                                         |
| `no-manifest.png`                                  | n/a              | `not_detected` / `not_present`                                        |
| `remote-manifest.png`                              | n/a              | `inconclusive` / `incomplete`, no fetch                               |

## Trust policy

Production trust is the C2PA Conformance Program trust list snapshot in
`src/analysis/trust/c2pa-trust-list.pem`:

- Source: `https://github.com/c2pa-org/conformance-public/blob/main/trust-list/C2PA-TRUST-LIST.pem`
- Retrieved: 2026-09-15
- SHA-256: `75cacc98b79ecac33713c7ecfb58d4a0ef383f3c1f886e7409f9e37e8664aea5`
- Certificates: 30

The test root is a separate file (`tests/fixtures/trust/test-roots.pem`,
`FOR TESTING_ONLY`) and is injected as a _user_ anchor only on `localhost` /
`127.0.0.1` (`src/analysis/c2paClient.ts`). A deployed host never accepts it.

## Commands

```bash
vp install
vp run typecheck
vp test run
vp exec playwright install chromium   # once
vp exec playwright test
vp build
```

## Phase 1: input and single-page shell

The page is one responsive surface with a drop target, file chooser, direct-link
field, inline errors and a live region. Acquisition rules are implemented in
`src/acquisition/`:

- Container signatures (PNG, JPEG, WebP) are authoritative; filenames, declared
  MIME types and URL extensions are never trusted.
- Product limits: 10 MiB, 40 megapixels, 16,384 pixels per side. Animated PNG
  and WebP, empty, truncated and unsupported containers are rejected with
  specific messages.
- The exact received bytes are the analysis input. A preview is a separate blob
  URL, is skipped above 16 megapixels, and is revoked on replace, cancel or
  reset. SHA-256 is computed locally from the received bytes.
- URL input requires HTTPS, rejects credentials, non-default ports, IP literals
  and local hostnames, caps the URL at 2,048 characters, uses
  `redirect: "error"`, `cache: "no-store"`, `credentials: "omit"`,
  `referrerPolicy: "no-referrer"`, a 15-second deadline and a bounded reader.
  CORS, redirect and non-image failures show the download-and-drop fallback.
- A scan ID plus reducer (`src/domain/scan.ts`) discards stale updates. A new
  image aborts the previous read and fetch.

Required tests are in `src/acquisition/*.test.ts`, `src/domain/scan.test.ts`
and `tests/e2e/input.spec.ts`. Injecting a synthetic paste event was necessary
because browsers do not expose a programmable clipboard to Playwright; the
handler itself is exercised, while the browser's own clipboard insertion is not.

## Phase 2: local checks and evidence interpretation

`src/analysis/metadata.ts` performs bounded extraction inside the same browser
worker as C2PA verification:

- PNG `tEXt`/`iTXt`/`zTXt`, JPEG Exif `Software`/`DateTime` and JPEG/WebP XMP
  `xmp:CreatorTool`, with offset validation against the file, a 1 MiB
  per-field limit, a 4 MiB cumulative limit, an entry cap and an output cap.
- Prompt-bearing fields (`parameters`, `workflow`, `prompt`, `comment`,
  `description`) record field presence and size but never their values. GPS,
  camera make/model, serial numbers and personal fields are not extracted.
- `src/analysis/metadataRules.ts` is a five-rule explicit table (AI generator
  tool, generation parameters, workflow, editing tool, unknown software).
  Generator names are matched only in tool-name fields, never in prompts.
  Every rule has a supporting fixture in `tests/fixtures/`.

`src/domain/headline.ts` implements the MVP headline order in plain language:
AI provenance ("Made with AI"), AI related ("Possible AI involvement"), Content
Credentials ("Image history found"), unverified credentials ("Image history
couldn't be verified"), no signals ("No background information found") and
incomplete, plus "Conflicting information found" for contradictory trusted
claims. The machine-readable `kind` in the report is unchanged, so the six rule
outcomes remain distinct. AI assertions from an invalid signature are not
promoted to AI evidence; the scan reports unverified credentials instead. A
failed adapter stays a failure and cannot produce a negative finding.

`src/domain/report.ts` builds the downloadable JSON report from an explicit
allowlist: schema version, app version, UTC time, local SHA-256, input method,
findings, coverage, trust-snapshot date and caveats. Filenames, full URLs, GPS,
prompts and raw payloads cannot be copied into it, and a unit test asserts
producer payloads are dropped.

Additional end-to-end coverage in `tests/e2e/headlines.spec.ts`:

- all eight headline outcomes through real fixtures, including contradictory
  claims and the metadata-only AI hint;
- positive evidence with partial coverage (extra services unavailable);
- the per-check deadline firing, then the worker recovering for the next scan;
- large-image preview skipped while byte-level checks still complete;
- hostile metadata rendered as inert text and redacted;
- the downloaded report containing no filename, URL or prompt.

## Phase 3: Cloudflare delivery shell (fail-closed)

The Worker is built by `@cloudflare/vite-plugin` and runs on workerd both in
development and in the production preview. Its API surface is deliberately
closed:

- `GET /api/capabilities` returns schema version, the two local checkers as
  available, and every documented remote provider as unavailable with an
  explicit reason code (`activation_requirements_not_met` or
  `provider_deferred`). It returns no credentials, account identifiers or
  provider URLs. This is asserted by worker tests.
- `POST /api/check` performs an exact-origin check and then fails closed with
  `503 remote_checks_disabled` without reading any bytes, because no provider
  has an approved activation record, credential binding or quota. Requests with
  a forged or missing `Origin` and non-POST methods are rejected before any
  work.
- Unknown `/api/*` routes return a bounded JSON envelope with no internals.

`public/_headers` applies the static-asset security policy: CSP
(`wasm-unsafe-eval` is required for the SDK's WebAssembly; `connect-src https:`
covers explicitly initiated direct-link input), `nosniff`, `no-referrer`,
`Permissions-Policy`, `X-Frame-Options: DENY` and no-store on API responses.

Verification added in this phase:

- `tests/workers/api.spec.ts` (8 tests, `@cloudflare/vitest-pool-workers`
  0.22.0, Vitest 4.1.11) runs the real Worker in workerd: capabilities shape
  and disabled providers, no secret leakage, method and origin rejection,
  fail-closed check, and safe 404 envelopes.
- `tests/preview/production.spec.ts` runs the built Worker through
  `vp preview` (workerd) with Chromium: security headers present, capabilities
  correct, `/api/check` fails closed, a real local scan completes in the
  production build, no console errors and no external requests. Run with
  `pnpm test:preview`.

The compatibility date is `2026-08-22`, the newest date supported by the
workerd binary bundled with the worker test pool; the Vite plugin's own workerd
accepts it.

The subsequent development integration adds per-scan consent, bounded streaming
responses and a Durable Object quota gate. Automated provider transport is
mocked and does not establish live detector coverage. Public abuse controls and
activation still have the gates recorded in
[the OpenAI validation record](provider-validation/openai.md).

## Current limitations

- Public provider checks remain disabled. The optional OpenAI development
  integration requires explicit environment configuration and per-image
  consent; its existence does not establish approved public watermark coverage.
- The production trust list is a dated snapshot; it must be refreshed
  deliberately, with the new hash recorded here.
- Chromium 153 has the full browser suite. Additional Firefox and Linux WebKit
  checks, their environment and limitations are recorded in
  [browser compatibility](browser-compatibility.md). Physical iOS/Android devices
  and Apple's Safari application have not been exercised.
- No online revocation (OCSP) checking is performed, and no claim of
  certification or conformance is made by using the SDK.
- Test-only trust anchors are injected only on `localhost`/`127.0.0.1`.
  A deployed host never accepts them.

## Addendum: PNG and WebP Exif coverage

Recorded **18 September 2026**. The local metadata parser now reads bounded
`Software` and `DateTime` fields from the raw TIFF payload in PNG `eXIf`
chunks and WebP `EXIF` chunks. PNG `eXIf` data is parsed without the JPEG
`Exif` identifier, as required by the PNG specification; WebP metadata is read
only inside the bounded RIFF chunk declared by its length. Existing limits,
offset checks, redaction, and unsigned-hint treatment remain in force.

This layout is based on the [PNG eXIf profile](https://www.w3.org/TR/png-3/#eXIf)
and the [WebP container metadata specification](https://developers.google.com/speed/webp/docs/riff_container#metadata).

The parser also recognizes the exact `XML:com.adobe.xmp` PNG iTXt keyword.
It accepts the documented empty language and translated-keyword fields, and
supports the PNG-defined deflate option within the same decompressed-size
bound. It scans only bounded `xmp:CreatorTool` element or compact RDF
attribute forms; XMP packets and prompt-bearing properties are never retained.
Other XML layouts, entity expansion, and external references are outside this
local check. The bounded scanner requires the exact XMP and RDF namespace
bindings, skips comments and CDATA, and reports malformed tags rather than
matching text that only looks like a property. References: the [PNG
textual-data specification](https://w3c.github.io/png/#textual-information),
[Adobe XMP Part 3](https://github.com/adobe/XMP-Toolkit-SDK/blob/main/docs/XMPSpecificationPart3.pdf),
and [Adobe's XMP basic namespace](https://developer.adobe.com/xmp/docs/xmp-namespaces/xmp/).

The scanner accepts one bounded document root: a bare RDF root or an `x:xmpmeta`
root with the exact `adobe:ns:meta/` binding. It attributes `CreatorTool` only
to a direct top-level `rdf:Description` whose `rdf:about` is absent or empty;
other-resource descriptions are reported as incomplete. QName syntax, XML
whitespace, nesting depth (128), and element count (4096) are bounded, and
outside-root text or multiple roots are rejected as malformed.
