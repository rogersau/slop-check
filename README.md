# Image Provenance

A minimal, client-first website for checking an image for Content Credentials, AI-related metadata, and supported provider watermarks.

**Status: local checks, Cloudflare delivery, public hardening (Turnstile + per-IP rate limiting + DO quota/replay protection), and an optional OpenAI content provenance check implemented. Remote checks remain strictly fail-closed by default in public deployments.** A Vite+ (React, TypeScript, Vite) application checks one image in a browser worker for C2PA Content Credentials and bounded file metadata, interprets the evidence into headline rules, generates a sanitised local report, and is served by a Cloudflare Worker at `https://provenance.maybalco.com`. Local browser checks work publicly with zero remote keys and zero image uploads. Remote provider checks require explicit activation gates (in production: `OPENAI_PUBLIC_APPROVED=true`, Cloudflare Turnstile site & secret keys, per-IP rate limiting, the `ProviderQuota` Durable Object, `OPENAI_API_KEY`, `OPENAI_FEATURE_FLAG=true`, and a positive `OPENAI_DAILY_QUOTA`); if any control is missing, every provider stays unavailable with an honest reason code and `POST /api/check` fails closed before reading image bytes. Evidence, hardening and manual activation steps are recorded in [docs/local-verification.md](docs/local-verification.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), and [docs/provider-validation/openai.md](docs/provider-validation/openai.md).

## The experience

Open the page. Drop an image, choose a file, paste an image, or submit a direct image URL. Browser checks start immediately and results appear on the same page. An optional **Run additional checks** action sends the image to explicitly selected, available verification providers.

Try the bundled synthetic examples to see how evidence is interpreted. Results show completed checks as they arrive, qualitative evidence strength, a recommended next step, separate credential verification checks, and the declared image history when available. A stalled local check can be retried with the same original file. Copy a short result summary or save a printable HTML report; the detailed JSON report remains available. All exports are generated locally and exclude the image itself. See [the implemented features and test record](docs/ui-verification.md).

Enlarge the image preview, page through long evidence lists, or compare the file's SHA-256 fingerprint with one in a saved report. Fingerprint comparison stays in the browser and checks file identity; it does not establish authorship or authenticate a report. A failed preview does not discard the provenance findings.

The product reports evidence and coverage, not an invented probability that an image is AI-generated. **Finding no provenance does not establish that an image is human-made.** [OpenAI verification limitations](https://developers.openai.com/api/reference/cli/resources/content_provenance_checks/methods/create)

## Specification

| Document                                          | Purpose                                                                            |
| ------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [MVP](docs/MVP.md)                                | User experience, scope, inputs, evidence interpretation, acceptance criteria       |
| [Architecture and security](docs/ARCHITECTURE.md) | Browser processing, Cloudflare boundary, API contracts, privacy and abuse controls |
| [Provider register](docs/PROVIDERS.md)            | Verified documentation, access constraints, pricing uncertainty, activation gates  |
| [Implementation runbook](docs/IMPLEMENTATION.md)  | Ordered delivery steps and required tests                                          |
| [Agent instructions](AGENTS.md)                   | Constraints for implementation agents                                              |

Product decisions: React + TypeScript + Vite; Cloudflare Workers with static assets; C2PA WebAssembly in a browser worker; one image at a time; no accounts, saved scan history, image storage, general-purpose classifier, or arbitrary URL proxy in the core release. Server-side counters are permitted for abuse prevention; image data is not.

## Create the private GitHub repository

Requires Git, the GitHub CLI authenticated to **rogersau**, and an existing Git author name/email configuration. Extract this package somewhere outside another Git repository, then run:

```bash
bash scripts/create-private-repo.sh
```

The script creates a **new private** repository, verifies its privacy before pushing, and uploads the specification in one initial commit. It refuses to reuse an existing repository or operate inside another working tree. It does not modify global Git configuration, create a Cloudflare deployment, enable billing, or configure provider credentials.

Inspect the planned action without changing anything:

```bash
bash scripts/create-private-repo.sh --dry-run
```

If creation or pushing fails, the script leaves any partial state in place and reports the failure; it does not delete repositories. The script's local tests use mocked GitHub responses and do not prove live account permissions.

## Development

The application is built on **Vite+** (`vp`), which provides the runtime,
package manager, dev server, checks, tests and build for this repository.

```bash
vp install
vp dev                # one-page app at http://localhost:5173
vp run typecheck
vp test run           # Vitest pure-logic tests
vp exec playwright test   # Chromium end-to-end tests (install once: vp exec playwright install chromium)
pnpm test:workers     # Worker tests in workerd
pnpm test:preview     # production build served by workerd + Chromium smoke test
pnpm test:compat --project=firefox # focused checks; WebKit also needs local HTTPS, see docs/browser-compatibility.md
vp build              # Worker + static assets
```

The Phase 0 implementation is a browser worker that loads the self-hosted
`@contentauth/c2pa-web` WASM, verifies against the dated production trust
snapshot in `src/analysis/trust/`, and performs no image-dependent network
requests. See [docs/local-verification.md](docs/local-verification.md) for the
recorded APIs, versions, fixture outcomes and test evidence.

## Optional browser-model experiment

An isolated visual classifier prototype runs entirely in a browser worker. Start it with
`pnpm visual:prepare` followed by `pnpm visual:dev`, then open **http://127.0.0.1:4176**.
Use `pnpm visual:data` and `pnpm visual:benchmark` for the repeatable local pilot.
The selected model did not show useful detection on this small corpus, so it remains outside
the public checker. See the [results](docs/visual-clues-evaluation.md) and
[experiment instructions](experiments/visual-clues/README.md).

## Local provider testing

Remote checks stay closed until all of these are set in `.dev.vars` (gitignored; see `.dev.vars.example`):

```bash
OPENAI_API_KEY=...
OPENAI_FEATURE_FLAG=true
OPENAI_DAILY_QUOTA=20
ENVIRONMENT=development
```

Then `pnpm dev`, open the page, run a local check, tick the OpenAI disclosure and press **Send to OpenAI and check**. The Worker consumes one request from the Durable Object daily quota, sends the original bytes once, and streams the mapped result. Deleting `ENVIRONMENT` or setting the quota to `0` disables the provider again. `pnpm build` removes the generated `dist/<worker>/.dev.vars` so build output and previews never carry local keys, and `pnpm test:preview` runs fail-closed. Public activation is not approved and requires the remaining gates in [docs/provider-validation/openai.md](docs/provider-validation/openai.md).

Specification date: **14 September 2026**. External APIs must be rechecked before activation. No open-source licence is granted by this specification package.
