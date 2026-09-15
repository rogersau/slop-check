# Image Provenance

A minimal, client-first website for checking an image for Content Credentials, AI-related metadata, and supported provider watermarks.

**Status: Phases 0–3 implemented; local-only release with a fail-closed Cloudflare shell.** A Vite+ (React, TypeScript, Vite) application checks one image in a browser worker for C2PA Content Credentials and bounded file metadata, interprets the evidence into headline rules, generates a sanitised local report, and is served by a Cloudflare Worker whose capability endpoint reports every remote provider as unavailable and whose check endpoint fails closed. Evidence, versions and limitations are recorded in [docs/local-verification.md](docs/local-verification.md). No provider integration is activated, and there is no deployment, configured provider, or completed live API test in this package.

## The experience

Open the page. Drop an image, choose a file, paste an image, or submit a direct image URL. Browser checks start immediately and results appear on the same page. An optional **Run additional checks** action sends the image to explicitly selected, available verification providers.

The product reports evidence and coverage, not an invented probability that an image is AI-generated. **Finding no provenance does not establish that an image is human-made.** [OpenAI verification limitations](https://developers.openai.com/api/reference/cli/resources/content_provenance_checks/methods/create)

## Specification

| Document                                          | Purpose                                                                            |
| ------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [MVP](docs/MVP.md)                                | User experience, scope, inputs, evidence interpretation, acceptance criteria       |
| [Architecture and security](docs/ARCHITECTURE.md) | Browser processing, Cloudflare boundary, API contracts, privacy and abuse controls |
| [Provider register](docs/PROVIDERS.md)            | Verified documentation, access constraints, pricing uncertainty, activation gates  |
| [Implementation runbook](docs/IMPLEMENTATION.md)  | Ordered delivery steps and required tests                                          |
| [Agent instructions](AGENTS.md)                   | Constraints for implementation agents                                              |

Product decisions: React + TypeScript + Vite; Cloudflare Workers with static assets; C2PA WebAssembly in a browser worker; one image at a time; no accounts, image history, image storage, general-purpose classifier, or arbitrary URL proxy in the core release. Server-side counters are permitted for abuse prevention; image data is not.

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
vp build              # Worker + static assets
```

The Phase 0 implementation is a browser worker that loads the self-hosted
`@contentauth/c2pa-web` WASM, verifies against the dated production trust
snapshot in `src/analysis/trust/`, and performs no image-dependent network
requests. See [docs/local-verification.md](docs/local-verification.md) for the
recorded APIs, versions, fixture outcomes and test evidence.

## First implementation task

Phases 0–3 are complete: the local-only release works with networking blocked and no keys, and the Worker API fails closed. The next work is [Phase 4](docs/IMPLEMENTATION.md#phase-4-first-authoritative-remote-check), which is blocked until the owner supplies account access, approves provider terms and data handling, and sets a positive daily quota. Until then every provider remains disabled with an honest reason code.

Specification date: **14 September 2026**. External APIs must be rechecked before activation. No open-source licence is granted by this specification package.
