# AGENTS.md

- Read `docs/MVP.md`, `docs/ARCHITECTURE.md`, and `docs/PROVIDERS.md`; implement in the order in `docs/IMPLEMENTATION.md`.
- Keep the UI one page and the implementation small. No accounts, dashboards, analytics, image storage, classifiers, or speculative infrastructure.
- Authorized evaluation exception (19 September 2026): a separate local browser visual-classifier prototype and benchmark may be developed under `experiments/visual-clues`. It must not change provenance verdicts or ship in the public app before its evaluation supports a release decision. Record source, license, original-byte handling and measured limitations; never interpret raw model scores as calibrated probabilities.
- Preserve the exact received image bytes. Preview transformations must never become detector inputs.
- Run local checks automatically. Never send image bytes, metadata, hashes, or embedded references to external services without the specified consent.
- Parsing C2PA is not verification; a valid signature is not trusted identity; an absent signal is not proof of human authorship.
- Do not invent provider APIs, SDK methods, supported models, prices, retention guarantees, confidence scores, or successful test results. Record uncertainties and keep affected integrations disabled.
- Ship independent local functionality when remote access is blocked. Never replace a real detector with mocked success or a classifier.
- Use strict TypeScript, small explicit modules, and focused tests. Add dependencies only for concrete requirements; pin the lockfile.
- Batch independent reads and tests. Wait for meaningful completion events; do not repeatedly poll long-running commands with empty input.
- Make reversible, scoped changes. Do not touch another repository, deploy publicly, enable paid services, or commit credentials without explicit authorisation.
- Report completed work, actual test commands/results, and remaining gates. Spec-only files are not an implemented product.
