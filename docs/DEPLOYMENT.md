# Deployment & Security Hardening

This document covers the production deployment model for **Slop Check · Image Facts** (`master`, Blood Lang codebase) on **Google Cloud Run**, automated CI/CD via **GitHub Actions + Workload Identity Federation**, external **Hugging Face CDN** visual model streaming, and fail-closed controls for optional remote providers.

---

## Production Architecture (GCP Cloud Run)

- **Container:** Multi-stage Ubuntu 24.04 [Dockerfile](../Dockerfile) (non-root `uid=10001`):
  - **Stage 1 (`builder`):** Installs pinned Blood `v0.0.26`, fetches locked packages (`blood pkg fetch`), compiles release native ELF `prov_cli.main` (`blood-provenance`) and zero-host-import Wasm `prov_wasm.wasm`, and stages SHA-256-verified ONNX Runtime Web assets (`scripts/stage-ort-web.sh`).
  - **Stage 2 (`runtime`):** Ubuntu 24.04 minimal image with OpenSSL 3 (`libssl3t64`), `libheif1` + `libheif-plugin-aomdec` (native AV1/AVIF decode), `blood-provenance`, `assets/wasm/prov_wasm.wasm`, `assets/ort/`, `assets/trust/c2pa-trust-list.pem`, `assets/weights/poster-quad-v1.bin`, `packages/prov_web/client/`, and `public/`.
- **Runtime service:** GCP Cloud Run service `slop-check-blood` in `us-central1` (`1 vCPU`, `1 GiB` RAM, port `8080`, scales to `0`, public unauthenticated HTTPS).
- **Live URLs:**
  - Cloud Run: `https://slop-check-blood-335260070980.us-central1.run.app`
  - Custom domain: `https://slop.maybalco.com` (via Cloud Run Domain Mapping `CNAME slop -> ghs.googlehosted.com` after Google Search Console verification of `maybalco.com`)
- **Visual AI model weights (`CC-BY-NC-4.0`, never committed to git):**
  - Served to browsers via `PROV_MODELS_BASE_URL=https://huggingface.co/Maybalco/slop-check-visual-models/resolve/b0b68df69502b0f7f409888003d677690a490388`.
  - Browser sessions only download weights when the user clicks **Run Visual AI Scan** and verify every shard against pinned SHA-256 digests with WebCrypto before ONNX Runtime Web loads them.

### Live `/health` Contract

`GET /health` reports live runtime capabilities without leaking secrets:

```json
{
  "ok": true,
  "status": "ok",
  "app_version": "0.1.0-blood",
  "schema_version": 1,
  "zero_js": true,
  "remote_enabled": false,
  "avif_decode": true,
  "openssl_available": true,
  "openssl_version": "OpenSSL 3.0.13 30 Jan 2024",
  "visual_models_staged": false,
  "models_base_url": "https://huggingface.co/Maybalco/slop-check-visual-models/resolve/b0b68df69502b0f7f409888003d677690a490388",
  "ort_web_staged": true,
  "onnx_native_available": false
}
```

---

## Automated GitHub Actions CI & Cloud Run Deploy

- **[`.github/workflows/ci.yml`](../.github/workflows/ci.yml)** runs on every push to `master` and every pull request:
  1. `verify`: Installs Blood `v0.0.26`, runs `blood check --frozen`, `blood lint`, `BLOOD_NO_VERDICT_CACHE=1 blood test` (`242/242`), builds release `blood-provenance` + zero-import `prov_wasm.wasm`, stages `assets/ort/`, syntax-checks client JS, runs `scripts/check-trust-list.mjs`, runs `extension/test_extension.mjs` (`13/13`), and runs Playwright Chromium E2E `tests/e2e/run-e2e.mjs` (`9/9`).
  2. `docker`: Verifies the full multi-stage `Dockerfile` build.
- **[`.github/workflows/deploy.yml`](../.github/workflows/deploy.yml)** runs on `workflow_dispatch` and pushes to `master` when `vars.AUTO_DEPLOY_ENABLED == 'true'`, authenticating with **zero static keys** via GCP Workload Identity Federation (`google-github-actions/auth@v2`, OIDC provider restricted strictly to `assertion.repository == 'rogersau/slop-check'`):
  - **Repository secrets:** `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT`
  - **Repository variables:** `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_CLOUD_RUN_SERVICE`, `GCP_ARTIFACT_REPO`, `PROV_MODELS_BASE_URL`, `AUTO_DEPLOY_ENABLED`
  - **Deployer IAM (least privilege):** `roles/artifactregistry.writer` on the Artifact Registry repo, `roles/run.admin` on `slop-check-blood`, `roles/run.viewer` on project, and `roles/iam.serviceAccountUser` on the Cloud Run runtime service account.

---

## Reverse Proxy & Custom Domain Notes

`prov_web` dynamically validates `Origin` and `Sec-Fetch-Site` against the incoming `Host` header. When serving behind an additional reverse proxy or custom origin that rewrites `Host`, configure:

- `PROV_ALLOWED_ORIGINS="https://slop.maybalco.com"` (comma-separated explicit origins)
- `PROV_TRUST_PROXY_HEADERS="true"` (only when behind a trusted edge proxy)

---

## Fail-Closed Remote Provider Controls (`POST /api/check`)

All 5 remote provider slots (OpenAI Content Provenance, Google Cloud Verify AI, Microsoft Content Safety Provenance, AWS Titan/Nova Canvas, Meta Watermark Check) are **disabled by default** in production. Local browser Wasm inspection, Forensic Lab, and opt-in browser Visual AI always operate with zero remote provider keys.

To activate a supported remote provider (`openai` or `google`), all gates must be simultaneously configured:

1. `PROV_REMOTE_ENVIRONMENT="production"`
2. Provider approval flag (`OPENAI_PUBLIC_APPROVED="true"` or `GOOGLE_PUBLIC_APPROVED="true"`) after completing the owner sign-off gates in [docs/PROVIDERS.md](PROVIDERS.md)
3. Provider feature flag (`OPENAI_FEATURE_FLAG="true"` or `GOOGLE_FEATURE_FLAG="true"`)
4. Positive integer daily quota (`OPENAI_DAILY_QUOTA` / `GOOGLE_DAILY_QUOTA >= 1`) backed by durable fail-closed quota state (`PROV_QUOTA_STATE_PATH`)
5. Cloudflare Turnstile configured (`TURNSTILE_SITE_KEY` and `TURNSTILE_SECRET_KEY`)
6. Provider credentials set via secret environment variables (never committed to git)

If any gate is missing, corrupt, or exhausted, `GET /api/capabilities` advertises the provider as disabled and `POST /api/check` fails closed (`503` / `403` / `429`) without contacting external APIs.
