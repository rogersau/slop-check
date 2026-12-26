#!/usr/bin/env node
/**
 * Opt-in live Google Cloud Verify AI (`ai-content-detection:detectContent`)
 * validation harness.
 *
 * Never runs automatically and is never invoked by automated tests or CI.
 * Explicit `--confirm-send` consent, a valid `GOOGLE_PROJECT_ID` (or service
 * account JSON containing `project_id`), and credentials are always required:
 *
 *   # Option A — Service account JSON secret (same credential path as Cloudflare Workers):
 *   GOOGLE_PROJECT_ID=my-project GOOGLE_SERVICE_ACCOUNT_JSON="$(cat sa.json)" \
 *     node scripts/google-live-check.mjs --confirm-send tests/fixtures/images/no-manifest.png
 *
 *   # Option B — Short-lived gcloud OAuth token (local developer diagnostic):
 *   GOOGLE_PROJECT_ID=my-project node scripts/google-live-check.mjs \
 *     --confirm-send --use-gcloud-token tests/fixtures/images/no-manifest.png
 *
 *   # Option C — Capped batch validation manifest:
 *   GOOGLE_PROJECT_ID=my-project node scripts/google-live-check.mjs \
 *     --confirm-send --use-gcloud-token --batch manifest.json --max-requests 4
 *
 * Writes sanitized results (zero keys, zero tokens, zero filenames/paths, zero
 * raw upstream response bodies) to `.cache/validation-results/google-live.json`.
 */
import { execFileSync } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, extname, resolve } from "node:path";
import { isValidGcpProjectId, runGoogleVerifyAICheck } from "../worker/providers/google.ts";
import { parseGoogleServiceAccountJson } from "../worker/providers/googleAuth.ts";

const REPO_ROOT = resolve(import.meta.dirname, "..");
const DEFAULT_SINGLE_FILE = resolve(REPO_ROOT, "tests/fixtures/images/no-manifest.png");
const DEFAULT_OUTPUT_PATH = resolve(REPO_ROOT, ".cache/validation-results/google-live.json");
const DEFAULT_MAX_REQUESTS = 4;
const HARD_MAX_REQUESTS_CEILING = 20;

const MEDIA_TYPES = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
};

function parseCliArgs(argv) {
  let confirmed = false;
  let useGcloudToken = false;
  let batchPath = null;
  let maxRequests = DEFAULT_MAX_REQUESTS;
  let outputPath = DEFAULT_OUTPUT_PATH;
  let projectId = process.env.GOOGLE_PROJECT_ID ?? "";
  const positional = [];

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--confirm-send") {
      confirmed = true;
    } else if (arg === "--use-gcloud-token") {
      useGcloudToken = true;
    } else if (arg === "--project") {
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        throw new Error("--project requires a Google Cloud project ID.");
      }
      projectId = next;
      i += 1;
    } else if (arg === "--batch") {
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        throw new Error("--batch requires a manifest JSON path.");
      }
      batchPath = resolve(next);
      i += 1;
    } else if (arg === "--max-requests") {
      const next = argv[i + 1];
      if (!next || !/^\d+$/.test(next)) {
        throw new Error("--max-requests requires a positive integer.");
      }
      maxRequests = Number.parseInt(next, 10);
      i += 1;
    } else if (arg === "--out") {
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        throw new Error("--out requires a file path.");
      }
      outputPath = resolve(next);
      i += 1;
    } else if (arg.startsWith("--")) {
      throw new Error(`Unknown flag: ${arg}`);
    } else {
      positional.push(arg);
    }
  }

  return { confirmed, useGcloudToken, projectId, batchPath, maxRequests, outputPath, positional };
}

function sanitizeCaseId(raw, fallback) {
  if (typeof raw !== "string" || raw.trim().length === 0) return fallback;
  const cleaned = raw
    .trim()
    .replace(/[^a-zA-Z0-9._-]/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
  return cleaned.length > 0 ? cleaned : fallback;
}

async function loadBatchCases(manifestPath) {
  const raw = JSON.parse(await readFile(manifestPath, "utf8"));
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray(raw?.cases)
      ? raw.cases
      : Array.isArray(raw?.items)
        ? raw.items
        : null;

  if (!list || list.length === 0) {
    throw new Error(
      "Batch manifest must be a non-empty array or contain a non-empty `cases` array.",
    );
  }

  const manifestDir = dirname(manifestPath);
  return list.map((entry, index) => {
    if (typeof entry !== "object" || entry === null || typeof entry.file !== "string") {
      throw new Error(`Batch manifest entry ${index} must specify a string 'file' path.`);
    }
    const resolvedFile = resolve(manifestDir, entry.file);
    const ext = extname(resolvedFile).toLowerCase();
    const mediaType = MEDIA_TYPES[ext];
    if (!mediaType) {
      throw new Error(
        `Batch entry ${index} has unsupported image extension: ${ext || "(none)"} (supported: png, jpg, jpeg, webp).`,
      );
    }
    return {
      id: sanitizeCaseId(entry.id, `case-${index + 1}`),
      category:
        typeof entry.category === "string" && entry.category.trim().length > 0
          ? sanitizeCaseId(entry.category, "unspecified")
          : "unspecified",
      file: resolvedFile,
      mediaType,
    };
  });
}

function sanitizeFindings(findings) {
  return findings.map((finding) => ({
    kind: finding.kind,
    technique: finding.technique,
    detection: finding.detection,
    validation: finding.validation,
    scope: finding.scope,
    aiRelated: finding.aiRelated,
    issuer: finding.issuer,
    model: finding.model,
    generatedAt: finding.generatedAt,
    fieldPath: finding.fieldPath,
  }));
}

function readGcloudAccessToken() {
  const token = execFileSync("gcloud", ["auth", "print-access-token"], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  }).trim();
  if (!token) {
    throw new Error("`gcloud auth print-access-token` returned an empty token.");
  }
  return token;
}

async function main() {
  const options = parseCliArgs(process.argv.slice(2));

  if (!options.confirmed) {
    console.error(
      "Refusing to send any image. Re-run with --confirm-send to authorize live Verify AI requests.",
    );
    process.exit(2);
  }

  if (
    !Number.isInteger(options.maxRequests) ||
    options.maxRequests < 1 ||
    options.maxRequests > HARD_MAX_REQUESTS_CEILING
  ) {
    console.error(`--max-requests must be an integer between 1 and ${HARD_MAX_REQUESTS_CEILING}.`);
    process.exit(2);
  }

  let serviceAccountJson = process.env.GOOGLE_SERVICE_ACCOUNT_JSON ?? "";
  if (serviceAccountJson.trim().length === 0 && process.env.GOOGLE_APPLICATION_CREDENTIALS) {
    serviceAccountJson = await readFile(process.env.GOOGLE_APPLICATION_CREDENTIALS, "utf8");
  }

  let accessToken = process.env.GOOGLE_ACCESS_TOKEN ?? "";
  if (options.useGcloudToken && accessToken.trim().length === 0) {
    accessToken = readGcloudAccessToken();
  }

  const parsedSa = parseGoogleServiceAccountJson(serviceAccountJson);
  const projectId =
    options.projectId.trim() || (parsedSa.ok ? (parsedSa.account.projectId ?? "") : "");

  if (!isValidGcpProjectId(projectId)) {
    console.error("Set a valid GOOGLE_PROJECT_ID (or pass --project <gcp-project-id>) and re-run.");
    process.exit(2);
  }

  if (!parsedSa.ok && accessToken.trim().length === 0) {
    console.error(
      "Provide GOOGLE_SERVICE_ACCOUNT_JSON, GOOGLE_APPLICATION_CREDENTIALS, GOOGLE_ACCESS_TOKEN, or --use-gcloud-token.",
    );
    process.exit(2);
  }

  let cases;
  let mode;
  if (options.batchPath) {
    mode = "batch";
    cases = await loadBatchCases(options.batchPath);
    if (cases.length > options.maxRequests) {
      console.error(
        `Refusing to send ${cases.length} requests: exceeds --max-requests cap of ${options.maxRequests}.`,
      );
      process.exit(2);
    }
  } else {
    mode = "single";
    const file = resolve(options.positional[0] ?? DEFAULT_SINGLE_FILE);
    const ext = extname(file).toLowerCase();
    const mediaType = MEDIA_TYPES[ext];
    if (!mediaType) {
      console.error(`Unsupported fixture type: ${ext || "(none)"}`);
      process.exit(2);
    }
    cases = [
      {
        id: "single-check",
        category: "diagnostic",
        file,
        mediaType,
      },
    ];
  }

  const prepared = [];
  for (const item of cases) {
    const bytes = new Uint8Array(await readFile(item.file));
    prepared.push({ ...item, bytes });
  }

  let requestsSent = 0;
  const results = [];

  for (const item of prepared) {
    if (requestsSent >= options.maxRequests) {
      throw new Error(`Hard cap reached: refused to exceed ${options.maxRequests} requests.`);
    }
    requestsSent += 1;

    const startedAt = Date.now();
    const outcome = await runGoogleVerifyAICheck({
      projectId,
      serviceAccountJson: accessToken.trim().length === 0 ? serviceAccountJson : undefined,
      accessToken: accessToken.trim().length > 0 ? accessToken : undefined,
      bytes: item.bytes,
      mediaType: item.mediaType,
    });
    const durationMs = Math.max(0, Date.now() - startedAt);

    results.push({
      id: item.id,
      category: item.category,
      mediaType: item.mediaType,
      bytes: item.bytes.byteLength,
      durationMs,
      ok: outcome.ok,
      httpStatus: outcome.httpStatus,
      errorCode: outcome.ok ? null : outcome.errorCode,
      retryAfterMs: outcome.ok ? null : outcome.retryAfterMs,
      findings: outcome.ok ? sanitizeFindings(outcome.findings) : [],
      limitations: outcome.ok ? outcome.limitations : [outcome.message],
    });
  }

  const succeeded = results.filter((entry) => entry.ok).length;
  const failed = results.length - succeeded;

  const report = {
    schemaVersion: 1,
    checkedAt: new Date().toISOString(),
    mode,
    provider: "google-watermark-check",
    maxRequests: options.maxRequests,
    requestsSent,
    summary: {
      total: results.length,
      succeeded,
      failed,
    },
    cases: results,
  };

  await mkdir(dirname(options.outputPath), { recursive: true });
  await writeFile(options.outputPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");

  console.log(JSON.stringify(report, null, 2));
  process.exit(failed === 0 ? 0 : 1);
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(2);
});
