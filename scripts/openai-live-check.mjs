#!/usr/bin/env node
/**
 * Opt-in live OpenAI Content Provenance validation harness.
 *
 * Never runs automatically and is never invoked by automated tests or CI.
 * Explicit `--confirm-send` consent and an environment-provided `OPENAI_API_KEY`
 * are always required. Supports both single-image diagnostic mode and capped
 * batch validation (`--batch <manifest.json> --max-requests <N>`):
 *
 *   OPENAI_API_KEY=... node scripts/openai-live-check.mjs --confirm-send [file]
 *   OPENAI_API_KEY=... node scripts/openai-live-check.mjs --confirm-send \
 *     --batch validation-manifest.json --max-requests 4
 *
 * Writes sanitized results (zero keys, zero filenames/paths, zero raw upstream
 * response bodies) to `.cache/validation-results/openai-live.json`.
 */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, extname, resolve } from "node:path";
import { runOpenAICheck } from "../worker/providers/openai.ts";

const REPO_ROOT = resolve(import.meta.dirname, "..");
const DEFAULT_SINGLE_FILE = resolve(REPO_ROOT, "tests/fixtures/images/no-manifest.png");
const DEFAULT_OUTPUT_PATH = resolve(REPO_ROOT, ".cache/validation-results/openai-live.json");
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
  let batchPath = null;
  let maxRequests = DEFAULT_MAX_REQUESTS;
  let outputPath = DEFAULT_OUTPUT_PATH;
  const positional = [];

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--confirm-send") {
      confirmed = true;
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

  return { confirmed, batchPath, maxRequests, outputPath, positional };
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

function sanitizeExpected(expected) {
  if (typeof expected !== "object" || expected === null || Array.isArray(expected)) {
    return null;
  }
  const allowed = {};
  if (typeof expected.ok === "boolean") allowed.ok = expected.ok;
  if (typeof expected.anyDetected === "boolean") allowed.anyDetected = expected.anyDetected;
  for (const key of ["c2pa", "synthid"]) {
    const value = expected[key];
    if (value === "detected" || value === "not_detected" || value === "inconclusive") {
      allowed[key] = value;
    } else if (typeof value === "object" && value !== null && !Array.isArray(value)) {
      const sub = {};
      if (
        value.detection === "detected" ||
        value.detection === "not_detected" ||
        value.detection === "inconclusive"
      ) {
        sub.detection = value.detection;
      }
      if (
        value.validation === "trusted" ||
        value.validation === "valid_untrusted" ||
        value.validation === "invalid" ||
        value.validation === "not_present" ||
        value.validation === "incomplete" ||
        value.validation === "not_applicable"
      ) {
        sub.validation = value.validation;
      }
      if (Object.keys(sub).length > 0) allowed[key] = sub;
    }
  }
  return Object.keys(allowed).length > 0 ? allowed : null;
}

function evaluateExpectations(outcome, expected) {
  if (!expected) return { expectedMatch: null, mismatches: [] };
  const mismatches = [];
  const expectOk = expected.ok ?? true;
  if (outcome.ok !== expectOk) {
    mismatches.push(`expected ok=${expectOk}, got ok=${outcome.ok}`);
  }
  if (!outcome.ok) {
    return { expectedMatch: mismatches.length === 0, mismatches };
  }

  const findings = outcome.findings;
  if (typeof expected.anyDetected === "boolean") {
    const actualAny = findings.some((finding) => finding.detection === "detected");
    if (actualAny !== expected.anyDetected) {
      mismatches.push(`expected anyDetected=${expected.anyDetected}, got ${actualAny}`);
    }
  }

  for (const technique of ["c2pa", "synthid"]) {
    const rule = expected[technique];
    if (!rule) continue;
    const finding = findings.find((item) => item.technique === technique);
    if (!finding) {
      mismatches.push(`expected ${technique} finding, but none was returned`);
      continue;
    }
    if (typeof rule === "string") {
      if (finding.detection !== rule) {
        mismatches.push(`expected ${technique}=${rule}, got ${finding.detection}`);
      }
    } else {
      if (rule.detection && finding.detection !== rule.detection) {
        mismatches.push(
          `expected ${technique}.detection=${rule.detection}, got ${finding.detection}`,
        );
      }
      if (rule.validation && finding.validation !== rule.validation) {
        mismatches.push(
          `expected ${technique}.validation=${rule.validation}, got ${finding.validation}`,
        );
      }
    }
  }

  return { expectedMatch: mismatches.length === 0, mismatches };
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
      expected: sanitizeExpected(entry.expected),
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
    model: finding.model,
    generatedAt: finding.generatedAt,
  }));
}

async function main() {
  const options = parseCliArgs(process.argv.slice(2));

  if (!options.confirmed) {
    console.error(
      "Refusing to send any image. Re-run with --confirm-send to authorize live requests.",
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
        expected: null,
      },
    ];
  }

  const apiKey = process.env.OPENAI_API_KEY ?? "";
  if (apiKey.trim().length === 0) {
    console.error("Set OPENAI_API_KEY in this shell (never commit it) and re-run.");
    process.exit(2);
  }

  // Pre-read all local image files before sending any request so missing/unreadable
  // files fail fast without consuming remote quota.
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
    const outcome = await runOpenAICheck({
      apiKey,
      bytes: item.bytes,
      mediaType: item.mediaType,
    });
    const durationMs = Math.max(0, Date.now() - startedAt);
    const evaluation = evaluateExpectations(outcome, item.expected);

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
      expected: item.expected,
      expectedMatch: evaluation.expectedMatch,
      mismatches: evaluation.mismatches,
    });
  }

  const succeeded = results.filter((entry) => entry.ok).length;
  const failed = results.length - succeeded;
  const expectedMatched = results.filter((entry) => entry.expectedMatch === true).length;
  const expectedMismatched = results.filter((entry) => entry.expectedMatch === false).length;
  const expectedUnchecked = results.filter((entry) => entry.expectedMatch === null).length;

  const report = {
    schemaVersion: 1,
    checkedAt: new Date().toISOString(),
    mode,
    provider: "openai-provenance",
    maxRequests: options.maxRequests,
    requestsSent,
    summary: {
      total: results.length,
      succeeded,
      failed,
      expectedMatched,
      expectedMismatched,
      expectedUnchecked,
    },
    cases: results,
  };

  await mkdir(dirname(options.outputPath), { recursive: true });
  await writeFile(options.outputPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");

  console.log(JSON.stringify(report, null, 2));
  const allPassed = failed === 0 && expectedMismatched === 0;
  process.exit(allPassed ? 0 : 1);
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(2);
});
