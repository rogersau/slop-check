#!/usr/bin/env node
/**
 * Opt-in live diagnostic: sends exactly one local test fixture to the OpenAI
 * Content Provenance API and prints the mapped outcome. It never runs
 * automatically and is not part of the test suite. Explicit consent is
 * required:
 *
 *   OPENAI_API_KEY=... node scripts/openai-live-check.mjs --confirm-send [file]
 *
 * The key is read from the environment only. No key, filename or raw provider
 * body is printed. A default fixture is used rather than any user image.
 */
import { readFile } from "node:fs/promises";
import { extname, resolve } from "node:path";
import { runOpenAICheck } from "../worker/providers/openai.ts";

const MEDIA_TYPES = {
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
};

const args = process.argv.slice(2);
const confirmed = args.includes("--confirm-send");
const file = resolve(
  args.find((arg) => !arg.startsWith("--")) ?? "tests/fixtures/images/no-manifest.png",
);
const apiKey = process.env.OPENAI_API_KEY ?? "";

if (!confirmed) {
  console.error("Refusing to send any image. Re-run with --confirm-send for this one request.");
  process.exit(2);
}
if (apiKey.trim().length === 0) {
  console.error("Set OPENAI_API_KEY in this shell (never commit it) and re-run.");
  process.exit(2);
}

const mediaType = MEDIA_TYPES[extname(file).toLowerCase()];
if (!mediaType) {
  console.error(`Unsupported fixture type: ${extname(file) || "(none)"}`);
  process.exit(2);
}

const bytes = new Uint8Array(await readFile(file));
const outcome = await runOpenAICheck({ apiKey, bytes, mediaType });

const report = outcome.ok
  ? {
      ok: true,
      httpStatus: outcome.httpStatus,
      findings: outcome.findings.map((finding) => ({
        technique: finding.technique,
        detection: finding.detection,
        validation: finding.validation,
        model: finding.model,
      })),
      limitations: outcome.limitations,
    }
  : {
      ok: false,
      httpStatus: outcome.httpStatus,
      errorCode: outcome.errorCode,
      message: outcome.message,
      retryAfterMs: outcome.retryAfterMs,
    };

console.log(JSON.stringify(report, null, 2));
process.exit(outcome.ok ? 0 : 1);
