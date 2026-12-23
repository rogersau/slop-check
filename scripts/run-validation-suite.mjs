#!/usr/bin/env node
/**
 * Unified local developer/QA validation runner for Slop Check (Image Provenance).
 *
 * Modes:
 *   --quick (default): Vitest unit + workers + trust-list health + corpus/manifest check + build isolation
 *   --full:            Everything in --quick plus Playwright Chromium E2E + production preview smoke + transform survival matrix
 *
 * Optional flags:
 *   --skip-build       Skip re-running `pnpm build` if `dist/` already exists
 *   --no-history       Do not append a snapshot to `.cache/validation-results/history/`
 *
 * Isolation & safety invariants (AGENTS.md):
 * - Writes all artifacts under gitignored `.cache/validation-results/`.
 * - Never invokes live remote provider APIs (only reads optional cached `openai-live.json` if present).
 * - Never fabricates results or silently turns missing/unrun checks into passes.
 * - Verifies `dist/` contains zero dashboard code, zero visual-clues model/WASM assets, and zero `.dev.vars`.
 */
import { spawn } from "node:child_process";
import { createHash, X509Certificate } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readdir, readFile, rename, stat, writeFile } from "node:fs/promises";
import { basename, extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("../", import.meta.url)));
const RESULTS_DIR = join(ROOT, ".cache", "validation-results");
const HISTORY_DIR = join(RESULTS_DIR, "history");
const RAW_DIR = join(RESULTS_DIR, "raw");
const DASHBOARD_DIR = join(ROOT, "tools", "validation-dashboard");
const VISUAL_CLUES_RESULTS_DIR = join(ROOT, "experiments", "visual-clues", "results");

const CANONICAL_TRANSFORMS = [
  { key: "original", label: "Original" },
  { key: "jpeg-85", label: "JPEG 85" },
  { key: "jpeg-65", label: "JPEG 65" },
  { key: "webp-80", label: "WebP 80" },
  { key: "resize-1080", label: "1080px Resize" },
  { key: "crop-70", label: "70% Crop" },
  { key: "retina-png", label: "Retina PNG" },
  { key: "tamper-1byte", label: "1-Byte Tamper" },
];

const CAVEATS = [
  "No detection does not prove an image is human-made. Images may be unmarked, altered, or made with unsupported tools.",
  "Automated validation suites never invoke live remote provider APIs; remote coverage stays disabled until explicit opt-in testing and activation sign-off.",
  "This validation dashboard is a local developer/QA tool strictly isolated from the single-page public app bundle in dist/.",
];

const args = new Set(process.argv.slice(2));
const mode = args.has("--full") ? "full" : "quick";
const skipBuild = args.has("--skip-build");
const writeHistory = !args.has("--no-history");

function emit(event, payload = {}) {
  const line = `[suite] ${event} ${JSON.stringify(payload)}`;
  process.stdout.write(`${line}\n`);
}

function runCommand(command, commandArgs, options = {}) {
  const { timeoutMs = 180_000, env = {}, cwd = ROOT } = options;
  const startedAt = Date.now();
  return new Promise((resolvePromise) => {
    let stdout = "";
    let stderr = "";
    let timedOut = false;

    const child = spawn(command, commandArgs, {
      cwd,
      env: { ...process.env, ...env },
      stdio: ["ignore", "pipe", "pipe"],
    });

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill("SIGTERM");
      setTimeout(() => child.kill("SIGKILL"), 3000).unref();
    }, timeoutMs);

    child.stdout.on("data", (chunk) => {
      const text = chunk.toString("utf8");
      stdout += text;
      if (stdout.length > 512_000) stdout = stdout.slice(-512_000);
    });

    child.stderr.on("data", (chunk) => {
      const text = chunk.toString("utf8");
      stderr += text;
      if (stderr.length > 512_000) stderr = stderr.slice(-512_000);
    });

    child.on("error", (error) => {
      clearTimeout(timer);
      resolvePromise({
        exitCode: -1,
        timedOut,
        durationMs: Date.now() - startedAt,
        stdout,
        stderr: `${stderr}\n${error.message}`.trim(),
      });
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      resolvePromise({
        exitCode: timedOut ? 124 : (code ?? 1),
        timedOut,
        durationMs: Date.now() - startedAt,
        stdout,
        stderr,
      });
    });
  });
}

async function readJsonSafe(filePath) {
  try {
    const raw = await readFile(filePath, "utf8");
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

async function writeJsonAtomic(filePath, data) {
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  await writeFile(tmpPath, `${JSON.stringify(data, null, 2)}\n`, "utf8");
  await rename(tmpPath, filePath);
}

async function getGitInfo() {
  const [branchRes, shaRes, statusRes] = await Promise.all([
    runCommand("git", ["rev-parse", "--abbrev-ref", "HEAD"], { timeoutMs: 10_000 }),
    runCommand("git", ["rev-parse", "--short", "HEAD"], { timeoutMs: 10_000 }),
    runCommand("git", ["status", "--porcelain"], { timeoutMs: 10_000 }),
  ]);
  return {
    branch: branchRes.exitCode === 0 ? branchRes.stdout.trim() : "unknown",
    commit: shaRes.exitCode === 0 ? shaRes.stdout.trim() : "unknown",
    dirty: statusRes.exitCode === 0 ? statusRes.stdout.trim().length > 0 : false,
  };
}

function summarizeVitestJson(json, fallbackDurationMs, exitCode) {
  if (!json || !Array.isArray(json.testResults)) {
    return {
      status: exitCode === 0 ? "passed" : "failed",
      passed: 0,
      failed: exitCode === 0 ? 0 : 1,
      skipped: 0,
      total: 0,
      files: 0,
      durationMs: fallbackDurationMs,
      testFiles: [],
      error: exitCode === 0 ? null : "Vitest JSON report missing or unreadable",
    };
  }

  const testFiles = json.testResults.map((fileResult) => {
    const assertions = Array.isArray(fileResult.assertionResults)
      ? fileResult.assertionResults
      : [];
    const passed = assertions.filter((a) => a.status === "passed").length;
    const failed = assertions.filter((a) => a.status === "failed").length;
    const skipped = assertions.filter(
      (a) => a.status === "pending" || a.status === "skipped" || a.status === "todo",
    ).length;
    const relName = fileResult.name
      ? relative(ROOT, fileResult.name).replace(/\\/g, "/")
      : "unknown";
    const fileDuration =
      typeof fileResult.startTime === "number" && typeof fileResult.endTime === "number"
        ? Math.max(0, Math.round(fileResult.endTime - fileResult.startTime))
        : 0;
    const failures = assertions
      .filter((a) => a.status === "failed")
      .slice(0, 10)
      .map((a) => ({
        title: a.fullName || a.title || "Unnamed test",
        message: Array.isArray(a.failureMessages)
          ? String(a.failureMessages[0] ?? "").slice(0, 400)
          : "",
      }));

    return {
      file: relName,
      status: fileResult.status === "passed" && failed === 0 ? "passed" : "failed",
      passed,
      failed,
      skipped,
      total: assertions.length,
      durationMs: fileDuration,
      failures,
    };
  });

  const passed = Number(json.numPassedTests ?? 0);
  const failed = Number(json.numFailedTests ?? 0);
  const skipped = Number(json.numPendingTests ?? 0) + Number(json.numTodoTests ?? 0);
  const total = Number(json.numTotalTests ?? passed + failed + skipped);
  const ok = Boolean(json.success) && exitCode === 0 && failed === 0;

  return {
    status: ok ? "passed" : "failed",
    passed,
    failed,
    skipped,
    total,
    files: testFiles.length,
    durationMs: fallbackDurationMs,
    testFiles,
    error: ok ? null : `Vitest exited with code ${exitCode} (${failed} failed tests)`,
  };
}

function summarizePlaywrightJson(json, fallbackDurationMs, exitCode) {
  if (!json || !Array.isArray(json.suites)) {
    return {
      status: exitCode === 0 ? "passed" : "failed",
      passed: 0,
      failed: exitCode === 0 ? 0 : 1,
      skipped: 0,
      total: 0,
      files: 0,
      durationMs: fallbackDurationMs,
      testFiles: [],
      error: exitCode === 0 ? null : "Playwright JSON report missing or unreadable",
    };
  }

  const byFile = new Map();

  function walkSuite(suite, inheritedFile) {
    const file = suite.file || inheritedFile || "unknown";
    if (Array.isArray(suite.specs)) {
      for (const spec of suite.specs) {
        const specFile = spec.file || file;
        let bucket = byFile.get(specFile);
        if (!bucket) {
          bucket = {
            file: specFile.replace(/\\/g, "/"),
            status: "passed",
            passed: 0,
            failed: 0,
            skipped: 0,
            total: 0,
            durationMs: 0,
            failures: [],
          };
          byFile.set(specFile, bucket);
        }
        const tests = Array.isArray(spec.tests) ? spec.tests : [];
        for (const testItem of tests) {
          bucket.total += 1;
          const results = Array.isArray(testItem.results) ? testItem.results : [];
          const last = results[results.length - 1];
          const duration = results.reduce((acc, r) => acc + Number(r.duration ?? 0), 0);
          bucket.durationMs += Math.round(duration);
          const status = testItem.status || last?.status || "unknown";
          if (status === "expected" || status === "passed" || status === "flaky") {
            bucket.passed += 1;
          } else if (status === "skipped") {
            bucket.skipped += 1;
          } else {
            bucket.failed += 1;
            bucket.status = "failed";
            const errMsg = last?.error?.message || last?.errors?.[0]?.message || "";
            if (bucket.failures.length < 10) {
              bucket.failures.push({
                title: spec.title || "Unnamed spec",
                message: String(errMsg).slice(0, 400),
              });
            }
          }
        }
      }
    }
    if (Array.isArray(suite.suites)) {
      for (const child of suite.suites) {
        walkSuite(child, file);
      }
    }
  }

  for (const suite of json.suites) {
    walkSuite(suite, suite.file || "");
  }

  const testFiles = [...byFile.values()];
  const passed = testFiles.reduce((acc, f) => acc + f.passed, 0);
  const failed = testFiles.reduce((acc, f) => acc + f.failed, 0);
  const skipped = testFiles.reduce((acc, f) => acc + f.skipped, 0);
  const total = testFiles.reduce((acc, f) => acc + f.total, 0);
  const ok = exitCode === 0 && failed === 0;

  return {
    status: ok ? "passed" : "failed",
    passed,
    failed,
    skipped,
    total,
    files: testFiles.length,
    durationMs: Math.round(Number(json.stats?.duration ?? fallbackDurationMs)),
    testFiles,
    error: ok ? null : `Playwright exited with code ${exitCode} (${failed} failed tests)`,
  };
}

async function runFallbackTrustCheck() {
  const snapshotPath = join(ROOT, "src", "analysis", "trust", "snapshot.ts");
  const pemPath = join(ROOT, "src", "analysis", "trust", "c2pa-trust-list.pem");
  const [snapshotSource, pemBuffer] = await Promise.all([
    readFile(snapshotPath, "utf8"),
    readFile(pemPath),
  ]);

  const snapshotDate = /retrievedAt:\s*"([^"]+)"/.exec(snapshotSource)?.[1] ?? "unknown";
  const expectedSha256 = /sha256:\s*"([a-f0-9]+)"/i.exec(snapshotSource)?.[1] ?? "";
  const expectedCount = Number(/certificateCount:\s*(\d+)/.exec(snapshotSource)?.[1] ?? 0);

  const actualSha256 = createHash("sha256").update(pemBuffer).digest("hex");
  const pemText = pemBuffer.toString("utf8");
  const blocks =
    pemText.match(/-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g) ?? [];

  const nowMs = Date.now();
  let expiredCount = 0;
  let expiringWithin90Days = 0;
  let containsTestRoot = false;
  let soonestExpiryMs = Number.POSITIVE_INFINITY;

  const certificates = blocks.map((block) => {
    const cert = new X509Certificate(block);
    const validFromMs = Date.parse(cert.validFrom);
    const validToMs = Date.parse(cert.validTo);
    const daysRemaining = Math.floor((validToMs - nowMs) / 86_400_000);
    const expired = validToMs <= nowMs;
    if (expired) expiredCount += 1;
    else if (daysRemaining <= 90) expiringWithin90Days += 1;
    if (Number.isFinite(validToMs) && validToMs < soonestExpiryMs) {
      soonestExpiryMs = validToMs;
    }
    const combinedText = `${cert.subject}\n${cert.issuer}`;
    if (/FOR TESTING_ONLY|TESTING_ONLY|C2PA Test/i.test(combinedText)) {
      containsTestRoot = true;
    }
    return {
      subject: cert.subject.replace(/\n/g, ", "),
      issuer: cert.issuer.replace(/\n/g, ", "),
      validFrom: Number.isFinite(validFromMs)
        ? new Date(validFromMs).toISOString()
        : cert.validFrom,
      validTo: Number.isFinite(validToMs) ? new Date(validToMs).toISOString() : cert.validTo,
      expired,
      daysRemaining,
    };
  });

  certificates.sort((a, b) => a.daysRemaining - b.daysRemaining);

  const sha256Match = expectedSha256.length > 0 && actualSha256 === expectedSha256;
  const countMatch = expectedCount > 0 && certificates.length === expectedCount;
  const ok = sha256Match && countMatch && !containsTestRoot && expiredCount === 0;

  const trustHealth = {
    checkedAt: new Date().toISOString(),
    snapshotDate,
    expectedSha256,
    actualSha256,
    sha256Match,
    expectedCount,
    actualCount: certificates.length,
    countMatch,
    expiredCount,
    expiringWithin90Days,
    soonestExpiry: Number.isFinite(soonestExpiryMs)
      ? new Date(soonestExpiryMs).toISOString()
      : null,
    containsTestRoot,
    certificates,
    ok,
  };

  await writeJsonAtomic(join(RESULTS_DIR, "trust-health.json"), trustHealth);
  return trustHealth;
}

async function runTrustCheck() {
  const startedAt = Date.now();
  const scriptPath = join(ROOT, "scripts", "check-trust-list.mjs");
  if (existsSync(scriptPath)) {
    const res = await runCommand(process.execPath, [scriptPath], { timeoutMs: 30_000 });
    const data = await readJsonSafe(join(RESULTS_DIR, "trust-health.json"));
    if (data) {
      return {
        source: "scripts/check-trust-list.mjs",
        durationMs: res.durationMs,
        exitCode: res.exitCode,
        data,
      };
    }
  }
  const data = await runFallbackTrustCheck();
  return {
    source: "inline-fallback",
    durationMs: Date.now() - startedAt,
    exitCode: data.ok ? 0 : 1,
    data,
  };
}

async function runInlineManifestCheck() {
  const startedAt = Date.now();
  const manifestPath = join(ROOT, "tests", "fixtures", "manifest.json");
  const manifest = await readJsonSafe(manifestPath);
  if (!manifest || !Array.isArray(manifest.fixtures)) {
    return {
      source: "inline-manifest-verification",
      available: false,
      summary: { total: 0, passed: 0, failed: 0, skipped: 0, falsePositives: 0, redactionLeaks: 0 },
      coverageMatrix: [],
      items: [],
      durationMs: Date.now() - startedAt,
    };
  }

  let validateImageBytes = null;
  let parseMetadata = null;
  let metadataFindings = null;
  let inspectForensicContext = null;

  try {
    const [imgMod, metaMod, rulesMod, forensicMod] = await Promise.all([
      import(new URL("../shared/imageInfo.ts", import.meta.url).href),
      import(new URL("../src/analysis/metadata.ts", import.meta.url).href),
      import(new URL("../src/analysis/metadataRules.ts", import.meta.url).href),
      import(new URL("../src/analysis/forensicContext.ts", import.meta.url).href),
    ]);
    validateImageBytes = imgMod.validateImageBytes;
    parseMetadata = metaMod.parseMetadata;
    metadataFindings = rulesMod.metadataFindings;
    inspectForensicContext = forensicMod.inspectForensicContext;
  } catch {
    // Fallback to SHA-256 and byte verification only if TS direct import is unavailable.
  }

  const items = [];
  let passed = 0;
  let failed = 0;
  let falsePositives = 0;
  let redactionLeaks = 0;

  for (const fixture of manifest.fixtures) {
    const itemStart = Date.now();
    const filePath = join(ROOT, "tests", "fixtures", "images", fixture.file);
    let fileBytes = null;
    try {
      fileBytes = await readFile(filePath);
    } catch {
      failed += 1;
      items.push({
        id: fixture.file.replace(/\.[^.]+$/, ""),
        file: fixture.file,
        tier: fixture.synthetic ? "synthetic" : "curated",
        category: inferFixtureCategory(fixture),
        format: fixture.format || extname(fixture.file).slice(1).toLowerCase() || "unknown",
        expectedHeadline: fixture.expectedHeadline || fixture.expected || "unknown",
        actualHeadline: "missing-file",
        passed: false,
        redactionClean: true,
        findings: [],
        durationMs: Date.now() - itemStart,
      });
      continue;
    }

    const actualSha = createHash("sha256").update(fileBytes).digest("hex");
    const hashOk = fixture.sha256 ? actualSha === fixture.sha256 : true;
    const sizeOk =
      typeof fixture.bytes === "number" ? fileBytes.byteLength === fixture.bytes : true;

    let format = fixture.format || extname(fixture.file).slice(1).toLowerCase() || "png";
    let findings = [];
    let redactionClean = true;
    let actualOutcome = "hash-verified";
    let containerOk = true;
    const category = inferFixtureCategory(fixture);

    if (validateImageBytes && parseMetadata && metadataFindings && inspectForensicContext) {
      const ab = fileBytes.buffer.slice(
        fileBytes.byteOffset,
        fileBytes.byteOffset + fileBytes.byteLength,
      );
      const validation = validateImageBytes(ab);
      containerOk = validation.ok;
      if (validation.ok) {
        format = validation.info.format;
      }
      const meta = await parseMetadata(ab);
      findings = metadataFindings(meta);
      const forensic = inspectForensicContext(ab, {
        format: validation.ok ? validation.info.mime : `image/${format}`,
        width: validation.ok ? validation.info.width : undefined,
        height: validation.ok ? validation.info.height : undefined,
        metadata: meta,
        c2pa: null,
      });

      const redactedEntries = meta.entries.filter((e) =>
        /^(?:parameters|workflow|prompt|invokeai_metadata|sui_image_params|UserComment:ai-parameters)$/i.test(
          e.field,
        ),
      );
      if (redactedEntries.some((e) => e.value !== null)) {
        redactionClean = false;
      }
      const serialized = JSON.stringify({ findings, forensic });
      if (/secret-prompt|<script|ignore previous/i.test(serialized)) {
        redactionClean = false;
      }

      const hasAiMeta = findings.some((f) => f.aiRelated);
      if (category === "negative" || category === "metadata-edit") {
        if (hasAiMeta) falsePositives += 1;
      }

      if (category.startsWith("c2pa")) {
        actualOutcome = "bytes-verified (C2PA in browser E2E)";
      } else if (hasAiMeta) {
        actualOutcome = "ai-related";
      } else {
        actualOutcome = "no-signals";
      }
    }

    if (!redactionClean) redactionLeaks += 1;
    const itemPassed = hashOk && sizeOk && containerOk && redactionClean;
    if (itemPassed) passed += 1;
    else failed += 1;

    items.push({
      id: fixture.file.replace(/\.[^.]+$/, ""),
      file: fixture.file,
      tier: fixture.synthetic ? "synthetic" : "curated",
      category,
      format,
      expectedHeadline: fixture.expectedHeadline || fixture.expected || "unknown",
      actualHeadline: actualOutcome,
      passed: itemPassed,
      redactionClean,
      findings: findings.map((f) => `${f.technique}:${f.fieldPath ?? f.kind} (${f.scope})`),
      durationMs: Date.now() - itemStart,
    });
  }

  return {
    source: "inline-manifest-verification",
    available: true,
    generatedAt: new Date().toISOString(),
    summary: {
      total: items.length,
      passed,
      failed,
      skipped: 0,
      falsePositives,
      redactionLeaks,
    },
    coverageMatrix: [],
    items,
    durationMs: Date.now() - startedAt,
  };
}

function inferFixtureCategory(fixture) {
  if (fixture.category) return fixture.category;
  const name = String(fixture.file || "").toLowerCase();
  if (name.includes("ai-claim")) return "c2pa-ai";
  if (name.includes("capture-claim")) return "c2pa-capture";
  if (name.includes("contradictory")) return "c2pa-conflict";
  if (name.includes("corrupted")) return "c2pa-corrupted";
  if (name.includes("remote-manifest")) return "c2pa-remote";
  if (name.includes("metadata-ai") || name.includes("params") || name.includes("workflow")) {
    return "metadata-ai";
  }
  if (name.includes("edit-tool")) return "metadata-edit";
  if (
    name.includes("unsigned-software") ||
    name.includes("no-manifest") ||
    name.includes("large")
  ) {
    return "negative";
  }
  return "other";
}

async function runCorpusCheck() {
  const scriptPath = join(ROOT, "scripts", "validate-corpus.mjs");
  const corpusJsonPath = join(RESULTS_DIR, "corpus.json");
  if (existsSync(scriptPath)) {
    const scriptArgs = mode === "full" ? [scriptPath, "--with-browser"] : [scriptPath];
    const res = await runCommand(process.execPath, scriptArgs, { timeoutMs: 180_000 });
    const data = await readJsonSafe(corpusJsonPath);
    if (data) {
      return {
        source: "scripts/validate-corpus.mjs",
        available: true,
        exitCode: res.exitCode,
        durationMs: res.durationMs,
        data,
      };
    }
    return {
      source: "scripts/validate-corpus.mjs",
      available: false,
      exitCode: res.exitCode || 1,
      durationMs: res.durationMs,
      error: res.stderr.slice(0, 400) || "validate-corpus.mjs did not produce corpus.json",
      data: null,
    };
  }

  const cached = await readJsonSafe(corpusJsonPath);
  if (cached) {
    return {
      source: "cached-corpus.json",
      available: true,
      exitCode: Number(cached.summary?.failed ?? 0) === 0 ? 0 : 1,
      durationMs: 0,
      data: cached,
    };
  }

  const inline = await runInlineManifestCheck();
  return {
    source: inline.source,
    available: inline.available,
    exitCode: inline.summary.failed === 0 ? 0 : 1,
    durationMs: inline.durationMs,
    data: inline,
  };
}

async function runTransformMatrixCheck() {
  const scriptPath = join(ROOT, "scripts", "run-transform-matrix.mjs");
  const matrixPath = join(RESULTS_DIR, "transform-matrix.json");

  if (mode === "full" && existsSync(scriptPath)) {
    const res = await runCommand(process.execPath, [scriptPath], { timeoutMs: 300_000 });
    const data = await readJsonSafe(matrixPath);
    if (data) {
      return {
        source: "scripts/run-transform-matrix.mjs",
        executed: true,
        cached: false,
        available: true,
        exitCode: res.exitCode,
        durationMs: res.durationMs,
        data,
      };
    }
    return {
      source: "scripts/run-transform-matrix.mjs",
      executed: true,
      cached: false,
      available: false,
      exitCode: res.exitCode || 1,
      durationMs: res.durationMs,
      error:
        res.stderr.slice(0, 400) ||
        "run-transform-matrix.mjs did not produce transform-matrix.json",
      data: null,
    };
  }

  const cached = await readJsonSafe(matrixPath);
  if (cached) {
    return {
      source: "cached-transform-matrix.json",
      executed: false,
      cached: true,
      available: true,
      exitCode: 0,
      durationMs: 0,
      data: cached,
    };
  }

  return {
    source: existsSync(scriptPath) ? "skipped-in-quick-mode" : "script-not-present",
    executed: false,
    cached: false,
    available: false,
    exitCode: 0,
    durationMs: 0,
    data: null,
  };
}

async function walkFiles(dirPath) {
  const files = [];
  if (!existsSync(dirPath)) return files;
  const entries = await readdir(dirPath, { withFileTypes: true });
  for (const entry of entries) {
    const full = join(dirPath, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await walkFiles(full)));
    } else if (entry.isFile()) {
      files.push(full);
    }
  }
  return files;
}

async function runBuildIsolationCheck() {
  const startedAt = Date.now();
  let buildRan = false;
  let buildExitCode = 0;
  let buildError = null;

  const distDir = join(ROOT, "dist");
  if (!skipBuild || !existsSync(join(distDir, "client", "index.html"))) {
    buildRan = true;
    const buildRes = await runCommand("pnpm", ["build"], { timeoutMs: 120_000 });
    buildExitCode = buildRes.exitCode;
    if (buildExitCode !== 0) {
      buildError = (buildRes.stderr || buildRes.stdout).slice(-500);
    }
  }

  const allFiles = await walkFiles(distDir);
  const relFiles = allFiles.map((f) => relative(ROOT, f).replace(/\\/g, "/"));

  const stats = {
    totalFiles: allFiles.length,
    totalBytes: 0,
    clientJsBytes: 0,
    clientCssBytes: 0,
    wasmBytes: 0,
    workerBytes: 0,
    htmlPages: [],
  };

  const dashboardHits = [];
  const visualCluesHits = [];
  const devVarsHits = [];
  const testRootHits = [];

  for (const fullPath of allFiles) {
    const rel = relative(ROOT, fullPath).replace(/\\/g, "/");
    const info = await stat(fullPath);
    stats.totalBytes += info.size;

    if (rel.endsWith(".html")) stats.htmlPages.push(rel);
    if (rel.startsWith("dist/client/") && rel.endsWith(".js")) stats.clientJsBytes += info.size;
    if (rel.startsWith("dist/client/") && rel.endsWith(".css")) stats.clientCssBytes += info.size;
    if (rel.endsWith(".wasm")) stats.wasmBytes += info.size;
    if (rel.startsWith("dist/image_provenance/") && rel.endsWith(".js")) {
      stats.workerBytes += info.size;
    }

    const isLazyLayer4Asset = /^dist\/client\/assets\/visualModel\.worker-[^/]+\.js$/.test(rel);

    if (/validation-dashboard/i.test(rel)) dashboardHits.push(`path:${rel}`);
    if (/visual-clues|\.onnx$/i.test(rel) || (!isLazyLayer4Asset && /ort-wasm/i.test(rel))) {
      visualCluesHits.push(`path:${rel}`);
    }
    if (/\.dev\.vars/i.test(basename(rel))) devVarsHits.push(`path:${rel}`);
    if (/test-roots\.pem/i.test(rel)) testRootHits.push(`path:${rel}`);

    if (/\.(?:js|mjs|html|css|json)$/.test(rel) && info.size <= 5 * 1024 * 1024) {
      const content = await readFile(fullPath, "utf8");
      if (
        /Slop Check Validation|validation-snapshot-data|VALIDATION_DASHBOARD_PORT|\/api\/latest|\/api\/history|\/api\/events|sc-val-theme/.test(
          content,
        )
      ) {
        dashboardHits.push(`content:${rel}`);
      }
      if (
        /onnx-community\/ai-image-detect|visual-clues-model/.test(content) ||
        (!isLazyLayer4Asset && /ort-wasm/.test(content))
      ) {
        visualCluesHits.push(`content:${rel}`);
      }
      if (/FOR TESTING_ONLY/.test(content)) {
        testRootHits.push(`content:${rel}`);
      }
    }
  }

  const checks = [
    {
      id: "build-succeeded",
      label: "Production build succeeded (`pnpm build`)",
      passed: buildExitCode === 0 && existsSync(join(distDir, "client", "index.html")),
      detail:
        buildExitCode === 0
          ? buildRan
            ? "Fresh `pnpm build` succeeded"
            : "Existing `dist/` verified (--skip-build)"
          : buildError || "Build command failed",
    },
    {
      id: "single-page-entry",
      label: "Public app stays strictly one HTML page",
      passed: stats.htmlPages.length === 1 && stats.htmlPages[0] === "dist/client/index.html",
      detail: `HTML entries in dist/: ${stats.htmlPages.join(", ") || "(none)"}`,
    },
    {
      id: "no-validation-dashboard",
      label: "Zero validation-dashboard code or assets in dist/",
      passed: dashboardHits.length === 0,
      detail:
        dashboardHits.length === 0 ? "0 matches across all dist/ files" : dashboardHits.join(", "),
    },
    {
      id: "no-visual-clues-assets",
      label:
        "Zero experimental visual-clues assets or .onnx weights in dist/ (Layer 4 worker isolated)",
      passed: visualCluesHits.length === 0,
      detail:
        visualCluesHits.length === 0
          ? "0 forbidden visual-clues / .onnx / eager ort-wasm matches across all dist/ files"
          : visualCluesHits.join(", "),
    },
    {
      id: "no-dev-vars",
      label: "Zero .dev.vars or secret files in dist/",
      passed: devVarsHits.length === 0,
      detail: devVarsHits.length === 0 ? "0 .dev.vars files present" : devVarsHits.join(", "),
    },
    {
      id: "no-test-roots",
      label: "Zero C2PA test-only signing roots in dist/",
      passed: testRootHits.length === 0,
      detail: testRootHits.length === 0 ? "0 test root matches in dist/" : testRootHits.join(", "),
    },
  ];

  const passedCount = checks.filter((c) => c.passed).length;
  const failedCount = checks.length - passedCount;

  return {
    status: failedCount === 0 ? "passed" : "failed",
    passed: passedCount,
    failed: failedCount,
    total: checks.length,
    durationMs: Date.now() - startedAt,
    checks,
    distStats: stats,
    filesChecked: relFiles.length,
  };
}

async function loadVisualCluesPilot() {
  const reports = [];
  if (existsSync(VISUAL_CLUES_RESULTS_DIR)) {
    const entries = (await readdir(VISUAL_CLUES_RESULTS_DIR))
      .filter((name) => name.endsWith(".json") && name !== "latest-benchmark.json")
      .sort();
    for (const file of entries) {
      const data = await readJsonSafe(join(VISUAL_CLUES_RESULTS_DIR, file));
      if (!data || Array.isArray(data.models)) continue;
      const firstLoadMs =
        Array.isArray(data.rows) && data.rows.length > 0
          ? Number(data.rows.find((r) => Number(r.loadMs) > 0)?.loadMs ?? 0)
          : null;
      reports.push({
        file,
        evaluatedAt: data.evaluatedAt ?? null,
        browser: data.browser ?? "unknown",
        browserVersion: data.browserVersion ?? "",
        platform: data.platform ?? "",
        cpu: data.cpu ?? "",
        model: {
          id: data.model?.id ?? "unknown",
          revision: data.model?.revision ?? "",
          dtype: data.model?.dtype ?? "",
          weightsBytes:
            data.model?.files?.find((f) => String(f.path).endsWith(".onnx"))?.bytes ?? null,
        },
        runtime: data.runtime ?? "",
        externalRequestsCount: Array.isArray(data.externalRequests)
          ? data.externalRequests.length
          : null,
        initLoadMs: firstLoadMs ? Math.round(firstLoadMs) : null,
        summary: data.summary ?? {},
        limitations: Array.isArray(data.limitations) ? data.limitations : [],
        totalObservations: Array.isArray(data.rows) ? data.rows.length : 0,
      });
    }
  }

  return {
    decision: "keep-experimental",
    shippedInPublicApp: false,
    evaluationDate: "2026-09-19",
    totalAssetBytes: 43_659_335,
    headline:
      "Browser pipeline works locally with zero uploads, but candidate missed 6/6 generated originals at 0.5 cutoff, flagged a Van Gogh painting (0.613), and scored 48/48 inconclusive in preselected bands.",
    reports,
  };
}

function normalizeRatePct(value, alreadyPercent = false) {
  if (value === null || value === undefined) return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  const pct = !alreadyPercent && n >= 0 && n <= 1 ? n * 100 : n;
  return Math.round(Math.max(0, Math.min(100, pct)) * 10) / 10;
}

function normalizeRocAuc(value) {
  if (value === null || value === undefined) return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  const auc = n > 1 && n <= 100 ? n / 100 : n;
  return Math.round(Math.max(0, Math.min(1, auc)) * 1000) / 1000;
}

function normalizeModelStatus(rawStatus, isRecommended) {
  const s = String(rawStatus || "").toLowerCase();
  if (isRecommended || s === "recommended" || s === "selected" || s === "winner") {
    return { status: "recommended", statusLabel: "Recommended" };
  }
  if (s === "rejected" || s === "failed" || s === "disqualified") {
    return { status: "rejected", statusLabel: "Rejected" };
  }
  if (s === "baseline") {
    return { status: "baseline", statusLabel: "Baseline" };
  }
  return { status: "experimental", statusLabel: "Experimental" };
}

function formatCategoryLabel(key) {
  const k = String(key || "").trim();
  const map = {
    photo: "Photos",
    photos: "Photos",
    artwork: "Artwork",
    art: "Artwork",
    screenshot: "Screenshots",
    screenshots: "Screenshots",
    "jpeg-65": "Recompressed JPEG-65",
    jpeg65: "Recompressed JPEG-65",
    recompressed: "Recompressed JPEG-65",
  };
  return map[k.toLowerCase()] ?? k;
}

function normalizeGeneratorBreakdown(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw
      .map((entry) => {
        if (!entry || typeof entry !== "object") return null;
        const key = String(entry.key ?? entry.generator ?? entry.family ?? entry.name ?? "").trim();
        if (!key) return null;
        const ratePct =
          normalizeRatePct(entry.ratePct ?? entry.tprPct, true) ??
          normalizeRatePct(entry.tpr ?? entry.recall ?? entry.rate ?? entry.detectionRate, false);
        if (ratePct === null) return null;
        const detected = Number.isFinite(Number(entry.detected ?? entry.tp ?? entry.passed))
          ? Number(entry.detected ?? entry.tp ?? entry.passed)
          : null;
        const total = Number.isFinite(Number(entry.total ?? entry.count ?? entry.samples))
          ? Number(entry.total ?? entry.count ?? entry.samples)
          : null;
        return {
          key,
          label: String(entry.label ?? key),
          ratePct,
          detected,
          total,
        };
      })
      .filter(Boolean);
  }
  if (typeof raw === "object") {
    return Object.entries(raw)
      .map(([key, val]) => {
        if (typeof val === "number") {
          const ratePct = normalizeRatePct(val, false);
          return ratePct === null
            ? null
            : { key, label: key, ratePct, detected: null, total: null };
        }
        if (!val || typeof val !== "object") return null;
        const ratePct =
          normalizeRatePct(val.ratePct ?? val.tprPct, true) ??
          normalizeRatePct(val.tpr ?? val.recall ?? val.rate ?? val.detectionRate, false);
        if (ratePct === null) return null;
        const detected = Number.isFinite(Number(val.detected ?? val.tp ?? val.passed))
          ? Number(val.detected ?? val.tp ?? val.passed)
          : null;
        const total = Number.isFinite(Number(val.total ?? val.count ?? val.samples))
          ? Number(val.total ?? val.count ?? val.samples)
          : null;
        return {
          key,
          label: String(val.label ?? key),
          ratePct,
          detected,
          total,
        };
      })
      .filter(Boolean);
  }
  return [];
}

function normalizeNegativeBreakdown(raw, variants) {
  const items = [];
  const seen = new Set();

  const pushItem = (key, label, fprPct, falsePositives, total) => {
    const normKey = String(key || "")
      .trim()
      .toLowerCase();
    if (!normKey || seen.has(normKey) || fprPct === null) return;
    seen.add(normKey);
    items.push({
      key: String(key),
      label: label || formatCategoryLabel(key),
      fprPct,
      falsePositives,
      total,
    });
  };

  if (Array.isArray(raw)) {
    for (const entry of raw) {
      if (!entry || typeof entry !== "object") continue;
      const key = String(entry.key ?? entry.category ?? entry.name ?? "").trim();
      if (!key) continue;
      const fprPct =
        normalizeRatePct(entry.fprPct, true) ??
        normalizeRatePct(entry.fpr ?? entry.rate ?? entry.falsePositiveRate, false);
      const fp = Number.isFinite(Number(entry.falsePositives ?? entry.fp))
        ? Number(entry.falsePositives ?? entry.fp)
        : null;
      const total = Number.isFinite(Number(entry.total ?? entry.count ?? entry.samples))
        ? Number(entry.total ?? entry.count ?? entry.samples)
        : null;
      pushItem(
        key,
        entry.label ? String(entry.label) : formatCategoryLabel(key),
        fprPct,
        fp,
        total,
      );
    }
  } else if (raw && typeof raw === "object") {
    for (const [key, val] of Object.entries(raw)) {
      if (typeof val === "number") {
        pushItem(key, formatCategoryLabel(key), normalizeRatePct(val, false), null, null);
      } else if (val && typeof val === "object") {
        const fprPct =
          normalizeRatePct(val.fprPct, true) ??
          normalizeRatePct(val.fpr ?? val.rate ?? val.falsePositiveRate, false);
        const fp = Number.isFinite(Number(val.falsePositives ?? val.fp))
          ? Number(val.falsePositives ?? val.fp)
          : null;
        const total = Number.isFinite(Number(val.total ?? val.count ?? val.samples))
          ? Number(val.total ?? val.count ?? val.samples)
          : null;
        pushItem(key, val.label ? String(val.label) : formatCategoryLabel(key), fprPct, fp, total);
      }
    }
  }

  // Automatically surface Recompressed JPEG-65 non-AI FPR from variants if not already present.
  const jpeg65 = variants?.["jpeg-65"] ?? variants?.jpeg65;
  if (jpeg65 && typeof jpeg65 === "object" && !seen.has("jpeg-65") && !seen.has("recompressed")) {
    const fprPct =
      normalizeRatePct(jpeg65.nonAiFprPct ?? jpeg65.fprPct, true) ??
      normalizeRatePct(jpeg65.nonAiFpr ?? jpeg65.fpr, false);
    if (fprPct !== null) {
      const fp = Number.isFinite(Number(jpeg65.falsePositives ?? jpeg65.fp))
        ? Number(jpeg65.falsePositives ?? jpeg65.fp)
        : null;
      const total = Number.isFinite(
        Number(jpeg65.nonGenerated ?? jpeg65.nonAiCount ?? jpeg65.total),
      )
        ? Number(jpeg65.nonGenerated ?? jpeg65.nonAiCount ?? jpeg65.total)
        : null;
      pushItem("jpeg-65", "Recompressed JPEG-65", fprPct, fp, total);
    }
  }

  return items;
}

function normalizeLocalDetectors(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw
      .map((item) => {
        if (!item || typeof item !== "object") return null;
        const id = String(item.id ?? item.name ?? "").trim();
        if (!id) return null;
        return {
          id,
          label: String(item.label ?? item.name ?? id),
          layer: String(item.layer ?? "Local Detector"),
          recallPct:
            normalizeRatePct(item.recallPct ?? item.tprPct, true) ??
            normalizeRatePct(item.recall ?? item.tpr ?? item.detectionRate, false),
          fprPct:
            normalizeRatePct(item.fprPct, true) ??
            normalizeRatePct(item.fpr ?? item.falsePositiveRate, false),
          medianMs: Number.isFinite(Number(item.medianMs ?? item.medianInferenceMs))
            ? Math.round(Number(item.medianMs ?? item.medianInferenceMs))
            : null,
          summary: String(item.summary ?? item.detail ?? ""),
        };
      })
      .filter(Boolean);
  }
  if (typeof raw === "object") {
    return Object.entries(raw)
      .map(([id, item]) => {
        if (!item || typeof item !== "object") return null;
        return {
          id,
          label: String(item.label ?? id),
          layer: String(item.layer ?? "Local Detector"),
          recallPct:
            normalizeRatePct(item.recallPct ?? item.tprPct, true) ??
            normalizeRatePct(item.recall ?? item.tpr, false),
          fprPct:
            normalizeRatePct(item.fprPct, true) ??
            normalizeRatePct(item.fpr ?? item.falsePositiveRate, false),
          medianMs: Number.isFinite(Number(item.medianMs ?? item.medianInferenceMs))
            ? Math.round(Number(item.medianMs ?? item.medianInferenceMs))
            : null,
          summary: String(item.summary ?? item.detail ?? ""),
        };
      })
      .filter(Boolean);
  }
  return [];
}

async function loadAiDetectionBenchmark() {
  const candidates = [
    {
      path: join(RESULTS_DIR, "ai-detection-benchmark.json"),
      rel: ".cache/validation-results/ai-detection-benchmark.json",
    },
    {
      path: join(VISUAL_CLUES_RESULTS_DIR, "latest-benchmark.json"),
      rel: "experiments/visual-clues/results/latest-benchmark.json",
    },
  ];

  let raw = null;
  let source = "pending";
  for (const cand of candidates) {
    const parsed = await readJsonSafe(cand.path);
    if (parsed && typeof parsed === "object") {
      raw = parsed;
      source = cand.rel;
      break;
    }
  }

  if (!raw) {
    return {
      available: false,
      source: "pending",
      generatedAt: null,
      corpus: {
        total: 0,
        aiCount: 0,
        nonAiCount: 0,
        variants: [],
        note: null,
      },
      recommendedModelId: null,
      models: [],
      perGenerator: [],
      negativeCategories: [],
      localDetectors: [],
      limitations: [
        "No real-world multi-model benchmark snapshot found yet at `.cache/validation-results/ai-detection-benchmark.json` or `experiments/visual-clues/results/latest-benchmark.json`.",
        "Run `pnpm visual:benchmark` (or `node scripts/benchmark-visual-clues.mjs`) to populate measured per-generator recall, non-AI false-positive rates, ROC-AUC, and inference speed.",
      ],
    };
  }

  const rawModels = Array.isArray(raw.models)
    ? raw.models
    : Array.isArray(raw.candidates)
      ? raw.candidates
      : [];
  const recommendedModelId =
    typeof raw.recommendedModelId === "string" && raw.recommendedModelId.trim().length > 0
      ? raw.recommendedModelId.trim()
      : null;

  const models = rawModels
    .map((m) => {
      if (!m || typeof m !== "object") return null;
      const id = String(m.id ?? m.modelId ?? m.repoId ?? "").trim();
      if (!id) return null;
      const overall = m.overall && typeof m.overall === "object" ? m.overall : (m.metrics ?? m);
      const variants = m.variants && typeof m.variants === "object" ? m.variants : {};
      const orig =
        variants.original && typeof variants.original === "object" ? variants.original : {};
      const isRec = Boolean(
        m.recommended === true ||
        (recommendedModelId && id === recommendedModelId) ||
        String(m.status || "").toLowerCase() === "recommended",
      );
      const { status, statusLabel } = normalizeModelStatus(m.status, isRec);

      const sizeBytes = Number.isFinite(Number(m.sizeBytes ?? m.weightsBytes ?? m.modelSizeBytes))
        ? Number(m.sizeBytes ?? m.weightsBytes ?? m.modelSizeBytes)
        : Number.isFinite(Number(m.sizeMB ?? m.sizeMb))
          ? Math.round(Number(m.sizeMB ?? m.sizeMb) * 1024 * 1024)
          : null;

      const overallAiRecallPct =
        normalizeRatePct(overall.aiRecallPct ?? overall.overallAiRecallPct, true) ??
        normalizeRatePct(
          overall.aiRecall ?? overall.overallAiRecall ?? overall.tpr ?? orig.aiRecall ?? orig.tpr,
          false,
        );
      const nonAiFprPct =
        normalizeRatePct(overall.nonAiFprPct ?? overall.fprPct, true) ??
        normalizeRatePct(
          overall.nonAiFpr ?? overall.overallFpr ?? overall.fpr ?? orig.nonAiFpr ?? orig.fpr,
          false,
        );
      const worstSubgroupFprPct =
        normalizeRatePct(overall.worstSubgroupFprPct, true) ??
        normalizeRatePct(overall.worstSubgroupFpr, false);
      const tprAt5FprPct =
        normalizeRatePct(overall.tprAt5FprPct, true) ??
        normalizeRatePct(
          overall.tprAt5Fpr ?? overall.tprAtFpr5 ?? overall.tprAt5PctFpr ?? orig.tprAt5Fpr,
          false,
        );
      const rocAuc = normalizeRocAuc(
        overall.rocAuc ?? overall.auc ?? overall.roc_auc ?? orig.rocAuc,
      );

      const medianInferenceMs = Number.isFinite(
        Number(
          overall.medianInferenceMs ??
            overall.inferenceMs ??
            m.medianInferenceMs ??
            orig.medianInferenceMs,
        ),
      )
        ? Math.round(
            Number(
              overall.medianInferenceMs ??
                overall.inferenceMs ??
                m.medianInferenceMs ??
                orig.medianInferenceMs,
            ),
          )
        : null;

      const coldLoadMs = Number.isFinite(Number(overall.loadMs ?? m.loadMs ?? overall.coldLoadMs))
        ? Math.round(Number(overall.loadMs ?? m.loadMs ?? overall.coldLoadMs))
        : null;

      const calibratedThreshold = Number.isFinite(
        Number(overall.threshold ?? overall.calibratedThreshold),
      )
        ? Number(overall.threshold ?? overall.calibratedThreshold)
        : null;

      const abstentionBand =
        Array.isArray(overall.abstentionBand) && overall.abstentionBand.length === 2
          ? [Number(overall.abstentionBand[0]), Number(overall.abstentionBand[1])]
          : null;

      const perGenerator = normalizeGeneratorBreakdown(
        m.byGenerator ?? m.perGenerator ?? m.generatorTpr ?? m.generatorBreakdown,
      );
      const negativeCategories = normalizeNegativeBreakdown(
        m.byNegativeCategory ?? m.negativeCategories ?? m.perCategoryFpr ?? m.subgroups,
        variants,
      );

      return {
        id,
        label: String(m.label ?? m.name ?? id),
        repoId: m.repoId ? String(m.repoId) : null,
        revision: m.revision ? String(m.revision) : null,
        license: m.license ? String(m.license) : null,
        sizeBytes,
        sizeLabel: m.sizeLabel ? String(m.sizeLabel) : null,
        backend: String(m.backend ?? m.runtime ?? m.device ?? "wasm"),
        dtype: m.dtype ? String(m.dtype) : null,
        preprocessing: m.preprocessing ? String(m.preprocessing) : null,
        overallAiRecallPct,
        nonAiFprPct,
        worstSubgroupFprPct,
        tprAt5FprPct,
        rocAuc,
        medianInferenceMs,
        coldLoadMs,
        calibratedThreshold,
        abstentionBand,
        status,
        statusLabel,
        perGenerator,
        negativeCategories,
        notes: m.notes ? String(m.notes) : null,
      };
    })
    .filter(Boolean);

  const primaryModel =
    models.find((m) => recommendedModelId && m.id === recommendedModelId) ??
    models.find((m) => m.status === "recommended") ??
    models[0] ??
    null;

  const topPerGenerator = normalizeGeneratorBreakdown(
    raw.byGenerator ?? raw.perGenerator ?? raw.generatorBreakdown,
  );
  const topNegativeCategories = normalizeNegativeBreakdown(
    raw.byNegativeCategory ?? raw.negativeCategories ?? raw.perCategoryFpr,
    raw.variants,
  );

  const perGenerator =
    topPerGenerator.length > 0 ? topPerGenerator : (primaryModel?.perGenerator ?? []);
  const negativeCategories =
    topNegativeCategories.length > 0
      ? topNegativeCategories
      : (primaryModel?.negativeCategories ?? []);

  const corpusRaw = raw.corpus && typeof raw.corpus === "object" ? raw.corpus : {};
  const aiCount = Number(corpusRaw.generated ?? corpusRaw.aiCount ?? 0);
  const nonAiCount = Number(corpusRaw.nonGenerated ?? corpusRaw.nonAiCount ?? 0);
  const total = Number(corpusRaw.total ?? aiCount + nonAiCount);

  const localDetectors = normalizeLocalDetectors(
    raw.localDetectors ?? raw.localBenchmarks ?? raw.deterministicBenchmarks,
  );

  const limitations = Array.isArray(raw.limitations)
    ? raw.limitations.map((x) => String(x))
    : [
        "Measured rates reflect the documented local evaluation corpus, not universal real-world accuracy.",
        "Raw neural classifier outputs are statistical clues with nonzero false positives — never calibrated authorship probabilities.",
      ];

  return {
    available: models.length > 0 || perGenerator.length > 0 || localDetectors.length > 0,
    source,
    generatedAt: String(raw.evaluatedAt ?? raw.generatedAt ?? "") || null,
    corpus: {
      total,
      aiCount,
      nonAiCount,
      variants: Array.isArray(corpusRaw.variants) ? corpusRaw.variants.map(String) : [],
      note: corpusRaw.note ? String(corpusRaw.note) : null,
    },
    recommendedModelId: recommendedModelId ?? primaryModel?.id ?? null,
    models,
    perGenerator,
    negativeCategories,
    localDetectors,
    limitations,
  };
}

function buildProviderGates(trustHealth, openaiLive, workerSuite) {
  const openaiWorkerTests = (workerSuite?.testFiles ?? []).filter((f) =>
    /openai|gating|turnstile|quota|rateLimit|check/i.test(f.file),
  );
  const openaiWorkerPassed = openaiWorkerTests.reduce((acc, f) => acc + f.passed, 0);
  const openaiWorkerTotal = openaiWorkerTests.reduce((acc, f) => acc + f.total, 0);

  const liveCases = Array.isArray(openaiLive?.cases) ? openaiLive.cases : [];
  const liveResults = Array.isArray(openaiLive?.results) ? openaiLive.results : [];
  const hasLivePositive = Boolean(
    liveCases.some(
      (c) =>
        c?.ok === true &&
        c?.expectedMatch !== false &&
        Array.isArray(c?.findings) &&
        c.findings.some((f) => f?.detection === "detected"),
    ) ||
    liveResults.some(
      (r) => (r?.expected === "detected" || r?.category === "known-positive") && r?.passed === true,
    ) ||
    (openaiLive?.ok === true &&
      Array.isArray(openaiLive?.findings) &&
      openaiLive.findings.some((f) => f?.detection === "detected")),
  );

  return [
    {
      id: "local-c2pa-metadata",
      name: "Local C2PA + Metadata + Forensics",
      layer: "C2PA · IPTC · EXIF/XMP/PNG · Forensics",
      status: "active",
      statusLabel: "Active (Required)",
      costPosition: "Local browser execution — zero remote verification API fees.",
      dataHandling:
        "100% in-browser worker; zero image bytes, hashes, or manifest fetches leave the device.",
      checklist: [
        { label: "Self-hosted @contentauth/c2pa-web WASM in browser worker", done: true },
        {
          label: "Bundled C2PA trust snapshot verified (SHA-256 & X.509 expiry)",
          done: Boolean(trustHealth?.ok),
        },
        { label: "Strict byte preservation & prompt/GPS/XSS redaction", done: true },
        { label: "Zero external requests during local file scans", done: true },
      ],
    },
    {
      id: "openai-provenance",
      name: "OpenAI Content Provenance (C2PA + SynthID)",
      layer: "Remote C2PA · Watermark (SynthID)",
      status: "local_dev_only",
      statusLabel: "Local Dev Only · Public Blocked",
      costPosition:
        "Unknown detector price — unknown price is not zero price. Not eligible for Zero Data Retention.",
      dataHandling:
        "Synchronous multipart upload from Worker only after per-scan consent; never called in automated suites.",
      checklist: [
        {
          label: `Worker adapter, Turnstile, rate limit & DO quota unit tests (${openaiWorkerPassed}/${openaiWorkerTotal} passing)`,
          done: openaiWorkerTotal > 0 && openaiWorkerPassed === openaiWorkerTotal,
        },
        {
          label:
            "Local dev organisation access & known-negative live check (15 Sep 2026, HTTP 200)",
          done: true,
        },
        {
          label: "Known-positive live fixture confirming real `detected` mapping",
          done: hasLivePositive,
        },
        {
          label: "Detector pricing confirmed & owner-approved public daily quota",
          done: false,
        },
        {
          label: "Owner sign-off on terms, retention & consent disclosure copy",
          done: false,
        },
        {
          label: "Manual Cloudflare Turnstile widget & production secret provisioning",
          done: false,
        },
      ],
      liveCacheNote: openaiLive
        ? `Cached opt-in report found (${openaiLive.generatedAt || openaiLive.checkedAt || "timestamp unknown"})`
        : "No cached `.cache/validation-results/openai-live.json` (live checks are strictly opt-in).",
    },
    {
      id: "microsoft-provenance",
      name: "Microsoft Content Safety Provenance",
      layer: "Remote C2PA · Microsoft Watermark",
      status: "disabled",
      statusLabel: "Disabled · Conditional Extension",
      costPosition:
        "Verification API described as free in docs, but temporary storage, egress, and commercial terms are unverified.",
      dataHandling:
        "Async `202` + `Operation-Location` + `content.uri` contract; requires approved temporary storage privacy design before activation.",
      checklist: [
        {
          label: "Confirm Azure resource/region & API version `2026-07-01-preview` access",
          done: false,
        },
        { label: "Verify permitted media-URI storage & owner privacy approval", done: false },
        { label: "Implement & test async polling with origin pinning and deadline", done: false },
        { label: "Record activation report in docs/provider-validation/microsoft.md", done: false },
      ],
    },
    {
      id: "aws-watermark",
      name: "AWS Bedrock Watermark (Titan G1 / Nova Canvas)",
      layer: "Remote Watermark",
      status: "disabled",
      statusLabel: "Disabled · Conditional Extension",
      costPosition: "Public preview in us-east-1 / us-west-2; pricing not established.",
      dataHandling:
        "Contract not yet verified against Cloudflare Workers runtime; adapter not enabled.",
      checklist: [
        { label: "Verify preview API/SDK request & response contract", done: false },
        { label: "Demonstrate SigV4 signed request from Cloudflare Workers runtime", done: false },
        { label: "Confirm pricing, retention terms & known-positive/negative tests", done: false },
      ],
    },
    {
      id: "google-meta-deferred",
      name: "Google / Meta Watermark Detection",
      layer: "Deferred",
      status: "deferred",
      statusLabel: "Deferred",
      costPosition: "No approved authoritative production detector API verified.",
      dataHandling:
        "Google AI Content Detection is private-preview probabilistic analysis (excludes C2PA); Meta has no verified production API. Never simulated via classifiers.",
      checklist: [
        {
          label: "Authoritative public production watermark API published & verified",
          done: false,
        },
        { label: "Terms, pricing & real fixture validation completed", done: false },
      ],
    },
  ];
}

function normalizeCoverageStatus(rawStatus) {
  const s = String(rawStatus || "").toLowerCase();
  if (s === "failed" || s === "fail" || s === "error") {
    return { status: "failed", statusLabel: "Failed" };
  }
  if (s === "verified" || s === "passed" || s === "pass") {
    return { status: "verified", statusLabel: "Verified" };
  }
  if (s === "synthetic" || s === "synthetic-verified" || s === "unit") {
    return { status: "synthetic", statusLabel: "Synthetic" };
  }
  if (s === "optional_cached" || s === "optional-cached" || s === "optional" || s === "cached") {
    return { status: "optional_cached", statusLabel: "Optional Cached" };
  }
  return { status: "blocked_deferred", statusLabel: "Blocked / Deferred" };
}

function normalizeContainerToken(token) {
  const s = token.trim().toUpperCase();
  if (!s) return null;
  if (s === "PNG") return "PNG";
  if (s === "JPEG" || s === "JPG") return "JPEG";
  if (s === "WEBP") return "WebP";
  if (s === "AVIF") return "AVIF";
  if (s === "ALL" || s === "*") return "All";
  return token.trim();
}

function normalizeContainer(raw) {
  const text = String(raw || "").trim();
  if (!text) return "All";
  const tokens = text
    .split(/[/,|]+/)
    .map(normalizeContainerToken)
    .filter(Boolean);
  if (tokens.length === 0) return "All";
  const unique = [...new Set(tokens)];
  return unique.join("/");
}

function normalizeLayer(raw) {
  const s = String(raw || "").toLowerCase();
  if (s.includes("c2pa")) return "C2PA";
  if (s.includes("iptc")) return "IPTC";
  if (s.includes("watermark") || s.includes("synthid")) return "Watermark";
  if (s.includes("forensic") || s.includes("delivery") || s.includes("camera")) {
    return "Forensic Clues";
  }
  return "EXIF/XMP/PNG Metadata";
}

function buildCoverageMatrix(corpusResult, unitSuite, workerSuite, e2eSuite, visualCluesPilot) {
  const rows = [];
  const seenKeys = new Set();

  const pushRow = (row) => {
    const key = `${row.family}|${row.container}|${row.layer}`;
    if (seenKeys.has(key)) return;
    seenKeys.add(key);
    rows.push({
      id: `cov-${rows.length + 1}`,
      ...row,
    });
  };

  // 1. Ingest coverageMatrix emitted by scripts/validate-corpus.mjs if present.
  const corpusMatrix = corpusResult?.data?.coverageMatrix;
  if (Array.isArray(corpusMatrix) && corpusMatrix.length > 0) {
    for (const entry of corpusMatrix) {
      const norm = normalizeCoverageStatus(entry.status);
      pushRow({
        family: entry.family || "Corpus Signal",
        container: normalizeContainer(entry.container),
        layer: normalizeLayer(entry.layer),
        status: norm.status,
        statusLabel: norm.statusLabel,
        evidenceSource: corpusResult.source,
        detail: entry.detail || "Reported by validate-corpus.mjs",
        evidence: Array.isArray(entry.evidence) ? entry.evidence : [corpusResult.source],
      });
    }
  }

  // 2. Augment with observed unit/worker/fixture evidence so the matrix is complete and honest.
  const unitFileMap = new Map((unitSuite?.testFiles ?? []).map((f) => [f.file, f]));
  const metaFile = unitFileMap.get("src/analysis/metadata.test.ts");
  const rulesFile = unitFileMap.get("src/analysis/metadataRules.test.ts");
  const c2paFile = unitFileMap.get("src/analysis/c2paReport.test.ts");
  const forensicFile = unitFileMap.get("src/analysis/forensicContext.test.ts");
  const imageInfoFile = unitFileMap.get("src/acquisition/imageInfo.test.ts");
  const e2ePassed = e2eSuite?.status === "passed";

  const metaStatus =
    metaFile?.status === "passed" && rulesFile?.status === "passed"
      ? { status: "synthetic", statusLabel: "Synthetic" }
      : { status: "blocked_deferred", statusLabel: "Blocked / Deferred" };
  const c2paPngStatus = e2ePassed
    ? { status: "verified", statusLabel: "Verified" }
    : c2paFile?.status === "passed"
      ? { status: "synthetic", statusLabel: "Synthetic" }
      : { status: "blocked_deferred", statusLabel: "Blocked / Deferred" };
  const forensicStatus =
    forensicFile?.status === "passed"
      ? { status: "synthetic", statusLabel: "Synthetic" }
      : { status: "blocked_deferred", statusLabel: "Blocked / Deferred" };

  // C2PA Content Credentials
  pushRow({
    family: "C2PA Content Credentials (AI Gen / Edit / Capture)",
    container: "PNG",
    layer: "C2PA",
    ...c2paPngStatus,
    evidenceSource: e2ePassed ? "unit+e2e+fixtures" : "unit+fixtures",
    detail: e2ePassed
      ? `Verified in browser WASM E2E + ${c2paFile?.passed ?? 0} c2paReport unit tests across signed AI, capture, corrupted, contradictory, and remote-manifest PNG fixtures.`
      : `Verified via ${c2paFile?.passed ?? 0} c2paReport unit tests and 5 committed test-root PNG fixtures. Run --full for headless Chromium WASM E2E.`,
    evidence: [
      "tests/fixtures/images/ai-claim-test-root.png",
      "tests/fixtures/images/capture-claim-test-root.png",
      "tests/fixtures/images/corrupted-asset.png",
      "tests/fixtures/images/contradictory-claim-test-root.png",
      "src/analysis/c2paReport.test.ts",
    ],
  });

  for (const container of ["JPEG", "WebP", "AVIF"]) {
    pushRow({
      family: "C2PA Content Credentials (Real-World Camera / Generator)",
      container,
      layer: "C2PA",
      status: "optional_cached",
      statusLabel: "Optional Cached",
      evidenceSource: "corpus-policy",
      detail: `Supported by @contentauth/c2pa-web WASM & container validator (${imageInfoFile?.passed ?? 0} imageInfo tests). Real-world ${container} C2PA assets are optional cached corpus files (not committed as binaries).`,
      evidence: ["shared/imageInfo.ts", "src/analysis/c2paReport.ts"],
    });
  }

  // IPTC DigitalSourceType
  for (const container of ["PNG", "JPEG", "WebP", "AVIF"]) {
    pushRow({
      family: "IPTC DigitalSourceType (trainedAlgorithmicMedia / capture)",
      container,
      layer: "IPTC",
      ...metaStatus,
      evidenceSource: "unit-tests",
      detail: `XMP IPTC DigitalSourceType extraction & rule matching verified in ${metaFile?.passed ?? 0} metadata parser tests and ${rulesFile?.passed ?? 0} rule tests (editable unsigned clue, never proof).`,
      evidence: ["src/analysis/metadata.test.ts", "src/analysis/metadataRules.test.ts"],
    });
  }

  // EXIF / XMP / PNG Metadata
  pushRow({
    family: "PNG AI Text Chunks (A1111 parameters / ComfyUI workflow / InvokeAI / SwarmUI)",
    container: "PNG",
    layer: "EXIF/XMP/PNG Metadata",
    ...metaStatus,
    evidenceSource: "unit+fixtures",
    detail: `Verified against committed synthetic PNG fixtures (metadata-ai-tool, metadata-params, metadata-workflow, metadata-edit-tool, metadata-unsigned-software) with strict prompt redaction.`,
    evidence: [
      "tests/fixtures/images/metadata-ai-tool.png",
      "tests/fixtures/images/metadata-params.png",
      "tests/fixtures/images/metadata-workflow.png",
      "src/analysis/metadata.test.ts",
    ],
  });

  for (const container of ["JPEG", "WebP", "AVIF"]) {
    pushRow({
      family: "EXIF / XMP Generator Software & AI UserComment",
      container,
      layer: "EXIF/XMP/PNG Metadata",
      ...metaStatus,
      evidenceSource: "unit-tests",
      detail: `${container} EXIF/XMP parser & bounded-value rules verified by ${metaFile?.passed ?? 0} parser tests (UserComment A1111/ComfyUI redacted, tool hints bounded to 200 chars).`,
      evidence: ["src/analysis/metadata.ts", "src/analysis/metadata.test.ts"],
    });
  }

  // Forensic Clues
  for (const container of ["PNG", "JPEG", "WebP", "AVIF"]) {
    pushRow({
      family: "Forensic Context (Camera EXIF, GPS Privacy Flag, Delivery Clues)",
      container,
      layer: "Forensic Clues",
      ...forensicStatus,
      evidenceSource: "unit-tests",
      detail: `Camera/ICC/DPI/GPS presence and delivery-clue heuristics (Retina screenshot & stripped re-encode) verified by ${forensicFile?.passed ?? 0} forensicContext tests without inflating AI verdicts.`,
      evidence: ["src/analysis/forensicContext.ts", "src/analysis/forensicContext.test.ts"],
    });
  }

  // Remote Providers (Honest Blocked / Deferred status)
  const workerPassed = workerSuite?.status === "passed";
  for (const container of ["PNG", "JPEG", "WebP"]) {
    pushRow({
      family: "OpenAI Content Provenance (Remote C2PA + SynthID)",
      container,
      layer: "Watermark",
      status: "blocked_deferred",
      statusLabel: "Blocked / Deferred",
      evidenceSource: workerPassed ? "workers-mock+provider-register" : "provider-register",
      detail: `Worker adapter & fail-closed controls verified (${workerSuite?.passed ?? 0} Worker tests); local dev negative tested 15 Sep 2026. Public activation blocked on known-positive live test, pricing, and terms sign-off.`,
      evidence: [
        "worker/providers/openai.ts",
        "tests/workers/openai.spec.ts",
        "docs/provider-validation/openai.md",
      ],
    });
  }

  pushRow({
    family: "OpenAI Content Provenance (Unsupported Container Guard)",
    container: "AVIF",
    layer: "Watermark",
    status: "blocked_deferred",
    statusLabel: "Blocked / Deferred",
    evidenceSource: "provider-register",
    detail:
      "OpenAI endpoint documents PNG/JPEG/WebP only; AVIF stays local-only and is not uploaded to OpenAI.",
    evidence: ["docs/provider-validation/openai.md", "worker/providers/openai.ts"],
  });

  pushRow({
    family: "Microsoft Content Safety Provenance",
    container: "JPEG",
    layer: "Watermark",
    status: "blocked_deferred",
    statusLabel: "Blocked / Deferred",
    evidenceSource: "provider-register",
    detail:
      "Conditional extension kept disabled pending async `content.uri` temporary storage approval & live API validation.",
    evidence: ["docs/PROVIDERS.md"],
  });

  pushRow({
    family: "AWS Bedrock Watermark (Titan G1 / Nova Canvas)",
    container: "PNG",
    layer: "Watermark",
    status: "blocked_deferred",
    statusLabel: "Blocked / Deferred",
    evidenceSource: "provider-register",
    detail:
      "Conditional extension kept disabled pending preview API/SDK contract, SigV4 in Workers, and pricing confirmation.",
    evidence: ["docs/PROVIDERS.md"],
  });

  pushRow({
    family: "Google / Meta Watermark Verification",
    container: "JPEG",
    layer: "Watermark",
    status: "blocked_deferred",
    statusLabel: "Blocked / Deferred",
    evidenceSource: "provider-register",
    detail:
      "Deferred — no authoritative public production watermark API verified; probabilistic classifiers are not substituted.",
    evidence: ["docs/PROVIDERS.md"],
  });

  pushRow({
    family: "Visual-Clues Browser Pilot (ONNX Classifier — Experimental)",
    container: "PNG",
    layer: "Forensic Clues",
    status: "blocked_deferred",
    statusLabel: "Blocked / Deferred",
    evidenceSource: "experiments/visual-clues",
    detail: `Decision: keep experimental (${visualCluesPilot.reports.length} browser reports, 0/6 generated originals detected at 0.5 cutoff, 48/48 inconclusive in preselected bands). Excluded from public app.`,
    evidence: [
      "docs/visual-clues-evaluation.md",
      "experiments/visual-clues/results/2026-09-19-chromium.json",
      "experiments/visual-clues/results/2026-09-19-firefox.json",
    ],
  });

  return rows;
}

function buildGuardrails(unitSuite, corpusResult, transformResult) {
  const unitFiles = unitSuite?.testFiles ?? [];
  const fuzzFile = unitFiles.find((f) => /fuzz\.test\./i.test(f.file)) ?? null;
  const rulesFile = unitFiles.find((f) => f.file.endsWith("metadataRules.test.ts")) ?? null;
  const metaFile = unitFiles.find((f) => f.file.endsWith("metadata.test.ts")) ?? null;
  const forensicFile = unitFiles.find((f) => f.file.endsWith("forensicContext.test.ts")) ?? null;
  const reportFile = unitFiles.find((f) => f.file.endsWith("report.test.ts")) ?? null;
  const imageInfoFile = unitFiles.find((f) => f.file.endsWith("imageInfo.test.ts")) ?? null;

  const corpusItems = corpusResult?.data?.items ?? [];
  const executedCorpusItems = corpusItems.filter(
    (item) => item.passed === true || item.passed === false,
  );
  const nonAiControls = corpusItems.filter((item) =>
    /negative|edit|capture|photo|non-ai|control|screen/i.test(
      `${item.category || ""} ${item.id || ""} ${item.file || ""}`,
    ),
  );
  const executedNonAiControls = nonAiControls.filter(
    (item) => item.passed === true || item.passed === false,
  );
  const skippedNonAiControls = nonAiControls.filter(
    (item) => item.passed === null || item.passed === undefined,
  );
  const orderedNonAiControls = [...executedNonAiControls, ...skippedNonAiControls];
  const corpusFalsePositives = Number(corpusResult?.data?.summary?.falsePositives ?? 0);
  const corpusRedactionLeaks = Number(corpusResult?.data?.summary?.redactionLeaks ?? 0);

  let transformRedactionChecked = 0;
  let transformRedactionLeaks = 0;
  if (transformResult?.available && Array.isArray(transformResult.data?.cases)) {
    for (const c of transformResult.data.cases) {
      for (const res of Object.values(c.results ?? {})) {
        if (typeof res?.redactionClean === "boolean") {
          transformRedactionChecked += 1;
          if (!res.redactionClean) transformRedactionLeaks += 1;
        }
      }
    }
  }

  return {
    falsePositives: {
      count: corpusFalsePositives,
      controlsChecked: executedNonAiControls.length,
      controlsSkipped: skippedNonAiControls.length,
      ruleTestsPassed: rulesFile?.passed ?? 0,
      ruleTestsTotal: rulesFile?.total ?? 0,
      status: corpusFalsePositives === 0 && (rulesFile?.failed ?? 0) === 0 ? "passed" : "failed",
      controls: orderedNonAiControls.slice(0, 12).map((item) => ({
        id: item.id || item.file,
        category: item.category || "negative",
        passed: item.passed === true ? true : item.passed === false ? false : null,
        actualHeadline:
          item.actualHeadline ??
          (item.passed === null || item.passed === undefined ? "skipped" : "unknown"),
      })),
      note: "Zero false positives on tested synthetic/non-AI controls does not prove a 0% false-positive rate on arbitrary real-world images.",
    },
    redaction: {
      leaks: corpusRedactionLeaks + transformRedactionLeaks,
      corpusItemsChecked: executedCorpusItems.length,
      corpusItemsSkipped: corpusItems.length - executedCorpusItems.length,
      transformChecksChecked: transformRedactionChecked,
      metadataTestsPassed: metaFile?.passed ?? 0,
      forensicTestsPassed: forensicFile?.passed ?? 0,
      reportTestsPassed: reportFile?.passed ?? 0,
      status:
        corpusRedactionLeaks === 0 &&
        transformRedactionLeaks === 0 &&
        (metaFile?.failed ?? 0) === 0 &&
        (reportFile?.failed ?? 0) === 0
          ? "passed"
          : "failed",
      invariants: [
        {
          label:
            "Prompt-bearing fields (`parameters`, `workflow`, `UserComment`, InvokeAI/SwarmUI) always store `value: null`",
          passed: corpusRedactionLeaks === 0 && (metaFile?.failed ?? 0) === 0,
        },
        {
          label: "GPS coordinates never printed (boolean `hasGps` privacy flag only)",
          passed: (forensicFile?.failed ?? 0) === 0,
        },
        {
          label: "Hostile XSS / script payloads in unsigned software fields sanitized & bounded",
          passed: corpusRedactionLeaks === 0 && (metaFile?.failed ?? 0) === 0,
        },
        {
          label:
            "JSON reports exclude raw images, filenames, source URLs, prompts, and raw provider bodies",
          passed: (reportFile?.failed ?? 0) === 0,
        },
      ],
    },
    fuzz: {
      present: fuzzFile !== null,
      status: fuzzFile ? fuzzFile.status : "not_present",
      passed: fuzzFile?.passed ?? 0,
      failed: fuzzFile?.failed ?? 0,
      total: fuzzFile?.total ?? 0,
      durationMs: fuzzFile?.durationMs ?? 0,
      file: fuzzFile?.file ?? "src/analysis/fuzz.test.ts",
      parserLimitTestsPassed: (metaFile?.passed ?? 0) + (imageInfoFile?.passed ?? 0),
      boundedLimits: [
        "Max file size: 10 MiB",
        "Max dimensions: 40 MP / 16,384 px per side",
        "Metadata cap: 1 MiB/field · 4 MiB cumulative · 64 entries",
        "XMP guard: 128 max nesting depth · 4,096 max elements",
        "Container chunk cap: 4,096 chunks · bounded deflate inflate",
      ],
    },
  };
}

function buildTransformMatrixView(transformResult, corpusResult) {
  if (transformResult?.available && transformResult.data) {
    const raw = transformResult.data;
    const totalChecks = Number(raw.summary?.totalChecks ?? 0);
    const passed = Number(raw.summary?.passed ?? 0);
    const failed = Number(raw.summary?.failed ?? 0);
    const survivalPct = totalChecks > 0 ? Math.round((passed / totalChecks) * 1000) / 10 : null;
    const transforms =
      Array.isArray(raw.transforms) && raw.transforms.length > 0
        ? raw.transforms.map((t) => {
            const match = CANONICAL_TRANSFORMS.find((c) => c.key === t);
            return match ?? { key: String(t), label: String(t) };
          })
        : CANONICAL_TRANSFORMS;

    return {
      available: true,
      executedInRun: Boolean(transformResult.executed),
      cached: Boolean(transformResult.cached),
      source: transformResult.source,
      generatedAt: raw.generatedAt ?? null,
      transforms,
      cases: Array.isArray(raw.cases) ? raw.cases : [],
      summary: { totalChecks, passed, failed, survivalPct },
      baselineRows: [],
      note: transformResult.cached
        ? "Loaded from cached `.cache/validation-results/transform-matrix.json` (run `--full` or `pnpm validate:transforms` to refresh)."
        : "Freshly executed by `scripts/run-transform-matrix.mjs`.",
    };
  }

  // Honest baseline rows from verified manifest fixtures when transform-matrix.json is not yet generated.
  const corpusItems = corpusResult?.data?.items ?? [];
  const pickIds = [
    "ai-claim-test-root",
    "capture-claim-test-root",
    "corrupted-asset",
    "metadata-ai-tool",
    "metadata-edit-tool",
    "no-manifest",
  ];
  const baselineRows = pickIds
    .map((id) => corpusItems.find((item) => item.id === id))
    .filter(Boolean)
    .map((item) => ({
      fixtureId: item.id,
      category: item.category,
      format: item.format,
      originalVerified: item.passed === true ? true : item.passed === false ? false : null,
      originalOutcome:
        item.actualHeadline ??
        (item.passed === null || item.passed === undefined ? "skipped (browser C2PA)" : "unknown"),
      redactionClean: item.redactionClean === false ? false : true,
      isTamperBaseline: item.id === "corrupted-asset",
    }));

  return {
    available: false,
    executedInRun: false,
    cached: false,
    source: transformResult?.source ?? "not_run",
    generatedAt: null,
    transforms: CANONICAL_TRANSFORMS,
    cases: [],
    summary: { totalChecks: 0, passed: 0, failed: 0, survivalPct: null },
    baselineRows,
    note:
      transformResult?.source === "script-not-present"
        ? "`scripts/run-transform-matrix.mjs` is not yet present in this branch. Showing verified baseline fixture integrity for Original / 1-Byte Tamper only; remaining 6 browser transform columns are honestly unrun."
        : "Transform survival matrix runs in `--full` mode (`pnpm validate:all` or `pnpm validate:transforms`). Showing verified baseline fixture rows until executed.",
  };
}

function toHistoryPoint(snapshot) {
  const verifiedCells = snapshot.coverageMatrix.filter(
    (c) => c.status === "verified" || c.status === "synthetic",
  ).length;
  return {
    runId: snapshot.runId,
    generatedAt: snapshot.generatedAt,
    mode: snapshot.mode,
    durationMs: snapshot.durationMs,
    overallStatus: snapshot.overview.overallStatus,
    passRatePct: snapshot.overview.passRatePct,
    passedAssertions: snapshot.overview.passedAssertions,
    totalAssertions: snapshot.overview.totalAssertions,
    failedAssertions: snapshot.overview.failedAssertions,
    coverageVerifiedCells: verifiedCells,
    coverageTotalCells: snapshot.coverageMatrix.length,
    corpusPassed: snapshot.overview.corpusPassed,
    corpusTotal: snapshot.overview.corpusTotal,
    transformSurvivalPct: snapshot.overview.transformSurvivalPct,
    buildIsolated: snapshot.overview.buildIsolated,
    trustOk: Boolean(snapshot.trustHealth?.ok),
  };
}

async function loadHistoryPoints() {
  if (!existsSync(HISTORY_DIR)) return [];
  const files = (await readdir(HISTORY_DIR))
    .filter((name) => name.endsWith(".json"))
    .sort()
    .slice(-50);
  const points = [];
  for (const file of files) {
    const point = await readJsonSafe(join(HISTORY_DIR, file));
    if (point && point.generatedAt) {
      points.push(point);
    }
  }
  return points;
}

function escapeJsonForHtmlScript(value) {
  return JSON.stringify(value)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}

async function emitStaticDashboardHtml(latest, historyPoints) {
  const indexPath = join(DASHBOARD_DIR, "index.html");
  const stylesPath = join(DASHBOARD_DIR, "styles.css");
  const appPath = join(DASHBOARD_DIR, "app.js");

  if (!existsSync(indexPath) || !existsSync(stylesPath) || !existsSync(appPath)) {
    return null;
  }

  const [htmlTemplate, css, js] = await Promise.all([
    readFile(indexPath, "utf8"),
    readFile(stylesPath, "utf8"),
    readFile(appPath, "utf8"),
  ]);

  const embeddedPayload = escapeJsonForHtmlScript({
    offline: true,
    latest,
    history: historyPoints,
  });

  const inlinedHtml = htmlTemplate
    .replace(/<link\s+rel="stylesheet"\s+href="\/styles\.css"\s*\/?>/i, `<style>\n${css}\n</style>`)
    .replace(
      /<script\s+src="\/app\.js"(?:\s+defer)?\s*><\/script>/i,
      `<script id="validation-snapshot-data" type="application/json">${embeddedPayload}</script>\n<script>\n${js}\n</script>`,
    );

  const outputPath = join(RESULTS_DIR, "dashboard.html");
  const tmpPath = `${outputPath}.${process.pid}.tmp`;
  await writeFile(tmpPath, inlinedHtml, "utf8");
  await rename(tmpPath, outputPath);
  return outputPath;
}

async function main() {
  const suiteStart = Date.now();
  await mkdir(RAW_DIR, { recursive: true });
  await mkdir(HISTORY_DIR, { recursive: true });

  const generatedAt = new Date().toISOString();
  const runId = generatedAt.replace(/[:.]/g, "-");
  emit("start", { runId, mode, generatedAt });

  const gitInfoPromise = getGitInfo();

  // 1. Unit tests (Vitest)
  emit("step:start", { step: "unit", label: "Vitest unit tests" });
  const unitOutPath = join(RAW_DIR, "unit.json");
  const unitCmd = await runCommand(
    "pnpm",
    ["exec", "vp", "test", "run", "--reporter=json", `--outputFile=${unitOutPath}`],
    { timeoutMs: 180_000 },
  );
  const unitJson = await readJsonSafe(unitOutPath);
  const unitSuite = summarizeVitestJson(unitJson, unitCmd.durationMs, unitCmd.exitCode);
  emit("step:done", {
    step: "unit",
    status: unitSuite.status,
    passed: unitSuite.passed,
    total: unitSuite.total,
    durationMs: unitSuite.durationMs,
  });

  // 2. Worker tests (Vitest + Cloudflare workerd pool)
  emit("step:start", { step: "workers", label: "Cloudflare Worker tests" });
  const workersOutPath = join(RAW_DIR, "workers.json");
  const workersCmd = await runCommand(
    "pnpm",
    [
      "exec",
      "vitest",
      "run",
      "--config",
      "vitest.workers.config.ts",
      "--reporter=json",
      `--outputFile=${workersOutPath}`,
    ],
    { timeoutMs: 180_000 },
  );
  const workersJson = await readJsonSafe(workersOutPath);
  const workerSuite = summarizeVitestJson(workersJson, workersCmd.durationMs, workersCmd.exitCode);
  emit("step:done", {
    step: "workers",
    status: workerSuite.status,
    passed: workerSuite.passed,
    total: workerSuite.total,
    durationMs: workerSuite.durationMs,
  });

  // 3. Trust list health
  emit("step:start", { step: "trust", label: "C2PA trust list health" });
  const trustResult = await runTrustCheck();
  emit("step:done", {
    step: "trust",
    status: trustResult.data?.ok ? "passed" : "failed",
    source: trustResult.source,
    certs: trustResult.data?.actualCount ?? 0,
    durationMs: trustResult.durationMs,
  });

  // 4. Corpus / fixture manifest verification
  emit("step:start", { step: "corpus", label: "Fixture corpus validation" });
  const corpusResult = await runCorpusCheck();
  const corpusSummary = corpusResult.data?.summary ?? {
    total: 0,
    passed: 0,
    failed: 0,
    skipped: 0,
    falsePositives: 0,
    redactionLeaks: 0,
  };
  emit("step:done", {
    step: "corpus",
    status: corpusResult.exitCode === 0 ? "passed" : "failed",
    source: corpusResult.source,
    passed: corpusSummary.passed,
    total: corpusSummary.total,
    durationMs: corpusResult.durationMs,
  });

  // 5. Build isolation check (runs `pnpm build` unless --skip-build and dist exists)
  emit("step:start", { step: "buildIsolation", label: "Production build & dist/ isolation" });
  const buildIsolation = await runBuildIsolationCheck();
  emit("step:done", {
    step: "buildIsolation",
    status: buildIsolation.status,
    passed: buildIsolation.passed,
    total: buildIsolation.total,
    durationMs: buildIsolation.durationMs,
  });

  // 6-8. Full-mode browser suites (E2E, preview smoke, transform survival matrix)
  let e2eSuite = {
    status: "not_run",
    passed: 0,
    failed: 0,
    skipped: 0,
    total: 0,
    files: 0,
    durationMs: 0,
    testFiles: [],
    note: "Skipped in --quick mode. Run `--full` or `pnpm validate:all` to execute Chromium E2E.",
  };

  let previewSuite = {
    status: "not_run",
    passed: 0,
    failed: 0,
    skipped: 0,
    total: 0,
    files: 0,
    durationMs: 0,
    testFiles: [],
    note: "Skipped in --quick mode. Run `--full` or `pnpm validate:all` to execute production preview smoke.",
  };

  if (mode === "full") {
    emit("step:start", { step: "e2e", label: "Playwright Chromium E2E suite" });
    const e2eOutPath = join(RAW_DIR, "e2e.json");
    const e2eCmd = await runCommand("pnpm", ["exec", "playwright", "test", "--reporter=json"], {
      timeoutMs: 360_000,
      env: { CI: "1", PLAYWRIGHT_JSON_OUTPUT_NAME: e2eOutPath },
    });
    const e2eJson = await readJsonSafe(e2eOutPath);
    e2eSuite = summarizePlaywrightJson(e2eJson, e2eCmd.durationMs, e2eCmd.exitCode);
    emit("step:done", {
      step: "e2e",
      status: e2eSuite.status,
      passed: e2eSuite.passed,
      total: e2eSuite.total,
      durationMs: e2eSuite.durationMs,
    });

    emit("step:start", { step: "preview", label: "Production preview smoke test" });
    const previewOutPath = join(RAW_DIR, "preview.json");
    const previewCmd = await runCommand(
      "pnpm",
      ["exec", "playwright", "test", "--config", "playwright.preview.config.ts", "--reporter=json"],
      {
        timeoutMs: 180_000,
        env: { CI: "1", PLAYWRIGHT_JSON_OUTPUT_NAME: previewOutPath },
      },
    );
    const previewJson = await readJsonSafe(previewOutPath);
    previewSuite = summarizePlaywrightJson(previewJson, previewCmd.durationMs, previewCmd.exitCode);
    emit("step:done", {
      step: "preview",
      status: previewSuite.status,
      passed: previewSuite.passed,
      total: previewSuite.total,
      durationMs: previewSuite.durationMs,
    });
  }

  emit("step:start", { step: "transforms", label: "Transformation survival matrix" });
  const transformResult = await runTransformMatrixCheck();
  emit("step:done", {
    step: "transforms",
    status: transformResult.available
      ? Number(transformResult.data?.summary?.failed ?? 0) === 0
        ? "passed"
        : "failed"
      : "not_run",
    source: transformResult.source,
    durationMs: transformResult.durationMs,
  });

  // Read optional cached artifacts (NEVER triggers live provider API calls).
  const [openaiLive, visualCluesPilot, aiDetectionBenchmark, git] = await Promise.all([
    readJsonSafe(join(RESULTS_DIR, "openai-live.json")),
    loadVisualCluesPilot(),
    loadAiDetectionBenchmark(),
    gitInfoPromise,
  ]);

  const guardrails = buildGuardrails(unitSuite, corpusResult, transformResult);
  const transformMatrix = buildTransformMatrixView(transformResult, corpusResult);
  const coverageMatrix = buildCoverageMatrix(
    corpusResult,
    unitSuite,
    workerSuite,
    e2eSuite,
    visualCluesPilot,
  );
  const providerGates = buildProviderGates(trustResult.data, openaiLive, workerSuite);

  const fuzzSuite = guardrails.fuzz.present
    ? {
        status: guardrails.fuzz.status,
        passed: guardrails.fuzz.passed,
        failed: guardrails.fuzz.failed,
        skipped: 0,
        total: guardrails.fuzz.total,
        durationMs: guardrails.fuzz.durationMs,
        note: "Executed inside Vitest unit suite (`src/analysis/fuzz.test.ts`).",
      }
    : {
        status: "not_present",
        passed: 0,
        failed: 0,
        skipped: 0,
        total: 0,
        durationMs: 0,
        note: "Awaiting `src/analysis/fuzz.test.ts` (bounded parser limit tests run inside unit suite).",
      };

  const corpusSuite = {
    status: !corpusResult.available
      ? "failed"
      : corpusSummary.failed > 0 || corpusResult.exitCode !== 0
        ? "failed"
        : "passed",
    source: corpusResult.source,
    passed: corpusSummary.passed,
    failed: corpusSummary.failed,
    skipped: corpusSummary.skipped ?? 0,
    total: corpusSummary.total,
    falsePositives: corpusSummary.falsePositives ?? 0,
    redactionLeaks: corpusSummary.redactionLeaks ?? 0,
    durationMs: corpusResult.durationMs,
  };

  const transformsSuite = transformMatrix.available
    ? {
        status: transformMatrix.summary.failed > 0 ? "failed" : "passed",
        source: transformMatrix.source,
        cached: transformMatrix.cached,
        passed: transformMatrix.summary.passed,
        failed: transformMatrix.summary.failed,
        total: transformMatrix.summary.totalChecks,
        survivalPct: transformMatrix.summary.survivalPct,
        durationMs: transformResult.durationMs,
      }
    : {
        status: "not_run",
        source: transformMatrix.source,
        cached: false,
        passed: 0,
        failed: 0,
        total: 0,
        survivalPct: null,
        durationMs: 0,
        note: transformMatrix.note,
      };

  // Aggregate assertions across distinct executed suites (avoid double-counting fuzz inside unit).
  const assertionSources = [
    unitSuite,
    workerSuite,
    e2eSuite.status === "passed" || e2eSuite.status === "failed" ? e2eSuite : null,
    previewSuite.status === "passed" || previewSuite.status === "failed" ? previewSuite : null,
    corpusSuite.total > 0 ? corpusSuite : null,
    transformsSuite.status === "passed" || transformsSuite.status === "failed"
      ? transformsSuite
      : null,
    buildIsolation,
  ].filter(Boolean);

  const passedAssertions = assertionSources.reduce((acc, s) => acc + Number(s.passed ?? 0), 0);
  const failedAssertions = assertionSources.reduce((acc, s) => acc + Number(s.failed ?? 0), 0);
  const skippedAssertions = assertionSources.reduce((acc, s) => acc + Number(s.skipped ?? 0), 0);
  const totalAssertions = passedAssertions + failedAssertions + skippedAssertions;
  const executedAssertions = passedAssertions + failedAssertions;
  const passRatePct =
    executedAssertions > 0 ? Math.round((passedAssertions / executedAssertions) * 1000) / 10 : 0;

  const allCards = [
    unitSuite,
    workerSuite,
    e2eSuite,
    previewSuite,
    fuzzSuite,
    corpusSuite,
    transformsSuite,
    buildIsolation,
  ];
  const suitesCompleted = allCards.filter(
    (s) => s.status === "passed" || s.status === "failed",
  ).length;
  const suitesFailed = allCards.filter((s) => s.status === "failed").length;
  const trustFailed = !trustResult.data?.ok;
  const overallStatus =
    suitesFailed > 0 || trustFailed
      ? "fail"
      : suitesCompleted < allCards.length
        ? "partial_pass"
        : "pass";

  const durationMs = Date.now() - suiteStart;

  const snapshot = {
    schemaVersion: 1,
    runId,
    generatedAt,
    mode,
    durationMs,
    git,
    runtime: {
      node: process.version,
      platform: process.platform,
    },
    overview: {
      overallStatus,
      passRatePct,
      passedAssertions,
      failedAssertions,
      skippedAssertions,
      totalAssertions,
      suitesCompleted,
      suitesTotal: allCards.length,
      suitesFailed,
      corpusPassed: corpusSuite.passed,
      corpusTotal: corpusSuite.total,
      transformSurvivalPct: transformsSuite.survivalPct,
      buildIsolated: buildIsolation.status === "passed",
      trustOk: Boolean(trustResult.data?.ok),
    },
    suites: {
      unit: unitSuite,
      workers: workerSuite,
      e2e: e2eSuite,
      preview: previewSuite,
      fuzz: fuzzSuite,
      corpus: corpusSuite,
      transforms: transformsSuite,
      buildIsolation,
    },
    coverageMatrix,
    corpus: {
      source: corpusResult.source,
      available: corpusResult.available,
      generatedAt: corpusResult.data?.generatedAt ?? generatedAt,
      summary: corpusSummary,
      items: Array.isArray(corpusResult.data?.items) ? corpusResult.data.items : [],
    },
    transformMatrix,
    guardrails,
    trustHealth: {
      source: trustResult.source,
      ...trustResult.data,
      certificates: Array.isArray(trustResult.data?.certificates)
        ? [...trustResult.data.certificates].sort(
            (a, b) => Number(a?.daysRemaining ?? Infinity) - Number(b?.daysRemaining ?? Infinity),
          )
        : [],
    },
    providerGates,
    openaiLive: {
      present: openaiLive !== null,
      data: openaiLive,
    },
    visualCluesPilot,
    aiDetectionBenchmark,
    caveats: CAVEATS,
  };

  await writeJsonAtomic(join(RESULTS_DIR, "latest.json"), snapshot);

  const historyPoint = toHistoryPoint(snapshot);
  if (writeHistory) {
    await writeJsonAtomic(join(HISTORY_DIR, `${runId}.json`), historyPoint);
  }
  const historyPoints = await loadHistoryPoints();

  const htmlPath = await emitStaticDashboardHtml(snapshot, historyPoints);

  emit("complete", {
    runId,
    mode,
    overallStatus,
    passRatePct,
    passedAssertions,
    failedAssertions,
    totalAssertions,
    durationMs,
    latestJson: relative(ROOT, join(RESULTS_DIR, "latest.json")),
    dashboardHtml: htmlPath ? relative(ROOT, htmlPath) : null,
  });

  if (suitesFailed > 0 || trustFailed) {
    process.exit(1);
  }
}

await main();
