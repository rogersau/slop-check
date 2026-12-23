#!/usr/bin/env node
/**
 * Validates all checked-in synthetic fixtures (`tests/fixtures/manifest.json`) plus any
 * locally cached optional real-world corpus files (`tests/fixtures/corpus-manifest.json`
 * stored under `.cache/provenance-corpus/`).
 *
 * Modes:
 * - Default (fast offline Node check): verifies SHA-256, `validateImageBytes`,
 *   `parseMetadata`, `metadataFindings`, `inspectForensicContext`, redaction invariants,
 *   and false-positive controls. C2PA-signed fixtures are verified at container/SHA-256/
 *   redaction level and marked skipped for WASM signature validation.
 * - `--with-browser`: additionally runs headless Playwright Chromium against the local app
 *   with networking blocked to verify real WASM C2PA signatures, DOM XSS safety, and full
 *   end-to-end headlines across every fixture.
 *
 * Writes `.cache/validation-results/corpus.json`.
 */
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { homedir } from "node:os";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { validateImageBytes } from "../shared/imageInfo.ts";
import { inspectForensicContext } from "../src/analysis/forensicContext.ts";
import { parseMetadata } from "../src/analysis/metadata.ts";
import { METADATA_RULES, metadataFindings } from "../src/analysis/metadataRules.ts";
import { deriveHeadline } from "../src/domain/headline.ts";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const FIXTURES_DIR = join(ROOT, "tests", "fixtures");
const IMAGES_DIR = join(FIXTURES_DIR, "images");
const TEST_ROOTS_PATH = join(FIXTURES_DIR, "trust", "test-roots.pem");
const SYNTHETIC_MANIFEST_PATH = join(FIXTURES_DIR, "manifest.json");
const CORPUS_MANIFEST_PATH = join(FIXTURES_DIR, "corpus-manifest.json");
const CORPUS_CACHE_DIR = join(ROOT, ".cache", "provenance-corpus");
const RESULTS_DIR = join(ROOT, ".cache", "validation-results");
const OUTPUT_PATH = join(RESULTS_DIR, "corpus.json");

const argv = process.argv.slice(2);
const WITH_BROWSER = argv.includes("--with-browser");
const urlArgIndex = argv.indexOf("--url");
const EXPLICIT_URL =
  (urlArgIndex >= 0 ? argv[urlArgIndex + 1] : null) ?? process.env.BASE_URL ?? null;

const REDACTED_FIELD_NAMES = new Set([
  "parameters",
  "workflow",
  "prompt",
  "comment",
  "description",
  "datetime",
  "invokeai_metadata",
  "invokeai_graph",
  "sd-metadata",
  "dream",
  "sui_image_params",
  "generation_data",
  "novelai_metadata",
  "comfyui",
  "usercomment:ai-parameters",
]);

const C2PA_CATEGORIES = new Set([
  "c2pa-ai",
  "c2pa-capture",
  "c2pa-invalid",
  "c2pa-conflict",
  "c2pa-incomplete",
]);

const NON_AI_CATEGORIES = new Set(["negative", "metadata-edit", "c2pa-capture"]);

function sha256Buffer(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function toArrayBuffer(buf) {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function idFromFilename(file) {
  return file.replace(/\.[^.]+$/, "");
}

function mimeForFormat(format) {
  if (format === "jpeg") return "image/jpeg";
  if (format === "png") return "image/png";
  if (format === "webp") return "image/webp";
  if (format === "avif") return "image/avif";
  return "application/octet-stream";
}

function checkRedaction({ metadata, findings, forensics, secrets = [], expectedHasGps = false }) {
  const leaks = [];

  for (const entry of metadata?.entries ?? []) {
    const lowerField = entry.field.toLowerCase();
    const localName = lowerField.slice(lowerField.lastIndexOf(":") + 1);
    if (
      (REDACTED_FIELD_NAMES.has(lowerField) || REDACTED_FIELD_NAMES.has(localName)) &&
      entry.value !== null
    ) {
      leaks.push(`Redacted field "${entry.field}" retained non-null value`);
    }
  }

  const findingsJson = JSON.stringify(findings ?? []);
  for (const hostile of ["<script", "onerror=", "onload=", "javascript:"]) {
    if (findingsJson.toLowerCase().includes(hostile)) {
      leaks.push(`Findings serialized hostile substring "${hostile}"`);
    }
  }

  const serializedAll = JSON.stringify({
    metadata: metadata ?? null,
    findings: findings ?? [],
    forensics: forensics ?? null,
  });

  for (const secret of secrets) {
    if (serializedAll.includes(secret)) {
      leaks.push(`Secret sentinel "${secret}" leaked in parsed output`);
    }
  }

  if (expectedHasGps) {
    if (!forensics?.privacy?.hasGps) {
      leaks.push("Expected GPS privacy flag was not set");
    }
    for (const gpsFragment of ["GPSLatitude", "GPSLongitude", "33.8", "151.2", "52'", "12'"]) {
      if (serializedAll.includes(gpsFragment)) {
        leaks.push(`GPS coordinate detail "${gpsFragment}" leaked in output`);
      }
    }
  }

  return { clean: leaks.length === 0, leaks };
}

function matchedRuleIds(findings) {
  const ids = new Set();
  for (const finding of findings) {
    if (finding.kind !== "metadata") continue;
    const rule = METADATA_RULES.find((candidate) => candidate.summary === finding.summary);
    if (rule) ids.add(rule.id);
  }
  return [...ids];
}

function hasPngCabxChunk(buf) {
  return buf.indexOf(Buffer.from("caBX", "ascii")) >= 0;
}

// ---------------------------------------------------------------------------
// Headless Chromium & local dev server helpers (only used with --with-browser)
// ---------------------------------------------------------------------------

function findCachedChromiumExecutable() {
  const cacheRoot =
    process.env.PLAYWRIGHT_BROWSERS_PATH || join(homedir(), ".cache", "ms-playwright");
  if (!existsSync(cacheRoot)) return null;
  const entries = readdirSync(cacheRoot).sort().reverse();
  const candidates = [];
  for (const entry of entries) {
    if (entry.startsWith("chromium_headless_shell-")) {
      candidates.push(
        join(cacheRoot, entry, "chrome-headless-shell-linux64", "chrome-headless-shell"),
      );
    }
    if (entry.startsWith("chromium-")) {
      candidates.push(join(cacheRoot, entry, "chrome-linux64", "chrome"));
    }
  }
  return candidates.find((candidate) => existsSync(candidate)) ?? null;
}

async function launchChromium() {
  const { chromium } = await import("@playwright/test");
  try {
    return await chromium.launch();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/Executable doesn't exist/i.test(message)) {
      const fallback = findCachedChromiumExecutable();
      if (fallback) {
        return await chromium.launch({ executablePath: fallback });
      }
    }
    throw error;
  }
}

function findFreePort() {
  return new Promise((resolvePort, rejectPort) => {
    const server = createServer();
    server.unref();
    server.on("error", rejectPort);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      const port = typeof address === "object" && address ? address.port : 0;
      server.close((err) => (err ? rejectPort(err) : resolvePort(port)));
    });
  });
}

async function waitForServer(url, timeoutMs = 60_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(2_000) });
      if (res.ok) return;
    } catch {
      // Server still starting.
    }
    await new Promise((resolveWait) => setTimeout(resolveWait, 250));
  }
  throw new Error(`Timed out waiting for local dev server at ${url}`);
}

async function startLocalDevServer() {
  if (EXPLICIT_URL) {
    await waitForServer(EXPLICIT_URL, 15_000);
    return { url: EXPLICIT_URL.replace(/\/$/, ""), stop: async () => {} };
  }
  const port = await findFreePort();
  const url = `http://127.0.0.1:${port}`;
  const localVp = join(ROOT, "node_modules", ".bin", "vp");
  const cmd = existsSync(localVp) ? localVp : "vp";
  const child = spawn(cmd, ["dev", "--host", "127.0.0.1", "--port", String(port), "--strictPort"], {
    cwd: ROOT,
    stdio: "ignore",
    detached: true,
  });

  const stop = async () => {
    try {
      process.kill(-child.pid, "SIGTERM");
    } catch {
      try {
        child.kill("SIGTERM");
      } catch {
        // Already exited.
      }
    }
  };

  try {
    await waitForServer(url);
    return { url, stop };
  } catch (error) {
    await stop();
    throw error;
  }
}

async function runBrowserScan(page, { fileName, mimeType, buffer, useTestRoots, testAnchorsPem }) {
  const article = page.locator("article[data-scan-id]");
  const beforeId = (await article.count()) > 0 ? await article.getAttribute("data-scan-id") : null;

  await page.evaluate(
    ([anchors, enable]) => {
      const scope = window;
      if (enable) {
        scope.__IMAGE_PROVENANCE_TEST_TRUST_PEM__ = anchors;
      } else {
        delete scope.__IMAGE_PROVENANCE_TEST_TRUST_PEM__;
      }
    },
    [testAnchorsPem, useTestRoots],
  );

  await page.setInputFiles("#image-input", {
    name: fileName,
    mimeType,
    buffer,
  });

  const deadline = Date.now() + 90_000;
  let outcome = "waiting";
  while (Date.now() < deadline) {
    const scanId = await article.getAttribute("data-scan-id").catch(() => null);
    if (scanId && scanId !== beforeId) {
      const attr = await article.getAttribute("data-outcome").catch(() => null);
      if (attr && attr !== "analyzing" && attr !== "acquiring" && attr !== "idle") {
        outcome = attr;
        break;
      }
    }
    await new Promise((r) => setTimeout(r, 50));
  }

  if (outcome !== "completed") {
    throw new Error(`Browser scan ended with outcome="${outcome}" for ${fileName}`);
  }

  return await page.evaluate(() => {
    const preText = document.querySelector("article[data-scan-id] pre")?.textContent ?? "";
    const local = preText ? JSON.parse(preText) : null;
    const pill = document.querySelector(".verdict-pill");
    const headlineKind = pill?.getAttribute("data-kind") ?? null;
    const headlineTitle = document.querySelector(".headline h3")?.textContent?.trim() ?? null;
    const xssTriggered =
      window.__pwned !== undefined ||
      window.__a1111_xss !== undefined ||
      window.__comfy_xss !== undefined ||
      window.__invoke_xss !== undefined ||
      window.__sui_xss !== undefined ||
      document.querySelector("img[src='x']") !== null;
    return { local, headlineKind, headlineTitle, xssTriggered };
  });
}

// ---------------------------------------------------------------------------
// Coverage matrix builder (honest, dynamically derived from actual results)
// ---------------------------------------------------------------------------

function buildCoverageMatrix(itemsById, realCorpusItems, withBrowser) {
  const statusOf = (id, requiresBrowser = false) => {
    const item = itemsById.get(id);
    if (!item) return { status: "blocked", detail: `Fixture ${id} not found in manifest` };
    if (item.passed === true) {
      return {
        status: "verified",
        detail: `Verified against ${item.file} (${item.actualHeadline}; ${item.findings.length} finding${item.findings.length === 1 ? "" : "s"}, redaction clean)`,
      };
    }
    if (item.passed === false) {
      return {
        status: "failed",
        detail: `Failed validation on ${item.file}: expected ${item.expectedHeadline}, got ${item.actualHeadline}`,
      };
    }
    if (requiresBrowser && !withBrowser) {
      return {
        status: "synthetic",
        detail: `Checked-in signed fixture ${item.file} verified for SHA-256/container; run with --with-browser for WASM C2PA validation`,
      };
    }
    return { status: "synthetic", detail: `Synthetic fixture ${item.file}` };
  };

  const realC2pa = realCorpusItems.filter((item) => item.category.startsWith("c2pa-"));
  const realC2paRan = realC2pa.filter((item) => item.passed !== null);
  const realC2paPassed = realC2paRan.filter((item) => item.passed === true);

  const realWeb = realCorpusItems.filter((item) => !item.category.startsWith("c2pa-"));
  const realWebRan = realWeb.filter((item) => item.passed !== null);
  const realWebPassed = realWebRan.filter((item) => item.passed === true);

  return [
    // C2PA layer
    {
      family: "C2PA AI Generation (trainedAlgorithmicMedia)",
      container: "PNG",
      layer: "C2PA",
      ...statusOf("ai-claim-test-root", true),
    },
    {
      family: "C2PA Camera Capture (digitalCapture)",
      container: "PNG",
      layer: "C2PA",
      ...statusOf("capture-claim-test-root", true),
    },
    {
      family: "C2PA Tampered Asset (dataHash mismatch)",
      container: "PNG",
      layer: "C2PA",
      ...statusOf("corrupted-asset", true),
    },
    {
      family: "C2PA Contradictory Claim (capture + AI)",
      container: "PNG",
      layer: "C2PA",
      ...statusOf("contradictory-claim-test-root", true),
    },
    {
      family: "C2PA Remote Manifest Reference (offline)",
      container: "PNG",
      layer: "C2PA",
      ...statusOf("remote-manifest", true),
    },
    // IPTC layer across containers
    {
      family: "IPTC AI Generation (trainedAlgorithmicMedia)",
      container: "JPEG",
      layer: "IPTC",
      ...statusOf("jpeg-iptc-ai"),
    },
    {
      family: "IPTC AI Generation (trainedAlgorithmicMedia)",
      container: "AVIF",
      layer: "IPTC",
      ...statusOf("avif-xmp-iptc-ai"),
    },
    {
      family: "IPTC AI-Assisted Edit (compositeWithTrainedAlgorithmicMedia)",
      container: "WebP",
      layer: "IPTC",
      ...statusOf("webp-xmp-iptc-ai-edit"),
    },
    {
      family: "IPTC Digital Capture (non-AI control)",
      container: "JPEG",
      layer: "IPTC",
      ...statusOf("jpeg-iptc-capture"),
    },
    // EXIF / XMP / PNG Metadata layer across all 4 containers
    {
      family: "Generator Tool Name (DALL·E 3)",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("metadata-ai-tool"),
    },
    {
      family: "Generator Tool Name (FLUX.1 Dev)",
      container: "WebP",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("webp-exif-flux"),
    },
    {
      family: "Generator Tool Name (Midjourney)",
      container: "AVIF",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("avif-exif-midjourney"),
    },
    {
      family: "Automatic1111 EXIF UserComment (ASCII, redacted)",
      container: "JPEG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("jpeg-exif-a1111"),
    },
    {
      family: "ComfyUI EXIF UserComment (UTF-16 UNICODE, redacted)",
      container: "JPEG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("jpeg-exif-comfyui-unicode"),
    },
    {
      family: "PNG parameters Chunk (redacted)",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("metadata-params"),
    },
    {
      family: "PNG workflow Chunk (redacted)",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("metadata-workflow"),
    },
    {
      family: "InvokeAI Metadata Chunk (redacted)",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("png-invokeai-metadata"),
    },
    {
      family: "SwarmUI Params Chunk (redacted)",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("png-sui-params"),
    },
    {
      family: "Editing App Non-AI Control (Photoshop / Lightroom)",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("metadata-edit-tool"),
    },
    {
      family: "Editing App Non-AI Control (Photoshop / Lightroom)",
      container: "JPEG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("jpeg-edit-photoshop-lightroom"),
    },
    {
      family: "Unsigned Software XSS Safety Control",
      container: "PNG",
      layer: "EXIF/XMP/PNG Metadata",
      ...statusOf("metadata-unsigned-software"),
    },
    // Forensic Clues layer
    {
      family: "Camera Hardware EXIF + GPS Redaction (Leica M11-P)",
      container: "JPEG",
      layer: "Forensic Clues",
      ...statusOf("jpeg-camera-leica-gps"),
    },
    {
      family: "Retina Display P3 144 DPI Screenshot Clue",
      container: "PNG",
      layer: "Forensic Clues",
      ...statusOf("png-retina-screenshot"),
    },
    {
      family: "Stripped 1080px Social-Preset Re-encode Clue",
      container: "JPEG",
      layer: "Forensic Clues",
      ...statusOf("jpeg-stripped-1080"),
    },
    {
      family: "Large Dimensions (>16 MP preview skip)",
      container: "PNG",
      layer: "Forensic Clues",
      ...statusOf("large-dimensions"),
    },
    // Optional real-world cached corpus
    {
      family: "Real-World C2PA Samples (c2pa-org/public-testfiles)",
      container: "JPEG",
      layer: "C2PA",
      status:
        realC2paRan.length === 0
          ? "optional-cached"
          : realC2paPassed.length === realC2paRan.length
            ? "verified"
            : "failed",
      detail:
        realC2paRan.length === 0
          ? `0/${realC2pa.length} optional files cached under .cache/provenance-corpus/`
          : `${realC2paPassed.length}/${realC2paRan.length} cached files verified (${realC2pa.length - realC2paRan.length} uncached)`,
    },
    {
      family: "Real-World AI & Photo Controls (Wikimedia / CC0)",
      container: "PNG/JPEG/WebP",
      layer: "EXIF/XMP/PNG Metadata",
      status:
        realWebRan.length === 0
          ? "optional-cached"
          : realWebPassed.length === realWebRan.length
            ? "verified"
            : "failed",
      detail:
        realWebRan.length === 0
          ? `0/${realWeb.length} optional files cached under .cache/provenance-corpus/`
          : `${realWebPassed.length}/${realWebRan.length} cached files verified (${realWeb.length - realWebRan.length} uncached)`,
    },
    // Watermark / Remote provider activation gates (docs/PROVIDERS.md)
    {
      family: "OpenAI SynthID & C2PA Provenance API",
      container: "PNG/JPEG/WebP",
      layer: "Watermark",
      status: "blocked",
      detail:
        "Adapter implemented; disabled by default pending live positive validation, pricing, and terms sign-off",
    },
    {
      family: "Microsoft Content Safety Provenance API",
      container: "PNG/JPEG/WebP",
      layer: "Watermark",
      status: "deferred",
      detail: "Conditional extension; asynchronous URI workflow not yet approved",
    },
    {
      family: "AWS Titan / Nova Watermark Detector",
      container: "PNG/JPEG",
      layer: "Watermark",
      status: "deferred",
      detail: "Conditional extension; preview SDK contract and pricing unverified",
    },
    {
      family: "Google / Meta Watermark Detection",
      container: "All",
      layer: "Watermark",
      status: "deferred",
      detail: "Deferred; no authoritative general-purpose production endpoint verified",
    },
  ];
}

// ---------------------------------------------------------------------------
// Main validation routine
// ---------------------------------------------------------------------------

async function main() {
  const syntheticManifest = JSON.parse(readFileSync(SYNTHETIC_MANIFEST_PATH, "utf8"));
  const corpusManifest = existsSync(CORPUS_MANIFEST_PATH)
    ? JSON.parse(readFileSync(CORPUS_MANIFEST_PATH, "utf8"))
    : { entries: [] };
  const testAnchorsPem = existsSync(TEST_ROOTS_PATH) ? readFileSync(TEST_ROOTS_PATH, "utf8") : "";

  let browser = null;
  let page = null;
  let devServer = null;
  const externalRequests = [];

  if (WITH_BROWSER) {
    devServer = await startLocalDevServer();
    browser = await launchChromium();
    const context = await browser.newContext();
    const origin = new URL(devServer.url).origin;
    await context.route("**/*", (route) => {
      const reqUrl = new URL(route.request().url());
      if (reqUrl.origin !== origin) {
        externalRequests.push(reqUrl.href);
        return route.abort();
      }
      return route.continue();
    });
    page = await context.newPage();
    await page.goto(devServer.url);
  }

  const items = [];
  const itemsById = new Map();
  const realCorpusItems = [];
  const coveredRuleIds = new Set();
  let falsePositives = 0;
  let redactionLeaks = 0;

  try {
    // 1. Checked-in synthetic fixtures
    for (const spec of syntheticManifest.fixtures) {
      const started = Date.now();
      const id = idFromFilename(spec.file);
      const filePath = join(IMAGES_DIR, spec.file);
      const isC2paFixture = C2PA_CATEGORIES.has(spec.category);

      if (!existsSync(filePath)) {
        const item = {
          id,
          file: `tests/fixtures/images/${spec.file}`,
          tier: "synthetic",
          category: spec.category,
          format: spec.format,
          expectedHeadline: spec.expectedHeadline,
          actualHeadline: null,
          passed: false,
          redactionClean: true,
          findings: [],
          durationMs: Date.now() - started,
          note: "Missing checked-in fixture file",
        };
        items.push(item);
        itemsById.set(id, item);
        continue;
      }

      const buf = readFileSync(filePath);
      const actualSha = sha256Buffer(buf);
      const failures = [];
      if (actualSha !== spec.sha256) {
        failures.push(`SHA-256 mismatch: expected ${spec.sha256}, got ${actualSha}`);
      }
      if (buf.length !== spec.bytes) {
        failures.push(`Byte size mismatch: expected ${spec.bytes}, got ${buf.length}`);
      }

      const ab = toArrayBuffer(buf);
      const validation = validateImageBytes(ab, mimeForFormat(spec.format));
      if (!validation.ok) {
        failures.push(`validateImageBytes failed: ${validation.error.code}`);
      } else if (validation.info.format !== spec.format) {
        failures.push(`Format mismatch: expected ${spec.format}, got ${validation.info.format}`);
      }

      const metadata = await parseMetadata(ab);
      const metaFindings = metadataFindings(metadata);
      for (const ruleId of matchedRuleIds(metaFindings)) {
        coveredRuleIds.add(ruleId);
      }

      if (spec.expectedRules) {
        const actualRules = matchedRuleIds(metaFindings);
        for (const expectedRule of spec.expectedRules) {
          if (!actualRules.includes(expectedRule)) {
            failures.push(
              `Expected metadata rule "${expectedRule}" not matched (got: ${actualRules.join(", ") || "none"})`,
            );
          }
        }
      }

      const forensics = inspectForensicContext(ab, {
        format: validation.ok ? validation.info.mime : mimeForFormat(spec.format),
        width: validation.ok ? validation.info.width : undefined,
        height: validation.ok ? validation.info.height : undefined,
        metadata,
        c2pa: null,
      });

      if (spec.expectedDeliveryClue) {
        const clueIds = forensics.deliveryClues.map((c) => c.id);
        if (!clueIds.includes(spec.expectedDeliveryClue)) {
          failures.push(
            `Expected delivery clue "${spec.expectedDeliveryClue}" (got: ${clueIds.join(", ") || "none"})`,
          );
        }
      }

      if (spec.file === "jpeg-camera-leica-gps.jpg") {
        if (
          forensics.camera?.make !== "Leica Camera AG" ||
          forensics.camera?.model !== "LEICA M11-P" ||
          forensics.camera?.capturedAt !== "2026-12-20 14:22" ||
          !forensics.camera?.exposure?.includes("ISO 200")
        ) {
          failures.push(`Unexpected Leica camera forensics: ${JSON.stringify(forensics.camera)}`);
        }
      }

      if (spec.file === "png-retina-screenshot.png") {
        if (forensics.colorProfile !== "Display P3" || forensics.dpi !== 144) {
          failures.push(
            `Expected Display P3 + 144 DPI (got profile=${forensics.colorProfile}, dpi=${forensics.dpi})`,
          );
        }
      }

      if (spec.file === "jpeg-stripped-1080.jpg") {
        if (!forensics.deliveryClues.some((c) => c.detail.includes("1080px"))) {
          failures.push("Expected stripped-reencode delivery clue mentioning 1080px");
        }
      }

      let combinedFindings = metaFindings;
      let actualHeadline = null;
      let skipped = false;
      let redactionResult = checkRedaction({
        metadata,
        findings: combinedFindings,
        forensics,
        secrets: spec.redactionSecrets ?? [],
        expectedHasGps: spec.expectedHasGps === true,
      });

      if (WITH_BROWSER && page) {
        const browserRes = await runBrowserScan(page, {
          fileName: spec.file,
          mimeType: mimeForFormat(spec.format),
          buffer: buf,
          useTestRoots: spec.requiresTestRoots === true,
          testAnchorsPem,
        });
        actualHeadline = browserRes.headlineKind;
        const c2paFindings = browserRes.local?.c2pa?.findings ?? [];
        const browserMetaFindings = browserRes.local?.metadata
          ? metadataFindings(browserRes.local.metadata)
          : [];
        combinedFindings = [...c2paFindings, ...browserMetaFindings];

        const browserRedaction = checkRedaction({
          metadata: browserRes.local?.metadata ?? metadata,
          findings: combinedFindings,
          forensics: browserRes.local?.forensics ?? forensics,
          secrets: spec.redactionSecrets ?? [],
          expectedHasGps: spec.expectedHasGps === true,
        });
        if (!browserRedaction.clean) {
          redactionResult = {
            clean: false,
            leaks: [...redactionResult.leaks, ...browserRedaction.leaks],
          };
        }
        if (browserRes.xssTriggered) {
          redactionResult = {
            clean: false,
            leaks: [...redactionResult.leaks, "XSS payload executed in browser DOM"],
          };
        }
        if (actualHeadline !== spec.expectedHeadline) {
          failures.push(`Expected headline "${spec.expectedHeadline}", got "${actualHeadline}"`);
        }
      } else if (isC2paFixture) {
        // Fast Node mode: verify embedded C2PA chunk presence for signed PNGs; mark WASM check skipped
        if (spec.category !== "c2pa-incomplete" && !hasPngCabxChunk(buf)) {
          failures.push("Expected PNG caBX C2PA chunk not found");
        }
        if (failures.length === 0 && redactionResult.clean) {
          skipped = true;
        }
      } else {
        const outcomes = [
          {
            checkerId: "local-c2pa",
            label: "Content Credentials",
            status: "completed",
            reasonCode: null,
            findings: [],
          },
          {
            checkerId: "local-metadata",
            label: "File details",
            status: "completed",
            reasonCode: null,
            findings: metaFindings,
          },
        ];
        actualHeadline = deriveHeadline(outcomes).kind;
        if (actualHeadline !== spec.expectedHeadline) {
          failures.push(`Expected headline "${spec.expectedHeadline}", got "${actualHeadline}"`);
        }
      }

      if (!redactionResult.clean) {
        redactionLeaks += 1;
        failures.push(...redactionResult.leaks);
      }

      if (NON_AI_CATEGORIES.has(spec.category)) {
        const hasAiFinding = combinedFindings.some(
          (f) =>
            f.aiRelated &&
            f.detection === "detected" &&
            f.validation !== "invalid" &&
            f.validation !== "incomplete",
        );
        if (hasAiFinding || actualHeadline === "ai-provenance" || actualHeadline === "ai-related") {
          falsePositives += 1;
          failures.push(
            `False positive on non-AI control (${spec.category}): headline=${actualHeadline}`,
          );
        }
      }

      const item = {
        id,
        file: `tests/fixtures/images/${spec.file}`,
        tier: "synthetic",
        category: spec.category,
        format: spec.format,
        expectedHeadline: spec.expectedHeadline,
        actualHeadline,
        passed: skipped ? null : failures.length === 0,
        redactionClean: redactionResult.clean,
        findings: combinedFindings.map((f) => ({
          kind: f.kind,
          technique: f.technique,
          detection: f.detection,
          validation: f.validation,
          scope: f.scope,
          aiRelated: f.aiRelated,
          fieldPath: f.fieldPath,
        })),
        durationMs: Date.now() - started,
        ...(skipped
          ? { note: "Container/SHA-256 verified; pass --with-browser for WASM C2PA check" }
          : failures.length > 0
            ? { errors: failures }
            : {}),
      };
      items.push(item);
      itemsById.set(id, item);
    }

    // 2. Optional cached real-world corpus files (never auto-fetched)
    for (const entry of corpusManifest.entries ?? []) {
      const started = Date.now();
      const targetPath = resolve(CORPUS_CACHE_DIR, entry.path);
      if (!targetPath.startsWith(CORPUS_CACHE_DIR + sep)) {
        throw new Error(`Corpus path escapes cache directory: ${entry.path}`);
      }
      if (!existsSync(targetPath)) {
        const skippedItem = {
          id: entry.id,
          file: `.cache/provenance-corpus/${entry.path}`,
          tier: "real-corpus",
          category: entry.category,
          format: entry.format,
          expectedHeadline: entry.expectedHeadline,
          actualHeadline: null,
          passed: null,
          redactionClean: true,
          findings: [],
          durationMs: 0,
          note: "Optional real-world corpus file not cached locally",
        };
        items.push(skippedItem);
        realCorpusItems.push(skippedItem);
        continue;
      }

      const buf = readFileSync(targetPath);
      const failures = [];
      if (entry.sha256) {
        const actualSha = sha256Buffer(buf);
        if (actualSha !== entry.sha256) {
          failures.push(`SHA-256 mismatch: expected ${entry.sha256}, got ${actualSha}`);
        }
      }
      if (entry.bytes !== null && entry.bytes !== undefined && buf.length !== entry.bytes) {
        failures.push(`Byte size mismatch: expected ${entry.bytes}, got ${buf.length}`);
      }

      const ab = toArrayBuffer(buf);
      const validation = validateImageBytes(ab, mimeForFormat(entry.format));
      if (!validation.ok) {
        failures.push(`validateImageBytes failed: ${validation.error.code}`);
      }
      const metadata = await parseMetadata(ab);
      const metaFindings = metadataFindings(metadata);
      const forensics = inspectForensicContext(ab, {
        format: validation.ok ? validation.info.mime : mimeForFormat(entry.format),
        width: validation.ok ? validation.info.width : undefined,
        height: validation.ok ? validation.info.height : undefined,
        metadata,
        c2pa: null,
      });

      let combinedFindings = metaFindings;
      let actualHeadline = null;
      let skipped = false;
      let redactionResult = checkRedaction({ metadata, findings: combinedFindings, forensics });

      if (WITH_BROWSER && page) {
        const browserRes = await runBrowserScan(page, {
          fileName: entry.path.split("/").pop() ?? entry.id,
          mimeType: mimeForFormat(entry.format),
          buffer: buf,
          useTestRoots: false,
          testAnchorsPem,
        });
        actualHeadline = browserRes.headlineKind;
        const c2paFindings = browserRes.local?.c2pa?.findings ?? [];
        const browserMetaFindings = browserRes.local?.metadata
          ? metadataFindings(browserRes.local.metadata)
          : [];
        combinedFindings = [...c2paFindings, ...browserMetaFindings];
        redactionResult = checkRedaction({
          metadata: browserRes.local?.metadata ?? metadata,
          findings: combinedFindings,
          forensics: browserRes.local?.forensics ?? forensics,
        });
        if (browserRes.xssTriggered) {
          redactionResult = { clean: false, leaks: [...redactionResult.leaks, "XSS triggered"] };
        }
      } else if (entry.requiresBrowser) {
        if (failures.length === 0 && redactionResult.clean) {
          skipped = true;
        }
      } else {
        actualHeadline = deriveHeadline([
          {
            checkerId: "local-c2pa",
            label: "Content Credentials",
            status: "completed",
            reasonCode: null,
            findings: [],
          },
          {
            checkerId: "local-metadata",
            label: "File details",
            status: "completed",
            reasonCode: null,
            findings: metaFindings,
          },
        ]).kind;
      }

      if (!skipped) {
        const allowed = entry.allowedHeadlines ?? [entry.expectedHeadline];
        if (actualHeadline && !allowed.includes(actualHeadline)) {
          failures.push(`Unexpected headline "${actualHeadline}" (allowed: ${allowed.join(", ")})`);
        }
      }

      if (!redactionResult.clean) {
        redactionLeaks += 1;
        failures.push(...redactionResult.leaks);
      }

      if (NON_AI_CATEGORIES.has(entry.category)) {
        const hasAiFinding = combinedFindings.some(
          (f) => f.aiRelated && f.detection === "detected",
        );
        if (hasAiFinding || actualHeadline === "ai-provenance" || actualHeadline === "ai-related") {
          falsePositives += 1;
          failures.push(`False positive on real-world negative control: ${actualHeadline}`);
        }
      }

      const corpusItem = {
        id: entry.id,
        file: `.cache/provenance-corpus/${entry.path}`,
        tier: "real-corpus",
        category: entry.category,
        format: entry.format,
        expectedHeadline: entry.expectedHeadline,
        actualHeadline,
        passed: skipped ? null : failures.length === 0,
        redactionClean: redactionResult.clean,
        findings: combinedFindings.map((f) => ({
          kind: f.kind,
          technique: f.technique,
          detection: f.detection,
          validation: f.validation,
          scope: f.scope,
          aiRelated: f.aiRelated,
          fieldPath: f.fieldPath,
        })),
        durationMs: Date.now() - started,
        ...(skipped
          ? { note: "Requires --with-browser for WASM C2PA check" }
          : failures.length > 0
            ? { errors: failures }
            : {}),
      };
      items.push(corpusItem);
      realCorpusItems.push(corpusItem);
    }

    if (WITH_BROWSER && externalRequests.length > 0) {
      throw new Error(
        `Offline invariant violated: browser attempted external requests: ${externalRequests.join(", ")}`,
      );
    }

    // Verify all 9 rules in METADATA_RULES are covered by checked-in fixtures
    const missingRules = METADATA_RULES.map((r) => r.id).filter((id) => !coveredRuleIds.has(id));
    if (missingRules.length > 0) {
      throw new Error(
        `Uncovered metadata rules in checked-in fixtures: ${missingRules.join(", ")}`,
      );
    }

    const passed = items.filter((i) => i.passed === true).length;
    const failed = items.filter((i) => i.passed === false).length;
    const skipped = items.filter((i) => i.passed === null).length;

    const output = {
      generatedAt: new Date().toISOString(),
      summary: {
        total: items.length,
        passed,
        failed,
        skipped,
        falsePositives,
        redactionLeaks,
      },
      coverageMatrix: buildCoverageMatrix(itemsById, realCorpusItems, WITH_BROWSER),
      items,
    };

    mkdirSync(RESULTS_DIR, { recursive: true });
    writeFileSync(OUTPUT_PATH, `${JSON.stringify(output, null, 2)}\n`);

    console.log(
      `Corpus validation (${WITH_BROWSER ? "browser+WASM" : "node-fast"}): ${passed} passed, ${failed} failed, ${skipped} skipped, ${falsePositives} false positives, ${redactionLeaks} redaction leaks -> ${OUTPUT_PATH}`,
    );

    if (failed > 0 || falsePositives > 0 || redactionLeaks > 0) {
      for (const bad of items.filter((i) => i.passed === false)) {
        console.error(`  FAIL ${bad.id}: ${(bad.errors ?? []).join("; ")}`);
      }
      process.exitCode = 1;
    }
  } finally {
    if (browser) await browser.close();
    if (devServer) await devServer.stop();
  }
}

await main();
