#!/usr/bin/env node
/**
 * Transformation survival matrix runner.
 *
 * Takes representative checked-in fixtures across categories (`c2pa-ai`, `c2pa-capture`,
 * `metadata-ai`, `metadata-edit`, `negative`), deterministically generates 8 derived
 * variants using Playwright Chromium `OffscreenCanvas` (plus deterministic Node byte
 * tamper for `tamper-1byte`), evaluates every variant through the real browser local
 * analysis pipeline (real WASM C2PA, metadata, forensics, and headline derivation with
 * external network requests blocked), and writes:
 *
 *   .cache/validation-results/transform-matrix.json
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

import { metadataFindings } from "../src/analysis/metadataRules.ts";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const FIXTURES_DIR = join(ROOT, "tests", "fixtures");
const IMAGES_DIR = join(FIXTURES_DIR, "images");
const TEST_ROOTS_PATH = join(FIXTURES_DIR, "trust", "test-roots.pem");
const RESULTS_DIR = join(ROOT, ".cache", "validation-results");
const OUTPUT_PATH = join(RESULTS_DIR, "transform-matrix.json");

const argv = process.argv.slice(2);
const urlArgIndex = argv.indexOf("--url");
const EXPLICIT_URL =
  (urlArgIndex >= 0 ? argv[urlArgIndex + 1] : null) ?? process.env.BASE_URL ?? null;

const TRANSFORMS = [
  "original",
  "jpeg-85",
  "jpeg-65",
  "webp-80",
  "resize-1080",
  "crop-70",
  "retina-png",
  "tamper-1byte",
];

const REPRESENTATIVE_CASES = [
  {
    fixtureId: "ai-claim-test-root",
    file: "ai-claim-test-root.png",
    category: "c2pa-ai",
    format: "png",
    requiresTestRoots: true,
    redactionSecrets: [],
  },
  {
    fixtureId: "capture-claim-test-root",
    file: "capture-claim-test-root.png",
    category: "c2pa-capture",
    format: "png",
    requiresTestRoots: true,
    redactionSecrets: [],
  },
  {
    fixtureId: "metadata-ai-tool",
    file: "metadata-ai-tool.png",
    category: "metadata-ai",
    format: "png",
    requiresTestRoots: false,
    redactionSecrets: [],
  },
  {
    fixtureId: "jpeg-exif-a1111",
    file: "jpeg-exif-a1111.jpg",
    category: "metadata-ai",
    format: "jpeg",
    requiresTestRoots: false,
    redactionSecrets: ["SECRET_A1111_PROMPT_TOKEN", "__a1111_xss"],
  },
  {
    fixtureId: "jpeg-iptc-ai",
    file: "jpeg-iptc-ai.jpg",
    category: "metadata-ai",
    format: "jpeg",
    requiresTestRoots: false,
    redactionSecrets: [],
  },
  {
    fixtureId: "webp-exif-flux",
    file: "webp-exif-flux.webp",
    category: "metadata-ai",
    format: "webp",
    requiresTestRoots: false,
    redactionSecrets: [],
  },
  {
    fixtureId: "jpeg-edit-photoshop-lightroom",
    file: "jpeg-edit-photoshop-lightroom.jpg",
    category: "metadata-edit",
    format: "jpeg",
    requiresTestRoots: false,
    redactionSecrets: [],
  },
  {
    fixtureId: "jpeg-camera-leica-gps",
    file: "jpeg-camera-leica-gps.jpg",
    category: "negative",
    format: "jpeg",
    requiresTestRoots: false,
    redactionSecrets: ["GPSLatitude", "151"],
  },
  {
    fixtureId: "no-manifest",
    file: "no-manifest.png",
    category: "negative",
    format: "png",
    requiresTestRoots: false,
    redactionSecrets: [],
  },
];

// ---------------------------------------------------------------------------
// Deterministic binary helpers for `retina-png` and `tamper-1byte`
// ---------------------------------------------------------------------------

function crc32(buf) {
  let c = ~0;
  for (const b of buf) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typed = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(typed), 0);
  return Buffer.concat([len, typed, crc]);
}

function injectRetinaDisplayP3Markers(pngBuffer) {
  // Insert iCCP ("Display P3") + pHYs (144 DPI) immediately after IHDR chunk (offset 8 + 12 + 13 = 33).
  if (pngBuffer.length < 33 || pngBuffer.subarray(12, 16).toString("ascii") !== "IHDR") {
    throw new Error("Expected valid PNG buffer with IHDR chunk for retina-png transform");
  }
  const ihdrLen = pngBuffer.readUInt32BE(8);
  const insertAt = 8 + 12 + ihdrLen;

  const iccHeader = Buffer.alloc(132);
  iccHeader.writeUInt32BE(132, 0);
  iccHeader.write("acsp", 36, "ascii");
  const iccp = Buffer.concat([
    Buffer.from("Display P3", "ascii"),
    Buffer.from([0, 0]),
    deflateSync(iccHeader, { level: 9 }),
  ]);
  const phys = Buffer.alloc(9);
  phys.writeUInt32BE(5669, 0); // 144 DPI
  phys.writeUInt32BE(5669, 4);
  phys[8] = 1;

  return Buffer.concat([
    pngBuffer.subarray(0, insertAt),
    pngChunk("iCCP", iccp),
    pngChunk("pHYs", phys),
    pngBuffer.subarray(insertAt),
  ]);
}

function tamperOneByte(original, format) {
  const copy = Buffer.from(original);

  if (format === "png") {
    const idat = copy.indexOf(Buffer.from("IDAT", "ascii"));
    if (idat < 0 || idat + 8 >= copy.length) {
      throw new Error("Unable to locate PNG IDAT payload for tamper-1byte");
    }
    copy[idat + 8] ^= 0xff;
    return copy;
  }

  if (format === "jpeg") {
    // Walk JPEG segments to SOS (0xFF 0xDA) and flip 1 bit inside scan payload without creating 0xFF.
    let offset = 2;
    while (offset + 4 < copy.length) {
      if (copy[offset] !== 0xff) break;
      while (offset < copy.length && copy[offset] === 0xff) offset += 1;
      const marker = copy[offset];
      offset += 1;
      if (marker === 0xd9) break;
      const segLen = copy.readUInt16BE(offset);
      if (marker === 0xda) {
        const scanStart = offset + segLen;
        const scanEnd = copy.length - 2;
        for (let i = scanStart; i < scanEnd; i += 1) {
          const byte = copy[i];
          if (
            byte !== 0xff &&
            (byte ^ 0x01) !== 0xff &&
            (i === scanStart || copy[i - 1] !== 0xff)
          ) {
            copy[i] ^= 0x01;
            return copy;
          }
        }
        throw new Error("Unable to find safe JPEG scan byte for tamper-1byte");
      }
      offset += segLen;
    }
    throw new Error("Unable to locate JPEG SOS segment for tamper-1byte");
  }

  if (format === "webp") {
    // Locate VP8L or VP8 chunk and flip a byte inside image payload while leaving RIFF/VP8X/EXIF/XMP intact.
    let offset = 12;
    while (offset + 8 <= copy.length) {
      const type = copy.subarray(offset, offset + 4).toString("ascii");
      const size = copy.readUInt32LE(offset + 4);
      if ((type === "VP8L" || type === "VP8 ") && size >= 10) {
        copy[offset + 8 + 7] ^= 0x01;
        return copy;
      }
      offset += 8 + size + (size % 2);
    }
    throw new Error("Unable to locate WebP image chunk for tamper-1byte");
  }

  throw new Error(`Unsupported format for tamper-1byte: ${format}`);
}

function mimeForFormat(format) {
  if (format === "jpeg") return "image/jpeg";
  if (format === "png") return "image/png";
  if (format === "webp") return "image/webp";
  return "application/octet-stream";
}

function deriveC2paState(local) {
  if (local?.c2paError) return "error";
  const c2pa = local?.c2pa;
  if (!c2pa) return "not_present";
  if (c2pa.manifestPresent) return c2pa.validationState ?? "incomplete";
  if (c2pa.findings?.some((f) => f.validation === "incomplete")) return "incomplete";
  return "not_present";
}

// ---------------------------------------------------------------------------
// Headless Chromium & local dev server helpers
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
    await new Promise((r) => setTimeout(r, 250));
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

async function buildVariantBuffer(page, originalBuffer, originalFormat, transform) {
  if (transform === "original") {
    return {
      buffer: originalBuffer,
      mimeType: mimeForFormat(originalFormat),
      ext: originalFormat === "jpeg" ? "jpg" : originalFormat,
    };
  }
  if (transform === "tamper-1byte") {
    return {
      buffer: tamperOneByte(originalBuffer, originalFormat),
      mimeType: mimeForFormat(originalFormat),
      ext: originalFormat === "jpeg" ? "jpg" : originalFormat,
    };
  }

  // Browser OffscreenCanvas re-encoding transforms
  const rendered = await page.evaluate(
    async ([b64, srcMime, mode]) => {
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const blob = new Blob([bytes], { type: srcMime });
      const bitmap = await createImageBitmap(blob);
      let dstW = bitmap.width;
      let dstH = bitmap.height;
      let sx = 0;
      let sy = 0;
      let sw = bitmap.width;
      let sh = bitmap.height;

      if (mode === "resize-1080") {
        const scale = 1080 / Math.max(bitmap.width, bitmap.height);
        dstW = Math.max(1, Math.round(bitmap.width * scale));
        dstH = Math.max(1, Math.round(bitmap.height * scale));
      } else if (mode === "crop-70") {
        sw = Math.max(1, Math.round(bitmap.width * 0.7));
        sh = Math.max(1, Math.round(bitmap.height * 0.7));
        sx = Math.floor((bitmap.width - sw) / 2);
        sy = Math.floor((bitmap.height - sh) / 2);
        dstW = sw;
        dstH = sh;
      } else if (mode === "retina-png") {
        dstW = bitmap.width * 2;
        dstH = bitmap.height * 2;
      }

      const canvas = new OffscreenCanvas(dstW, dstH);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, dstW, dstH);
      ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, dstW, dstH);
      bitmap.close();

      let options;
      if (mode === "jpeg-85" || mode === "resize-1080" || mode === "crop-70") {
        options = { type: "image/jpeg", quality: 0.85 };
      } else if (mode === "jpeg-65") {
        options = { type: "image/jpeg", quality: 0.65 };
      } else if (mode === "webp-80") {
        options = { type: "image/webp", quality: 0.8 };
      } else {
        options = { type: "image/png" };
      }

      const outBlob = await canvas.convertToBlob(options);
      const outBytes = new Uint8Array(await outBlob.arrayBuffer());
      let binary = "";
      for (let i = 0; i < outBytes.length; i += 0x8000) {
        binary += String.fromCharCode(...outBytes.subarray(i, i + 0x8000));
      }
      return { base64: btoa(binary), mimeType: outBlob.type };
    },
    [originalBuffer.toString("base64"), mimeForFormat(originalFormat), transform],
  );

  let outBuf = Buffer.from(rendered.base64, "base64");
  if (transform === "retina-png") {
    outBuf = injectRetinaDisplayP3Markers(outBuf);
  }
  const ext =
    rendered.mimeType === "image/jpeg"
      ? "jpg"
      : rendered.mimeType === "image/webp"
        ? "webp"
        : "png";
  return { buffer: outBuf, mimeType: rendered.mimeType, ext };
}

async function analyzeInBrowser(
  page,
  { fileName, mimeType, buffer, useTestRoots, testAnchorsPem },
) {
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

  const started = Date.now();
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
    await new Promise((r) => setTimeout(r, 40));
  }

  const durationMs = Date.now() - started;
  if (outcome !== "completed") {
    throw new Error(`Browser scan ended with outcome="${outcome}" for ${fileName}`);
  }

  const extracted = await page.evaluate(() => {
    const preText = document.querySelector("article[data-scan-id] pre")?.textContent ?? "";
    const local = preText ? JSON.parse(preText) : null;
    const headlineKind = document.querySelector(".verdict-pill")?.getAttribute("data-kind") ?? null;
    const xssTriggered =
      window.__pwned !== undefined ||
      window.__a1111_xss !== undefined ||
      window.__comfy_xss !== undefined ||
      window.__invoke_xss !== undefined ||
      window.__sui_xss !== undefined ||
      document.querySelector("img[src='x']") !== null;
    return { local, headlineKind, preText, xssTriggered };
  });

  return { ...extracted, durationMs };
}

function evaluateExpectation(testCase, transform, measured) {
  const { headlineKind, c2paState, metadataCount, aiRelatedCount, deliveryClues, redactionClean } =
    measured;
  const reasons = [];

  if (!redactionClean) {
    reasons.push("redaction check failed");
  }

  if (transform === "original") {
    if (testCase.category === "c2pa-ai") {
      if (headlineKind !== "ai-provenance" || c2paState !== "Trusted" || aiRelatedCount < 1) {
        reasons.push(`expected ai-provenance/Trusted, got ${headlineKind}/${c2paState}`);
      }
      return {
        expectedMatch: reasons.length === 0,
        notes:
          reasons.length === 0
            ? "Trusted C2PA AI generation claim preserved on original bytes."
            : reasons.join("; "),
      };
    }
    if (testCase.category === "c2pa-capture") {
      if (headlineKind !== "credentials" || c2paState !== "Trusted" || aiRelatedCount !== 0) {
        reasons.push(`expected credentials/Trusted/0 AI, got ${headlineKind}/${c2paState}`);
      }
      return {
        expectedMatch: reasons.length === 0,
        notes:
          reasons.length === 0
            ? "Trusted C2PA capture credential preserved with zero AI false positives."
            : reasons.join("; "),
      };
    }
    if (testCase.category === "metadata-ai") {
      if (headlineKind !== "ai-related" || metadataCount < 1 || aiRelatedCount < 1) {
        reasons.push(`expected ai-related with metadata finding, got ${headlineKind}`);
      }
      return {
        expectedMatch: reasons.length === 0,
        notes:
          reasons.length === 0
            ? "Unsigned AI metadata detected on original bytes; prompt values redacted."
            : reasons.join("; "),
      };
    }
    if (testCase.category === "metadata-edit") {
      if (headlineKind !== "no-signals" || metadataCount < 1 || aiRelatedCount !== 0) {
        reasons.push(`expected no-signals with edit hint, got ${headlineKind}`);
      }
      return {
        expectedMatch: reasons.length === 0,
        notes:
          reasons.length === 0
            ? "Editing software hint recorded without false-positive AI verdict."
            : reasons.join("; "),
      };
    }
    // negative
    if (headlineKind !== "no-signals" || aiRelatedCount !== 0) {
      reasons.push(`expected no-signals/0 AI, got ${headlineKind}/${aiRelatedCount}`);
    }
    return {
      expectedMatch: reasons.length === 0,
      notes:
        reasons.length === 0
          ? "Clean negative control with zero AI signals and safe privacy redaction."
          : reasons.join("; "),
    };
  }

  if (transform === "tamper-1byte") {
    if (testCase.category === "c2pa-ai" || testCase.category === "c2pa-capture") {
      if (
        headlineKind !== "unverified-credentials" ||
        c2paState !== "Invalid" ||
        aiRelatedCount !== 0
      ) {
        reasons.push(
          `expected unverified-credentials/Invalid/0 AI on tampered C2PA, got ${headlineKind}/${c2paState}/${aiRelatedCount}`,
        );
      }
      return {
        expectedMatch: reasons.length === 0,
        notes:
          reasons.length === 0
            ? "1-byte pixel tamper invalidated C2PA asset hash binding as expected."
            : reasons.join("; "),
      };
    }
    if (testCase.category === "metadata-ai") {
      if (headlineKind !== "ai-related" || metadataCount < 1 || aiRelatedCount < 1) {
        reasons.push(
          `expected unsigned metadata to survive 1-byte pixel flip, got ${headlineKind}`,
        );
      }
      return {
        expectedMatch: reasons.length === 0,
        notes:
          reasons.length === 0
            ? "Unsigned metadata survived pixel tamper (demonstrating lack of cryptographic binding)."
            : reasons.join("; "),
      };
    }
    if (headlineKind !== "no-signals" || aiRelatedCount !== 0) {
      reasons.push(`expected no-signals on non-AI tamper control, got ${headlineKind}`);
    }
    return {
      expectedMatch: reasons.length === 0,
      notes:
        reasons.length === 0
          ? "Non-AI control remained clean after 1-byte payload flip."
          : reasons.join("; "),
    };
  }

  if (transform === "retina-png") {
    if (
      headlineKind !== "no-signals" ||
      c2paState !== "not_present" ||
      metadataCount !== 0 ||
      aiRelatedCount !== 0 ||
      !deliveryClues.includes("retina-screenshot")
    ) {
      reasons.push(
        `expected stripped retina-screenshot (no-signals), got ${headlineKind}/${c2paState}/clues=${deliveryClues.join(",")}`,
      );
    }
    return {
      expectedMatch: reasons.length === 0,
      notes:
        reasons.length === 0
          ? "Retina Display P3 screenshot dropped embedded provenance and surfaced retina-screenshot clue."
          : reasons.join("; "),
    };
  }

  // Canvas re-encodes: jpeg-85, jpeg-65, webp-80, resize-1080, crop-70
  if (
    headlineKind !== "no-signals" ||
    c2paState !== "not_present" ||
    metadataCount !== 0 ||
    aiRelatedCount !== 0 ||
    !deliveryClues.includes("stripped-reencode")
  ) {
    reasons.push(
      `expected stripped-reencode (no-signals), got ${headlineKind}/${c2paState}/meta=${metadataCount}/clues=${deliveryClues.join(",")}`,
    );
  }
  return {
    expectedMatch: reasons.length === 0,
    notes:
      reasons.length === 0
        ? `Canvas ${transform} re-encode stripped container provenance and surfaced stripped-reencode clue.`
        : reasons.join("; "),
  };
}

// ---------------------------------------------------------------------------
// Main runner
// ---------------------------------------------------------------------------

async function main() {
  const testAnchorsPem = readFileSync(TEST_ROOTS_PATH, "utf8");
  const devServer = await startLocalDevServer();
  const browser = await launchChromium();
  const externalRequests = [];

  try {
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

    const page = await context.newPage();
    await page.goto(devServer.url);

    const cases = [];
    let totalChecks = 0;
    let passed = 0;
    let failed = 0;

    for (const testCase of REPRESENTATIVE_CASES) {
      const originalBuffer = readFileSync(join(IMAGES_DIR, testCase.file));
      const results = {};

      for (const transform of TRANSFORMS) {
        const variant = await buildVariantBuffer(page, originalBuffer, testCase.format, transform);
        const scan = await analyzeInBrowser(page, {
          fileName: `${testCase.fixtureId}-${transform}.${variant.ext}`,
          mimeType: variant.mimeType,
          buffer: variant.buffer,
          useTestRoots: testCase.requiresTestRoots,
          testAnchorsPem,
        });

        const local = scan.local;
        const c2paState = deriveC2paState(local);
        const c2paFindings = local?.c2pa?.findings ?? [];
        const metaFindings = local?.metadata ? metadataFindings(local.metadata) : [];
        const allFindings = [...c2paFindings, ...metaFindings];
        const aiRelatedCount = allFindings.filter(
          (f) =>
            f.aiRelated &&
            f.detection === "detected" &&
            f.validation !== "invalid" &&
            f.validation !== "incomplete",
        ).length;
        const deliveryClues = (local?.forensics?.deliveryClues ?? []).map((clue) => clue.id);

        const serialized = scan.preText + JSON.stringify(allFindings);
        const secretLeak = testCase.redactionSecrets.some((secret) => serialized.includes(secret));
        const redactionClean = !scan.xssTriggered && !secretLeak;

        const { expectedMatch, notes } = evaluateExpectation(testCase, transform, {
          headlineKind: scan.headlineKind,
          c2paState,
          metadataCount: metaFindings.length,
          aiRelatedCount,
          deliveryClues,
          redactionClean,
        });

        totalChecks += 1;
        if (expectedMatch) passed += 1;
        else failed += 1;

        results[transform] = {
          headlineKind: scan.headlineKind,
          c2paState,
          metadataFindings: metaFindings.length,
          aiRelatedFindings: aiRelatedCount,
          deliveryClues,
          redactionClean,
          expectedMatch,
          durationMs: scan.durationMs,
          notes,
        };
      }

      cases.push({
        fixtureId: testCase.fixtureId,
        category: testCase.category,
        format: testCase.format,
        results,
      });
    }

    if (externalRequests.length > 0) {
      throw new Error(
        `Offline invariant violated: browser attempted external requests: ${externalRequests.join(", ")}`,
      );
    }

    const report = {
      generatedAt: new Date().toISOString(),
      transforms: TRANSFORMS,
      cases,
      summary: {
        totalChecks,
        passed,
        failed,
      },
    };

    mkdirSync(RESULTS_DIR, { recursive: true });
    writeFileSync(OUTPUT_PATH, `${JSON.stringify(report, null, 2)}\n`);

    console.log(
      `Transform survival matrix: ${passed}/${totalChecks} checks matched expectations (${failed} failed) -> ${OUTPUT_PATH}`,
    );

    if (failed > 0) {
      for (const c of cases) {
        for (const t of TRANSFORMS) {
          if (!c.results[t].expectedMatch) {
            console.error(`  FAIL ${c.fixtureId} [${t}]: ${c.results[t].notes}`);
          }
        }
      }
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
    await devServer.stop();
  }
}

await main();
