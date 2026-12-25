#!/usr/bin/env node
/**
 * Real-World Open-Dataset Evaluation Harness for Slop Check.
 *
 * Evaluates the exact production visual AI detector (`commfor-lowq-2026-fp16`)
 * together with the production native-resolution print/recapture forensics,
 * poster quad detection, perspective rectification, and selective 2D FFT notch
 * de-screening pipeline on an open, source-documented real-world image corpus.
 *
 * Original image bytes are always preserved untouched. Downloaded third-party
 * images are cached under the gitignored `--cache-dir` (default
 * `.cache/realworld-eval/`) and are never committed. Visual scores are learned
 * pattern indicators — never calibrated authorship probabilities.
 *
 * Usage:
 *   node experiments/visual-clues/eval-realworld-corpus.mjs --manifest=<path>
 *   node experiments/visual-clues/eval-realworld-corpus.mjs --dir=<path>
 *   node experiments/visual-clues/eval-realworld-corpus.mjs --self-test
 *
 * Options:
 *   --manifest=<path>        JSON manifest: { items: [{ id, bucket, label, url,
 *                            sourcePage, license, generatorOrCamera, notes }] }
 *   --dir=<path>             Local folder fallback with subfolders `ai/`, `real/`,
 *                            `printed-real/`, `printed-ai/`, `hard-real/`
 *   --cache-dir=<path>       Image download cache (default `.cache/realworld-eval`)
 *   --out-dir=<path>         Report output directory (default `experiments/visual-clues`)
 *   --model=<path>           Optional explicit cached ONNX model path
 *   --threads=<n>            ONNX Runtime CPU threads
 *   --self-test              Offline zero-network end-to-end verification
 *   --help                   Show this help
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, realpathSync } from "node:fs";
import { mkdir, readdir, readFile, stat, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { cpus } from "node:os";
import { dirname, extname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import {
  ACTIVE_VISUAL_PROFILE,
  getVisualThresholdsForMode,
  interpretVisualScore,
  scoreFromLogits,
} from "../../src/analysis/visualModel.ts";
import { analyzePrintRecapture, detectPosterQuad } from "../../src/analysis/recaptureForensics.ts";
import { descreenHalftone, rectifyPosterRegion } from "../../src/analysis/perspectiveRectify.ts";
import { planNativeRecapturePatches } from "../../src/analysis/forensics.worker.ts";
import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
} from "../../src/analysis/pixelForensics.ts";

// ---------------------------------------------------------------------------
// Paths, CLI & constants
// ---------------------------------------------------------------------------
const ROOT = dirname(dirname(dirname(fileURLToPath(import.meta.url))));
const COMMON_ROOT = resolveGitCommonRoot();
const DEFAULT_CACHE_DIR = resolve(ROOT, ".cache/realworld-eval");
const DEFAULT_OUT_DIR = resolve(ROOT, "experiments/visual-clues");

const USER_AGENT = "slop-check-eval/0.1 (open-dataset evaluation)";
const MAX_IMAGE_BYTES = 30 * 1024 * 1024;
const MAX_IMAGE_PIXELS = 40_000_000;
const RECTIFY_SOURCE_MAX_EDGE = 2048;
const RECTIFY_MAX_DIMENSION = 1280;

const RECAPTURE_NATIVE_PATCH_NAME = "planNativeRecapturePatches";
const SUPPORTED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"]);
const LOCAL_BUCKETS = ["ai", "real", "printed-real", "printed-ai", "hard-real"];
const BUCKET_ORDER = ["ai", "ai-modern", "printed-ai", "real", "printed-real", "hard-real"];
const PRINT_MODE_BUCKETS = new Set(["printed-real", "printed-ai"]);

/** Clean 12% inset rectangle matching `CENTER_ARTWORK_QUAD` in `src/app/PosterRectifyDrawer.tsx`. */
const CENTER_ARTWORK_QUAD = [
  { x: 0.12, y: 0.12 },
  { x: 0.88, y: 0.12 },
  { x: 0.88, y: 0.88 },
  { x: 0.12, y: 0.88 },
];

const argv = process.argv.slice(2);
const options = parseCliOptions(argv);
const ORT_THREADS =
  options.threads !== null &&
  Number.isInteger(Number(options.threads)) &&
  Number(options.threads) > 0
    ? Number(options.threads)
    : Math.min(8, Math.max(2, cpus().length - 2));
const STANDARD_MODEL_SPEC = ACTIVE_VISUAL_PROFILE.models[0];
const STANDARD_THRESHOLDS = getVisualThresholdsForMode("standard", ACTIVE_VISUAL_PROFILE);
const PRINT_THRESHOLDS = getVisualThresholdsForMode("printed-poster", ACTIVE_VISUAL_PROFILE);

function resolveGitCommonRoot() {
  try {
    const commonDir = execFileSync("git", ["rev-parse", "--git-common-dir"], {
      cwd: ROOT,
      encoding: "utf8",
    }).trim();
    return resolve(ROOT, commonDir, "..");
  } catch {
    return ROOT;
  }
}

function parseCliOptions(args) {
  const valueFlags = new Set([
    "manifest",
    "dir",
    "cache-dir",
    "out-dir",
    "threads",
    "model",
    "slope",
    "intercept",
    "candidate-label",
  ]);
  const boolFlags = new Set(["self-test", "help", "allow-custom-model"]);
  let help = false;
  let selfTest = false;
  let allowCustomModel = false;
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (!arg.startsWith("--")) {
      throw new Error(`Unexpected argument: ${arg}`);
    }
    const body = arg.slice(2);
    const eqIndex = body.indexOf("=");
    const name = eqIndex >= 0 ? body.slice(0, eqIndex) : body;
    if (boolFlags.has(name)) {
      if (name === "help") help = true;
      if (name === "self-test") selfTest = true;
      if (name === "allow-custom-model") allowCustomModel = true;
      continue;
    }
    if (!valueFlags.has(name)) {
      throw new Error(`Unknown option: ${arg}`);
    }
    if (eqIndex < 0) {
      const next = args[i + 1];
      if (next === undefined || next.startsWith("--")) {
        throw new Error(`Missing value for --${name}`);
      }
      i += 1;
    }
  }
  const getValue = (name) => {
    const eqPrefix = `--${name}=`;
    const foundEq = args.find((arg) => arg.startsWith(eqPrefix));
    if (foundEq !== undefined) return foundEq.slice(eqPrefix.length);
    const idx = args.indexOf(`--${name}`);
    if (idx >= 0) {
      const next = args[idx + 1];
      if (next !== undefined && !next.startsWith("--")) return next;
    }
    return null;
  };
  const cacheDirRaw = getValue("cache-dir");
  const outDirRaw = getValue("out-dir");
  const outDirExplicit = outDirRaw !== null;
  const manifestRaw = getValue("manifest");
  const dirRaw = getValue("dir");
  const slopeRaw = getValue("slope");
  const interceptRaw = getValue("intercept");
  return {
    help,
    selfTest,
    allowCustomModel,
    manifest: manifestRaw !== null ? resolve(process.cwd(), manifestRaw) : null,
    dir: dirRaw !== null ? resolve(process.cwd(), dirRaw) : null,
    cacheDir: cacheDirRaw !== null ? resolve(process.cwd(), cacheDirRaw) : DEFAULT_CACHE_DIR,
    outDir: outDirRaw !== null ? resolve(process.cwd(), outDirRaw) : DEFAULT_OUT_DIR,
    outDirExplicit,
    model: getValue("model") !== null ? resolve(process.cwd(), getValue("model")) : null,
    slope: slopeRaw !== null ? Number(slopeRaw) : null,
    intercept: interceptRaw !== null ? Number(interceptRaw) : null,
    candidateLabel: getValue("candidate-label"),
    threads: getValue("threads"),
  };
}

function printUsage() {
  console.log(
    [
      "Real-World Open-Dataset Evaluation Harness",
      "",
      "Usage:",
      "  node experiments/visual-clues/eval-realworld-corpus.mjs --manifest=<path>",
      "  node experiments/visual-clues/eval-realworld-corpus.mjs --dir=<path>",
      "  node experiments/visual-clues/eval-realworld-corpus.mjs --self-test",
      "",
      "Options:",
      "  --manifest=<path>    JSON manifest: { items: [{ id, bucket, label, url, sourcePage, license, generatorOrCamera, notes }] }",
      "  --dir=<path>         Local folder fallback with subfolders ai/, real/, printed-real/, printed-ai/, hard-real/",
      "  --cache-dir=<path>   Image download cache (default .cache/realworld-eval)",
      "  --out-dir=<path>     Report output directory (default experiments/visual-clues)",
      "  --model=<path>       Optional explicit cached ONNX model path",
      "  --threads=<n>        ONNX Runtime CPU threads",
      "  --self-test          Offline zero-network end-to-end verification",
      "  --help               Show this help",
    ].join("\n"),
  );
}

// ---------------------------------------------------------------------------
// Runtime dependency resolution (same strategy as benchmark-print-recapture.mjs)
// ---------------------------------------------------------------------------
function resolveTransformersPackageJson() {
  const candidates = [join(ROOT, "node_modules/@huggingface/transformers/package.json")];
  if (COMMON_ROOT !== ROOT) {
    candidates.push(join(COMMON_ROOT, "node_modules/@huggingface/transformers/package.json"));
  }
  for (const candidate of candidates) {
    if (existsSync(candidate)) return realpathSync(candidate);
  }
  throw new Error(
    "Unable to locate @huggingface/transformers in node_modules. Run `pnpm install --frozen-lockfile`.",
  );
}

let cachedSharp = null;
let cachedOrt = null;
let cachedRequire = null;

function getTransformersRequire() {
  if (!cachedRequire) {
    cachedRequire = createRequire(resolveTransformersPackageJson());
  }
  return cachedRequire;
}

function getSharp() {
  if (!cachedSharp) {
    cachedSharp = getTransformersRequire()("sharp");
  }
  return cachedSharp;
}

function getOrt() {
  if (!cachedOrt) {
    cachedOrt = getTransformersRequire()("onnxruntime-node");
  }
  return cachedOrt;
}

// ---------------------------------------------------------------------------
// Small general helpers
// ---------------------------------------------------------------------------
function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function errorMessage(error) {
  if (error instanceof Error) return error.message;
  return String(error);
}

function roundNumber(value, decimals = 4) {
  if (!Number.isFinite(value)) return null;
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function sleep(ms) {
  return new Promise((resolveSleep) => setTimeout(resolveSleep, ms));
}

function displayPath(fullPath) {
  if (!fullPath) return null;
  const rel = relative(ROOT, fullPath);
  return rel.startsWith("..") || rel.includes(`..${sep}`) ? fullPath : rel;
}

function sanitizeCacheId(id) {
  const safe = String(id)
    .trim()
    .replace(/[^a-zA-Z0-9_-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 160);
  return safe || "image";
}

function normalizeBucket(rawBucket, rawLabel) {
  if (typeof rawBucket === "string" && rawBucket.trim()) {
    return rawBucket.trim().toLowerCase();
  }
  return normalizeLabel(rawLabel, "unknown") === "ai" ? "ai" : "real";
}

function isAiBucket(bucket) {
  return (
    bucket === "ai" ||
    bucket === "generated" ||
    bucket === "synthetic" ||
    bucket.startsWith("ai-") ||
    bucket.endsWith("-ai")
  );
}

function normalizeLabel(rawLabel, bucket) {
  if (typeof rawLabel === "string" && rawLabel.trim()) {
    const value = rawLabel.trim().toLowerCase();
    if (
      [
        "real",
        "non-ai",
        "nonai",
        "not-ai",
        "human",
        "human-made",
        "photo",
        "photograph",
        "camera",
      ].includes(value)
    ) {
      return "real";
    }
    if (
      ["ai", "generated", "ai-generated", "synthetic", "fake", "machine-generated"].includes(
        value,
      ) ||
      value.includes("ai")
    ) {
      return "ai";
    }
  }
  return isAiBucket(bucket) ? "ai" : "real";
}

function compareBuckets(a, b) {
  const ia = BUCKET_ORDER.indexOf(a);
  const ib = BUCKET_ORDER.indexOf(b);
  if (ia >= 0 && ib >= 0) return ia - ib;
  if (ia >= 0) return -1;
  if (ib >= 0) return 1;
  return a.localeCompare(b);
}

// ---------------------------------------------------------------------------
// Image magic-byte validation & download cache
// ---------------------------------------------------------------------------
function asciiAt(buffer, offset, length) {
  if (buffer.length < offset + length) return "";
  let out = "";
  for (let i = 0; i < length; i += 1) {
    out += String.fromCharCode(buffer[offset + i]);
  }
  return out;
}

function detectImageFormat(buffer) {
  if (
    buffer.length >= 8 &&
    buffer.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))
  ) {
    return "png";
  }
  if (buffer.length >= 3 && buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return "jpeg";
  }
  if (buffer.length >= 12 && asciiAt(buffer, 0, 4) === "RIFF" && asciiAt(buffer, 8, 4) === "WEBP") {
    return "webp";
  }
  if (
    buffer.length >= 6 &&
    (asciiAt(buffer, 0, 6) === "GIF87a" || asciiAt(buffer, 0, 6) === "GIF89a")
  ) {
    return "gif";
  }
  if (buffer.length >= 12 && asciiAt(buffer, 4, 4) === "ftyp") {
    const brand = asciiAt(buffer, 8, 4);
    if (["avif", "avis", "mif1", "msf1", "heic", "heix", "hevc", "hevx"].includes(brand)) {
      return brand.startsWith("hei") || brand.startsWith("hev") ? "heic" : "avif";
    }
  }
  return null;
}

function imageExtension(format) {
  switch (format) {
    case "jpeg":
      return "jpg";
    case "png":
      return "png";
    case "webp":
      return "webp";
    case "gif":
      return "gif";
    case "avif":
      return "avif";
    case "heic":
      return "heic";
    default:
      return "img";
  }
}

function validateImageBytes(bytes) {
  if (!bytes || bytes.length === 0) {
    throw new Error("Empty image file.");
  }
  if (bytes.length > MAX_IMAGE_BYTES) {
    throw new Error(`Image is ${bytes.length} bytes, exceeding max size ${MAX_IMAGE_BYTES} bytes.`);
  }
  const format = detectImageFormat(bytes);
  if (!format) {
    throw new Error("Unsupported or invalid image magic bytes (expected JPEG/PNG/WebP/GIF/AVIF).");
  }
  return format;
}

async function findCachedImage(cacheDir, safeId) {
  const imagesDir = join(cacheDir, "images");
  let names;
  try {
    names = await readdir(imagesDir);
  } catch {
    return null;
  }
  const prefix = `${safeId}.`;
  for (const name of names.sort((a, b) => a.localeCompare(b))) {
    if (!name.startsWith(prefix)) continue;
    const fullPath = join(imagesDir, name);
    try {
      const bytes = await readFile(fullPath);
      const format = validateImageBytes(bytes);
      return { path: fullPath, bytes, format };
    } catch {
      // Ignore corrupt cache entries and attempt a fresh download.
    }
  }
  return null;
}

async function fetchImageBytes(url) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    throw new Error(`Invalid source URL: ${url}`);
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error(`Unsupported URL protocol: ${parsed.protocol}`);
  }

  for (let attempt = 1; attempt <= 2; attempt += 1) {
    let response;
    try {
      response = await fetch(parsed, {
        headers: {
          "User-Agent": USER_AGENT,
          Accept: "image/avif,image/webp,image/png,image/jpeg,image/gif,*/*;q=0.5",
        },
        redirect: "follow",
        signal: AbortSignal.timeout(45_000),
      });
    } catch (error) {
      if (attempt === 2) throw new Error(`Network error: ${errorMessage(error)}`);
      await sleep(1200 * attempt);
      continue;
    }

    if (response.status === 429 || (response.status >= 500 && attempt === 1)) {
      if (attempt === 2) throw new Error(`HTTP ${response.status} from source`);
      await sleep(2000 * attempt);
      continue;
    }
    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status} from source`);
    }

    const contentLength = Number(response.headers.get("content-length"));
    if (Number.isFinite(contentLength) && contentLength > MAX_IMAGE_BYTES) {
      throw new Error(
        `Declared Content-Length ${contentLength} exceeds max size ${MAX_IMAGE_BYTES} bytes.`,
      );
    }

    const chunks = [];
    let total = 0;
    for await (const chunk of response.body) {
      const buf = Buffer.from(chunk);
      total += buf.length;
      if (total > MAX_IMAGE_BYTES) {
        throw new Error(`Downloaded bytes exceed max size ${MAX_IMAGE_BYTES} bytes.`);
      }
      chunks.push(buf);
    }
    return Buffer.concat(chunks, total);
  }
  throw new Error("Download failed");
}

// ---------------------------------------------------------------------------
// Decoding & production pipeline helpers
// ---------------------------------------------------------------------------
async function decodeNativeRaster(sharp, bytes) {
  const { data, info } = await sharp(bytes, {
    failOn: "warning",
    limitInputPixels: MAX_IMAGE_PIXELS,
  })
    .flatten({ background: { r: 0, g: 0, b: 0, alpha: 1 } })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  if (info.channels !== 4) {
    throw new Error(`Unexpected decoded channel count: ${info.channels}`);
  }
  return {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data),
  };
}

async function resizeRaster(sharp, raster, targetWidth, targetHeight) {
  if (raster.width === targetWidth && raster.height === targetHeight) return raster;
  const input = Buffer.from(raster.data.buffer, raster.data.byteOffset, raster.data.byteLength);
  const { data, info } = await sharp(input, {
    raw: { width: raster.width, height: raster.height, channels: 4 },
  })
    .resize(targetWidth, targetHeight, { fit: "fill", kernel: "lanczos3" })
    .raw()
    .toBuffer({ resolveWithObject: true });
  if (info.channels !== 4) {
    throw new Error(`Unexpected resized channel count: ${info.channels}`);
  }
  return {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data),
  };
}

function cropRaster(raster, sx, sy, size) {
  const out = new Uint8ClampedArray(size * size * 4);
  for (let row = 0; row < size; row += 1) {
    const srcOff = ((sy + row) * raster.width + sx) * 4;
    out.set(raster.data.subarray(srcOff, srcOff + size * 4), row * size * 4);
  }
  return { width: size, height: size, data: out };
}

async function runModelInference(runner, raster) {
  const result = await runner.infer(raster.data, raster.width, raster.height);
  return {
    score: Number(result.score.toFixed(6)),
    rawLogit:
      result.rawLogit !== null && result.rawLogit !== undefined
        ? Number(result.rawLogit.toFixed(6))
        : null,
    inferenceMs: Number(result.inferenceMs.toFixed(1)),
  };
}

// ---------------------------------------------------------------------------
// ONNX model resolution & runner (exact production preprocessing/output rule)
// ---------------------------------------------------------------------------
async function collectOnnxFiles(dir, depth = 4) {
  if (depth < 0 || !existsSync(dir)) return [];
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const found = [];
  for (const entry of entries) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      found.push(...(await collectOnnxFiles(full, depth - 1)));
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith(".onnx")) {
      found.push(full);
    }
  }
  return found;
}

async function collectModelCandidates(explicitModelPath) {
  const candidates = [];
  if (explicitModelPath) candidates.push(explicitModelPath);
  const relativeCandidates = [
    ".cache/visual-clues-eval/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
    ".cache/visual-clues-eval/community_forensics_low_quality_fp16.onnx",
    ".cache/visual-clues-eval/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
    ".cache/visual-clues-eval/models/commfor-lowq-2026-fp16/onnx/community_forensics_low_quality_fp16.onnx",
    ".cache/visual-clues-model/public/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
    ".cache/visual-clues-model/public/models/commfor-lowq-2026-fp16/onnx/community_forensics_low_quality_fp16.onnx",
    "public/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
  ];
  const roots = COMMON_ROOT !== ROOT ? [ROOT, COMMON_ROOT] : [ROOT];
  for (const root of roots) {
    for (const rel of relativeCandidates) {
      candidates.push(resolve(root, rel));
    }
    const discovered = (await collectOnnxFiles(join(root, ".cache/visual-clues-eval"))).sort(
      (a, b) => a.localeCompare(b),
    );
    candidates.push(...discovered);
  }
  return [...new Set(candidates)];
}

async function createModelRunner(spec, modelPath) {
  const ort = getOrt();
  const session = await ort.InferenceSession.create(modelPath, {
    executionProviders: ["cpu"],
    intraOpNumThreads: ORT_THREADS,
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const loadMs = session.loadMs ?? 0;
  return {
    loadMs,
    async infer(rgba, width, height) {
      const started = performance.now();
      const prepared = preprocessRgbaToNchw(rgba, width, height, spec.preprocess);
      const outputs = await session.run({
        [inputName]: new ort.Tensor("float32", prepared.data, prepared.dims),
      });
      const output = outputs[outputName] ?? Object.values(outputs)[0];
      if (!output) throw new Error("ONNX model returned no output tensor.");
      const scored = scoreFromLogits(output.data, spec.output);
      return {
        score: scored.score,
        rawLogit: scored.rawLogit,
        inferenceMs: performance.now() - started,
      };
    },
    async dispose() {
      if (typeof session.release === "function") {
        await session.release();
      }
    },
  };
}

async function prepareModel(explicitModelPath) {
  const baseSpec = STANDARD_MODEL_SPEC;
  const isCustomCandidate = Boolean(explicitModelPath && options.allowCustomModel);
  const spec = isCustomCandidate
    ? {
        ...baseSpec,
        id: options.candidateLabel ?? "custom-candidate-vit384-fp16",
        label: options.candidateLabel ?? "Custom Candidate ViT-Small 384 (FP16)",
        revision: "local-candidate",
        output:
          baseSpec.output.kind === "sigmoid"
            ? {
                kind: "sigmoid",
                slope: Number.isFinite(options.slope) ? options.slope : baseSpec.output.slope,
                intercept: Number.isFinite(options.intercept)
                  ? options.intercept
                  : baseSpec.output.intercept,
              }
            : baseSpec.output,
      }
    : baseSpec;
  const candidates = isCustomCandidate
    ? [explicitModelPath]
    : await collectModelCandidates(explicitModelPath);
  const info = {
    id: spec.id,
    label: spec.label,
    revision: spec.revision,
    license: spec.license,
    expectedSha256: isCustomCandidate ? null : spec.sha256,
    expectedBytes: isCustomCandidate ? null : spec.sizeBytes,
    path: null,
    verified: false,
    available: false,
    loadMs: null,
    error: null,
    searchedCount: candidates.length,
  };

  let foundPath = null;
  let firstExisting = null;
  let mismatchNote = null;

  for (const candidate of candidates) {
    if (!existsSync(candidate)) continue;
    let candidateStat;
    try {
      candidateStat = await stat(candidate);
    } catch {
      continue;
    }
    if (!candidateStat.isFile()) continue;
    if (firstExisting === null) firstExisting = candidate;
    if (!isCustomCandidate && candidateStat.size !== spec.sizeBytes) {
      mismatchNote = `size ${candidateStat.size} != expected ${spec.sizeBytes}`;
      continue;
    }
    const bytes = await readFile(candidate);
    const actualSha = sha256Hex(bytes);
    if (!isCustomCandidate && actualSha !== spec.sha256) {
      mismatchNote = `SHA-256 ${actualSha} != expected ${spec.sha256}`;
      continue;
    }
    foundPath = candidate;
    info.path = displayPath(candidate);
    info.verified = !isCustomCandidate;
    info.actualSha256 = actualSha;
    info.actualBytes = bytes.length;
    break;
  }

  if (!foundPath) {
    if (firstExisting) {
      info.path = displayPath(firstExisting);
      info.error = `Cached ONNX model failed integrity verification (${mismatchNote ?? "unknown mismatch"}).`;
    } else {
      info.error = "Cached commfor-lowq-2026-fp16 ONNX model not found in local caches.";
    }
    return { info, runner: null };
  }

  try {
    const started = performance.now();
    const runner = await createModelRunner(spec, foundPath);
    runner.loadMs = performance.now() - started;
    info.loadMs = Number(runner.loadMs.toFixed(1));
    info.available = true;
    return { info, runner };
  } catch (error) {
    info.error = `Failed to initialize ONNX Runtime session: ${errorMessage(error)}`;
    return { info, runner: null };
  }
}

// ---------------------------------------------------------------------------
// Per-image evaluation (non-mutating on original bytes)
// ---------------------------------------------------------------------------
function makeBaseResult(input) {
  return {
    id: input.id,
    bucket: input.bucket,
    label: input.label,
    isAi: input.isAi,
    source: input.source,
  };
}

function failedResult(input, error, stage = "evaluate") {
  return {
    ...makeBaseResult(input),
    status: "failed",
    stage,
    error: errorMessage(error),
  };
}

function isFiniteScore(value) {
  return typeof value === "number" && Number.isFinite(value);
}

async function evaluateItem(input, context) {
  const { sharp, modelRunner } = context;
  const started = performance.now();
  const bytes = input.bytes;
  const shaBefore = sha256Hex(bytes);

  const native = await decodeNativeRaster(sharp, bytes);
  const workingDims = computeAnalysisDimensions(
    native.width,
    native.height,
    MAX_ANALYSIS_LONG_EDGE,
  );
  const workingRaster =
    workingDims.width === native.width && workingDims.height === native.height
      ? native
      : await resizeRaster(sharp, native, workingDims.width, workingDims.height);

  // Mirrors src/analysis/forensics.worker.ts pipeline order exactly.
  const posterQuad = detectPosterQuad(workingRaster);
  const regionQuad = posterQuad.detected ? posterQuad.quad : undefined;
  const patchRects = planNativeRecapturePatches(native.width, native.height, regionQuad);
  const nativePatches = patchRects.map((rect) => ({
    name: rect.name,
    x: rect.sx,
    y: rect.sy,
    buffer: cropRaster(native, rect.sx, rect.sy, rect.size),
  }));
  const recapture = analyzePrintRecapture(workingRaster, {
    nativePatches: nativePatches.length > 0 ? nativePatches : undefined,
    regionQuad,
  });

  // Standard mode: exact production preprocessing + ONNX inference on raw image.
  let standard;
  if (modelRunner) {
    try {
      const standardInference = await runModelInference(modelRunner, native);
      const interpreted = interpretVisualScore(
        standardInference.score,
        STANDARD_THRESHOLDS,
        "standard",
      );
      standard = {
        mode: "standard",
        score: standardInference.score,
        rawLogit: standardInference.rawLogit,
        inferenceMs: standardInference.inferenceMs,
        verdict: interpreted.verdict,
        verdictLabel: interpreted.verdictLabel,
        summary: interpreted.summary,
      };
    } catch (error) {
      standard = {
        mode: "standard",
        score: null,
        rawLogit: null,
        inferenceMs: null,
        verdict: null,
        verdictLabel: null,
        summary: null,
        error: errorMessage(error),
      };
    }
  } else {
    standard = {
      mode: "standard",
      score: null,
      rawLogit: null,
      inferenceMs: null,
      verdict: null,
      verdictLabel: null,
      summary: null,
      error: "ONNX model unavailable; inference not run.",
    };
  }

  const shouldPrint = PRINT_MODE_BUCKETS.has(input.bucket) || recapture.likelihoodTier !== "none";
  let printMode;
  if (!shouldPrint) {
    printMode = {
      applied: false,
      reason: "Not a printed-* bucket and recapture likelihoodTier is none.",
    };
  } else {
    const quadSource = posterQuad.detected ? "detected" : "center-artwork-12pct-inset";
    const rectifyQuad = posterQuad.detected ? posterQuad.quad : CENTER_ARTWORK_QUAD;
    try {
      let rectifySource = native;
      const nativeLongEdge = Math.max(native.width, native.height);
      if (nativeLongEdge > RECTIFY_SOURCE_MAX_EDGE) {
        const scale = RECTIFY_SOURCE_MAX_EDGE / nativeLongEdge;
        const targetWidth = Math.max(2, Math.round(native.width * scale));
        const targetHeight = Math.max(2, Math.round(native.height * scale));
        rectifySource = await resizeRaster(sharp, native, targetWidth, targetHeight);
      }

      const rectified = rectifyPosterRegion(rectifySource, rectifyQuad, {
        maxDimension: RECTIFY_MAX_DIMENSION,
        coordinateMode: "normalized",
        interpolation: "bicubic",
      });
      const descreened = descreenHalftone(rectified, {
        method: "fft-notch",
        flattenIllumination: false,
      });
      const outputCopiedFromRectified = descreened.data !== rectified.data;

      let printInference = null;
      let printError = null;
      if (modelRunner) {
        try {
          printInference = await runModelInference(modelRunner, descreened);
        } catch (error) {
          printError = errorMessage(error);
        }
      } else {
        printError = "ONNX model unavailable; inference not run.";
      }

      const printScore = printInference?.score ?? null;
      const interpreted =
        isFiniteScore(printScore) && printScore !== null
          ? interpretVisualScore(printScore, PRINT_THRESHOLDS, "printed-poster")
          : null;

      printMode = {
        applied: true,
        bucketForced: PRINT_MODE_BUCKETS.has(input.bucket),
        recaptureTriggered: recapture.likelihoodTier !== "none",
        quadSource,
        quad: rectifyQuad,
        rectified: { width: rectified.width, height: rectified.height },
        descreen: {
          method: descreened.method,
          appliedNotches: descreened.appliedNotches,
          lumaNotches: descreened.lumaNotches,
          chromaNotches: descreened.chromaNotches,
          peakAttenuationDb: descreened.peakAttenuationDb,
          illuminationFlattened: descreened.illuminationFlattened,
          outputCopiedFromRectified,
        },
        mode: "printed-poster",
        score: isFiniteScore(printScore) ? printScore : null,
        rawLogit: printInference?.rawLogit ?? null,
        inferenceMs: printInference?.inferenceMs ?? null,
        verdict: interpreted?.verdict ?? null,
        verdictLabel: interpreted?.verdictLabel ?? null,
        summary: interpreted?.summary ?? null,
        error: printError,
      };
    } catch (error) {
      printMode = {
        applied: false,
        attempted: true,
        quadSource,
        quad: rectifyQuad,
        error: errorMessage(error),
      };
    }
  }

  const shaAfter = sha256Hex(bytes);
  if (shaAfter !== shaBefore) {
    throw new Error("Original image bytes were modified during evaluation.");
  }

  return {
    ...makeBaseResult(input),
    status: "ok",
    sha256: shaBefore,
    bytes: bytes.length,
    originalBytesPreserved: true,
    dimensions: {
      native: { width: native.width, height: native.height },
      working: { width: workingRaster.width, height: workingRaster.height },
    },
    patches: {
      planner: RECAPTURE_NATIVE_PATCH_NAME,
      planned: patchRects.length,
      patchSize: patchRects[0]?.size ?? null,
      names: patchRects.map((rect) => rect.name),
    },
    posterQuad: {
      detected: posterQuad.detected,
      quad: posterQuad.quad,
      confidence: posterQuad.confidence,
      areaFraction: posterQuad.areaFraction,
      sideSupport: posterQuad.sideSupport,
      fallbackReason: posterQuad.fallbackReason,
    },
    recapture: {
      likelihoodTier: recapture.likelihoodTier,
      surfaceClassification: recapture.surfaceClassification,
      screenVsPrintNote: recapture.screenVsPrintNote,
      summary: recapture.summary,
      indicators: recapture.indicators,
      metrics: recapture.metrics,
      limitations: recapture.limitations,
    },
    standard,
    printMode,
    durationMs: Number((performance.now() - started).toFixed(1)),
  };
}

// ---------------------------------------------------------------------------
// Input collection: manifest downloads, local directory fallback
// ---------------------------------------------------------------------------
async function loadManifestInputs(manifestPath, cacheDir) {
  let parsed;
  try {
    parsed = JSON.parse(await readFile(manifestPath, "utf8"));
  } catch (error) {
    throw new Error(`Could not read manifest ${manifestPath}: ${errorMessage(error)}`);
  }
  if (!parsed || !Array.isArray(parsed.items)) {
    throw new Error('Manifest must be JSON with an "items" array.');
  }

  const inputs = [];
  const failures = [];
  const seenIds = new Set();

  for (let index = 0; index < parsed.items.length; index += 1) {
    const raw = parsed.items[index];
    const rawItem = raw && typeof raw === "object" ? raw : {};
    const id =
      rawItem.id !== undefined && rawItem.id !== null && String(rawItem.id).trim()
        ? String(rawItem.id).trim()
        : `item-${index + 1}`;
    const manifestUrl =
      typeof rawItem.url === "string"
        ? rawItem.url.trim()
        : typeof rawItem.downloadUrl === "string"
          ? rawItem.downloadUrl.trim()
          : "";
    const bucket = normalizeBucket(rawItem.bucket, rawItem.label);
    const label = normalizeLabel(rawItem.label, bucket);
    const isAi = label === "ai";
    const base = {
      id,
      bucket,
      label,
      isAi,
      source: {
        kind: "manifest",
        url: manifestUrl || null,
        sourcePage: rawItem.sourcePage ?? null,
        license: rawItem.license ?? null,
        generatorOrCamera: rawItem.generatorOrCamera ?? null,
        notes: rawItem.notes ?? null,
      },
    };

    if (seenIds.has(id)) {
      failures.push({
        ...base,
        status: "failed",
        stage: "manifest",
        error: `Duplicate item id: ${id}`,
      });
      continue;
    }
    seenIds.add(id);

    if (!raw || typeof raw !== "object") {
      failures.push({
        ...base,
        status: "failed",
        stage: "manifest",
        error: "Manifest item is not an object.",
      });
      continue;
    }
    if (!manifestUrl) {
      failures.push({
        ...base,
        status: "failed",
        stage: "manifest",
        error: "Manifest item is missing a url / downloadUrl.",
      });
      continue;
    }
    const url = manifestUrl;
    const expectedSha =
      typeof rawItem.sha256 === "string" && rawItem.sha256.trim()
        ? rawItem.sha256.trim().toLowerCase()
        : null;
    const safeId = sanitizeCacheId(id);

    try {
      let bytes = null;
      let cacheStatus = null;
      let cacheFile = null;

      const cached = await findCachedImage(cacheDir, safeId);
      if (cached) {
        const cachedSha = sha256Hex(cached.bytes);
        if (!expectedSha || cachedSha === expectedSha) {
          bytes = cached.bytes;
          cacheStatus = "hit";
          cacheFile = displayPath(cached.path);
        }
      }

      if (!bytes) {
        const downloaded = await fetchImageBytes(url);
        const format = validateImageBytes(downloaded);
        const downloadedSha = sha256Hex(downloaded);
        if (expectedSha && downloadedSha !== expectedSha) {
          throw new Error(
            `Downloaded SHA-256 ${downloadedSha} does not match manifest sha256 ${expectedSha}.`,
          );
        }
        const destination = join(cacheDir, "images", `${safeId}.${imageExtension(format)}`);
        await mkdir(dirname(destination), { recursive: true });
        await writeFile(destination, downloaded);
        bytes = downloaded;
        cacheStatus = "downloaded";
        cacheFile = displayPath(destination);
      }

      inputs.push({
        ...base,
        source: { ...base.source, url, cacheStatus, cacheFile },
        bytes,
      });
    } catch (error) {
      failures.push({
        ...base,
        status: "failed",
        stage: "download",
        source: { ...base.source, url },
        error: errorMessage(error),
      });
    }
  }

  return { inputs, failures };
}

async function walkFiles(dir) {
  let entries;
  try {
    entries = await readdir(dir, { withFileTypes: true });
  } catch {
    return [];
  }
  const files = [];
  for (const entry of entries) {
    if (entry.name.startsWith(".")) continue;
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await walkFiles(full)));
    } else if (entry.isFile()) {
      files.push(full);
    }
  }
  return files;
}

async function loadLocalDirInputs(dirPath) {
  let dirStat;
  try {
    dirStat = await stat(dirPath);
  } catch (error) {
    throw new Error(`Could not access --dir ${dirPath}: ${errorMessage(error)}`);
  }
  if (!dirStat.isDirectory()) {
    throw new Error(`--dir path is not a directory: ${dirPath}`);
  }

  const inputs = [];
  const failures = [];
  for (const bucket of LOCAL_BUCKETS) {
    const bucketDir = join(dirPath, bucket);
    if (!existsSync(bucketDir)) continue;
    const files = (await walkFiles(bucketDir)).sort((a, b) => a.localeCompare(b));
    for (const file of files) {
      const extension = extname(file).toLowerCase();
      if (!SUPPORTED_EXTENSIONS.has(extension)) continue;
      const rel = relative(bucketDir, file).split(sep).join("/");
      const id = `${bucket}/${rel.replace(/\.[^.]+$/, "")}`;
      const label = normalizeLabel(null, bucket);
      const base = {
        id,
        bucket,
        label,
        isAi: label === "ai",
        source: {
          kind: "dir",
          path: displayPath(file),
          license: "Local user-provided evaluation file",
          generatorOrCamera: bucket,
          notes: "Loaded via --dir local folder fallback",
        },
      };
      try {
        const bytes = await readFile(file);
        validateImageBytes(bytes);
        inputs.push({ ...base, bytes });
      } catch (error) {
        failures.push({
          ...base,
          status: "failed",
          stage: "local-read",
          error: errorMessage(error),
        });
      }
    }
  }
  return { inputs, failures };
}

// ---------------------------------------------------------------------------
// Statistics & metrics
// ---------------------------------------------------------------------------
function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (n === 0) return null;
  if (n === 1) return sorted[0];
  const pos = Math.min(1, Math.max(0, q)) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function distribution(values) {
  const finite = values.filter(isFiniteScore);
  if (finite.length === 0) return null;
  const sorted = [...finite].sort((a, b) => a - b);
  return {
    n: sorted.length,
    min: roundNumber(sorted[0], 4),
    median: roundNumber(quantileSorted(sorted, 0.5), 4),
    max: roundNumber(sorted[sorted.length - 1], 4),
  };
}

function computeRocAuc(posScores, negScores) {
  if (posScores.length === 0 || negScores.length === 0) return null;
  let wins = 0;
  for (const pos of posScores) {
    for (const neg of negScores) {
      if (pos > neg) wins += 1;
      else if (pos === neg) wins += 0.5;
    }
  }
  return roundNumber(wins / (posScores.length * negScores.length), 4);
}

function summarizeScored(rows, getScore, thresholds) {
  const positives = rows.filter((row) => row.isAi);
  const negatives = rows.filter((row) => !row.isAi);
  const posScores = positives.map(getScore).filter(isFiniteScore);
  const negScores = negatives.map(getScore).filter(isFiniteScore);

  const thresholdResult = (threshold) => {
    const tp = posScores.filter((score) => score >= threshold).length;
    const fp = negScores.filter((score) => score >= threshold).length;
    return {
      threshold,
      ai: {
        n: posScores.length,
        tp,
        fn: posScores.length - tp,
        recall: posScores.length > 0 ? roundNumber(tp / posScores.length, 4) : null,
      },
      nonAi: {
        n: negScores.length,
        fp,
        tn: negScores.length - fp,
        fpr: negScores.length > 0 ? roundNumber(fp / negScores.length, 4) : null,
      },
    };
  };

  return {
    n: posScores.length + negScores.length,
    aiCount: posScores.length,
    nonAiCount: negScores.length,
    rocAuc: computeRocAuc(posScores, negScores),
    distribution: distribution([...posScores, ...negScores]),
    thresholds: {
      noStrongMax: thresholds.noStrongMax,
      moderate: thresholdResult(thresholds.moderateMin),
      strong: thresholdResult(thresholds.strongMin),
    },
  };
}

function summarizeRecapture(items) {
  const n = items.length;
  let likely = 0;
  let possible = 0;
  let none = 0;
  let likelyPrintSurface = 0;
  for (const item of items) {
    const tier = item.recapture?.likelihoodTier ?? "none";
    if (tier === "likely-print-recapture") likely += 1;
    else if (tier === "possible-print-or-screen") possible += 1;
    else none += 1;
    if (item.recapture?.surfaceClassification === "likely-print") likelyPrintSurface += 1;
  }
  const flagged = likely + possible;
  return {
    n,
    flagged,
    rate: n > 0 ? roundNumber(flagged / n, 4) : null,
    likelyPrintRecapture: likely,
    possiblePrintOrScreen: possible,
    none,
    likelyPrintSurface,
  };
}

function buildErrorCallouts(results, scoreField, thresholds) {
  const scored = results.filter(
    (row) => row.status === "ok" && isFiniteScore(row[scoreField]?.score),
  );
  const getScore = (row) => row[scoreField].score;
  const makeCase = (row) => {
    const score = getScore(row);
    return {
      id: row.id,
      bucket: row.bucket,
      label: row.label,
      score,
      aboveModerate: score >= thresholds.moderateMin,
      aboveStrong: score >= thresholds.strongMin,
      verdict: row[scoreField]?.verdict ?? null,
      verdictLabel: row[scoreField]?.verdictLabel ?? null,
      diagnostic: buildDiagnosticNote(row),
    };
  };
  const falsePositives = scored
    .filter((row) => !row.isAi)
    .sort((a, b) => getScore(b) - getScore(a))
    .slice(0, 5)
    .map(makeCase);
  const falseNegatives = scored
    .filter((row) => row.isAi)
    .sort((a, b) => getScore(a) - getScore(b))
    .slice(0, 5)
    .map(makeCase);
  return {
    thresholdModerate: thresholds.moderateMin,
    thresholdStrong: thresholds.strongMin,
    falsePositives,
    falseNegatives,
  };
}

function buildDiagnosticNote(row) {
  const parts = [];
  if (isFiniteScore(row.standard?.score)) {
    parts.push(
      `standard ${row.standard.score.toFixed(4)} (${row.standard.verdictLabel ?? row.standard.verdict ?? "scored"})`,
    );
  } else if (row.standard?.error) {
    parts.push(`standard error: ${row.standard.error}`);
  }
  if (row.printMode?.applied) {
    if (isFiniteScore(row.printMode.score)) {
      parts.push(
        `print ${row.printMode.score.toFixed(4)} (${row.printMode.verdictLabel ?? row.printMode.verdict ?? "scored"})`,
      );
    } else if (row.printMode.error) {
      parts.push(`print error: ${row.printMode.error}`);
    }
    if (row.printMode.rectified) {
      parts.push(
        `rectified ${row.printMode.rectified.width}x${row.printMode.rectified.height} via ${row.printMode.quadSource}`,
      );
    }
    if (row.printMode.descreen) {
      parts.push(
        `FFT notch ${row.printMode.descreen.appliedNotches} (luma ${row.printMode.descreen.lumaNotches}, chroma ${row.printMode.descreen.chromaNotches})`,
      );
    }
  } else if (row.printMode) {
    parts.push("print-mode pipeline not triggered");
  }
  if (row.recapture) {
    const metrics = row.recapture.metrics;
    parts.push(
      `recapture ${row.recapture.likelihoodTier} (${row.recapture.surfaceClassification}; halftone ${metrics.halftone.rosetteScore.toFixed(2)}, moire ${metrics.moire.score.toFixed(2)}, tonal ${metrics.tonalIllumination.score.toFixed(2)})`,
    );
  }
  if (row.posterQuad) {
    parts.push(
      row.posterQuad.detected
        ? `poster quad detected conf ${row.posterQuad.confidence.toFixed(2)} area ${row.posterQuad.areaFraction.toFixed(2)}`
        : `poster quad full-frame (${row.posterQuad.fallbackReason ?? "fallback"})`,
    );
  }
  if (row.source?.notes) {
    parts.push(`notes: ${row.source.notes}`);
  }
  return parts.join("; ");
}

function buildMetrics(results) {
  const completed = results.filter((row) => row.status === "ok");
  const standardRows = completed.filter((row) => isFiniteScore(row.standard?.score));
  const printRows = completed.filter((row) => isFiniteScore(row.printMode?.score));

  const standard = summarizeScored(standardRows, (row) => row.standard.score, STANDARD_THRESHOLDS);
  const printMode = summarizeScored(printRows, (row) => row.printMode.score, PRINT_THRESHOLDS);
  printMode.evaluatedBuckets = [...new Set(printRows.map((row) => row.bucket))].sort(
    compareBuckets,
  );

  const bucketNames = [...new Set(results.map((row) => row.bucket ?? "unknown"))].sort(
    compareBuckets,
  );
  const perBucket = {};
  for (const bucket of bucketNames) {
    const all = results.filter((row) => row.bucket === bucket);
    const done = all.filter((row) => row.status === "ok");
    perBucket[bucket] = {
      total: all.length,
      completed: done.length,
      labels: [...new Set(all.map((row) => row.label))].sort((a, b) => a.localeCompare(b)),
      standard: distribution(done.map((row) => row.standard?.score)),
      printMode: distribution(done.map((row) => row.printMode?.score)),
      recapture: summarizeRecapture(done),
    };
  }

  const byBucketRecapture = {};
  for (const bucket of bucketNames) {
    byBucketRecapture[bucket] = summarizeRecapture(
      completed.filter((row) => row.bucket === bucket),
    );
  }

  const printedReal = summarizeRecapture(completed.filter((row) => row.bucket === "printed-real"));
  const hardReal = summarizeRecapture(completed.filter((row) => row.bucket === "hard-real"));
  const aiModern = summarizeRecapture(completed.filter((row) => row.bucket === "ai-modern"));
  const printedAi = summarizeRecapture(completed.filter((row) => row.bucket === "printed-ai"));

  const recaptureDetection = {
    definition: "recapture.likelihoodTier !== 'none'",
    printedReal: { ...printedReal, detectionRate: printedReal.rate },
    hardReal: { ...hardReal, falsePositiveRate: hardReal.rate },
    aiModern: { ...aiModern, falsePositiveRate: aiModern.rate },
    printedAi: { ...printedAi, detectionRate: printedAi.rate },
    byBucket: byBucketRecapture,
  };

  return {
    standard,
    printMode,
    perBucket,
    recaptureDetection,
  };
}

// ---------------------------------------------------------------------------
// Report JSON, Markdown & self-contained HTML scorecard
// ---------------------------------------------------------------------------
function buildReport({
  mode,
  options: runOptions,
  modelInfo,
  results,
  selfTest,
  selfTestInfo,
  inputSummary,
}) {
  const metrics = buildMetrics(results);
  const failures = results
    .filter((row) => row.status !== "ok")
    .map((row) => ({
      id: row.id,
      bucket: row.bucket,
      label: row.label,
      stage: row.stage ?? "unknown",
      error: row.error ?? "Unknown error",
    }));

  const byBucket = {};
  for (const row of results) {
    byBucket[row.bucket] = (byBucket[row.bucket] ?? 0) + 1;
  }
  const completed = results.filter((row) => row.status === "ok");

  return {
    schemaVersion: "1.0.0",
    generatedAt: new Date().toISOString(),
    selfTest: Boolean(selfTest),
    mode,
    inputs: {
      manifest: runOptions.manifest ? displayPath(runOptions.manifest) : null,
      dir: runOptions.dir ? displayPath(runOptions.dir) : null,
      cacheDir: displayPath(runOptions.cacheDir),
      outDir: displayPath(runOptions.outDir),
      downloadCounts: inputSummary ?? null,
    },
    runtime: {
      node: process.version,
      platform: process.platform,
      cpu: cpus()[0]?.model ?? "unknown",
      ortThreads: ORT_THREADS,
      userAgent: USER_AGENT,
      pipeline:
        "sharp decode -> production detectPosterQuad/analyzePrintRecapture/planNativeRecapturePatches -> production imageResample preprocess + commfor-lowq-2026-fp16 ONNX -> rectifyPosterRegion + descreenHalftone(fft-notch) printed-poster mode",
    },
    limits: {
      maxImageBytes: MAX_IMAGE_BYTES,
      maxImagePixels: MAX_IMAGE_PIXELS,
      maskOrMatte: "transparent pixels matted onto opaque black (matches browser canvas baseline)",
    },
    model: modelInfo,
    thresholds: {
      standard: {
        source: "ACTIVE_VISUAL_PROFILE.thresholds",
        noStrongMax: STANDARD_THRESHOLDS.noStrongMax,
        moderateMin: STANDARD_THRESHOLDS.moderateMin,
        strongMin: STANDARD_THRESHOLDS.strongMin,
      },
      printedPoster: {
        source: "PRINT_POSTER_THRESHOLDS",
        noStrongMax: PRINT_THRESHOLDS.noStrongMax,
        moderateMin: PRINT_THRESHOLDS.moderateMin,
        strongMin: PRINT_THRESHOLDS.strongMin,
      },
    },
    corpus: {
      total: results.length,
      completed: completed.length,
      failed: results.length - completed.length,
      ai: results.filter((row) => row.isAi).length,
      nonAi: results.filter((row) => !row.isAi).length,
      byBucket,
    },
    metrics,
    topErrorCases: {
      standard: buildErrorCallouts(results, "standard", STANDARD_THRESHOLDS),
      printMode: buildErrorCallouts(results, "printMode", PRINT_THRESHOLDS),
    },
    failures,
    results,
    selfTestInfo: selfTestInfo ?? null,
    limitations: [
      "Downloaded third-party evaluation images remain in the ignored local cache and are never committed to git.",
      "Visual model scores are learned pattern indicators, never calibrated probabilities of AI authorship or cryptographic proof; absence of a signal does not prove human authorship.",
      "Recapture forensics detects physical print/screen surface cues (halftone rosette, moire, tonal/illumination cues) and never proves whether the artwork itself is AI-generated or human-made.",
      "A manifest describes source provenance; this harness verifies local byte hashes and integrity but does not independently establish third-party license truth or prevent dataset overlap with upstream training corpora.",
      "Small per-bucket counts make subgroup recall/FPR and printed real-world accuracy provisional; report confidence intervals or raw counts when interpreting claims.",
      "Printed-poster thresholds are provisional pending broad physical real-printer and real-smartphone validation.",
    ],
  };
}

function fmtScore(value) {
  return isFiniteScore(value) ? value.toFixed(4) : "—";
}

function fmtPct(value) {
  return isFiniteScore(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

function fmtDist(dist) {
  if (!dist) return "—";
  return `${dist.min.toFixed(3)} / ${dist.median.toFixed(3)} / ${dist.max.toFixed(3)}`;
}

function mdCell(value) {
  return String(value ?? "—")
    .replaceAll("|", "\\|")
    .replaceAll("\n", " ");
}

function buildMarkdownReport(report) {
  const metrics = report.metrics;
  const lines = [];
  lines.push("# Real-World Open-Dataset Evaluation");
  lines.push("");
  if (report.selfTest) {
    lines.push(
      "> **Self-test run (offline verification only):** fixtures are forced through the pipeline to verify recapture, quad detection, rectification, FFT notch de-screening, and report generation. These numbers are not an evaluation result.",
    );
    lines.push("");
  }
  lines.push(`- Generated: \`${report.generatedAt}\``);
  lines.push(`- Mode: \`${report.mode}\``);
  lines.push(
    `- Model: \`${report.model.id}\` (${report.model.label}); revision \`${report.model.revision}\`; status: **${report.model.available ? "available" : "unavailable"}**${report.model.error ? ` — ${mdCell(report.model.error)}` : ""}`,
  );
  lines.push(
    `- Model artifact: expected SHA-256 \`${report.model.expectedSha256}\` (${report.model.expectedBytes} bytes)${report.model.path ? `; local path \`${mdCell(report.model.path)}\`` : ""}`,
  );
  lines.push(
    `- Corpus: **${report.corpus.completed}/${report.corpus.total}** completed (${report.corpus.ai} AI-labeled, ${report.corpus.nonAi} Non-AI-labeled; ${report.corpus.failed} failed)`,
  );
  if (report.inputs.manifest) lines.push(`- Manifest: \`${mdCell(report.inputs.manifest)}\``);
  if (report.inputs.dir) lines.push(`- Local directory: \`${mdCell(report.inputs.dir)}\``);
  lines.push(`- Cache directory: \`${mdCell(report.inputs.cacheDir)}\``);
  if (report.inputs.downloadCounts) {
    const dc = report.inputs.downloadCounts;
    lines.push(
      `- Cache activity: ${dc.downloaded ?? 0} downloaded, ${dc.cacheHits ?? 0} cache hits, ${dc.local ?? 0} local files`,
    );
  }
  lines.push("");

  lines.push("## Summary Metrics");
  lines.push("");
  lines.push("| Metric | Value |");
  lines.push("| --- | ---: |");
  lines.push(`| Overall ROC-AUC (standard scores) | ${fmtScore(metrics.standard.rocAuc)} |`);
  lines.push(`| Print-mode ROC-AUC (print-mode scores) | ${fmtScore(metrics.printMode.rocAuc)} |`);
  lines.push(
    `| Standard AI recall @ ${metrics.standard.thresholds.moderate.threshold} / ${metrics.standard.thresholds.strong.threshold} | ${fmtPct(metrics.standard.thresholds.moderate.ai.recall)} / ${fmtPct(metrics.standard.thresholds.strong.ai.recall)} |`,
  );
  lines.push(
    `| Standard Non-AI FPR @ ${metrics.standard.thresholds.moderate.threshold} / ${metrics.standard.thresholds.strong.threshold} | ${fmtPct(metrics.standard.thresholds.moderate.nonAi.fpr)} / ${fmtPct(metrics.standard.thresholds.strong.nonAi.fpr)} |`,
  );
  lines.push(
    `| Print-mode AI recall @ ${metrics.printMode.thresholds.moderate.threshold} / ${metrics.printMode.thresholds.strong.threshold} | ${fmtPct(metrics.printMode.thresholds.moderate.ai.recall)} / ${fmtPct(metrics.printMode.thresholds.strong.ai.recall)} |`,
  );
  lines.push(
    `| Print-mode Non-AI FPR @ ${metrics.printMode.thresholds.moderate.threshold} / ${metrics.printMode.thresholds.strong.threshold} | ${fmtPct(metrics.printMode.thresholds.moderate.nonAi.fpr)} / ${fmtPct(metrics.printMode.thresholds.strong.nonAi.fpr)} |`,
  );
  lines.push(
    `| Recapture detected on \`printed-real\` | ${fmtPct(metrics.recaptureDetection.printedReal.rate)} (${metrics.recaptureDetection.printedReal.flagged}/${metrics.recaptureDetection.printedReal.n}) |`,
  );
  lines.push(
    `| Recapture false-positive rate on \`hard-real\` | ${fmtPct(metrics.recaptureDetection.hardReal.rate)} (${metrics.recaptureDetection.hardReal.flagged}/${metrics.recaptureDetection.hardReal.n}) |`,
  );
  lines.push(
    `| Recapture false-positive rate on \`ai-modern\` | ${fmtPct(metrics.recaptureDetection.aiModern.rate)} (${metrics.recaptureDetection.aiModern.flagged}/${metrics.recaptureDetection.aiModern.n}) |`,
  );
  lines.push("");

  lines.push("## Threshold Breakdown");
  lines.push("");
  lines.push(
    "| Mode | Band | Threshold | AI n | AI recall (TP/FP) | Non-AI n | Non-AI FPR (FP/TN) |",
  );
  lines.push("| --- | --- | ---: | ---: | --- | ---: | --- |");
  for (const [modeLabel, summary, thresholds] of [
    ["standard", metrics.standard, report.thresholds.standard],
    ["printed-poster", metrics.printMode, report.thresholds.printedPoster],
  ]) {
    for (const band of ["moderate", "strong"]) {
      const t = summary.thresholds[band];
      const limitationNote = band === "moderate" ? thresholds.moderateMin : thresholds.strongMin;
      lines.push(
        `| ${modeLabel} | ${band} (abstain > ${thresholds.noStrongMax}) | ${limitationNote} | ${t.ai.n} | ${fmtPct(t.ai.recall)} (${t.ai.tp}/${t.ai.n}) | ${t.nonAi.n} | ${fmtPct(t.nonAi.fpr)} (${t.nonAi.fp}/${t.nonAi.n}) |`,
      );
    }
  }
  lines.push("");

  lines.push("## Bucket Breakdown");
  lines.push("");
  lines.push(
    "| Bucket | Labels | Total | Completed | Standard n (min / median / max) | Print-mode n (min / median / max) | Recapture flagged |",
  );
  lines.push("| --- | --- | ---: | ---: | --- | --- | --- |");
  for (const [bucket, row] of Object.entries(metrics.perBucket)) {
    lines.push(
      `| \`${mdCell(bucket)}\` | ${mdCell(row.labels.join(", "))} | ${row.total} | ${row.completed} | ${row.standard ? `${row.standard.n} (${fmtDist(row.standard)})` : "—"} | ${row.printMode ? `${row.printMode.n} (${fmtDist(row.printMode)})` : "—"} | ${fmtPct(row.recapture.rate)} (${row.recapture.flagged}/${row.recapture.n}) |`,
    );
  }
  lines.push("");

  lines.push("## Recapture Detection");
  lines.push("");
  lines.push(`Detection definition: \`${metrics.recaptureDetection.definition}\`.`);
  lines.push("");
  lines.push(
    "| Bucket / group | n | Flagged | Rate | likely-print-recapture | possible-print-or-screen | none |",
  );
  lines.push("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
  const recaptureRows = [
    ["printed-real", metrics.recaptureDetection.printedReal],
    ["hard-real", metrics.recaptureDetection.hardReal],
    ["ai-modern", metrics.recaptureDetection.aiModern],
    ["printed-ai", metrics.recaptureDetection.printedAi],
  ];
  for (const [name, row] of recaptureRows) {
    lines.push(
      `| \`${name}\` | ${row.n} | ${row.flagged} | ${fmtPct(row.rate)} | ${row.likelyPrintRecapture} | ${row.possiblePrintOrScreen} | ${row.none} |`,
    );
  }
  lines.push("");

  for (const [sectionTitle, sectionKey] of [
    ["Standard-Mode Error Callouts", "standard"],
    ["Printed-Poster-Mode Error Callouts", "printMode"],
  ]) {
    const section = report.topErrorCases[sectionKey];
    lines.push(`## ${sectionTitle}`);
    lines.push("");
    if (section.falsePositives.length === 0 && section.falseNegatives.length === 0) {
      lines.push("No scored items available for error callouts.");
      lines.push("");
      continue;
    }
    lines.push(
      `Bounds: moderate/min threshold \`${section.thresholdModerate}\`, strong threshold \`${section.thresholdStrong}\`.`,
    );
    lines.push("");
    lines.push("### Worst false positives (highest Non-AI scores)");
    lines.push("");
    if (section.falsePositives.length === 0) {
      lines.push("None (no scored Non-AI items).");
    } else {
      for (const item of section.falsePositives) {
        lines.push(
          `- **\`${mdCell(item.id)}\`** (\`${mdCell(item.bucket)}\`): **${fmtScore(item.score)}**${item.aboveModerate ? " — at/above moderate threshold" : ""}${item.aboveStrong ? " / at/above strong threshold" : ""}. ${mdCell(item.diagnostic)}`,
        );
      }
    }
    lines.push("");
    lines.push("### Worst false negatives (lowest AI scores)");
    lines.push("");
    if (section.falseNegatives.length === 0) {
      lines.push("None (no scored AI items).");
    } else {
      for (const item of section.falseNegatives) {
        lines.push(
          `- **\`${mdCell(item.id)}\`** (\`${mdCell(item.bucket)}\`): **${fmtScore(item.score)}**${item.aboveModerate ? " — at/above moderate threshold" : ""}${item.aboveStrong ? " / at/above strong threshold" : ""}. ${mdCell(item.diagnostic)}`,
        );
      }
    }
    lines.push("");
  }

  lines.push("## Failures");
  lines.push("");
  if (report.failures.length === 0) {
    lines.push("No download or evaluation failures recorded.");
  } else {
    lines.push("| ID | Bucket | Stage | Error |");
    lines.push("| --- | --- | --- | --- |");
    for (const failure of report.failures) {
      lines.push(
        `| \`${mdCell(failure.id)}\` | \`${mdCell(failure.bucket)}\` | ${mdCell(failure.stage)} | ${mdCell(failure.error)} |`,
      );
    }
  }
  lines.push("");

  lines.push("## Limitations");
  lines.push("");
  for (const limitation of report.limitations) {
    lines.push(`- ${limitation}`);
  }
  lines.push("");
  lines.push(
    `Runtime: Node ${report.runtime.node}; ${report.runtime.platform}; ${report.runtime.cpu}; ONNX threads ${report.runtime.ortThreads}.`,
  );
  lines.push("");
  return lines.join("\n");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderErrorCalloutsHtml(section) {
  const renderList = (items, emptyText) => {
    if (items.length === 0) {
      return `<p class="muted">${escapeHtml(emptyText)}</p>`;
    }
    return `<div class="callouts">${items
      .map((item) => {
        const flags = [
          item.aboveModerate
            ? `≥ moderate ${section.thresholdModerate}`
            : `below moderate ${section.thresholdModerate}`,
          item.aboveStrong
            ? `≥ strong ${section.thresholdStrong}`
            : `below strong ${section.thresholdStrong}`,
        ];
        return `<article class="callout">
          <header><span class="badge">${escapeHtml(item.bucket)}</span><strong>${escapeHtml(item.id)}</strong><span class="score">${escapeHtml(fmtScore(item.score))}</span></header>
          <p class="flags">${escapeHtml(flags.join(" · "))} · ${escapeHtml(item.verdictLabel ?? item.verdict ?? "unscored")}</p>
          <p class="diagnostic">${escapeHtml(item.diagnostic)}</p>
        </article>`;
      })
      .join("")}</div>`;
  };
  return {
    falsePositives: renderList(section.falsePositives, "No scored Non-AI items."),
    falseNegatives: renderList(section.falseNegatives, "No scored AI items."),
  };
}

function buildScorecardHtml(report) {
  const metrics = report.metrics;
  const standardModerate = metrics.standard.thresholds.moderate;
  const standardStrong = metrics.standard.thresholds.strong;
  const printModerate = metrics.printMode.thresholds.moderate;
  const printStrong = metrics.printMode.thresholds.strong;
  const standardCallouts = renderErrorCalloutsHtml(report.topErrorCases.standard);
  const printCallouts = renderErrorCalloutsHtml(report.topErrorCases.printMode);

  const modelStatus = report.model.available
    ? `<span class="pill ok">ONNX model available</span>`
    : `<span class="pill warn">ONNX model unavailable — score-based metrics are null</span>`;

  const bucketRows = Object.entries(metrics.perBucket)
    .map(
      ([bucket, row]) => `<tr>
        <td><code>${escapeHtml(bucket)}</code></td>
        <td>${escapeHtml(row.labels.join(", "))}</td>
        <td class="num">${row.total}</td>
        <td class="num">${row.completed}</td>
        <td class="num">${row.standard ? escapeHtml(String(row.standard.n)) : "—"}</td>
        <td>${escapeHtml(fmtDist(row.standard))}</td>
        <td class="num">${row.printMode ? escapeHtml(String(row.printMode.n)) : "—"}</td>
        <td>${escapeHtml(fmtDist(row.printMode))}</td>
        <td class="num">${escapeHtml(fmtPct(row.recapture.rate))} (${row.recapture.flagged}/${row.recapture.n})</td>
      </tr>`,
    )
    .join("");

  const thresholdRows = [
    ["standard", "moderate", report.thresholds.standard.noStrongMax, standardModerate],
    ["standard", "strong", report.thresholds.standard.noStrongMax, standardStrong],
    ["printed-poster", "moderate", report.thresholds.printedPoster.noStrongMax, printModerate],
    ["printed-poster", "strong", report.thresholds.printedPoster.noStrongMax, printStrong],
  ]
    .map(
      ([mode, band, noStrongMax, t]) => `<tr>
        <td>${escapeHtml(mode)}</td>
        <td>${escapeHtml(band)} <span class="muted">(abstain &gt; ${escapeHtml(String(noStrongMax))})</span></td>
        <td class="num">${escapeHtml(String(t.threshold))}</td>
        <td class="num">${t.ai.n}</td>
        <td>${escapeHtml(fmtPct(t.ai.recall))} <span class="muted">(${t.ai.tp}/${t.ai.n})</span></td>
        <td class="num">${t.nonAi.n}</td>
        <td>${escapeHtml(fmtPct(t.nonAi.fpr))} <span class="muted">(${t.nonAi.fp}/${t.nonAi.n})</span></td>
      </tr>`,
    )
    .join("");

  const recaptureRows = [
    ["printed-real", "Detection rate", metrics.recaptureDetection.printedReal],
    ["hard-real", "False-positive rate", metrics.recaptureDetection.hardReal],
    ["ai-modern", "False-positive rate", metrics.recaptureDetection.aiModern],
    ["printed-ai", "Detection rate", metrics.recaptureDetection.printedAi],
  ]
    .map(
      ([bucket, label, row]) => `<tr>
        <td><code>${escapeHtml(bucket)}</code></td>
        <td>${escapeHtml(label)}</td>
        <td class="num">${row.n}</td>
        <td class="num">${row.flagged}</td>
        <td>${escapeHtml(fmtPct(row.rate))}</td>
        <td class="num">${row.likelyPrintRecapture}</td>
        <td class="num">${row.possiblePrintOrScreen}</td>
        <td class="num">${row.none}</td>
      </tr>`,
    )
    .join("");

  const failureHtml =
    report.failures.length === 0
      ? `<p class="muted">No download or evaluation failures recorded.</p>`
      : `<table><thead><tr><th>ID</th><th>Bucket</th><th>Stage</th><th>Error</th></tr></thead><tbody>${report.failures
          .map(
            (failure) =>
              `<tr><td><code>${escapeHtml(failure.id)}</code></td><td>${escapeHtml(failure.bucket)}</td><td>${escapeHtml(failure.stage)}</td><td>${escapeHtml(failure.error)}</td></tr>`,
          )
          .join("")}</tbody></table>`;

  const limitationItems = report.limitations
    .map((limitation) => `<li>${escapeHtml(limitation)}</li>`)
    .join("");

  const selfTestBanner = report.selfTest
    ? `<p class="banner">Self-test run (offline verification only): fixtures are forced through recapture, quad detection, rectification, FFT notch de-screening, and report generation. These numbers are not an evaluation result.</p>`
    : "";

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Real-World Open-Dataset Evaluation Scorecard</title>
<style>
:root { color-scheme: light dark; --bg:#f4f7f5; --card:#ffffff; --border:#c4d2cb; --ink:#17332b; --muted:#587169; --accent:#1f6b58; --warn-bg:#fff4df; --warn-border:#e3b45f; --ok-bg:#e5f4ec; --ok-border:#78b99e; --chip:#eef4f1; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
@media (prefers-color-scheme: dark) { :root { --bg:#111d18; --card:#182a23; --border:#38584a; --ink:#e5f2ec; --muted:#a8c2b5; --accent:#7ed1b4; --warn-bg:#3a2e1a; --warn-border:#9a7333; --ok-bg:#173328; --ok-border:#3d8468; --chip:#20362d; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); line-height:1.5; }
main { max-width: 1180px; margin: 0 auto; padding: 32px 20px 56px; }
h1 { font-size: clamp(1.8rem, 4vw, 2.6rem); line-height:1.1; margin: 0 0 8px; }
h2 { margin: 36px 0 12px; font-size: 1.25rem; }
h3 { margin: 20px 0 8px; font-size: 1rem; }
p { margin: 8px 0; }
a { color: var(--accent); }
.eyebrow { text-transform: uppercase; letter-spacing: .08em; font-size: .75rem; font-weight: 700; color: var(--muted); margin: 0 0 6px; }
.meta { color: var(--muted); font-size: .9rem; }
.banner { background: var(--warn-bg); border: 1px solid var(--warn-border); border-radius: 10px; padding: 12px 14px; margin: 16px 0; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 18px 0; }
.metric { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
.metric .label { color: var(--muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; }
.metric .value { font-size: 1.55rem; font-weight: 700; margin-top: 4px; }
.metric .sub { color: var(--muted); font-size: .8rem; }
.badge, .pill { display: inline-block; border-radius: 999px; padding: 2px 8px; font-size: .75rem; font-weight: 700; background: var(--chip); border: 1px solid var(--border); }
.pill.ok { background: var(--ok-bg); border-color: var(--ok-border); }
.pill.warn { background: var(--warn-bg); border-color: var(--warn-border); }
table { width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: .88rem; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { background: var(--chip); font-size: .78rem; text-transform: uppercase; letter-spacing: .03em; }
tr:last-child td { border-bottom: none; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .86em; }
.muted { color: var(--muted); }
.callouts { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
.callout { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
.callout header { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.callout .score { margin-left: auto; font-weight: 700; font-variant-numeric: tabular-nums; }
.callout .flags { color: var(--muted); font-size: .78rem; }
.callout .diagnostic { font-size: .85rem; margin-bottom: 0; }
ul { margin-top: 8px; padding-left: 22px; }
footer { margin-top: 32px; color: var(--muted); font-size: .82rem; border-top: 1px solid var(--border); padding-top: 14px; }
</style>
</head>
<body>
<main>
  <p class="eyebrow">Slop Check · Local evaluation experiment · Not part of the public checker</p>
  <h1>Real-World Open-Dataset Evaluation Scorecard</h1>
  ${selfTestBanner}
  <p class="meta">
    Generated ${escapeHtml(report.generatedAt)} · mode <code>${escapeHtml(report.mode)}</code> ·
    corpus ${report.corpus.completed}/${report.corpus.total} completed (${report.corpus.ai} AI-labeled, ${report.corpus.nonAi} Non-AI-labeled) ·
    ${escapeHtml(report.model.id)} (${escapeHtml(report.model.revision)}) ${modelStatus}
  </p>
  ${report.model.error ? `<p class="banner"><strong>Model status:</strong> ${escapeHtml(report.model.error)}</p>` : ""}

  <section class="metrics" aria-label="Summary metrics">
    <div class="metric"><div class="label">Overall ROC-AUC</div><div class="value">${escapeHtml(fmtScore(metrics.standard.rocAuc))}</div><div class="sub">standard mode · n=${metrics.standard.n}</div></div>
    <div class="metric"><div class="label">Print-mode ROC-AUC</div><div class="value">${escapeHtml(fmtScore(metrics.printMode.rocAuc))}</div><div class="sub">printed-poster mode · n=${metrics.printMode.n}</div></div>
    <div class="metric"><div class="label">Standard AI recall</div><div class="value">${escapeHtml(fmtPct(standardModerate.ai.recall))} / ${escapeHtml(fmtPct(standardStrong.ai.recall))}</div><div class="sub">@ ${standardModerate.threshold} / ${standardStrong.threshold}</div></div>
    <div class="metric"><div class="label">Standard Non-AI FPR</div><div class="value">${escapeHtml(fmtPct(standardModerate.nonAi.fpr))} / ${escapeHtml(fmtPct(standardStrong.nonAi.fpr))}</div><div class="sub">@ ${standardModerate.threshold} / ${standardStrong.threshold}</div></div>
    <div class="metric"><div class="label">Print-mode AI recall</div><div class="value">${escapeHtml(fmtPct(printModerate.ai.recall))} / ${escapeHtml(fmtPct(printStrong.ai.recall))}</div><div class="sub">@ ${printModerate.threshold} / ${printStrong.threshold}</div></div>
    <div class="metric"><div class="label">Print-mode Non-AI FPR</div><div class="value">${escapeHtml(fmtPct(printModerate.nonAi.fpr))} / ${escapeHtml(fmtPct(printStrong.nonAi.fpr))}</div><div class="sub">@ ${printModerate.threshold} / ${printStrong.threshold}</div></div>
    <div class="metric"><div class="label">Recapture detection · printed-real</div><div class="value">${escapeHtml(fmtPct(metrics.recaptureDetection.printedReal.rate))}</div><div class="sub">${metrics.recaptureDetection.printedReal.flagged}/${metrics.recaptureDetection.printedReal.n} flagged</div></div>
    <div class="metric"><div class="label">Recapture FPR · hard-real</div><div class="value">${escapeHtml(fmtPct(metrics.recaptureDetection.hardReal.rate))}</div><div class="sub">${metrics.recaptureDetection.hardReal.flagged}/${metrics.recaptureDetection.hardReal.n} flagged</div></div>
    <div class="metric"><div class="label">Recapture FPR · ai-modern</div><div class="value">${escapeHtml(fmtPct(metrics.recaptureDetection.aiModern.rate))}</div><div class="sub">${metrics.recaptureDetection.aiModern.flagged}/${metrics.recaptureDetection.aiModern.n} flagged</div></div>
  </section>

  <h2>Threshold breakdown</h2>
  <table>
    <thead><tr><th>Mode</th><th>Band</th><th class="num">Threshold</th><th class="num">AI n</th><th>AI recall (TP/n)</th><th class="num">Non-AI n</th><th>Non-AI FPR (FP/n)</th></tr></thead>
    <tbody>${thresholdRows}</tbody>
  </table>

  <h2>Bucket breakdown</h2>
  <table>
    <thead><tr><th>Bucket</th><th>Labels</th><th class="num">Total</th><th class="num">Completed</th><th class="num">Std n</th><th>Std min / median / max</th><th class="num">Print n</th><th>Print min / median / max</th><th class="num">Recapture flagged</th></tr></thead>
    <tbody>${bucketRows || `<tr><td colspan="9" class="muted">No buckets present.</td></tr>`}</tbody>
  </table>

  <h2>Recapture detection</h2>
  <p class="muted">Detection definition: <code>${escapeHtml(metrics.recaptureDetection.definition)}</code>.</p>
  <table>
    <thead><tr><th>Bucket</th><th>Interpretation</th><th class="num">n</th><th class="num">Flagged</th><th>Rate</th><th class="num">likely-print-recapture</th><th class="num">possible-print-or-screen</th><th class="num">none</th></tr></thead>
    <tbody>${recaptureRows}</tbody>
  </table>

  <h2>Worst false positives (Non-AI)</h2>
  <h3>Standard mode</h3>
  ${standardCallouts.falsePositives}
  <h3>Printed-poster mode</h3>
  ${printCallouts.falsePositives}

  <h2>Worst false negatives (AI)</h2>
  <h3>Standard mode</h3>
  ${standardCallouts.falseNegatives}
  <h3>Printed-poster mode</h3>
  ${printCallouts.falseNegatives}

  <h2>Download &amp; evaluation failures</h2>
  ${failureHtml}

  <h2>Limitations</h2>
  <div class="card"><ul>${limitationItems}</ul></div>

  <footer>
    Self-contained offline scorecard · model artifact expected SHA-256 <code>${escapeHtml(report.model.expectedSha256)}</code> ·
    runtime Node ${escapeHtml(report.runtime.node)} / ${escapeHtml(report.runtime.platform)} / ${escapeHtml(report.runtime.cpu)}.
  </footer>
</main>
</body>
</html>
`;
}

async function writeReportFiles(report, outDir) {
  await mkdir(outDir, { recursive: true });
  const jsonPath = join(outDir, "realworld-eval-report.json");
  const mdPath = join(outDir, "realworld-eval-report.md");
  const htmlPath = join(outDir, "realworld-scorecard.html");
  await writeFile(jsonPath, `${JSON.stringify(report, null, 2)}\n`);
  await writeFile(mdPath, buildMarkdownReport(report));
  await writeFile(htmlPath, buildScorecardHtml(report));
  return { jsonPath, mdPath, htmlPath };
}

// ---------------------------------------------------------------------------
// Offline self-test (zero network)
// ---------------------------------------------------------------------------
function findExistingRelative(paths) {
  const roots = COMMON_ROOT !== ROOT ? [ROOT, COMMON_ROOT] : [ROOT];
  for (const rel of paths) {
    for (const root of roots) {
      const full = resolve(root, rel);
      if (existsSync(full)) return full;
    }
  }
  return null;
}

async function resolveSelfTestFixtures() {
  const aiPath = findExistingRelative([
    ".cache/visual-clues-eval/images/generated/stable-diffusion-cyberpunk-city.webp",
    ".cache/visual-clues-eval/images/generated/stable-diffusion-1-5-scenic-valley.jpg",
    ".cache/visual-clues-eval/images/generated/midjourney-galaxy-pool.png",
  ]);
  const realPath = findExistingRelative([
    ".cache/visual-clues-eval/images/photo/brick.png",
    ".cache/visual-clues-eval/images/photo/coffee.png",
    ".cache/visual-clues-eval/images/photo/grass.png",
    "tests/fixtures/images/jpeg-stripped-1080.jpg",
    "tests/fixtures/images/png-retina-screenshot.png",
  ]);

  if (aiPath && realPath && aiPath !== realPath) {
    return [
      {
        path: aiPath,
        bucket: "printed-ai",
        label: "ai",
        isAi: true,
        id: "self-test-ai-fixture",
        notes:
          "Offline self-test AI-labeled cached fixture; bucket forced to printed-ai to exercise printed-poster rectification + FFT notch path.",
      },
      {
        path: realPath,
        bucket: "printed-real",
        label: "real",
        isAi: false,
        id: "self-test-real-fixture",
        notes:
          "Offline self-test real-labeled cached fixture; bucket forced to printed-real to exercise printed-poster rectification + FFT notch path.",
      },
    ];
  }

  // Fallback: any two existing local test fixtures (zero network), preferring known valid files.
  const roots = COMMON_ROOT !== ROOT ? [ROOT, COMMON_ROOT] : [ROOT];
  const fallbackFiles = [];
  const addFallback = (file) => {
    if (file && existsSync(file) && !fallbackFiles.includes(file)) fallbackFiles.push(file);
  };
  addFallback(aiPath);
  addFallback(realPath);
  for (const root of roots) {
    for (const rel of [
      "tests/fixtures/images/jpeg-stripped-1080.jpg",
      "tests/fixtures/images/png-retina-screenshot.png",
      "tests/fixtures/images/jpeg-camera-leica-gps.jpg",
      "tests/fixtures/images/metadata-ai-tool.png",
    ]) {
      addFallback(join(root, rel));
    }
  }
  if (fallbackFiles.length < 2) {
    for (const root of roots) {
      const dir = join(root, "tests/fixtures/images");
      for (const file of (await walkFiles(dir)).sort((a, b) => a.localeCompare(b))) {
        if (!SUPPORTED_EXTENSIONS.has(extname(file).toLowerCase())) continue;
        addFallback(file);
      }
    }
  }
  if (fallbackFiles.length < 2) {
    throw new Error(
      "Self-test requires at least 2 existing local fixtures in tests/fixtures/images/ or .cache/visual-clues-eval/.",
    );
  }
  return fallbackFiles.slice(0, 2).map((file, index) => ({
    path: file,
    bucket: "printed-real",
    label: "real",
    isAi: false,
    id: `self-test-fixture-${index + 1}`,
    notes:
      "Offline self-test fixture from local test fixture pool; bucket forced to printed-real to exercise printed-poster rectification + FFT notch path.",
  }));
}

function assertSelfTest(condition, message) {
  if (!condition) throw new Error(`Self-test failed: ${message}`);
}

async function runSelfTest(options) {
  const fixtures = await resolveSelfTestFixtures();
  const inputs = [];
  for (const fixture of fixtures) {
    const bytes = await readFile(fixture.path);
    validateImageBytes(bytes);
    inputs.push({
      id: fixture.id,
      bucket: fixture.bucket,
      label: fixture.label,
      isAi: fixture.isAi,
      source: {
        kind: "self-test",
        localPath: displayPath(fixture.path),
        license: "Existing local evaluation fixture (not downloaded)",
        generatorOrCamera: "self-test",
        notes: fixture.notes,
        cacheStatus: "local",
      },
      bytes,
    });
  }

  const { info: modelInfo, runner } = await prepareModel(options.model);
  if (!runner) {
    const modelNote = modelInfo.error ?? "ONNX model unavailable";
    console.log(
      `[self-test] Cached ONNX model unavailable (${modelNote}); verifying deterministic print/recapture/rectify/FFT/report pipeline without inference.`,
    );
  }
  const sharp = getSharp();
  const results = [];
  try {
    for (const input of inputs) {
      results.push(await evaluateItem(input, { sharp, modelRunner: runner }));
    }
  } finally {
    if (runner) await runner.dispose().catch(() => {});
  }

  assertSelfTest(results.length === 2, "expected exactly 2 fixture results");
  for (const result of results) {
    assertSelfTest(result.status === "ok", `fixture ${result.id} failed: ${result.error}`);
    assertSelfTest(result.originalBytesPreserved === true, `${result.id} mutated original bytes`);
    assertSelfTest(
      result.posterQuad && typeof result.posterQuad.detected === "boolean",
      `${result.id} missing posterQuad`,
    );
    assertSelfTest(
      result.patches && result.patches.planned >= 1 && result.patches.planned <= 5,
      `${result.id} expected 1..5 native recapture patches, got ${result.patches?.planned}`,
    );
    assertSelfTest(
      result.recapture &&
        typeof result.recapture.likelihoodTier === "string" &&
        Number.isFinite(result.recapture.metrics.halftone.rosetteScore),
      `${result.id} missing finite recapture report`,
    );
    assertSelfTest(
      result.printMode?.applied === true,
      `${result.id} print-mode pipeline did not run`,
    );
    assertSelfTest(
      result.printMode.rectified?.width > 1 && result.printMode.rectified?.height > 1,
      `${result.id} rectification returned invalid dimensions`,
    );
    assertSelfTest(
      result.printMode.descreen?.method === "fft-notch" &&
        typeof result.printMode.descreen.appliedNotches === "number" &&
        result.printMode.descreen.outputCopiedFromRectified === true,
      `${result.id} FFT notch de-screen step did not complete cleanly`,
    );
    if (runner) {
      assertSelfTest(
        isFiniteScore(result.standard?.score) &&
          result.standard.score >= 0 &&
          result.standard.score <= 1,
        `${result.id} missing finite standard score`,
      );
      assertSelfTest(
        isFiniteScore(result.printMode.score) &&
          result.printMode.score >= 0 &&
          result.printMode.score <= 1,
        `${result.id} missing finite printed-poster score`,
      );
    } else {
      assertSelfTest(
        result.standard?.score === null && result.printMode.score === null,
        `${result.id} produced a score without a loaded model`,
      );
    }
  }

  const selfTestOutDir = options.outDirExplicit
    ? options.outDir
    : join(options.cacheDir, "self-test-output");
  const runOptions = { ...options, outDir: selfTestOutDir };
  const report = buildReport({
    mode: "self-test",
    options: runOptions,
    modelInfo,
    results,
    selfTest: true,
    selfTestInfo: {
      fixtures: fixtures.map((fixture) => displayPath(fixture.path)),
      modelUsed: Boolean(runner),
      checks: [
        "sharp decode + native/working rasters + planNativeRecapturePatches",
        "detectPosterQuad + analyzePrintRecapture",
        "rectifyPosterRegion (detected quad or 12% center artwork inset)",
        "descreenHalftone(method: fft-notch, flattenIllumination: false)",
        "printed-poster inference path when ONNX model is cached",
        "report JSON + Markdown + self-contained HTML generation",
        "original image bytes preserved (SHA-256 verified before/after)",
      ],
    },
    inputSummary: { downloaded: 0, cacheHits: 0, local: 2 },
  });

  const paths = await writeReportFiles(report, selfTestOutDir);
  const jsonBack = JSON.parse(await readFile(paths.jsonPath, "utf8"));
  assertSelfTest(jsonBack.selfTest === true, "JSON report missing selfTest flag");
  assertSelfTest(jsonBack.results?.length === 2, "JSON report missing 2 results");
  const mdBack = await readFile(paths.mdPath, "utf8");
  assertSelfTest(
    mdBack.includes("# Real-World Open-Dataset Evaluation"),
    "Markdown report missing title",
  );
  assertSelfTest(
    mdBack.includes("## Bucket Breakdown"),
    "Markdown report missing bucket breakdown",
  );
  const htmlBack = await readFile(paths.htmlPath, "utf8");
  assertSelfTest(htmlBack.startsWith("<!doctype html>"), "HTML scorecard missing doctype");
  assertSelfTest(htmlBack.includes("<style>"), "HTML scorecard missing inline styles");
  assertSelfTest(
    htmlBack.includes("Worst false positives") && htmlBack.includes("Worst false negatives"),
    "HTML scorecard missing error callout sections",
  );
  assertSelfTest(
    !/<script\s+src=|<link\s+[^>]*href=/i.test(htmlBack),
    "HTML scorecard must be self-contained with no external assets",
  );

  console.log(
    `[self-test] PASS | fixtures=2 | model=${runner ? "used" : "skipped"} | recapture+quad+rectify+fftNotch+report/HTML verified`,
  );
  console.log(`[self-test] JSON: ${paths.jsonPath}`);
  console.log(`[self-test] Markdown: ${paths.mdPath}`);
  console.log(`[self-test] Scorecard: ${paths.htmlPath}`);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
async function runEvaluation(options) {
  if (options.manifest && options.dir) {
    throw new Error("Please provide either --manifest=<path> or --dir=<path>, not both.");
  }
  if (!options.manifest && !options.dir) {
    throw new Error("Provide --manifest=<path>, --dir=<path>, or --self-test.");
  }
  if (options.selfTest) {
    await runSelfTest(options);
    return;
  }

  const { info: modelInfo, runner } = await prepareModel(options.model);
  if (!runner) {
    console.warn(
      `[realworld-eval] WARNING: ${modelInfo.error ?? "ONNX model unavailable"} Continuing with deterministic recapture/rectify/FFT pipeline; model scores and score-based metrics will be null.`,
    );
  }

  const collected = options.manifest
    ? await loadManifestInputs(options.manifest, options.cacheDir)
    : await loadLocalDirInputs(options.dir);

  const downloadCounts = {
    downloaded: collected.inputs.filter((item) => item.source?.cacheStatus === "downloaded").length,
    cacheHits: collected.inputs.filter((item) => item.source?.cacheStatus === "hit").length,
    local: collected.inputs.filter((item) => item.source?.cacheStatus === "local").length,
  };

  let sharp;
  try {
    sharp = getSharp();
  } catch (error) {
    throw new Error(`Unable to load sharp: ${errorMessage(error)}`);
  }

  const results = [...collected.failures];
  const total = collected.inputs.length;
  let completed = 0;
  try {
    for (const input of collected.inputs) {
      completed += 1;
      try {
        const result = await evaluateItem(input, { sharp, modelRunner: runner });
        results.push(result);
        const scoreNote = isFiniteScore(result.standard?.score)
          ? `std=${result.standard.score.toFixed(3)}`
          : "std=—";
        const printNote = result.printMode?.applied
          ? isFiniteScore(result.printMode.score)
            ? ` print=${result.printMode.score.toFixed(3)}`
            : ` print=—(notches ${result.printMode.descreen?.appliedNotches ?? 0})`
          : "";
        console.log(
          `[eval] ${completed}/${total} ${input.id} (${input.bucket}) ${scoreNote}${printNote} recapture=${result.recapture.likelihoodTier}`,
        );
      } catch (error) {
        results.push(failedResult(input, error, "evaluate"));
        console.error(`[eval] ${completed}/${total} ${input.id} FAILED: ${errorMessage(error)}`);
      }
    }
  } finally {
    if (runner) await runner.dispose().catch(() => {});
  }

  const mode = options.manifest ? "manifest" : "dir";
  const report = buildReport({
    mode,
    options,
    modelInfo,
    results,
    selfTest: false,
    selfTestInfo: null,
    inputSummary: downloadCounts,
  });
  const paths = await writeReportFiles(report, options.outDir);
  const metrics = report.metrics;
  console.log(
    `[realworld-eval] completed=${report.corpus.completed}/${report.corpus.total} failed=${report.corpus.failed} | standard AUC=${fmtScore(metrics.standard.rocAuc)} | print AUC=${fmtScore(metrics.printMode.rocAuc)}`,
  );
  console.log(
    `[metrics] std recall@${metrics.standard.thresholds.moderate.threshold}/${metrics.standard.thresholds.strong.threshold}=${fmtPct(metrics.standard.thresholds.moderate.ai.recall)}/${fmtPct(metrics.standard.thresholds.strong.ai.recall)} std FPR=${fmtPct(metrics.standard.thresholds.moderate.nonAi.fpr)}/${fmtPct(metrics.standard.thresholds.strong.nonAi.fpr)} | print recall@${metrics.printMode.thresholds.moderate.threshold}/${metrics.printMode.thresholds.strong.threshold}=${fmtPct(metrics.printMode.thresholds.moderate.ai.recall)}/${fmtPct(metrics.printMode.thresholds.strong.ai.recall)} print FPR=${fmtPct(metrics.printMode.thresholds.moderate.nonAi.fpr)}/${fmtPct(metrics.printMode.thresholds.strong.nonAi.fpr)}`,
  );
  console.log(
    `[recapture] printed-real detect=${fmtPct(metrics.recaptureDetection.printedReal.rate)} (${metrics.recaptureDetection.printedReal.flagged}/${metrics.recaptureDetection.printedReal.n}) | hard-real FPR=${fmtPct(metrics.recaptureDetection.hardReal.rate)} (${metrics.recaptureDetection.hardReal.flagged}/${metrics.recaptureDetection.hardReal.n}) | ai-modern FPR=${fmtPct(metrics.recaptureDetection.aiModern.rate)} (${metrics.recaptureDetection.aiModern.flagged}/${metrics.recaptureDetection.aiModern.n})`,
  );
  console.log(`Wrote ${paths.jsonPath}`);
  console.log(`Wrote ${paths.mdPath}`);
  console.log(`Wrote ${paths.htmlPath}`);
}

async function main() {
  if (options.help) {
    printUsage();
    return;
  }
  if (options.selfTest) {
    await runSelfTest(options);
    return;
  }
  await runEvaluation(options);
}

main().catch((error) => {
  console.error(errorMessage(error));
  process.exitCode = 1;
});
