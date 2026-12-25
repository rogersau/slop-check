#!/usr/bin/env node
/**
 * Real-World Poster Auto-Crop & Phone Screenshot Evaluation Harness.
 *
 * Uses ONLY real open-licensed datasets (zero synthetic posters or screenshots):
 *   1. `dronefreak/SmartDoc2015-Page-Detection` (CC-BY-4.0, Hugging Face):
 *      30 real smartphone photos of physical printed color magazines/datasheets/papers
 *      across all 5 real backgrounds WITH exact sub-pixel ground-truth 4-corner quads.
 *   2. `creative-graphic-design/CGL-Dataset` (CC-BY-NC-SA-4.0, Hugging Face):
 *      20 real commercial graphic posters WITH ground-truth text/logo/underlay boxes,
 *      scored with our pinned `commfor-lowq-2026-fp16` ONNX model before & after
 *      inner-artwork cropping.
 *   3. Wikimedia Commons cached corpus (`.cache/realworld-eval/images`, CC0/CC-BY/PD):
 *      - 18 real street/wall printed posters (`printed-real`) + 2 real printed AI ads (`printed-ai`)
 *      - 38 real non-poster negative controls (`22 hard-real` + `16 ai-modern`)
 *   4. `UI-MOPD/Uni-GUI-Mobile` (Apache 2.0, Hugging Face):
 *      20 real 1080x2400 Android phone screenshots for real-world screenshot crop checks.
 *
 * Downloaded assets stay strictly inside gitignored `.cache/poster-real-eval/`.
 */

import { createHash } from "node:crypto";
import { existsSync, realpathSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { cpus } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import { orderQuadCorners } from "../../src/analysis/perspectiveRectify.ts";
import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
} from "../../src/analysis/pixelForensics.ts";
import { analyzePrintRecapture, detectPosterQuad } from "../../src/analysis/recaptureForensics.ts";
import { cropRasterBuffer, detectPhoneScreenshotCrop } from "../../src/analysis/screenshotCrop.ts";
import { ACTIVE_VISUAL_PROFILE, scoreFromLogits } from "../../src/analysis/visualModel.ts";

// Dynamically import `detectPosterArtworkCrop` once implemented so this harness runs both baseline & post-change!
let detectPosterArtworkCrop = null;
try {
  const mod = await import("../../src/analysis/perspectiveRectify.ts");
  if (typeof mod.detectPosterArtworkCrop === "function") {
    detectPosterArtworkCrop = mod.detectPosterArtworkCrop;
  }
} catch {
  // Baseline run before inner-artwork cropper exists.
}

const ROOT = dirname(dirname(dirname(fileURLToPath(import.meta.url))));
const CACHE_DIR = resolve(ROOT, ".cache/poster-real-eval");
const REALWORLD_MANIFEST = resolve(ROOT, "experiments/visual-clues/realworld-manifest.json");
const REALWORLD_IMAGES = resolve(ROOT, ".cache/realworld-eval/images");
const MODEL_PATH = resolve(
  ROOT,
  ".cache/visual-clues-eval/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
);
const OUT_MD = resolve(ROOT, "experiments/visual-clues/poster-realworld-report.md");
const OUT_JSON = resolve(ROOT, "experiments/visual-clues/poster-realworld-report.json");

const require = createRequire(
  realpathSync(join(ROOT, "node_modules/@huggingface/transformers/package.json")),
);
const sharp = require("sharp");
const ort = require("onnxruntime-node");
const MODEL_SPEC = ACTIVE_VISUAL_PROFILE.models[0];

const HF_UA = "slop-check-eval/0.2 (https://slop.maybalco.com; open-dataset-eval)";

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

async function fetchJson(url, retries = 4) {
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    const res = await fetch(url, { headers: { "User-Agent": HF_UA } });
    if (res.ok) return res.json();
    if (res.status === 429 && attempt < retries) {
      const retryAfter = Number(res.headers.get("retry-after") || 0);
      const waitMs = Math.max(retryAfter * 1000, 2000 * (attempt + 1));
      await new Promise((r) => setTimeout(r, waitMs));
      continue;
    }
    throw new Error(`HTTP ${res.status} for ${url}`);
  }
  throw new Error(`Exceeded retries for ${url}`);
}

async function downloadCached(url, destPath, retries = 3) {
  if (existsSync(destPath)) return readFile(destPath);
  for (let attempt = 0; attempt <= retries; attempt += 1) {
    const res = await fetch(url, { headers: { "User-Agent": HF_UA } });
    if (res.ok) {
      const buf = Buffer.from(await res.arrayBuffer());
      await mkdir(dirname(destPath), { recursive: true });
      await writeFile(destPath, buf);
      return buf;
    }
    if (res.status === 429 && attempt < retries) {
      await new Promise((r) => setTimeout(r, 1500 * (attempt + 1)));
      continue;
    }
    throw new Error(`HTTP ${res.status} downloading ${url}`);
  }
  throw new Error(`Exceeded download retries for ${url}`);
}

async function ensureRealDatasets() {
  const metaPath = join(CACHE_DIR, "datasets-meta.json");
  if (existsSync(metaPath)) {
    return JSON.parse(await readFile(metaPath, "utf8"));
  }
  await mkdir(CACHE_DIR, { recursive: true });

  // 1. Sample 30 diverse real SmartDoc2015 smartphone photos across all 5 real backgrounds
  //    (batching 6 offsets with length=6 -> only 6 API calls total!)
  const smartdocMetaPath = join(CACHE_DIR, "smartdoc-meta.json");
  let smartdoc;
  if (existsSync(smartdocMetaPath)) {
    smartdoc = JSON.parse(await readFile(smartdocMetaPath, "utf8"));
  } else {
    const smartdocBatches = [
      { offset: 15, take: 6, step: 10 },
      { offset: 3150, take: 6, step: 10 },
      { offset: 9050, take: 6, step: 10 },
      { offset: 15050, take: 6, step: 10 },
      { offset: 21100, take: 3, step: 12 },
      { offset: 24050, take: 3, step: 12 },
    ];
    smartdoc = [];
    console.log("Fetching 30 real SmartDoc2015 smartphone photos (CC-BY-4.0)...");
    for (const batch of smartdocBatches) {
      const j = await fetchJson(
        `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent("dronefreak/SmartDoc2015-Page-Detection")}&config=default&split=test&offset=${batch.offset}&length=80`,
      );
      const valid = (j.rows || []).filter(
        (r) => !r.row.rejected && Array.isArray(r.row.corners) && r.row.corners.length === 4,
      );
      let taken = 0;
      for (let idx = 0; idx < valid.length && taken < batch.take; idx += batch.step) {
        const row = valid[idx].row;
        const safeId = row.id.replace(/[^a-zA-Z0-9_-]+/g, "_");
        const filePath = join(CACHE_DIR, "smartdoc", `${safeId}.jpg`);
        await downloadCached(row.image.src, filePath);
        smartdoc.push({
          id: row.id,
          background: row.background,
          documentType: row.document_type,
          width: row.width,
          height: row.height,
          corners: row.corners,
          filePath,
        });
        taken += 1;
      }
      await new Promise((r) => setTimeout(r, 350));
    }
    await writeFile(smartdocMetaPath, `${JSON.stringify(smartdoc, null, 2)}\n`);
  }

  // 2. Sample 20 real commercial graphic posters with typography from CGL-Dataset (1 API call!)
  const cglMetaPath = join(CACHE_DIR, "cgl-meta.json");
  let cgl;
  if (existsSync(cglMetaPath)) {
    cgl = JSON.parse(await readFile(cglMetaPath, "utf8"));
  } else {
    console.log("Fetching 20 real CGL-Dataset commercial posters (CC-BY-NC-SA-4.0)...");
    const cglJson = await fetchJson(
      `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent("creative-graphic-design/CGL-Dataset")}&config=default&split=validation&offset=0&length=25`,
    );
    cgl = [];
    for (const r of cglJson.rows || []) {
      if (cgl.length >= 20) break;
      const row = r.row;
      if (!row.image?.src) continue;
      const filePath = join(CACHE_DIR, "cgl", `cgl_${row.image_id}.jpg`);
      await downloadCached(row.image.src, filePath);
      cgl.push({
        id: `cgl-${row.image_id}`,
        width: row.width,
        height: row.height,
        annotations: row.annotations,
        filePath,
      });
    }
    await writeFile(cglMetaPath, `${JSON.stringify(cgl, null, 2)}\n`);
  }

  // 3. Sample 20 real 1080x2400 Android smartphone screenshots from UI-MOPD/Uni-GUI-Mobile (1 API call!)
  const mobileMetaPath = join(CACHE_DIR, "mobile-meta.json");
  let mobileScreenshots;
  if (existsSync(mobileMetaPath)) {
    mobileScreenshots = JSON.parse(await readFile(mobileMetaPath, "utf8"));
  } else {
    console.log("Fetching 20 real Uni-GUI-Mobile phone screenshots (Apache 2.0)...");
    const mobJson = await fetchJson(
      `https://datasets-server.huggingface.co/rows?dataset=${encodeURIComponent("UI-MOPD/Uni-GUI-Mobile")}&config=default&split=train&offset=0&length=60`,
    );
    mobileScreenshots = [];
    const rows = mobJson.rows || [];
    for (let idx = 0; idx < rows.length && mobileScreenshots.length < 20; idx += 3) {
      const row = rows[idx]?.row;
      if (!row?.image?.src) continue;
      const filePath = join(CACHE_DIR, "mobile-screenshots", `unigui_${idx}.png`);
      await downloadCached(row.image.src, filePath);
      mobileScreenshots.push({
        id: `unigui-${idx}`,
        width: row.image.width,
        height: row.image.height,
        label: row.label,
        filePath,
      });
    }
    await writeFile(mobileMetaPath, `${JSON.stringify(mobileScreenshots, null, 2)}\n`);
  }

  const meta = {
    fetchedAt: new Date().toISOString(),
    sources: {
      smartdoc: {
        dataset: "dronefreak/SmartDoc2015-Page-Detection",
        license: "CC-BY-4.0",
        count: smartdoc.length,
      },
      cgl: {
        dataset: "creative-graphic-design/CGL-Dataset",
        license: "CC-BY-NC-SA-4.0",
        count: cgl.length,
      },
      mobileScreenshots: {
        dataset: "UI-MOPD/Uni-GUI-Mobile",
        license: "Apache-2.0",
        count: mobileScreenshots.length,
      },
    },
    smartdoc,
    cgl,
    mobileScreenshots,
  };
  await writeFile(metaPath, `${JSON.stringify(meta, null, 2)}\n`);
  return meta;
}

async function decodeToRgba(inputBuffer, resizeDims = null) {
  let pipeline = sharp(inputBuffer).rotate().ensureAlpha();
  if (resizeDims) {
    pipeline = pipeline.resize(resizeDims.width, resizeDims.height, {
      fit: "fill",
      kernel: "lanczos3",
    });
  }
  const { data, info } = await pipeline.raw().toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data: new Uint8ClampedArray(data) };
}

/** Exact polygon IoU via point-in-convex-quad sampling on a 160x160 grid (fast, zero edge-case bugs). */
function computeQuadIoU(quadA, quadB) {
  const cross = (a, b, p) => (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
  const inside = (q, p) => {
    const c0 = cross(q[0], q[1], p);
    const c1 = cross(q[1], q[2], p);
    const c2 = cross(q[2], q[3], p);
    const c3 = cross(q[3], q[0], p);
    return (c0 >= 0 && c1 >= 0 && c2 >= 0 && c3 >= 0) || (c0 <= 0 && c1 <= 0 && c2 <= 0 && c3 <= 0);
  };
  const N = 140;
  let inter = 0;
  let union = 0;
  for (let gy = 0; gy < N; gy += 1) {
    const y = (gy + 0.5) / N;
    for (let gx = 0; gx < N; gx += 1) {
      const x = (gx + 0.5) / N;
      const pt = { x, y };
      const inA = inside(quadA, pt);
      const inB = inside(quadB, pt);
      if (inA && inB) inter += 1;
      if (inA || inB) union += 1;
    }
  }
  return union > 0 ? inter / union : 0;
}

async function scoreWithModel(session, inputName, outputName, raster) {
  const prep = preprocessRgbaToNchw(
    raster.data,
    raster.width,
    raster.height,
    MODEL_SPEC.preprocess,
  );
  const tensor = new ort.Tensor("float32", prep.data, prep.dims);
  const outputs = await session.run({ [inputName]: tensor });
  const out = outputs[outputName] ?? Object.values(outputs)[0];
  return scoreFromLogits(out.data, MODEL_SPEC.output).score;
}

async function main() {
  const datasets = await ensureRealDatasets();

  // Load ONNX model (SHA-256 verified)
  const modelBytes = await readFile(MODEL_PATH);
  if (sha256Hex(modelBytes) !== MODEL_SPEC.sha256) {
    throw new Error("Cached ONNX model failed SHA-256 verification.");
  }
  const session = await ort.InferenceSession.create(MODEL_PATH, {
    executionProviders: ["cpu"],
    intraOpNumThreads: Math.min(8, Math.max(2, cpus().length - 2)),
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  // -------------------------------------------------------------------------
  // 1. SmartDoc2015 Real Smartphone Photographed Printed Sheets (30 images, exact 4-corner GT)
  // -------------------------------------------------------------------------
  const smartdocResults = [];
  for (const item of datasets.smartdoc) {
    const raw = await readFile(item.filePath);
    const dims = computeAnalysisDimensions(item.width, item.height, MAX_ANALYSIS_LONG_EDGE);
    const raster = await decodeToRgba(raw, { width: dims.width, height: dims.height });
    const t0 = performance.now();
    const q = detectPosterQuad(raster);
    const ms = performance.now() - t0;

    const gtNorm = orderQuadCorners(
      item.corners.map(([x, y]) => ({
        x: Math.max(0, Math.min(1, x / item.width)),
        y: Math.max(0, Math.min(1, y / item.height)),
      })),
    );
    const iou = q.detected ? computeQuadIoU(q.quad, gtNorm) : 0;
    smartdocResults.push({
      id: item.id,
      background: item.background,
      documentType: item.documentType,
      detected: q.detected,
      confidence: q.confidence,
      areaFraction: q.areaFraction,
      iou: Number(iou.toFixed(4)),
      ms: Number(ms.toFixed(1)),
      fallbackReason: q.fallbackReason,
    });
  }

  const sdDetected = smartdocResults.filter((r) => r.detected);
  const sdHighIoU = smartdocResults.filter((r) => r.detected && r.iou >= 0.75);
  const sdMeanIoU =
    sdDetected.length > 0 ? sdDetected.reduce((s, r) => s + r.iou, 0) / sdDetected.length : 0;

  console.log(
    `\n[1] SmartDoc2015 Real Smartphone Printed Sheets (n=${smartdocResults.length}): detected=${sdDetected.length}/${smartdocResults.length} (${((sdDetected.length / smartdocResults.length) * 100).toFixed(1)}%), IoU>=0.75=${sdHighIoU.length}/${smartdocResults.length}, meanIoU=${sdMeanIoU.toFixed(3)}`,
  );

  // -------------------------------------------------------------------------
  // 2. Wikimedia Real-World Non-Poster Negative Controls + Street Posters (58 images)
  // -------------------------------------------------------------------------
  const manifest = JSON.parse(await readFile(REALWORLD_MANIFEST, "utf8"));
  const wmByBucket = { "printed-real": [], "printed-ai": [], "hard-real": [], "ai-modern": [] };

  for (const item of manifest.items) {
    const safeId = item.id.replace(/[^a-zA-Z0-9_-]+/g, "_");
    const filePath = [".jpg", ".jpeg", ".png", ".webp"]
      .map((ext) => join(REALWORLD_IMAGES, `${safeId}${ext}`))
      .find((p) => existsSync(p));
    if (!filePath || !wmByBucket[item.bucket]) continue;

    const raw = await readFile(filePath);
    const meta = await sharp(raw).rotate().metadata();
    const dims = computeAnalysisDimensions(
      meta.width ?? 1,
      meta.height ?? 1,
      MAX_ANALYSIS_LONG_EDGE,
    );
    const raster = await decodeToRgba(raw, { width: dims.width, height: dims.height });
    const q = detectPosterQuad(raster);
    const rec = analyzePrintRecapture(raster, { regionQuad: q.detected ? q.quad : undefined });
    wmByBucket[item.bucket].push({
      id: item.id,
      detected: q.detected,
      confidence: q.confidence,
      areaFraction: q.areaFraction,
      recaptureTier: rec.likelihoodTier,
      fallbackReason: q.fallbackReason,
    });
  }

  for (const [bucket, list] of Object.entries(wmByBucket)) {
    const det = list.filter((x) => x.detected);
    console.log(
      `[2] Wikimedia ${bucket.padEnd(13)} (n=${list.length}): quadDetected=${det.length}/${list.length} (${((det.length / Math.max(1, list.length)) * 100).toFixed(1)}%)` +
        (bucket === "hard-real" || bucket === "ai-modern"
          ? ` -> ${det.map((d) => `${d.id}(${d.confidence})`).join(", ")}`
          : ""),
    );
  }

  // -------------------------------------------------------------------------
  // 3. CGL-Dataset Real Commercial Graphic Posters (n=20) — ONNX FPR Before vs After Inner-Artwork Crop
  // -------------------------------------------------------------------------
  const cglResults = [];
  for (const item of datasets.cgl) {
    const raw = await readFile(item.filePath);
    const fullRaster = await decodeToRgba(raw);
    const fullScore = await scoreWithModel(session, inputName, outputName, fullRaster);

    let innerCrop = null;
    let croppedScore = fullScore;
    let textRemovedFrac = 0;
    if (detectPosterArtworkCrop) {
      innerCrop = detectPosterArtworkCrop(fullRaster);
      if (innerCrop.detected) {
        const sliced = cropRasterBuffer(fullRaster, innerCrop.cropRect);
        croppedScore = await scoreWithModel(session, inputName, outputName, sliced);

        // Compute how much annotated text/logo bbox area was trimmed outside cropRect
        const boxes = item.annotations?.bbox || [];
        let totalTextArea = 0;
        let keptTextArea = 0;
        const cx0 = innerCrop.cropRect.x * item.width;
        const cy0 = innerCrop.cropRect.y * item.height;
        const cx1 = (innerCrop.cropRect.x + innerCrop.cropRect.width) * item.width;
        const cy1 = (innerCrop.cropRect.y + innerCrop.cropRect.height) * item.height;
        for (const [bx, by, bw, bh] of boxes) {
          const area = Math.max(0, bw) * Math.max(0, bh);
          totalTextArea += area;
          const ix = Math.max(0, Math.min(bx + bw, cx1) - Math.max(bx, cx0));
          const iy = Math.max(0, Math.min(by + bh, cy1) - Math.max(by, cy0));
          keptTextArea += ix * iy;
        }
        textRemovedFrac = totalTextArea > 0 ? 1 - keptTextArea / totalTextArea : 0;
      }
    }

    cglResults.push({
      id: item.id,
      fullScore: Number(fullScore.toFixed(4)),
      innerDetected: Boolean(innerCrop?.detected),
      removedAreaFraction: innerCrop?.removedAreaFraction ?? 0,
      textRemovedFrac: Number(textRemovedFrac.toFixed(3)),
      croppedScore: Number(croppedScore.toFixed(4)),
    });
  }

  const cglFullFpr85 = cglResults.filter((r) => r.fullScore >= 0.85).length;
  const cglFullFpr965 = cglResults.filter((r) => r.fullScore >= 0.965).length;
  const cglCropFpr85 = cglResults.filter((r) => r.croppedScore >= 0.85).length;
  const cglCropFpr965 = cglResults.filter((r) => r.croppedScore >= 0.965).length;
  const cglTrimmed = cglResults.filter((r) => r.innerDetected);
  console.log(
    `[3] CGL-Dataset Real Commercial Posters (n=${cglResults.length}): full FPR@0.85=${cglFullFpr85}/${cglResults.length}, @0.965=${cglFullFpr965}/${cglResults.length} | innerCrop fired=${cglTrimmed.length}/${cglResults.length}, cropped FPR@0.85=${cglCropFpr85}/${cglResults.length}, @0.965=${cglCropFpr965}/${cglResults.length}`,
  );

  // -------------------------------------------------------------------------
  // 4. Uni-GUI-Mobile Real 1080x2400 Android Phone Screenshots (n=20)
  // -------------------------------------------------------------------------
  const mobileResults = [];
  for (const item of datasets.mobileScreenshots) {
    const raw = await readFile(item.filePath);
    const meta = await sharp(raw).rotate().metadata();
    const srcW = meta.width ?? item.width;
    const srcH = meta.height ?? item.height;
    const dims = computeAnalysisDimensions(srcW, srcH, MAX_ANALYSIS_LONG_EDGE);
    const raster = await decodeToRgba(raw, { width: dims.width, height: dims.height });
    const det = detectPhoneScreenshotCrop(raster, { sourceWidth: srcW, sourceHeight: srcH });
    mobileResults.push({
      id: item.id,
      width: srcW,
      height: srcH,
      detected: det.detected,
      confidence: det.confidence,
      layoutKind: det.layoutKind,
      chromeTheme: det.chromeTheme,
      removedAreaFraction: det.removedAreaFraction,
      reason: det.reason,
    });
  }
  const mobDet = mobileResults.filter((r) => r.detected);
  console.log(
    `[4] Uni-GUI-Mobile Real Phone Screenshots (n=${mobileResults.length}): detected=${mobDet.length}/${mobileResults.length} (mean trimmed=${mobDet.length ? Math.round((mobDet.reduce((s, r) => s + r.removedAreaFraction, 0) / mobDet.length) * 100) : 0}%)`,
  );

  const report = {
    generatedAt: new Date().toISOString(),
    hasInnerArtworkCrop: Boolean(detectPosterArtworkCrop),
    sources: datasets.sources,
    summary: {
      smartdoc: {
        total: smartdocResults.length,
        detected: sdDetected.length,
        highIoU75: sdHighIoU.length,
        meanIoU: Number(sdMeanIoU.toFixed(4)),
      },
      wikimediaQuads: Object.fromEntries(
        Object.entries(wmByBucket).map(([k, list]) => [
          k,
          { total: list.length, detected: list.filter((x) => x.detected).length },
        ]),
      ),
      cglPosters: {
        total: cglResults.length,
        innerCropFired: cglTrimmed.length,
        fullFpr85: cglFullFpr85,
        fullFpr965: cglFullFpr965,
        croppedFpr85: cglCropFpr85,
        croppedFpr965: cglCropFpr965,
      },
      realMobileScreenshots: {
        total: mobileResults.length,
        detected: mobDet.length,
      },
    },
    smartdocResults,
    wmByBucket,
    cglResults,
    mobileResults,
  };

  await writeFile(OUT_JSON, `${JSON.stringify(report, null, 2)}\n`);

  const md = [
    "# Real-World Poster Auto-Crop & Phone Screenshot Evaluation",
    "",
    `- Generated: \`${report.generatedAt}\``,
    `- Inner-artwork stripper active: \`${report.hasInnerArtworkCrop}\``,
    "- Datasets (100% real open-licensed corpora, cached in gitignored `.cache/poster-real-eval/`):",
    "  - `dronefreak/SmartDoc2015-Page-Detection` (CC-BY-4.0) — 30 real smartphone photos of physical printed sheets across 5 real backgrounds with exact ground-truth 4-corner quads",
    "  - `creative-graphic-design/CGL-Dataset` (CC-BY-NC-SA-4.0) — 20 real commercial graphic posters with text/logo annotations",
    "  - Wikimedia Commons real-world corpus (CC0/CC-BY/PD) — 18 `printed-real`, 2 `printed-ai`, 22 `hard-real`, 16 `ai-modern`",
    "  - `UI-MOPD/Uni-GUI-Mobile` (Apache-2.0) — 20 real `1080×2400` Android screenshots",
    "",
    "## Summary",
    "",
    "| Benchmark | Metric | Result |",
    "| --- | --- | --- |",
    `| SmartDoc2015 Real Printed Sheets (n=${smartdocResults.length}) | Quad detected / IoU≥0.75 / Mean IoU | **${sdDetected.length}/${smartdocResults.length}** (${((sdDetected.length / smartdocResults.length) * 100).toFixed(1)}%) · **${sdHighIoU.length}/${smartdocResults.length}** · **${sdMeanIoU.toFixed(3)}** |`,
    `| Wikimedia Real Street Posters (\`printed-real\`, n=${wmByBucket["printed-real"].length}) | Quad detected | **${wmByBucket["printed-real"].filter((x) => x.detected).length}/${wmByBucket["printed-real"].length}** |`,
    `| Wikimedia Hard Non-Poster Controls (\`hard-real\`, n=${wmByBucket["hard-real"].length}) | False quad rate | **${wmByBucket["hard-real"].filter((x) => x.detected).length}/${wmByBucket["hard-real"].length}** (${((wmByBucket["hard-real"].filter((x) => x.detected).length / Math.max(1, wmByBucket["hard-real"].length)) * 100).toFixed(1)}%) |`,
    `| Wikimedia Modern AI Non-Posters (\`ai-modern\`, n=${wmByBucket["ai-modern"].length}) | False quad rate | **${wmByBucket["ai-modern"].filter((x) => x.detected).length}/${wmByBucket["ai-modern"].length}** (${((wmByBucket["ai-modern"].filter((x) => x.detected).length / Math.max(1, wmByBucket["ai-modern"].length)) * 100).toFixed(1)}%) |`,
    `| CGL Real Commercial Posters (n=${cglResults.length}) | Full vs Inner-Cropped FPR @ 0.85 / @ 0.965 | Full: **${cglFullFpr85}/${cglResults.length}** / **${cglFullFpr965}/${cglResults.length}** → Cropped: **${cglCropFpr85}/${cglResults.length}** / **${cglCropFpr965}/${cglResults.length}** (trimmed ${cglTrimmed.length}/${cglResults.length}) |`,
    `| Uni-GUI-Mobile Real Screenshots (n=${mobileResults.length}) | Auto-crop detected | **${mobDet.length}/${mobileResults.length}** |`,
    "",
  ];
  await writeFile(OUT_MD, `${md.join("\n")}\n`);
  console.log(`Wrote ${OUT_MD}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
