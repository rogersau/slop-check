#!/usr/bin/env node
/**
 * Empirical Phone Screenshot Auto-Crop Benchmark (Offline / Local Cached Corpus).
 *
 * Tests `detectPhoneScreenshotCrop` + `cropRasterBuffer` + `commfor-lowq-2026-fp16`
 * across:
 *   1. All cached real-world non-screenshot images (negative-control FP audit)
 *   2. 6 realistic phone screenshot archetypes (Instagram Light PNG, Instagram Dark
 *      JPEG Q80, X/Twitter Dim rounded card with left gutter JPEG Q80, Reddit Mixed
 *      Android bars JPEG Q80, Black Letterbox JPEG Q80, TikTok top/bottom bars JPEG Q80)
 *      comparing Uncropped Screenshot vs Auto-Cropped Screenshot vs Clean Original.
 *
 * Strictly uses local cached images and the pinned SHA-256 verified ONNX model.
 */

import { createHash } from "node:crypto";
import { existsSync, realpathSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { cpus } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
} from "../../src/analysis/pixelForensics.ts";
import { cropRasterBuffer, detectPhoneScreenshotCrop } from "../../src/analysis/screenshotCrop.ts";
import { ACTIVE_VISUAL_PROFILE, scoreFromLogits } from "../../src/analysis/visualModel.ts";

const ROOT = dirname(dirname(dirname(fileURLToPath(import.meta.url))));
const MANIFEST_PATH = resolve(ROOT, "experiments/visual-clues/realworld-manifest.json");
const CACHE_IMAGES_DIR = resolve(ROOT, ".cache/realworld-eval/images");
const MODEL_PATH = resolve(
  ROOT,
  ".cache/visual-clues-eval/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
);
const OUT_REPORT_MD = resolve(ROOT, "experiments/visual-clues/screenshot-crop-report.md");
const OUT_REPORT_JSON = resolve(ROOT, "experiments/visual-clues/screenshot-crop-report.json");

const require = createRequire(
  realpathSync(join(ROOT, "node_modules/@huggingface/transformers/package.json")),
);
const sharp = require("sharp");
const ort = require("onnxruntime-node");

const MODEL_SPEC = ACTIVE_VISUAL_PROFILE.models[0];

function sha256Hex(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function fillRect(buf, x0, y0, w, h, color) {
  const rx0 = Math.max(0, Math.floor(x0));
  const ry0 = Math.max(0, Math.floor(y0));
  const rx1 = Math.min(buf.width, Math.ceil(x0 + w));
  const ry1 = Math.min(buf.height, Math.ceil(y0 + h));
  for (let y = ry0; y < ry1; y += 1) {
    const row = y * buf.width;
    for (let x = rx0; x < rx1; x += 1) {
      const p = (row + x) * 4;
      buf.data[p] = color[0];
      buf.data[p + 1] = color[1];
      buf.data[p + 2] = color[2];
      buf.data[p + 3] = 255;
    }
  }
}

function drawUiTextLine(buf, xStart, yStart, xEnd, glyphH, ink) {
  let x = Math.floor(xStart);
  let word = 0;
  while (x + 6 < xEnd) {
    const wordLen = 22 + ((word * 17) % 44);
    for (let gx = x; gx < Math.min(xEnd, x + wordLen); gx += 8) {
      fillRect(buf, gx, yStart, 5, glyphH, ink);
    }
    x += wordLen + 14;
    word += 1;
  }
}

function drawStatusBar(buf, ink) {
  const y = Math.round(buf.height * 0.017);
  const h = Math.max(8, Math.round(buf.height * 0.01));
  drawUiTextLine(buf, buf.width * 0.07, y, buf.width * 0.22, h, ink);
  drawUiTextLine(buf, buf.width * 0.74, y, buf.width * 0.93, h, ink);
}

function drawHomeIndicator(buf, ink) {
  const w = Math.round(buf.width * 0.34);
  const x = Math.round((buf.width - w) / 2);
  const y = Math.round(buf.height * 0.98);
  fillRect(buf, x, y, w, Math.max(6, Math.round(buf.height * 0.004)), ink);
}

function blitImage(canvas, img, dx0, dy0, roundedRadius = 0) {
  const r = roundedRadius;
  for (let y = 0; y < img.height; y += 1) {
    const cy = dy0 + y;
    if (cy < 0 || cy >= canvas.height) continue;
    for (let x = 0; x < img.width; x += 1) {
      const cx = dx0 + x;
      if (cx < 0 || cx >= canvas.width) continue;
      if (r > 0) {
        const rx = x < r ? r - x : x >= img.width - r ? x - (img.width - r - 1) : 0;
        const ry = y < r ? r - y : y >= img.height - r ? y - (img.height - r - 1) : 0;
        if (rx > 0 && ry > 0 && rx * rx + ry * ry > r * r) continue;
      }
      const sp = (y * img.width + x) * 4;
      const dp = (cy * canvas.width + cx) * 4;
      canvas.data[dp] = img.data[sp];
      canvas.data[dp + 1] = img.data[sp + 1];
      canvas.data[dp + 2] = img.data[sp + 2];
      canvas.data[dp + 3] = 255;
    }
  }
}

async function decodeToRgba(inputBuffer, resizeDims = null) {
  let pipeline = sharp(inputBuffer).rotate().ensureAlpha();
  if (resizeDims) {
    pipeline = pipeline.resize(resizeDims.width, resizeDims.height, {
      fit: resizeDims.fit ?? "fill",
      kernel: "lanczos3",
    });
  }
  const { data, info } = await pipeline.raw().toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data: new Uint8ClampedArray(data) };
}

async function encodeAndDecode(rgbaBuf, format = "jpeg", quality = 80) {
  const s = sharp(Buffer.from(rgbaBuf.data), {
    raw: { width: rgbaBuf.width, height: rgbaBuf.height, channels: 4 },
  });
  const encoded =
    format === "png"
      ? await s.png({ compressionLevel: 6 }).toBuffer()
      : await s.jpeg({ quality, chromaSubsampling: "4:2:0" }).toBuffer();
  return decodeToRgba(encoded);
}

function makeCanvas(width, height, bg) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const p = i * 4;
    data[p] = bg[0];
    data[p + 1] = bg[1];
    data[p + 2] = bg[2];
    data[p + 3] = 255;
  }
  return { width, height, data };
}

async function renderScreenshotArchetype(origBytes, archetype) {
  // Use realistic phone screen resolution 900x1950 (9:19.5) for fast sharp + ONNX throughput
  const W = 900;
  const H = 1950;
  let canvas;
  let gt;
  let format = "jpeg";

  if (archetype === "ig-light-png" || archetype === "ig-dark-jpg80") {
    const isDark = archetype === "ig-dark-jpg80";
    format = isDark ? "jpeg" : "png";
    const bg = isDark ? [0, 0, 0] : [255, 255, 255];
    const ink = isDark ? [242, 242, 242] : [26, 26, 28];
    const pill = isDark ? [38, 38, 38] : [239, 239, 239];
    canvas = makeCanvas(W, H, bg);

    drawStatusBar(canvas, ink);
    // IG Author header
    fillRect(canvas, 32, 168, 64, 64, [214, 78, 122]);
    drawUiTextLine(canvas, 118, 190, 440, 18, ink);
    fillRect(canvas, 0, 254, W, 2, isDark ? [40, 40, 40] : [232, 232, 232]);

    // 4:5 post placed off-center high (y=258..1338)
    const imgW = W;
    const imgH = 1080;
    const imgY = 258;
    const embedded = await decodeToRgba(origBytes, { width: imgW, height: imgH, fit: "cover" });
    blitImage(canvas, embedded, 0, imgY);

    // Action bar, likes, multi-line captions, comment pill, nav bar
    drawUiTextLine(canvas, 32, 1370, 320, 26, ink);
    drawUiTextLine(canvas, 32, 1430, 760, 20, ink);
    drawUiTextLine(canvas, 32, 1474, 620, 20, ink);
    fillRect(canvas, 32, 1550, W - 64, 68, pill);
    drawUiTextLine(canvas, 48, 1800, W - 48, 30, ink);
    drawHomeIndicator(canvas, ink);

    gt = { x: 0, y: imgY / H, width: 1, height: imgH / H };
  } else if (archetype === "x-dim-card-jpg80") {
    const bg = [21, 32, 43];
    const ink = [231, 233, 234];
    canvas = makeCanvas(W, H, bg);

    drawStatusBar(canvas, ink);
    fillRect(canvas, 32, 160, 82, 82, [68, 142, 224]);
    drawUiTextLine(canvas, 138, 170, 520, 20, ink);
    drawUiTextLine(canvas, 138, 224, 830, 20, ink);
    drawUiTextLine(canvas, 138, 268, 780, 20, ink);
    drawUiTextLine(canvas, 138, 312, 580, 20, ink);
    // Vertical thread connector line in left gutter
    fillRect(canvas, 71, 260, 4, 1080, [56, 74, 90]);

    // Indented rounded card (x=138..862, y=366..1030)
    const cardX = 138;
    const cardY = 366;
    const cardW = 724;
    const cardH = 664;
    const embedded = await decodeToRgba(origBytes, { width: cardW, height: cardH, fit: "cover" });
    blitImage(canvas, embedded, cardX, cardY, 22);

    drawUiTextLine(canvas, 138, 1076, 820, 22, [136, 153, 166]);
    fillRect(canvas, 0, 1140, W, 2, [56, 68, 77]);
    drawUiTextLine(canvas, 138, 1200, 780, 20, ink);
    drawUiTextLine(canvas, 138, 1254, 680, 20, ink);
    drawUiTextLine(canvas, 138, 1420, 800, 20, ink);
    drawHomeIndicator(canvas, ink);

    gt = { x: cardX / W, y: cardY / H, width: cardW / W, height: cardH / H };
  } else if (archetype === "reddit-mixed-jpg80") {
    canvas = makeCanvas(W, H, [255, 255, 255]);
    fillRect(canvas, 0, 0, W, 88, [0, 0, 0]);
    drawStatusBar(canvas, [242, 242, 242]);
    fillRect(canvas, 0, H - 110, W, 110, [0, 0, 0]);
    drawUiTextLine(canvas, 160, H - 72, W - 160, 22, [222, 222, 222]);

    drawUiTextLine(canvas, 32, 128, 460, 20, [52, 52, 52]);
    drawUiTextLine(canvas, 32, 180, 820, 24, [18, 18, 18]);
    drawUiTextLine(canvas, 32, 226, 660, 24, [18, 18, 18]);

    const cardX = 20;
    const cardY = 290;
    const cardW = W - 40;
    const cardH = 1020;
    const embedded = await decodeToRgba(origBytes, { width: cardW, height: cardH, fit: "cover" });
    blitImage(canvas, embedded, cardX, cardY, 16);

    drawUiTextLine(canvas, 32, 1350, 700, 24, [96, 96, 96]);
    drawUiTextLine(canvas, 32, 1430, 820, 20, [30, 30, 30]);
    drawUiTextLine(canvas, 32, 1480, 720, 20, [30, 30, 30]);

    gt = { x: cardX / W, y: cardY / H, width: cardW / W, height: cardH / H };
  } else if (archetype === "letterbox-black-jpg80") {
    canvas = makeCanvas(W, H, [0, 0, 0]);
    drawStatusBar(canvas, [235, 235, 235]);
    const imgW = W;
    const imgH = 520; // ~16:9 landscape photo in fullscreen viewer
    const imgY = Math.round((H - imgH) / 2);
    const embedded = await decodeToRgba(origBytes, { width: imgW, height: imgH, fit: "cover" });
    blitImage(canvas, embedded, 0, imgY);
    drawHomeIndicator(canvas, [235, 235, 235]);

    gt = { x: 0, y: imgY / H, width: 1, height: imgH / H };
  } else if (archetype === "tiktok-bars-jpg80") {
    canvas = makeCanvas(W, H, [0, 0, 0]);
    drawStatusBar(canvas, [240, 240, 240]);
    const topBar = 94;
    const botBar = 210;
    const imgH = H - topBar - botBar;
    const embedded = await decodeToRgba(origBytes, { width: W, height: imgH, fit: "cover" });
    blitImage(canvas, embedded, 0, topBar);
    drawUiTextLine(canvas, 50, H - 150, W - 50, 28, [235, 235, 235]);
    drawHomeIndicator(canvas, [240, 240, 240]);

    gt = { x: 0, y: topBar / H, width: 1, height: imgH / H };
  } else {
    throw new Error(`Unknown archetype: ${archetype}`);
  }

  const decoded = await encodeAndDecode(canvas, format, 80);
  return { raster: decoded, gt, format };
}

function computeIoU(a, b) {
  const ix0 = Math.max(a.x, b.x);
  const iy0 = Math.max(a.y, b.y);
  const ix1 = Math.min(a.x + a.width, b.x + b.width);
  const iy1 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

function computeRocAuc(posScores, negScores) {
  if (posScores.length === 0 || negScores.length === 0) return null;
  let wins = 0;
  for (const p of posScores) {
    for (const n of negScores) {
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  return wins / (posScores.length * negScores.length);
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
  if (!existsSync(MODEL_PATH)) {
    throw new Error(`Pinned ONNX model missing at ${MODEL_PATH}`);
  }
  const modelBytes = await readFile(MODEL_PATH);
  if (sha256Hex(modelBytes) !== MODEL_SPEC.sha256) {
    throw new Error("Cached ONNX model failed SHA-256 verification.");
  }

  const manifest = JSON.parse(await readFile(MANIFEST_PATH, "utf8"));
  const cachedItems = [];
  for (const item of manifest.items) {
    const safeId = item.id.replace(/[^a-zA-Z0-9_-]+/g, "_");
    const candidates = [".jpg", ".jpeg", ".png", ".webp"].map((ext) =>
      join(CACHE_IMAGES_DIR, `${safeId}${ext}`),
    );
    const filePath = candidates.find((p) => existsSync(p));
    if (filePath) {
      cachedItems.push({ ...item, filePath });
    }
  }
  console.log(`Found ${cachedItems.length} cached real-world images.`);

  // -------------------------------------------------------------------------
  // Part 1: Negative-Control False Positive Audit on ALL cached non-screenshots
  // -------------------------------------------------------------------------
  const negControlResults = [];
  for (const item of cachedItems) {
    const raw = await readFile(item.filePath);
    const meta = await sharp(raw).rotate().metadata();
    const srcW = meta.width ?? 1;
    const srcH = meta.height ?? 1;
    const dims = computeAnalysisDimensions(srcW, srcH, MAX_ANALYSIS_LONG_EDGE);
    const analysisRaster = await decodeToRgba(raw, { width: dims.width, height: dims.height });
    const t0 = performance.now();
    const det = detectPhoneScreenshotCrop(analysisRaster, {
      sourceWidth: srcW,
      sourceHeight: srcH,
    });
    const ms = performance.now() - t0;
    negControlResults.push({
      id: item.id,
      bucket: item.bucket,
      width: srcW,
      height: srcH,
      aspect: Number((srcH / srcW).toFixed(3)),
      detected: det.detected,
      confidence: det.confidence,
      layoutKind: det.layoutKind,
      reason: det.reason,
      removedAreaFraction: det.removedAreaFraction,
      ms: Number(ms.toFixed(2)),
    });
  }

  const negFps = negControlResults.filter((r) => r.detected);
  console.log(
    `Part 1 Negative Controls: ${negFps.length}/${negControlResults.length} false positives (${((negFps.length / Math.max(1, negControlResults.length)) * 100).toFixed(1)}%).`,
  );
  for (const fp of negFps) {
    console.log(
      `  FP: ${fp.id} (${fp.bucket}, ${fp.width}x${fp.height}, conf=${fp.confidence}, layout=${fp.layoutKind})`,
    );
  }

  // -------------------------------------------------------------------------
  // Part 2: Real ONNX Benchmark on Phone Screenshots (Before vs After Auto-Crop)
  // -------------------------------------------------------------------------
  const session = await ort.InferenceSession.create(MODEL_PATH, {
    executionProviders: ["cpu"],
    intraOpNumThreads: Math.min(8, Math.max(2, cpus().length - 2)),
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  // Select 10 modern AI images + 10 non-AI real photos (excluding paintings/illustrations for clean photo baseline)
  const aiSubset = cachedItems.filter((i) => i.bucket === "ai-modern").slice(0, 10);
  const realSubset = cachedItems
    .filter(
      (i) => i.bucket === "hard-real" && !/(met-|illustrated-avatar|plaid-homespun)/.test(i.id),
    )
    .slice(0, 10);
  const evalItems = [...aiSubset, ...realSubset];

  const archetypes = [
    "ig-light-png",
    "ig-dark-jpg80",
    "x-dim-card-jpg80",
    "reddit-mixed-jpg80",
    "letterbox-black-jpg80",
    "tiktok-bars-jpg80",
  ];

  // Score clean originals first
  const origScores = new Map();
  for (const item of evalItems) {
    const raw = await readFile(item.filePath);
    const raster = await decodeToRgba(raw);
    const score = await scoreWithModel(session, inputName, outputName, raster);
    origScores.set(item.id, score);
  }

  const archetypeSummaries = {};
  const allRows = [];

  for (const arch of archetypes) {
    const rows = [];
    for (const item of evalItems) {
      const raw = await readFile(item.filePath);
      const { raster, gt } = await renderScreenshotArchetype(raw, arch);
      const dims = computeAnalysisDimensions(raster.width, raster.height, MAX_ANALYSIS_LONG_EDGE);
      const analysisRaster = await decodeToRgba(
        await sharp(Buffer.from(raster.data), {
          raw: { width: raster.width, height: raster.height, channels: 4 },
        })
          .png({ compressionLevel: 1 })
          .toBuffer(),
        { width: dims.width, height: dims.height },
      );

      const t0 = performance.now();
      const det = detectPhoneScreenshotCrop(analysisRaster, {
        sourceWidth: raster.width,
        sourceHeight: raster.height,
      });
      const detectMs = performance.now() - t0;

      const iou = det.detected ? computeIoU(det.cropRect, gt) : 0;
      const uncroppedScore = await scoreWithModel(session, inputName, outputName, raster);
      let croppedScore = uncroppedScore;
      if (det.detected) {
        const cropped = cropRasterBuffer(raster, det.cropRect);
        croppedScore = await scoreWithModel(session, inputName, outputName, cropped);
      }

      const row = {
        archetype: arch,
        id: item.id,
        label: item.bucket === "ai-modern" ? "ai" : "real",
        origScore: Number(origScores.get(item.id).toFixed(4)),
        uncroppedScore: Number(uncroppedScore.toFixed(4)),
        croppedScore: Number(croppedScore.toFixed(4)),
        detected: det.detected,
        confidence: det.confidence,
        layoutKind: det.layoutKind,
        iou: Number(iou.toFixed(4)),
        detectMs: Number(detectMs.toFixed(2)),
      };
      rows.push(row);
      allRows.push(row);
    }

    const aiRows = rows.filter((r) => r.label === "ai");
    const realRows = rows.filter((r) => r.label === "real");
    const detectedRows = rows.filter((r) => r.detected);
    const meanIoU =
      detectedRows.length > 0
        ? detectedRows.reduce((s, r) => s + r.iou, 0) / detectedRows.length
        : 0;
    const meanMs = rows.reduce((s, r) => s + r.detectMs, 0) / rows.length;

    const summary = {
      total: rows.length,
      detectedCount: detectedRows.length,
      detectionRate: Number((detectedRows.length / rows.length).toFixed(4)),
      meanIoU: Number(meanIoU.toFixed(4)),
      meanDetectMs: Number(meanMs.toFixed(2)),
      uncropped: {
        rocAuc: Number(
          computeRocAuc(
            aiRows.map((r) => r.uncroppedScore),
            realRows.map((r) => r.uncroppedScore),
          ).toFixed(4),
        ),
        aiRecall78: Number(
          (aiRows.filter((r) => r.uncroppedScore >= 0.78).length / aiRows.length).toFixed(4),
        ),
        aiRecall85: Number(
          (aiRows.filter((r) => r.uncroppedScore >= 0.85).length / aiRows.length).toFixed(4),
        ),
        realFpr78: Number(
          (realRows.filter((r) => r.uncroppedScore >= 0.78).length / realRows.length).toFixed(4),
        ),
        realFpr85: Number(
          (realRows.filter((r) => r.uncroppedScore >= 0.85).length / realRows.length).toFixed(4),
        ),
      },
      autoCropped: {
        rocAuc: Number(
          computeRocAuc(
            aiRows.map((r) => r.croppedScore),
            realRows.map((r) => r.croppedScore),
          ).toFixed(4),
        ),
        aiRecall78: Number(
          (aiRows.filter((r) => r.croppedScore >= 0.78).length / aiRows.length).toFixed(4),
        ),
        aiRecall85: Number(
          (aiRows.filter((r) => r.croppedScore >= 0.85).length / aiRows.length).toFixed(4),
        ),
        realFpr78: Number(
          (realRows.filter((r) => r.croppedScore >= 0.78).length / realRows.length).toFixed(4),
        ),
        realFpr85: Number(
          (realRows.filter((r) => r.croppedScore >= 0.85).length / realRows.length).toFixed(4),
        ),
      },
    };
    archetypeSummaries[arch] = summary;
    console.log(
      `${arch.padEnd(22)} | det=${summary.detectedCount}/${summary.total} IoU=${summary.meanIoU.toFixed(3)} ${summary.meanDetectMs.toFixed(1)}ms | Uncropped AUC=${summary.uncropped.rocAuc.toFixed(3)} R@85=${(summary.uncropped.aiRecall85 * 100).toFixed(0)}% FPR@85=${(summary.uncropped.realFpr85 * 100).toFixed(0)}% | Cropped AUC=${summary.autoCropped.rocAuc.toFixed(3)} R@85=${(summary.autoCropped.aiRecall85 * 100).toFixed(0)}% FPR@85=${(summary.autoCropped.realFpr85 * 100).toFixed(0)}%`,
    );
  }

  // Overall aggregate across all 120 screenshot tests
  const allAi = allRows.filter((r) => r.label === "ai");
  const allReal = allRows.filter((r) => r.label === "real");
  const allDetected = allRows.filter((r) => r.detected);
  const overall = {
    screenshotTotal: allRows.length,
    detectedCount: allDetected.length,
    detectionRate: Number((allDetected.length / allRows.length).toFixed(4)),
    meanIoU: Number(
      (allDetected.reduce((s, r) => s + r.iou, 0) / Math.max(1, allDetected.length)).toFixed(4),
    ),
    negControlTotal: negControlResults.length,
    negControlFalsePositives: negFps.length,
    uncropped: {
      rocAuc: Number(
        computeRocAuc(
          allAi.map((r) => r.uncroppedScore),
          allReal.map((r) => r.uncroppedScore),
        ).toFixed(4),
      ),
      aiRecall78: Number(
        (allAi.filter((r) => r.uncroppedScore >= 0.78).length / allAi.length).toFixed(4),
      ),
      aiRecall85: Number(
        (allAi.filter((r) => r.uncroppedScore >= 0.85).length / allAi.length).toFixed(4),
      ),
      realFpr78: Number(
        (allReal.filter((r) => r.uncroppedScore >= 0.78).length / allReal.length).toFixed(4),
      ),
      realFpr85: Number(
        (allReal.filter((r) => r.uncroppedScore >= 0.85).length / allReal.length).toFixed(4),
      ),
    },
    autoCropped: {
      rocAuc: Number(
        computeRocAuc(
          allAi.map((r) => r.croppedScore),
          allReal.map((r) => r.croppedScore),
        ).toFixed(4),
      ),
      aiRecall78: Number(
        (allAi.filter((r) => r.croppedScore >= 0.78).length / allAi.length).toFixed(4),
      ),
      aiRecall85: Number(
        (allAi.filter((r) => r.croppedScore >= 0.85).length / allAi.length).toFixed(4),
      ),
      realFpr78: Number(
        (allReal.filter((r) => r.croppedScore >= 0.78).length / allReal.length).toFixed(4),
      ),
      realFpr85: Number(
        (allReal.filter((r) => r.croppedScore >= 0.85).length / allReal.length).toFixed(4),
      ),
    },
  };

  console.log("\nOVERALL:");
  console.log(JSON.stringify(overall, null, 2));

  const report = {
    generatedAt: new Date().toISOString(),
    modelId: ACTIVE_VISUAL_PROFILE.id,
    overall,
    archetypeSummaries,
    negativeControls: negControlResults,
    rows: allRows,
  };
  await writeFile(OUT_REPORT_JSON, `${JSON.stringify(report, null, 2)}\n`);

  const mdLines = [
    "# Phone Screenshot Auto-Crop Empirical Benchmark",
    "",
    `- Generated: \`${report.generatedAt}\``,
    `- Model: \`${ACTIVE_VISUAL_PROFILE.id}\` (SHA-256 verified local ONNX)`,
    `- Negative-control audit (non-screenshot real-world corpus): **${overall.negControlFalsePositives}/${overall.negControlTotal}** false detections`,
    `- Phone screenshot corpus: **${overall.screenshotTotal}** screenshots (10 AI + 10 real camera photos × 6 mobile UI archetypes, PNG & JPEG Q80)`,
    `- Auto-crop detection rate: **${(overall.detectionRate * 100).toFixed(1)}%** (${overall.detectedCount}/${overall.screenshotTotal}) · Mean Crop IoU: **${overall.meanIoU.toFixed(3)}**`,
    "",
    "## Overall Before vs. After Auto-Crop (`commfor-lowq-2026-fp16`)",
    "",
    "| Condition | ROC-AUC | AI Recall @ 0.78 | AI Recall @ 0.85 | Real FPR @ 0.78 | Real FPR @ 0.85 |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
    `| Uncropped phone screenshot | ${overall.uncropped.rocAuc.toFixed(4)} | ${(overall.uncropped.aiRecall78 * 100).toFixed(1)}% | ${(overall.uncropped.aiRecall85 * 100).toFixed(1)}% | ${(overall.uncropped.realFpr78 * 100).toFixed(1)}% | ${(overall.uncropped.realFpr85 * 100).toFixed(1)}% |`,
    `| Auto-cropped phone screenshot | ${overall.autoCropped.rocAuc.toFixed(4)} | ${(overall.autoCropped.aiRecall78 * 100).toFixed(1)}% | ${(overall.autoCropped.aiRecall85 * 100).toFixed(1)}% | ${(overall.autoCropped.realFpr78 * 100).toFixed(1)}% | ${(overall.autoCropped.realFpr85 * 100).toFixed(1)}% |`,
    "",
    "## Per-Archetype Breakdown",
    "",
    "| Archetype | Detected | Mean IoU | Detect ms | Uncropped AUC | Uncropped R@85 / FPR@85 | Auto-Cropped AUC | Auto-Cropped R@85 / FPR@85 |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ...archetypes.map((arch) => {
      const s = archetypeSummaries[arch];
      return `| \`${arch}\` | ${s.detectedCount}/${s.total} | ${s.meanIoU.toFixed(3)} | ${s.meanDetectMs.toFixed(1)} | ${s.uncropped.rocAuc.toFixed(4)} | ${(s.uncropped.aiRecall85 * 100).toFixed(0)}% / ${(s.uncropped.realFpr85 * 100).toFixed(0)}% | ${s.autoCropped.rocAuc.toFixed(4)} | ${(s.autoCropped.aiRecall85 * 100).toFixed(0)}% / ${(s.autoCropped.realFpr85 * 100).toFixed(0)}% |`;
    }),
    "",
  ];
  await writeFile(OUT_REPORT_MD, `${mdLines.join("\n")}\n`);
  console.log(`Wrote ${OUT_REPORT_MD} and ${OUT_REPORT_JSON}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
