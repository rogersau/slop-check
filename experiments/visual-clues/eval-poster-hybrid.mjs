#!/usr/bin/env node
/**
 * Head-to-head zero-leakage real-world benchmark comparing:
 *   1. Classical pure-TS `detectPosterQuad` (baseline)
 *   2. Pure-TS INT8 `PosterQuadNet-v1` (neural only)
 *   3. Hybrid `PosterQuadNet-v1` + sub-pixel chroma/luma edge snapping
 *
 * Evaluated on 100% held-out real open-licensed datasets:
 *   - SmartDoc2015 held-out docs 004/005 across all 5 backgrounds (n=100, CC-BY-4.0)
 *   - COCO val non-poster hard negatives (n=50, CC-BY-4.0)
 *   - Korean-Billboards real street billboards (n=20, CC-BY-4.0)
 *   - Wikimedia Commons zero-shot corpus (18 printed-real, 2 printed-ai, 22 hard-real, 16 ai-modern)
 */

import { existsSync, realpathSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { orderQuadCorners } from "../../src/analysis/perspectiveRectify.ts";
import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
} from "../../src/analysis/pixelForensics.ts";
import {
  detectPosterQuadHybrid,
  inferPosterQuadNetRaw,
  parsePosterQuadWeights,
} from "../../src/analysis/posterQuadNet.ts";
import { detectPosterQuad } from "../../src/analysis/recaptureForensics.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../..");
const EVAL_V2_DIR = join(REPO_ROOT, ".cache/poster-real-eval-v2");
const WM_DIR = join(REPO_ROOT, ".cache/realworld-eval/images");
const WM_MANIFEST_PATH = join(__dirname, "realworld-manifest.json");
const WEIGHTS_PATH =
  process.argv[2] ?? join(REPO_ROOT, ".cache/poster-real-eval-v2/poster-quad-v1.bin");
const TRAIN_REPORT_PATH = join(REPO_ROOT, ".cache/poster-real-eval-v2/train_report.json");

const require = createRequire(
  realpathSync(join(REPO_ROOT, "node_modules/@huggingface/transformers/package.json")),
);
const sharp = require("sharp");

async function decodeRaster(filePath, maxLongEdge = MAX_ANALYSIS_LONG_EDGE) {
  const meta = await sharp(filePath).rotate().metadata();
  const srcW = meta.width || 1;
  const srcH = meta.height || 1;
  const dims = computeAnalysisDimensions(srcW, srcH, maxLongEdge);
  const { data, info } = await sharp(filePath)
    .rotate()
    .resize(dims.width, dims.height, { fit: "fill" })
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength),
  };
}

function pointInConvexCw(px, py, quad) {
  for (let i = 0; i < 4; i += 1) {
    const a = quad[i];
    const b = quad[(i + 1) & 3];
    if ((b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x) < -1e-6) return false;
  }
  return true;
}

function quadIoU(q1, q2, grid = 96) {
  let inter = 0;
  let union = 0;
  for (let y = 0; y < grid; y += 1) {
    const py = (y + 0.5) / grid;
    for (let x = 0; x < grid; x += 1) {
      const px = (x + 0.5) / grid;
      const a = pointInConvexCw(px, py, q1);
      const b = pointInConvexCw(px, py, q2);
      if (a && b) inter += 1;
      if (a || b) union += 1;
    }
  }
  return union > 0 ? inter / union : 0;
}

function toPosterQuad(cornersArr) {
  return orderQuadCorners(cornersArr.map(([x, y]) => ({ x, y })));
}

async function main() {
  const manifest = JSON.parse(await readFile(join(EVAL_V2_DIR, "manifest.json"), "utf8"));
  const wmManifest = JSON.parse(await readFile(WM_MANIFEST_PATH, "utf8")).items;
  const weightBuf = await readFile(WEIGHTS_PATH);
  const weights = parsePosterQuadWeights(
    weightBuf.buffer.slice(weightBuf.byteOffset, weightBuf.byteOffset + weightBuf.byteLength),
  );
  console.log(
    `Loaded PosterQuadNet weights (${(weightBuf.byteLength / 1024).toFixed(1)} KB, ${weights.layers.length} tensors)`,
  );

  // 0. Python FP32 vs TypeScript INT8 parity check
  if (existsSync(TRAIN_REPORT_PATH)) {
    const tr = JSON.parse(await readFile(TRAIN_REPORT_PATH, "utf8"));
    console.log("\n=== Parity check (Python FP32 vs Pure-TS INT8) ===");
    for (const pc of tr.parityCases || []) {
      const sdHit = manifest.smartdocEval100.find((x) => x.id === pc.id);
      const cocoHit = manifest.cocoNeg50.find((x) => x.id === pc.id);
      const rel = sdHit
        ? join(EVAL_V2_DIR, "smartdoc100", `${sdHit.id}.jpg`)
        : cocoHit
          ? join(EVAL_V2_DIR, "coco_neg50", `coco_val_${cocoHit.id.replace("coco-val-", "")}.jpg`)
          : null;
      if (!rel || !existsSync(rel)) continue;
      const raster = await decodeRaster(rel, 256);
      const pred = inferPosterQuadNetRaw(raster, weights);
      const pDiff = Math.abs(pred.presenceProb - pc.presenceProbFp32);
      const mDiff = Math.abs(pred.maskMean - pc.maskMeanFp32);
      const cDiffs = pred.corners.map((pt, i) =>
        Math.hypot(pt.x - pc.cornersFp32[i][0], pt.y - pc.cornersFp32[i][1]),
      );
      console.log(
        `  ${pc.id}: prob Py=${pc.presenceProbFp32.toFixed(4)} TS=${pred.presenceProb.toFixed(4)} (Δ=${pDiff.toFixed(4)}) | maskMean Δ=${mDiff.toFixed(4)} | maxCornerΔ=${Math.max(...cDiffs).toFixed(4)} | ${pred.durationMs}ms`,
      );
    }
  }

  // Helper to evaluate a mode over all held-out real datasets
  const modes = [
    {
      name: "Classical (shipped 7e0c1b2)",
      run: (raster) => {
        const t0 = performance.now();
        const r = detectPosterQuad(raster);
        return {
          detected: r.detected,
          quad: r.quad,
          confidence: r.confidence,
          ms: performance.now() - t0,
        };
      },
    },
    {
      name: "Neural-only (INT8 thr=0.60)",
      run: (raster) => {
        const r = detectPosterQuadHybrid(raster, weights, {
          minPresenceProb: 0.6,
          minMaskConsistency: 0.5,
          snapToEdges: false,
        });
        return { detected: r.detected, quad: r.quad, confidence: r.confidence, ms: r.durationMs };
      },
    },
    {
      name: "Hybrid Neural+Snap (thr=0.60)",
      run: (raster) => {
        const t0 = performance.now();
        const r = detectPosterQuadHybrid(raster, weights, {
          minPresenceProb: 0.6,
          minMaskConsistency: 0.5,
          snapToEdges: true,
        });
        return {
          detected: r.detected,
          quad: r.quad,
          confidence: r.confidence,
          ms: performance.now() - t0,
        };
      },
    },
    {
      name: "Hybrid Neural+Snap (thr=0.72)",
      run: (raster) => {
        const t0 = performance.now();
        const r = detectPosterQuadHybrid(raster, weights, {
          minPresenceProb: 0.72,
          minMaskConsistency: 0.52,
          snapToEdges: true,
        });
        return {
          detected: r.detected,
          quad: r.quad,
          confidence: r.confidence,
          ms: performance.now() - t0,
        };
      },
    },
  ];

  // Pre-decode all held-out real images once so timing is pure detector compute
  console.log("\nDecoding held-out real datasets...");
  const sdItems = [];
  for (const item of manifest.smartdocEval100) {
    const file = join(EVAL_V2_DIR, "smartdoc100", `${item.id}.jpg`);
    if (!existsSync(file)) continue;
    sdItems.push({ ...item, gtQuad: toPosterQuad(item.corners), raster: await decodeRaster(file) });
  }
  const cocoItems = [];
  for (const item of manifest.cocoNeg50) {
    const file = join(
      EVAL_V2_DIR,
      "coco_neg50",
      `coco_val_${item.id.replace("coco-val-", "")}.jpg`,
    );
    if (!existsSync(file)) continue;
    cocoItems.push({ ...item, raster: await decodeRaster(file) });
  }
  const bbItems = [];
  for (const item of manifest.billboards20) {
    const file = join(
      EVAL_V2_DIR,
      "billboards20",
      `billboard_${item.id.replace("korean-billboard-", "")}.jpg`,
    );
    if (!existsSync(file)) continue;
    bbItems.push({ ...item, raster: await decodeRaster(file) });
  }
  const wmItems = [];
  for (const item of wmManifest) {
    const exts = ["jpg", "jpeg", "png", "webp", "JPG"];
    let found = null;
    for (const ext of exts) {
      const p = join(WM_DIR, `${item.id}.${ext}`);
      if (existsSync(p)) {
        found = p;
        break;
      }
    }
    if (!found) continue;
    wmItems.push({ ...item, raster: await decodeRaster(found) });
  }
  console.log(
    `Decoded: SmartDoc100=${sdItems.length}, COCO-Neg50=${cocoItems.length}, Billboards20=${bbItems.length}, Wikimedia=${wmItems.length}`,
  );

  const summary = [];
  for (const mode of modes) {
    let sdDet = 0;
    let sdHi75 = 0;
    let sdHi90 = 0;
    const sdIous = [];
    const sdByBg = {};
    const times = [];

    for (const it of sdItems) {
      const out = mode.run(it.raster);
      times.push(out.ms);
      const iou = out.detected ? quadIoU(out.quad, it.gtQuad) : 0;
      if (out.detected) {
        sdDet += 1;
        sdIous.push(iou);
        if (iou >= 0.75) sdHi75 += 1;
        if (iou >= 0.9) sdHi90 += 1;
      }
      (sdByBg[it.bg] ??= []).push(iou);
    }

    let cocoFp = 0;
    for (const it of cocoItems) {
      const out = mode.run(it.raster);
      times.push(out.ms);
      if (out.detected) cocoFp += 1;
    }

    let bbDet = 0;
    for (const it of bbItems) {
      const out = mode.run(it.raster);
      times.push(out.ms);
      if (out.detected) bbDet += 1;
    }

    const wmBuckets = {};
    for (const it of wmItems) {
      const out = mode.run(it.raster);
      times.push(out.ms);
      const b = (wmBuckets[it.bucket] ??= { total: 0, detected: 0 });
      b.total += 1;
      if (out.detected) b.detected += 1;
    }

    const meanIoUDet = sdIous.length ? sdIous.reduce((a, b) => a + b, 0) / sdIous.length : 0;
    const meanIoUAll = sdIous.reduce((a, b) => a + b, 0) / Math.max(1, sdItems.length);
    const meanMs = times.reduce((a, b) => a + b, 0) / Math.max(1, times.length);
    const bgSummary = Object.fromEntries(
      Object.entries(sdByBg)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, arr]) => [k, Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(3))]),
    );

    const row = {
      mode: mode.name,
      smartdoc100: {
        detected: sdDet,
        total: sdItems.length,
        hi75: sdHi75,
        hi90: sdHi90,
        meanIoUDet: Number(meanIoUDet.toFixed(4)),
        meanIoUAll: Number(meanIoUAll.toFixed(4)),
        byBg: bgSummary,
      },
      cocoNeg50: {
        fp: cocoFp,
        total: cocoItems.length,
        fpr: Number((cocoFp / cocoItems.length).toFixed(4)),
      },
      billboards20: { detected: bbDet, total: bbItems.length },
      wikimedia: wmBuckets,
      meanMs: Number(meanMs.toFixed(1)),
    };
    summary.push(row);

    console.log(`\n=== ${mode.name} (${meanMs.toFixed(1)} ms/img) ===`);
    console.log(
      `  SmartDoc100: det=${sdDet}/${sdItems.length} | IoU>=0.75: ${sdHi75} | IoU>=0.90: ${sdHi90} | meanIoU(det)=${meanIoUDet.toFixed(3)} | meanIoU(all)=${meanIoUAll.toFixed(3)}`,
    );
    console.log(`    byBg meanIoU:`, bgSummary);
    console.log(
      `  COCO-Neg50 FP: ${cocoFp}/${cocoItems.length} (${((cocoFp / cocoItems.length) * 100).toFixed(1)}%)`,
    );
    console.log(`  Korean-Billboards20: ${bbDet}/${bbItems.length}`);
    console.log(`  Wikimedia Zero-Shot:`, wmBuckets);
  }

  const outJson = join(__dirname, "poster-hybrid-report.json");
  await writeFile(
    outJson,
    JSON.stringify({ generatedAt: new Date().toISOString(), summary }, null, 2),
  );
  console.log(`\nWrote ${outJson}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
