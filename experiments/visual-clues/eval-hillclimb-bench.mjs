#!/usr/bin/env node
/**
 * Unified Zero-Leakage Hill-Climb Benchmark Harness for Slop Check.
 *
 * Evaluates any candidate Standard model (e.g. ViT-384), Orthogonal Deep Scan
 * model (e.g. DINOv2-Base/336 or ConvNeXt/SigLIP/EVA02), and their log-odds
 * ensemble across ALL local benchmarks in one reproducible pass:
 *
 *   1. Real-World 60-Image Digital Corpus (exact production native 1:1 multi-crop)
 *   2. Held-Out 51-Image Real Physical-Print Test Benchmark (exact PosterQuadNet-v1
 *      + inner artwork trim + Resolution-Gated Multi-View Poster Scan)
 *   3. Held-Out 20 CGL Commercial Real Posters + 22 Real Printed-AI Dev Set
 *   4. NEW Zero-Leakage Held-Out Pre-2021 Anti-AI + Helium-2026 AI Eval Suite
 *      (strictly `split === "eval"` items only — zero training overlap!)
 *
 * Usage:
 *   node experiments/visual-clues/eval-hillclimb-bench.mjs \
 *     --label="Round-0 Live Baseline" \
 *     --vit="public/models/slop-check-vit384-v3-fp16|0.6352260751077209|-0.2643220522904507" \
 *     --dino="public/models/slop-check-dinov2-b336-v2-q4|1.1835745171188867|-0.008617855944642738" \
 *     --out=".cache/hillclimb-data/eval-round0.json"
 */

import { existsSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import { mkdir, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import {
  detectPosterArtworkCrop,
  rectifyPosterRegion,
} from "../../src/analysis/perspectiveRectify.ts";
import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
} from "../../src/analysis/pixelForensics.ts";
import {
  detectPosterQuadHybrid,
  parsePosterQuadWeights,
  POSTER_QUAD_NET_DEFAULT_THRESHOLD,
  toPosterQuadDetection,
} from "../../src/analysis/posterQuadNet.ts";
import { detectPosterQuad } from "../../src/analysis/recaptureForensics.ts";
import {
  ACTIVE_VISUAL_PROFILE,
  combineEnsembleLogOdds,
  DEEP_VISUAL_PROFILE,
  scoreFromLogits,
} from "../../src/analysis/visualModel.ts";
import {
  aggregateMultiViewScores,
  combinePosterMultiViewScores,
  extractNativeDetailPatches,
  extractPosterCenterCrop,
  extractPosterInteriorTiles,
} from "../../src/analysis/visualMultiCrop.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../..");
const require = createRequire(
  realpathSync(join(REPO_ROOT, "node_modules/@huggingface/transformers/package.json")),
);
const sharp = require("sharp");
const ort = require("onnxruntime-node");

const EXCLUDED_PRINT_AI_IDS = new Set([
  "printed-ai-kina-yang-night-poster-01",
  "printed-ai-kina-yang-night-poster-02",
  "printed-ai-kina-yang-night-poster-03",
  "printed-ai-connaught-ai-baubles-wide",
  "printed-ai-connaught-ai-baubles-close",
  "printed-ai-swat-bbq-truck",
  "printed-ai-bento-master-menu",
  "printed-ai-ashdod-eye-exhibition-01",
]);

function parseArgs(argv) {
  const opts = {
    label: "Candidate",
    vit: null,
    dino: null,
    third: null,
    weights: null,
    dinoPreprocess: "336", // "336" or "384" or "224"
    vitPreprocess: "384",
    thirdPreprocess: "384",
    out: null,
    dumpScores: null,
    threads: 6,
  };
  for (const arg of argv) {
    if (arg.startsWith("--label=")) opts.label = arg.slice(8);
    else if (arg.startsWith("--vit=")) opts.vit = arg.slice(6);
    else if (arg.startsWith("--dino=")) opts.dino = arg.slice(7);
    else if (arg.startsWith("--third=")) opts.third = arg.slice(8);
    else if (arg.startsWith("--weights=")) {
      opts.weights = arg
        .slice(10)
        .split(",")
        .map((x) => Number(x));
    } else if (arg.startsWith("--dino-size=")) opts.dinoPreprocess = arg.slice(12);
    else if (arg.startsWith("--vit-size=")) opts.vitPreprocess = arg.slice(11);
    else if (arg.startsWith("--third-size=")) opts.thirdPreprocess = arg.slice(13);
    else if (arg.startsWith("--out=")) opts.out = arg.slice(6);
    else if (arg.startsWith("--dump-scores=")) opts.dumpScores = arg.slice(14);
    else if (arg.startsWith("--threads=")) opts.threads = Number(arg.slice(10));
  }
  if (!opts.weights) {
    opts.weights = opts.third ? [0.45, 0.35, 0.2] : [0.65, 0.35];
  }
  return opts;
}

function makePreprocessSpec(sizeTag) {
  if (sizeTag === "336") {
    return DEEP_VISUAL_PROFILE.models[1].preprocess;
  }
  if (sizeTag === "224") {
    return {
      resize: { kind: "shortest-edge", shortestEdge: 256, cropWidth: 224, cropHeight: 224 },
      resample: "bicubic",
      rescaleFactor: 1 / 255,
      mean: [0.485, 0.456, 0.406],
      std: [0.229, 0.224, 0.225],
    };
  }
  if (sizeTag === "siglip384") {
    return {
      resize: { kind: "shortest-edge", shortestEdge: 384, cropWidth: 384, cropHeight: 384 },
      resample: "bicubic",
      rescaleFactor: 1 / 255,
      mean: [0.5, 0.5, 0.5],
      std: [0.5, 0.5, 0.5],
    };
  }
  return ACTIVE_VISUAL_PROFILE.models[0].preprocess;
}

function loadModelBytesFromPathOrDir(p) {
  const abs = resolve(REPO_ROOT, p);
  if (!existsSync(abs)) {
    throw new Error(`Model path does not exist: ${abs}`);
  }
  if (abs.endsWith(".onnx")) {
    const buf = readFileSync(abs);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  // Directory containing .onnx or .onnx.part0..N
  const files = readdirSync(abs);
  const parts = files
    .filter((f) => /\.onnx\.part\d+$/.test(f))
    .sort((a, b) => Number(a.split(".part")[1]) - Number(b.split(".part")[1]));
  if (parts.length > 0) {
    const merged = Buffer.concat(parts.map((f) => readFileSync(join(abs, f))));
    return new Uint8Array(merged.buffer, merged.byteOffset, merged.byteLength);
  }
  const single = files.find((f) => f.endsWith(".onnx"));
  if (!single) throw new Error(`No .onnx or .onnx.part* found in ${abs}`);
  const buf = readFileSync(join(abs, single));
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

async function loadModelRunner(specStr, preprocessTag, defaultOutput, threads) {
  if (!specStr) return null;
  const parts = specStr.split("|");
  const pathOrDir = parts[0];
  const slope = parts[1] !== undefined && parts[1] !== "" ? Number(parts[1]) : defaultOutput.slope;
  const intercept =
    parts[2] !== undefined && parts[2] !== "" ? Number(parts[2]) : defaultOutput.intercept;
  const bytes = loadModelBytesFromPathOrDir(pathOrDir);
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["cpu"],
    intraOpNumThreads: threads,
  });
  return {
    pathOrDir,
    sizeBytes: bytes.byteLength,
    session,
    inputName: session.inputNames[0],
    outputName: session.outputNames[0],
    preprocess: makePreprocessSpec(preprocessTag),
    output: { kind: "sigmoid", slope, intercept },
  };
}

async function decodeRaster(filePath, maxLongEdge = null) {
  const meta = await sharp(filePath).rotate().metadata();
  const srcW = meta.width || 1;
  const srcH = meta.height || 1;
  let pipe = sharp(filePath).rotate();
  if (maxLongEdge && Math.max(srcW, srcH) > maxLongEdge) {
    const dims = computeAnalysisDimensions(srcW, srcH, maxLongEdge);
    pipe = pipe.resize(dims.width, dims.height, { fit: "fill" });
  }
  const { data, info } = await pipe.ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength),
  };
}

async function decodeSocialLaundered(filePath) {
  // Deterministic social-media recompression (max 768px + JPEG Q72 4:2:0)
  const buf = await sharp(filePath)
    .rotate()
    .resize({ width: 768, height: 768, fit: "inside", withoutEnlargement: true })
    .jpeg({ quality: 72, chromaSubsampling: "4:2:0" })
    .toBuffer();
  const { data, info } = await sharp(buf).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength),
  };
}

function rocAuc(pos, neg) {
  if (!pos.length || !neg.length) return null;
  let wins = 0;
  for (const p of pos) {
    for (const n of neg) {
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  return Number((wins / (pos.length * neg.length)).toFixed(4));
}

function tprAtMaxFpr(pos, neg, maxFpr = 0.05) {
  if (!pos.length || !neg.length) return null;
  const sortedNeg = [...neg].sort((a, b) => a - b);
  // Strict: allow at most floor(maxFpr * neg.length) false positives
  const maxAllowedFp = Math.floor(maxFpr * sortedNeg.length);
  const thr =
    maxAllowedFp === 0
      ? sortedNeg[sortedNeg.length - 1]
      : sortedNeg[Math.max(0, sortedNeg.length - 1 - maxAllowedFp)];
  return Number((pos.filter((p) => p > thr).length / pos.length).toFixed(4));
}

function median(arr) {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return Number((s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m])).toFixed(4));
}

function summarizePair(pos, neg, thresholds = [0.78, 0.85, 0.94, 0.965]) {
  const thrs = {};
  for (const t of thresholds) {
    thrs[String(t)] = {
      rec: pos.length ? Number((pos.filter((x) => x >= t).length / pos.length).toFixed(4)) : null,
      tp: pos.filter((x) => x >= t).length,
      fpr: neg.length ? Number((neg.filter((x) => x >= t).length / neg.length).toFixed(4)) : null,
      fp: neg.filter((x) => x >= t).length,
    };
  }
  return {
    nPos: pos.length,
    nNeg: neg.length,
    auc: rocAuc(pos, neg),
    tprAt0Fpr: tprAtMaxFpr(pos, neg, 0.0),
    tprAt5Fpr: tprAtMaxFpr(pos, neg, 0.05),
    posMed: median(pos),
    negMed: median(neg),
    thrs,
  };
}

async function scoreSingle(runner, raster) {
  const prep = preprocessRgbaToNchw(raster.data, raster.width, raster.height, runner.preprocess);
  const out = await runner.session.run({
    [runner.inputName]: new ort.Tensor("float32", prep.data, prep.dims),
  });
  return scoreFromLogits(out[runner.outputName].data, runner.output);
}

async function scoreStandardMultiCrop(runner, raster, maxPatches = 3) {
  const g = await scoreSingle(runner, raster);
  if (maxPatches <= 0) return { score: g.score, rawLogit: g.rawLogit, globalScore: g.score };
  const patches = extractNativeDetailPatches(raster, { maxPatches });
  if (patches.length === 0) return { score: g.score, rawLogit: g.rawLogit, globalScore: g.score };
  const pSamples = [];
  for (const p of patches) {
    const res = await scoreSingle(runner, p.buffer);
    pSamples.push({ ...res, rect: p.rect });
  }
  const agg = aggregateMultiViewScores(g, pSamples, runner.output);
  return { score: agg.score, rawLogit: agg.rawLogit, globalScore: g.score };
}

async function scorePosterMultiView(runner, raster, isStraightened) {
  const whole = (await scoreSingle(runner, raster)).score;
  const center = (await scoreSingle(runner, extractPosterCenterCrop(raster))).score;
  const tiles = isStraightened ? extractPosterInteriorTiles(raster) : [];
  const tileScores = [];
  for (const t of tiles) {
    tileScores.push((await scoreSingle(runner, t)).score);
  }
  return {
    single: whole,
    multi: combinePosterMultiViewScores(whole, center, tileScores).score,
  };
}

function makeQuadDetector() {
  const wb = readFileSync(join(REPO_ROOT, "src/analysis/weights/poster-quad-v1.bin"));
  const posterWeights = parsePosterQuadWeights(
    wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength),
  );
  return (workRaster) => {
    const hybrid = detectPosterQuadHybrid(workRaster, posterWeights, {
      minPresenceProb: POSTER_QUAD_NET_DEFAULT_THRESHOLD,
      minMaskConsistency: 0.52,
      snapToEdges: true,
    });
    let det;
    if (hybrid.detected) {
      det = { ...toPosterQuadDetection(hybrid), source: "hybrid" };
    } else if (hybrid.presenceProb >= 0.35 && hybrid.maskConsistency >= 0.65) {
      const classical = detectPosterQuad(workRaster);
      det =
        classical.detected && classical.confidence >= 0.84
          ? { ...classical, source: "classical-rescue" }
          : { ...toPosterQuadDetection(hybrid), source: "none" };
    } else {
      det = { ...toPosterQuadDetection(hybrid), source: "none" };
    }
    let artworkQuad = null;
    if (det.detected) {
      try {
        const previewFlat = rectifyPosterRegion(workRaster, det.quad, {
          maxDimension: 480,
          coordinateMode: "normalized",
          interpolation: "bilinear",
        });
        const inner = detectPosterArtworkCrop(previewFlat, { sourceQuad: det.quad });
        if (inner.detected && inner.mappedQuad) artworkQuad = inner.mappedQuad;
      } catch {}
    }
    return { detected: det.detected, quad: artworkQuad ?? det.quad };
  };
}

function blendDeep(vitScore, dinoScore, weights, thirdScore = null) {
  const items = [];
  if (vitScore !== null) items.push({ score: vitScore, weight: weights[0] ?? 0.5 });
  if (dinoScore !== null) items.push({ score: dinoScore, weight: weights[1] ?? 0.35 });
  if (thirdScore !== null) items.push({ score: thirdScore, weight: weights[2] ?? 0.2 });
  if (items.length === 0) return null;
  if (items.length === 1) return items[0].score;
  return combineEnsembleLogOdds(items);
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const t0 = Date.now();
  const vitRunner = await loadModelRunner(
    opts.vit,
    opts.vitPreprocess,
    ACTIVE_VISUAL_PROFILE.models[0].output,
    opts.threads,
  );
  const dinoRunner = await loadModelRunner(
    opts.dino,
    opts.dinoPreprocess,
    DEEP_VISUAL_PROFILE.models[1].output,
    opts.threads,
  );
  const thirdRunner = await loadModelRunner(
    opts.third,
    opts.thirdPreprocess,
    ACTIVE_VISUAL_PROFILE.models[0].output,
    opts.threads,
  );
  if (!vitRunner && !dinoRunner && !thirdRunner) {
    console.error("Provide at least --vit=..., --dino=..., or --third=...");
    process.exit(1);
  }
  const hasEnsem = [vitRunner, dinoRunner, thirdRunner].filter(Boolean).length >= 2;
  const runQuad = makeQuadDetector();

  const report = {
    label: opts.label,
    evaluatedAt: new Date().toISOString(),
    models: {
      vit: vitRunner ? { path: vitRunner.pathOrDir, output: vitRunner.output } : null,
      dino: dinoRunner ? { path: dinoRunner.pathOrDir, output: dinoRunner.output } : null,
      third: thirdRunner ? { path: thirdRunner.pathOrDir, output: thirdRunner.output } : null,
      weights: opts.weights,
    },
    benchmarks: {},
  };
  const rawDump = opts.dumpScores ? { label: opts.label, models: report.models } : null;

  // =========================================================================
  // 1. Real-World 60-Image Digital Corpus (exact production multi-crop)
  // =========================================================================
  const rwManifest = JSON.parse(
    readFileSync(join(REPO_ROOT, "experiments/visual-clues/realworld-manifest.json"), "utf8"),
  );
  const rwItems = [];
  for (const item of rwManifest.items) {
    const safeId = item.id.replace(/[^a-zA-Z0-9_-]+/g, "_");
    let filePath = null;
    for (const ext of ["jpg", "png", "webp"]) {
      const p = join(REPO_ROOT, `.cache/realworld-eval/images/${safeId}.${ext}`);
      if (existsSync(p)) {
        filePath = p;
        break;
      }
    }
    if (!filePath) continue;
    const raster = await decodeRaster(filePath);
    const vitRes = vitRunner ? await scoreStandardMultiCrop(vitRunner, raster, 3) : null;
    const dinoRes = dinoRunner ? await scoreStandardMultiCrop(dinoRunner, raster, 0) : null;
    const thirdRes = thirdRunner ? await scoreStandardMultiCrop(thirdRunner, raster, 0) : null;
    const deepScore = blendDeep(
      vitRes?.score ?? null,
      dinoRes?.score ?? null,
      opts.weights,
      thirdRes?.score ?? null,
    );
    rwItems.push({
      id: item.id,
      bucket: item.bucket,
      vit: vitRes ? Number(vitRes.score.toFixed(4)) : null,
      vitGlobal: vitRes ? Number(vitRes.globalScore.toFixed(4)) : null,
      dino: dinoRes ? Number(dinoRes.score.toFixed(4)) : null,
      third: thirdRes ? Number(thirdRes.score.toFixed(4)) : null,
      deep: deepScore !== null ? Number(deepScore.toFixed(4)) : null,
    });
  }
  if (rawDump) rawDump.realworldDigital = rwItems;
  const rwMetric = (key) => {
    const ai = rwItems.filter((x) => x.bucket === "ai-modern").map((x) => x[key]);
    const hard = rwItems.filter((x) => x.bucket === "hard-real").map((x) => x[key]);
    const allReal = rwItems
      .filter((x) => x.bucket === "hard-real" || x.bucket === "printed-real")
      .map((x) => x[key]);
    return {
      vsAllReal: summarizePair(ai, allReal, [0.78, 0.85]),
      vsHardReal: summarizePair(ai, hard, [0.78, 0.85]),
      topRealFp: rwItems
        .filter((x) => x.bucket === "hard-real" || x.bucket === "printed-real")
        .sort((a, b) => b[key] - a[key])
        .slice(0, 6)
        .map((x) => ({ id: x.id, bucket: x.bucket, score: x[key] })),
    };
  };
  report.benchmarks.realworldDigital = {
    count: rwItems.length,
    vit: vitRunner ? rwMetric("vit") : null,
    dino: dinoRunner ? rwMetric("dino") : null,
    third: thirdRunner ? rwMetric("third") : null,
    deep: hasEnsem ? rwMetric("deep") : null,
  };

  // =========================================================================
  // 2. Held-Out 51-Image Real Physical-Print Benchmark
  // =========================================================================
  const ppIdx = JSON.parse(
    readFileSync(join(REPO_ROOT, ".cache/physical-print-eval/downloaded-index.json"), "utf8"),
  );
  const ppItems = [
    ...ppIdx.ai.filter((x) => !EXCLUDED_PRINT_AI_IDS.has(x.id)).map((x) => ({ ...x, truth: "ai" })),
    ...ppIdx.real.map((x) => ({ ...x, truth: "real" })),
  ];
  const ppResults = [];
  for (const item of ppItems) {
    if (!existsSync(item.file)) continue;
    const work = await decodeRaster(item.file, MAX_ANALYSIS_LONG_EDGE);
    const native = await decodeRaster(item.file, 2048);
    const q = runQuad(work);
    const target = q.detected
      ? rectifyPosterRegion(native, q.quad, {
          maxDimension: 1280,
          coordinateMode: "normalized",
          interpolation: "bicubic",
        })
      : native;
    const vitMV = vitRunner ? await scorePosterMultiView(vitRunner, target, q.detected) : null;
    const dinoMV = dinoRunner ? await scorePosterMultiView(dinoRunner, target, q.detected) : null;
    const thirdMV = thirdRunner
      ? await scorePosterMultiView(thirdRunner, target, q.detected)
      : null;
    const deepSingle = blendDeep(
      vitMV?.single ?? null,
      dinoMV?.single ?? null,
      opts.weights,
      thirdMV?.single ?? null,
    );
    const deepMulti = blendDeep(
      vitMV?.multi ?? null,
      dinoMV?.multi ?? null,
      opts.weights,
      thirdMV?.multi ?? null,
    );
    ppResults.push({
      id: item.id,
      truth: item.truth,
      quadDetected: q.detected,
      vitSingle: vitMV ? Number(vitMV.single.toFixed(4)) : null,
      vitMulti: vitMV ? Number(vitMV.multi.toFixed(4)) : null,
      dinoSingle: dinoMV ? Number(dinoMV.single.toFixed(4)) : null,
      dinoMulti: dinoMV ? Number(dinoMV.multi.toFixed(4)) : null,
      thirdSingle: thirdMV ? Number(thirdMV.single.toFixed(4)) : null,
      thirdMulti: thirdMV ? Number(thirdMV.multi.toFixed(4)) : null,
      deepSingle: deepSingle !== null ? Number(deepSingle.toFixed(4)) : null,
      deepMulti: deepMulti !== null ? Number(deepMulti.toFixed(4)) : null,
    });
  }
  if (rawDump) rawDump.physicalPrint51 = ppResults;
  const ppMetric = (key) => {
    const aiAll = ppResults.filter((x) => x.truth === "ai").map((x) => x[key]);
    const realAll = ppResults.filter((x) => x.truth === "real").map((x) => x[key]);
    const aiDet = ppResults.filter((x) => x.truth === "ai" && x.quadDetected).map((x) => x[key]);
    const realDet = ppResults
      .filter((x) => x.truth === "real" && x.quadDetected)
      .map((x) => x[key]);
    return {
      all51: summarizePair(aiAll, realAll, [0.78, 0.85, 0.9, 0.94, 0.965]),
      autoRect31: summarizePair(aiDet, realDet, [0.78, 0.85, 0.9, 0.94, 0.965]),
      topRealFp: ppResults
        .filter((x) => x.truth === "real")
        .sort((a, b) => b[key] - a[key])
        .slice(0, 6)
        .map((x) => ({ id: x.id, det: x.quadDetected, score: x[key] })),
      worstAiFn: ppResults
        .filter((x) => x.truth === "ai")
        .sort((a, b) => a[key] - b[key])
        .slice(0, 6)
        .map((x) => ({ id: x.id, det: x.quadDetected, score: x[key] })),
    };
  };
  report.benchmarks.physicalPrint51 = {
    count: ppResults.length,
    vitMulti: vitRunner ? ppMetric("vitMulti") : null,
    vitSingle: vitRunner ? ppMetric("vitSingle") : null,
    dinoMulti: dinoRunner ? ppMetric("dinoMulti") : null,
    thirdMulti: thirdRunner ? ppMetric("thirdMulti") : null,
    deepMulti: hasEnsem ? ppMetric("deepMulti") : null,
    deepSingle: hasEnsem ? ppMetric("deepSingle") : null,
  };

  // =========================================================================
  // 3. CGL 20 Real Commercial Posters + 22 Real Printed-AI DEV Set
  // =========================================================================
  const cglDir = join(REPO_ROOT, ".cache/poster-real-eval/cgl");
  const cglScores = { vit: [], dino: [], third: [], deep: [] };
  if (existsSync(cglDir)) {
    for (const f of readdirSync(cglDir)
      .filter((x) => /\.(jpg|jpeg|png|webp)$/i.test(x))
      .sort()) {
      const r = await decodeRaster(join(cglDir, f));
      const v = vitRunner ? (await scorePosterMultiView(vitRunner, r, true)).multi : null;
      const d = dinoRunner ? (await scorePosterMultiView(dinoRunner, r, true)).multi : null;
      const t = thirdRunner ? (await scorePosterMultiView(thirdRunner, r, true)).multi : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) cglScores.vit.push(Number(v.toFixed(4)));
      if (d !== null) cglScores.dino.push(Number(d.toFixed(4)));
      if (t !== null) cglScores.third.push(Number(t.toFixed(4)));
      if (dp !== null) cglScores.deep.push(Number(dp.toFixed(4)));
    }
  }
  const devAiPath = join(REPO_ROOT, ".cache/physical-print-dev/ai-index.json");
  const devAiScores = { vit: [], dino: [], third: [], deep: [] };
  if (existsSync(devAiPath)) {
    const devAi = JSON.parse(readFileSync(devAiPath, "utf8"));
    for (const item of devAi) {
      const p = resolve(REPO_ROOT, item.localPath);
      if (!existsSync(p)) continue;
      const work = await decodeRaster(p, MAX_ANALYSIS_LONG_EDGE);
      const native = await decodeRaster(p, 2048);
      const q = runQuad(work);
      const target = q.detected
        ? rectifyPosterRegion(native, q.quad, {
            maxDimension: 1280,
            coordinateMode: "normalized",
            interpolation: "bicubic",
          })
        : native;
      const v = vitRunner
        ? (await scorePosterMultiView(vitRunner, target, q.detected)).multi
        : null;
      const d = dinoRunner
        ? (await scorePosterMultiView(dinoRunner, target, q.detected)).multi
        : null;
      const t = thirdRunner
        ? (await scorePosterMultiView(thirdRunner, target, q.detected)).multi
        : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) devAiScores.vit.push(Number(v.toFixed(4)));
      if (d !== null) devAiScores.dino.push(Number(d.toFixed(4)));
      if (t !== null) devAiScores.third.push(Number(t.toFixed(4)));
      if (dp !== null) devAiScores.deep.push(Number(dp.toFixed(4)));
    }
  }
  if (rawDump) rawDump.cglAndDevPrint = { cglScores, devAiScores };
  report.benchmarks.cglAndDevPrint = {
    cglCount: Math.max(cglScores.vit.length, cglScores.dino.length, cglScores.third.length),
    devAiCount: Math.max(devAiScores.vit.length, devAiScores.dino.length, devAiScores.third.length),
    vit: vitRunner
      ? summarizePair(devAiScores.vit, cglScores.vit, [0.78, 0.85, 0.94, 0.965])
      : null,
    dino: dinoRunner
      ? summarizePair(devAiScores.dino, cglScores.dino, [0.78, 0.85, 0.94, 0.965])
      : null,
    third: thirdRunner
      ? summarizePair(devAiScores.third, cglScores.third, [0.78, 0.85, 0.94, 0.965])
      : null,
    deep: hasEnsem
      ? summarizePair(devAiScores.deep, cglScores.deep, [0.78, 0.85, 0.94, 0.965])
      : null,
    cglMax: {
      vit: cglScores.vit.length ? Math.max(...cglScores.vit) : null,
      dino: cglScores.dino.length ? Math.max(...cglScores.dino) : null,
      third: cglScores.third.length ? Math.max(...cglScores.third) : null,
      deep: cglScores.deep.length ? Math.max(...cglScores.deep) : null,
    },
  };

  // =========================================================================
  // 4. NEW Held-Out Pre-2021 Anti-AI + Helium-2026 AI Eval Suite (split=eval!)
  // =========================================================================
  const pre2021ManifestPath = join(
    REPO_ROOT,
    ".cache/hillclimb-data/pre2021-anti-ai/manifest.json",
  );
  const heliumRoot = join(REPO_ROOT, ".cache/hillclimb-data/helium-ai");
  const heliumBatchPaths = existsSync(heliumRoot)
    ? readdirSync(heliumRoot)
        .sort()
        .map((d) => join(heliumRoot, d, "manifest.json"))
        .filter(existsSync)
    : [];

  if (existsSync(pre2021ManifestPath) || heliumBatchPaths.length > 0) {
    const preItems = existsSync(pre2021ManifestPath)
      ? JSON.parse(readFileSync(pre2021ManifestPath, "utf8"))
      : [];
    const preArr = Array.isArray(preItems) ? preItems : preItems.items || [];
    const preEvalDig = preArr.filter(
      (x) => x.split === "eval" && x.bucket === "digital-hard-real-pre2021",
    );
    const preEvalPrint = preArr.filter(
      (x) => x.split === "eval" && x.bucket === "printed-real-pre2021",
    );

    const heliumEval = [];
    for (const hp of heliumBatchPaths) {
      const raw = JSON.parse(readFileSync(hp, "utf8"));
      const arr = Array.isArray(raw) ? raw : raw.items || [];
      for (const x of arr) {
        if (x.split === "eval") heliumEval.push(x);
      }
    }

    const scoreDigitalList = async (list, laundered = false) => {
      const out = { vit: [], dino: [], third: [], deep: [], items: [] };
      for (const x of list) {
        const p = resolve(REPO_ROOT, x.localPath);
        if (!existsSync(p)) continue;
        const r = laundered ? await decodeSocialLaundered(p) : await decodeRaster(p);
        const v = vitRunner ? (await scoreStandardMultiCrop(vitRunner, r, 3)).score : null;
        const d = dinoRunner ? (await scoreStandardMultiCrop(dinoRunner, r, 0)).score : null;
        const t = thirdRunner ? (await scoreStandardMultiCrop(thirdRunner, r, 0)).score : null;
        const dp = blendDeep(v, d, opts.weights, t);
        if (v !== null) out.vit.push(Number(v.toFixed(4)));
        if (d !== null) out.dino.push(Number(d.toFixed(4)));
        if (t !== null) out.third.push(Number(t.toFixed(4)));
        if (dp !== null) out.deep.push(Number(dp.toFixed(4)));
        out.items.push({
          id: x.id,
          cat: x.category || x.subgenre || "",
          vit: v !== null ? Number(v.toFixed(4)) : null,
          dino: d !== null ? Number(d.toFixed(4)) : null,
          third: t !== null ? Number(t.toFixed(4)) : null,
          deep: dp !== null ? Number(dp.toFixed(4)) : null,
        });
      }
      return out;
    };

    const hClean = await scoreDigitalList(heliumEval, false);
    const hSocial = await scoreDigitalList(heliumEval, true);
    const pClean = await scoreDigitalList(preEvalDig, false);
    const pSocial = await scoreDigitalList(preEvalDig, true);

    const pPrint = { vit: [], dino: [], third: [], deep: [], items: [] };
    for (const x of preEvalPrint) {
      const p = resolve(REPO_ROOT, x.localPath);
      if (!existsSync(p)) continue;
      const work = await decodeRaster(p, MAX_ANALYSIS_LONG_EDGE);
      const native = await decodeRaster(p, 2048);
      const q = runQuad(work);
      const target = q.detected
        ? rectifyPosterRegion(native, q.quad, {
            maxDimension: 1280,
            coordinateMode: "normalized",
            interpolation: "bicubic",
          })
        : native;
      const v = vitRunner
        ? (await scorePosterMultiView(vitRunner, target, q.detected)).multi
        : null;
      const d = dinoRunner
        ? (await scorePosterMultiView(dinoRunner, target, q.detected)).multi
        : null;
      const t = thirdRunner
        ? (await scorePosterMultiView(thirdRunner, target, q.detected)).multi
        : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) pPrint.vit.push(Number(v.toFixed(4)));
      if (d !== null) pPrint.dino.push(Number(d.toFixed(4)));
      if (t !== null) pPrint.third.push(Number(t.toFixed(4)));
      if (dp !== null) pPrint.deep.push(Number(dp.toFixed(4)));
      pPrint.items.push({
        id: x.id,
        cat: x.subgenre || "",
        det: q.detected,
        vit: v !== null ? Number(v.toFixed(4)) : null,
        dino: d !== null ? Number(d.toFixed(4)) : null,
        third: t !== null ? Number(t.toFixed(4)) : null,
        deep: dp !== null ? Number(dp.toFixed(4)) : null,
      });
    }
    if (rawDump)
      rawDump.newPre2021AndHeliumEval = {
        hClean: hClean.items,
        hSocial: hSocial.items,
        pClean: pClean.items,
        pSocial: pSocial.items,
        pPrint: pPrint.items,
      };

    const buildNewSummary = (k) => ({
      cleanHeliumVsPre2021: summarizePair(hClean[k], pClean[k], [0.78, 0.85]),
      socialHeliumVsPre2021: summarizePair(hSocial[k], pSocial[k], [0.78, 0.85]),
      devPrintAiVsPre2021PrintReal: summarizePair(
        devAiScores[k],
        pPrint[k],
        [0.78, 0.85, 0.94, 0.965],
      ),
      worstPre2021CleanFp: [...pClean.items].sort((a, b) => b[k] - a[k]).slice(0, 6),
      worstHeliumCleanFn: [...hClean.items].sort((a, b) => a[k] - b[k]).slice(0, 6),
      worstPre2021PrintFp: [...pPrint.items].sort((a, b) => b[k] - a[k]).slice(0, 6),
    });

    report.benchmarks.newPre2021AndHeliumEval = {
      counts: {
        heliumEval: heliumEval.length,
        pre2021DigitalEval: preEvalDig.length,
        pre2021PrintEval: preEvalPrint.length,
      },
      vit: vitRunner ? buildNewSummary("vit") : null,
      dino: dinoRunner ? buildNewSummary("dino") : null,
      third: thirdRunner ? buildNewSummary("third") : null,
      deep: hasEnsem ? buildNewSummary("deep") : null,
    };
  }

  // Optional Wave-2 Pre-2021 CGI/Print/Art Hard-Negative Stress Eval (`split === "eval"` ONLY)
  const wave2Path = join(REPO_ROOT, ".cache/hillclimb-data/pre2021-anti-ai-wave2/manifest.json");
  if (existsSync(wave2Path)) {
    const w2Raw = JSON.parse(readFileSync(wave2Path, "utf8"));
    const w2Arr = Array.isArray(w2Raw) ? w2Raw : w2Raw.items || [];
    const w2Dig = w2Arr.filter(
      (x) => x.split === "eval" && x.bucket === "digital-hard-real-pre2021",
    );
    const w2Pr = w2Arr.filter((x) => x.split === "eval" && x.bucket === "printed-real-pre2021");
    const w2DigScores = { vit: [], dino: [], third: [], deep: [] };
    for (const x of w2Dig) {
      const p = resolve(REPO_ROOT, x.localPath);
      if (!existsSync(p)) continue;
      const r = await decodeRaster(p);
      const v = vitRunner ? (await scoreStandardMultiCrop(vitRunner, r, 3)).score : null;
      const d = dinoRunner ? (await scoreStandardMultiCrop(dinoRunner, r, 0)).score : null;
      const t = thirdRunner ? (await scoreStandardMultiCrop(thirdRunner, r, 0)).score : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) w2DigScores.vit.push(Number(v.toFixed(4)));
      if (d !== null) w2DigScores.dino.push(Number(d.toFixed(4)));
      if (t !== null) w2DigScores.third.push(Number(t.toFixed(4)));
      if (dp !== null) w2DigScores.deep.push(Number(dp.toFixed(4)));
    }
    const w2PrScores = { vit: [], dino: [], third: [], deep: [] };
    for (const x of w2Pr) {
      const p = resolve(REPO_ROOT, x.localPath);
      if (!existsSync(p)) continue;
      const work = await decodeRaster(p, MAX_ANALYSIS_LONG_EDGE);
      const native = await decodeRaster(p, 2048);
      const q = runQuad(work);
      const target = q.detected
        ? rectifyPosterRegion(native, q.quad, {
            maxDimension: 1280,
            coordinateMode: "normalized",
            interpolation: "bicubic",
          })
        : native;
      const v = vitRunner
        ? (await scorePosterMultiView(vitRunner, target, q.detected)).multi
        : null;
      const d = dinoRunner
        ? (await scorePosterMultiView(dinoRunner, target, q.detected)).multi
        : null;
      const t = thirdRunner
        ? (await scorePosterMultiView(thirdRunner, target, q.detected)).multi
        : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) w2PrScores.vit.push(Number(v.toFixed(4)));
      if (d !== null) w2PrScores.dino.push(Number(d.toFixed(4)));
      if (t !== null) w2PrScores.third.push(Number(t.toFixed(4)));
      if (dp !== null) w2PrScores.deep.push(Number(dp.toFixed(4)));
    }
    if (rawDump) rawDump.wave2Pre2021Stress = { w2DigScores, w2PrScores };
    const fpRate = (arr, thr) =>
      arr.length ? Number((arr.filter((s) => s >= thr).length / arr.length).toFixed(4)) : null;
    report.benchmarks.wave2Pre2021Stress = {
      counts: { digEval: w2Dig.length, printEval: w2Pr.length },
      vit: vitRunner
        ? {
            digFpr78: fpRate(w2DigScores.vit, 0.78),
            digMed: median(w2DigScores.vit),
            printFpr94: fpRate(w2PrScores.vit, 0.94),
            printMed: median(w2PrScores.vit),
          }
        : null,
      dino: dinoRunner
        ? {
            digFpr78: fpRate(w2DigScores.dino, 0.78),
            digMed: median(w2DigScores.dino),
            printFpr94: fpRate(w2PrScores.dino, 0.94),
            printMed: median(w2PrScores.dino),
          }
        : null,
      third: thirdRunner
        ? {
            digFpr78: fpRate(w2DigScores.third, 0.78),
            digMed: median(w2DigScores.third),
            printFpr94: fpRate(w2PrScores.third, 0.94),
            printMed: median(w2PrScores.third),
          }
        : null,
      deep: hasEnsem
        ? {
            digFpr78: fpRate(w2DigScores.deep, 0.78),
            digMed: median(w2DigScores.deep),
            printFpr94: fpRate(w2PrScores.deep, 0.94),
            printMed: median(w2PrScores.deep),
          }
        : null,
    };
  }

  // Optional Wave-3 Pre-2021 Vector/Oil/Station-Ad Stress Eval (`split === "eval"` ONLY)
  const wave3Path = join(REPO_ROOT, ".cache/hillclimb-data/pre2021-anti-ai-wave3/manifest.json");
  if (existsSync(wave3Path)) {
    const w3Raw = JSON.parse(readFileSync(wave3Path, "utf8"));
    const w3Arr = Array.isArray(w3Raw) ? w3Raw : w3Raw.items || [];
    const w3Dig = w3Arr.filter(
      (x) => x.split === "eval" && x.bucket === "digital-hard-real-pre2021",
    );
    const w3Pr = w3Arr.filter((x) => x.split === "eval" && x.bucket === "printed-real-pre2021");
    const w3DigScores = { vit: [], dino: [], third: [], deep: [] };
    for (const x of w3Dig) {
      const p = resolve(REPO_ROOT, x.localPath);
      if (!existsSync(p)) continue;
      const r = await decodeRaster(p);
      const v = vitRunner ? (await scoreStandardMultiCrop(vitRunner, r, 3)).score : null;
      const d = dinoRunner ? (await scoreStandardMultiCrop(dinoRunner, r, 0)).score : null;
      const t = thirdRunner ? (await scoreStandardMultiCrop(thirdRunner, r, 0)).score : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) w3DigScores.vit.push(Number(v.toFixed(4)));
      if (d !== null) w3DigScores.dino.push(Number(d.toFixed(4)));
      if (t !== null) w3DigScores.third.push(Number(t.toFixed(4)));
      if (dp !== null) w3DigScores.deep.push(Number(dp.toFixed(4)));
    }
    const w3PrScores = { vit: [], dino: [], third: [], deep: [] };
    for (const x of w3Pr) {
      const p = resolve(REPO_ROOT, x.localPath);
      if (!existsSync(p)) continue;
      const work = await decodeRaster(p, MAX_ANALYSIS_LONG_EDGE);
      const native = await decodeRaster(p, 2048);
      const q = runQuad(work);
      const target = q.detected
        ? rectifyPosterRegion(native, q.quad, {
            maxDimension: 1280,
            coordinateMode: "normalized",
            interpolation: "bicubic",
          })
        : native;
      const v = vitRunner
        ? (await scorePosterMultiView(vitRunner, target, q.detected)).multi
        : null;
      const d = dinoRunner
        ? (await scorePosterMultiView(dinoRunner, target, q.detected)).multi
        : null;
      const t = thirdRunner
        ? (await scorePosterMultiView(thirdRunner, target, q.detected)).multi
        : null;
      const dp = blendDeep(v, d, opts.weights, t);
      if (v !== null) w3PrScores.vit.push(Number(v.toFixed(4)));
      if (d !== null) w3PrScores.dino.push(Number(d.toFixed(4)));
      if (t !== null) w3PrScores.third.push(Number(t.toFixed(4)));
      if (dp !== null) w3PrScores.deep.push(Number(dp.toFixed(4)));
    }
    if (rawDump) rawDump.wave3Pre2021Stress = { w3DigScores, w3PrScores };
    const fpRate3 = (arr, thr) =>
      arr.length ? Number((arr.filter((s) => s >= thr).length / arr.length).toFixed(4)) : null;
    report.benchmarks.wave3Pre2021Stress = {
      counts: { digEval: w3Dig.length, printEval: w3Pr.length },
      vit: vitRunner
        ? {
            digFpr78: fpRate3(w3DigScores.vit, 0.78),
            digMed: median(w3DigScores.vit),
            printFpr94: fpRate3(w3PrScores.vit, 0.94),
            printMed: median(w3PrScores.vit),
          }
        : null,
      dino: dinoRunner
        ? {
            digFpr78: fpRate3(w3DigScores.dino, 0.78),
            digMed: median(w3DigScores.dino),
            printFpr94: fpRate3(w3PrScores.dino, 0.94),
            printMed: median(w3PrScores.dino),
          }
        : null,
      third: thirdRunner
        ? {
            digFpr78: fpRate3(w3DigScores.third, 0.78),
            digMed: median(w3DigScores.third),
            printFpr94: fpRate3(w3PrScores.third, 0.94),
            printMed: median(w3PrScores.third),
          }
        : null,
      deep: hasEnsem
        ? {
            digFpr78: fpRate3(w3DigScores.deep, 0.78),
            digMed: median(w3DigScores.deep),
            printFpr94: fpRate3(w3PrScores.deep, 0.94),
            printMed: median(w3PrScores.deep),
          }
        : null,
    };
  }

  report.elapsedSec = Number(((Date.now() - t0) / 1000).toFixed(1));

  if (opts.out) {
    const outAbs = resolve(REPO_ROOT, opts.out);
    await mkdir(dirname(outAbs), { recursive: true });
    await writeFile(outAbs, JSON.stringify(report, null, 2));
  }
  if (opts.dumpScores && rawDump) {
    const dumpAbs = resolve(REPO_ROOT, opts.dumpScores);
    await mkdir(dirname(dumpAbs), { recursive: true });
    await writeFile(dumpAbs, JSON.stringify(rawDump, null, 2));
  }

  // Print concise executive summary table
  const fmtPct = (v) => (v === null || v === undefined ? "  -  " : `${(v * 100).toFixed(1)}%`);
  const fmtAuc = (v) => (v === null || v === undefined ? "  -   " : v.toFixed(4));
  console.log(`\n==================== ${opts.label} (${report.elapsedSec}s) ====================`);
  for (const [mName, k] of [
    ["ViT-Standard", "vit"],
    ["Deep-Ortho  ", "dino"],
    ["Third-Ortho ", "third"],
    ["Deep-Ensem  ", "deep"],
  ]) {
    const rw = report.benchmarks.realworldDigital[k];
    const pp = report.benchmarks.physicalPrint51[`${k}Multi`];
    const cgl = report.benchmarks.cglAndDevPrint[k];
    if (!rw || !pp) continue;
    const nEval = report.benchmarks.newPre2021AndHeliumEval?.[k];
    console.log(
      `${mName} | Dig60 AUC=${fmtAuc(rw.vsAllReal.auc)} (Hard=${fmtAuc(rw.vsHardReal.auc)}) @78 Rec=${fmtPct(rw.vsAllReal.thrs["0.78"].rec)} FPR=${fmtPct(rw.vsAllReal.thrs["0.78"].fpr)} | ` +
        `Print51 AUC=${fmtAuc(pp.all51.auc)} (Rect=${fmtAuc(pp.autoRect31.auc)}) @94=${fmtPct(pp.all51.thrs["0.94"].rec)}/${fmtPct(pp.all51.thrs["0.94"].fpr)} @965=${fmtPct(pp.all51.thrs["0.965"].rec)}/${fmtPct(pp.all51.thrs["0.965"].fpr)} | ` +
        `CGLmax=${report.benchmarks.cglAndDevPrint.cglMax[k]?.toFixed(3)} DevPrint22@94=${fmtPct(cgl?.thrs["0.94"].rec)}` +
        (nEval
          ? ` | NEW Hel/Pre21 CleanAUC=${fmtAuc(nEval.cleanHeliumVsPre2021.auc)} SocAUC=${fmtAuc(nEval.socialHeliumVsPre2021.auc)} DevAIvPre21PrAUC=${fmtAuc(nEval.devPrintAiVsPre2021PrintReal.auc)}`
          : ""),
    );
  }
  if (vitRunner) await vitRunner.session.release();
  if (dinoRunner) await dinoRunner.session.release();
  if (thirdRunner) await thirdRunner.session.release();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
