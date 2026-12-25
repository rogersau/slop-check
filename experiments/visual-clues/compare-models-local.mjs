#!/usr/bin/env node
/**
 * Fast apples-to-apples head-to-head local benchmark comparing candidate
 * FP16 ONNX ViT-384 models against the active production baseline
 * (`commfor-lowq-2026-fp16`) across:
 *   1. Untouched 60-image real-world open corpus (standard + Print Mode)
 *   2. Real photographed Shanghai AIGC printed menu panels (rectified + FFT notch)
 *   3. Matched-pair physical print-and-recapture stress test on all 16 modern AI
 *      vs 22 hard-real images (CMYK halftone + room lighting + JPEG Q80 -> FFT notch)
 */

import { realpathSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { resolve } from "node:path";

import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import { ACTIVE_VISUAL_PROFILE, scoreFromLogits } from "../../src/analysis/visualModel.ts";
import { detectPosterQuad } from "../../src/analysis/recaptureForensics.ts";
import { descreenHalftone, rectifyPosterRegion } from "../../src/analysis/perspectiveRectify.ts";
import {
  computeAnalysisDimensions,
  MAX_ANALYSIS_LONG_EDGE,
} from "../../src/analysis/pixelForensics.ts";

const req = createRequire(realpathSync("node_modules/@huggingface/transformers/package.json"));
const ort = req("onnxruntime-node");
const sharp = req("sharp");

const PREPROCESS = ACTIVE_VISUAL_PROFILE.models[0].preprocess;
const BASE_OUT = ACTIVE_VISUAL_PROFILE.models[0].output;

// Deterministic matched print-and-recapture stress test (exact CMYK halftone + lighting + JPEG Q80)
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clampByte = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.floor(v + 0.5));

async function simulatePhysicalPrintRecapture(raster, seedIdx) {
  const rng = mulberry32(0x7057e400 + seedIdx * 7919);
  // Resize working print sheet to 640px short edge
  const short = Math.min(raster.width, raster.height);
  const scale = short > 640 ? 640 / short : 1;
  const w = Math.max(64, Math.round(raster.width * scale));
  const h = Math.max(64, Math.round(raster.height * scale));
  const rawIn = Buffer.from(raster.data.buffer, raster.data.byteOffset, raster.data.byteLength);
  const { data } = await sharp(rawIn, {
    raw: { width: raster.width, height: raster.height, channels: 4 },
  })
    .resize(w, h, { kernel: "lanczos3" })
    .raw()
    .toBuffer({ resolveWithObject: true });

  const out = new Uint8ClampedArray(w * h * 4);
  const blackFloor = 14 + (seedIdx % 9);
  const paperWhite = 236 + (seedIdx % 8);
  const period = 3.6 + (seedIdx % 5) * 0.35;
  const invP = (2 * Math.PI) / period;
  const amp = 0.24 + (seedIdx % 4) * 0.03;
  const rot = (-3 + rng() * 6) * (Math.PI / 180);
  const angs = [15, 75, 0, 45].map((d) => (d * Math.PI) / 180 + rot);
  const cosA = angs.map(Math.cos);
  const sinA = angs.map(Math.sin);
  const lightAng = rng() * Math.PI * 2;
  const lCos = Math.cos(lightAng);
  const lSin = Math.sin(lightAng);

  for (let y = 0; y < h; y++) {
    const vn = y / h - 0.5;
    for (let x = 0; x < w; x++) {
      const si = (y * w + x) * 4;
      let r = data[si] / 255;
      let g = data[si + 1] / 255;
      let b = data[si + 2] / 255;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      r = clamp(luma + (r - luma) * 0.9, 0, 1);
      g = clamp(luma + (g - luma) * 0.9, 0, 1);
      b = clamp(luma + (b - luma) * 0.9, 0, 1);
      const k = 0.65 * (1 - Math.max(r, g, b));
      const inv = k < 0.999 ? 1 / (1 - k) : 0;
      let c = clamp((1 - r - k) * inv, 0, 1);
      let m = clamp((1 - g - k) * inv, 0, 1);
      let yl = clamp((1 - b - k) * inv, 0, 1);
      const spot = (i) => {
        const u = (x * cosA[i] + y * sinA[i]) * invP;
        const v = (-x * sinA[i] + y * cosA[i]) * invP;
        return 0.5 * (Math.cos(u) + Math.cos(v));
      };
      c = clamp(c + amp * 3.5 * c * (1 - c) * spot(0), 0, 1);
      m = clamp(m + amp * 3.5 * m * (1 - m) * spot(1), 0, 1);
      yl = clamp(yl + amp * 3.0 * yl * (1 - yl) * spot(2), 0, 1);
      const kMod = clamp(k + amp * 3.2 * k * (1 - k) * spot(3), 0, 1);
      const grad = 1 + 0.12 * ((x / w - 0.5) * lCos + vn * lSin);
      const noise = (rng() - 0.5) * 9;
      out[si] = clampByte(
        (blackFloor + (1 - c) * (1 - kMod) * (paperWhite - blackFloor)) * grad + noise,
      );
      out[si + 1] = clampByte(
        (blackFloor + (1 - m) * (1 - kMod) * (paperWhite - blackFloor - 2)) * grad + noise,
      );
      out[si + 2] = clampByte(
        (blackFloor + (1 - yl) * (1 - kMod) * (paperWhite - blackFloor - 5)) * grad + noise,
      );
      out[si + 3] = 255;
    }
  }
  const jpg = await sharp(Buffer.from(out.buffer), { raw: { width: w, height: h, channels: 4 } })
    .blur(0.65)
    .jpeg({ quality: 80, chromaSubsampling: "4:2:0" })
    .toBuffer();
  const decoded = await sharp(jpg).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return {
    width: decoded.info.width,
    height: decoded.info.height,
    data: new Uint8ClampedArray(decoded.data),
  };
}

function rocAuc(pos, neg) {
  if (!pos.length || !neg.length) return 0;
  let w = 0;
  for (const p of pos) for (const n of neg) w += p > n ? 1 : p === n ? 0.5 : 0;
  return w / (pos.length * neg.length);
}

function tprAtMaxFpr(pos, neg, maxFpr = 0.05) {
  const sortedNeg = [...neg].sort((a, b) => a - b);
  const idx = Math.min(
    sortedNeg.length - 1,
    Math.max(0, Math.floor((1 - maxFpr) * sortedNeg.length)),
  );
  const thr = sortedNeg[idx];
  return pos.filter((p) => p > thr).length / pos.length;
}

// Parse --model=name|path|slope|intercept and --ensemble=name|modelA:wA+modelB:wB
const modelSpecs = [];
const ensembleSpecs = [];
for (const arg of process.argv.slice(2)) {
  if (arg.startsWith("--model=")) {
    const [name, p, s, b] = arg.slice(8).split("|");
    modelSpecs.push({
      name,
      path: resolve(process.cwd(), p),
      output: {
        kind: "sigmoid",
        slope: s !== undefined ? Number(s) : BASE_OUT.slope,
        intercept: b !== undefined ? Number(b) : BASE_OUT.intercept,
      },
    });
  } else if (arg.startsWith("--ensemble=")) {
    const [name, expr] = arg.slice(11).split("|");
    const parts = expr.split("+").map((p) => {
      const [mName, w] = p.split(":");
      return { name: mName, weight: Number(w) };
    });
    ensembleSpecs.push({ name, parts });
  }
}

if (modelSpecs.length === 0) {
  console.error("Usage: node compare-models-local.mjs --model=name|path|slope|intercept ...");
  process.exit(1);
}

const manifest = JSON.parse(
  await readFile("experiments/visual-clues/realworld-manifest.json", "utf8"),
);
const items = [];
for (const item of manifest.items) {
  const safeId = item.id.replace(/[^a-zA-Z0-9_-]+/g, "_");
  const candidates = [
    `.cache/realworld-eval/images/${safeId}.jpg`,
    `.cache/realworld-eval/images/${safeId}.png`,
    `.cache/realworld-eval/images/${safeId}.webp`,
  ];
  let buf = null;
  for (const c of candidates) {
    try {
      buf = await readFile(c);
      break;
    } catch {}
  }
  if (!buf) continue;
  const dec = await sharp(buf).rotate().ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const raster = {
    width: dec.info.width,
    height: dec.info.height,
    data: new Uint8ClampedArray(dec.data),
  };
  items.push({ ...item, raster });
}
console.log(
  `Loaded ${items.length} real-world cached images. Precomputing print-mode & matched print-stress variants...`,
);

// Precompute print-mode rect+FFT for printed-real, and matched physical print stress for ai-modern + hard-real
const printStressItems = [];
const printedRealRect = [];
let shanghaiItem = null;
let pairIdx = 0;

for (const it of items) {
  if (it.id === "printed-ai-shanghai-stall-aigc-menu") shanghaiItem = it;
  if (it.bucket === "printed-real") {
    const wd = computeAnalysisDimensions(it.raster.width, it.raster.height, MAX_ANALYSIS_LONG_EDGE);
    const work =
      wd.width === it.raster.width && wd.height === it.raster.height
        ? it.raster
        : await (async () => {
            const b = Buffer.from(
              it.raster.data.buffer,
              it.raster.data.byteOffset,
              it.raster.data.byteLength,
            );
            const r = await sharp(b, {
              raw: { width: it.raster.width, height: it.raster.height, channels: 4 },
            })
              .resize(wd.width, wd.height, { fit: "fill" })
              .raw()
              .toBuffer({ resolveWithObject: true });
            return {
              width: r.info.width,
              height: r.info.height,
              data: new Uint8ClampedArray(r.data),
            };
          })();
    const quad = detectPosterQuad(work);
    const q = quad.detected
      ? quad.quad
      : [
          { x: 0.12, y: 0.12 },
          { x: 0.88, y: 0.12 },
          { x: 0.88, y: 0.88 },
          { x: 0.12, y: 0.88 },
        ];
    const rect = rectifyPosterRegion(it.raster, q, { maxDimension: 1280 });
    const desc = descreenHalftone(rect, { method: "fft-notch", flattenIllumination: false });
    printedRealRect.push({ id: it.id, desc });
  }
  if (it.bucket === "ai-modern" || it.bucket === "hard-real") {
    const sim = await simulatePhysicalPrintRecapture(it.raster, pairIdx++);
    const desc = descreenHalftone(sim, { method: "fft-notch", flattenIllumination: false });
    printStressItems.push({ id: it.id, isAi: it.bucket === "ai-modern", raw: sim, desc });
  }
}

// Shanghai real photographed AIGC menu crops (full printed poster + 4 AI dish cards)
const shanghaiCrops = [];
if (shanghaiItem) {
  const quads = [
    [
      "poster-full",
      [
        { x: 0.02, y: 0.43 },
        { x: 0.98, y: 0.45 },
        { x: 0.99, y: 0.87 },
        { x: 0.01, y: 0.81 },
      ],
    ],
    [
      "card1-mochi",
      [
        { x: 0.06, y: 0.53 },
        { x: 0.28, y: 0.54 },
        { x: 0.28, y: 0.75 },
        { x: 0.06, y: 0.74 },
      ],
    ],
    [
      "card2-taro",
      [
        { x: 0.29, y: 0.54 },
        { x: 0.5, y: 0.55 },
        { x: 0.5, y: 0.76 },
        { x: 0.29, y: 0.75 },
      ],
    ],
    [
      "card3-pumpkin",
      [
        { x: 0.51, y: 0.55 },
        { x: 0.72, y: 0.56 },
        { x: 0.72, y: 0.77 },
        { x: 0.51, y: 0.76 },
      ],
    ],
    [
      "card4-pizza",
      [
        { x: 0.73, y: 0.57 },
        { x: 0.96, y: 0.58 },
        { x: 0.96, y: 0.79 },
        { x: 0.73, y: 0.78 },
      ],
    ],
  ];
  for (const [label, q] of quads) {
    const rect = rectifyPosterRegion(shanghaiItem.raster, q, { maxDimension: 1280 });
    const desc = descreenHalftone(rect, { method: "fft-notch", flattenIllumination: false });
    shanghaiCrops.push({ label, rect, desc });
  }
}

const savedResults = new Map();

function printReport(name, data) {
  const { byBucket, artScores, prModeScores, psAiRaw, psRealRaw, psAiFft, psRealFft, shanghaiRes } =
    data;
  const aiMod = byBucket["ai-modern"];
  const allReal = [...byBucket["hard-real"], ...byBucket["printed-real"]];
  const aucDig = rocAuc(
    aiMod.map((x) => x.score),
    allReal.map((x) => x.score),
  );
  const aucHard = rocAuc(
    aiMod.map((x) => x.score),
    byBucket["hard-real"].map((x) => x.score),
  );
  const rec78 = aiMod.filter((x) => x.score >= 0.78).length;
  const rec85 = aiMod.filter((x) => x.score >= 0.85).length;
  const fpr78 = allReal.filter((x) => x.score >= 0.78).length;
  const fpr85 = allReal.filter((x) => x.score >= 0.85).length;
  const fprPrStd78 = byBucket["printed-real"].filter((x) => x.score >= 0.78).length;
  const fprPrMode94 = prModeScores.filter((x) => x.score >= 0.94).length;
  const maxPrMode = Math.max(...prModeScores.map((x) => x.score));

  const aucPsRaw = rocAuc(
    psAiRaw.map((x) => x.score),
    psRealRaw.map((x) => x.score),
  );
  const aucPsFft = rocAuc(
    psAiFft.map((x) => x.score),
    psRealFft.map((x) => x.score),
  );
  const tpr5PsRaw = tprAtMaxFpr(
    psAiRaw.map((x) => x.score),
    psRealRaw.map((x) => x.score),
    0.05,
  );
  const tpr5PsFft = tprAtMaxFpr(
    psAiFft.map((x) => x.score),
    psRealFft.map((x) => x.score),
    0.05,
  );

  console.log(`\n==================== ${name} ====================`);
  console.log(
    `  Digital ai-modern(16) vs all-real(42): AUC=${aucDig.toFixed(4)} | vs hard-real(22): AUC=${aucHard.toFixed(4)}`,
  );
  console.log(
    `  Digital @0.78/0.85: ai-modern recall=${rec78}/16 (${((rec78 / 16) * 100).toFixed(1)}%) / ${rec85}/16 (${((rec85 / 16) * 100).toFixed(1)}%) | all-real FPR=${fpr78}/42 (${((fpr78 / 42) * 100).toFixed(1)}%) / ${fpr85}/42 (${((fpr85 / 42) * 100).toFixed(1)}%)`,
  );
  console.log(
    `  Physical printed-real(20): std@0.78 FPR=${fprPrStd78}/20 | print-mode@0.94 FPR=${fprPrMode94}/20 (max=${maxPrMode.toFixed(3)})`,
  );
  console.log(
    `  Matched Print Stress (16 AI vs 22 hard-real): Raw AUC=${aucPsRaw.toFixed(4)} (TPR@5%FPR=${(tpr5PsRaw * 100).toFixed(1)}%) | FFT-notch AUC=${aucPsFft.toFixed(4)} (TPR@5%FPR=${(tpr5PsFft * 100).toFixed(1)}%)`,
  );
  console.log("  Key stress items:");
  for (const [k, v] of Object.entries(artScores)) {
    const lStr = v.rawLogit !== null ? `  logit=${v.rawLogit.toFixed(2)}` : "";
    console.log(`    ${k.padEnd(42)} score=${v.score.toFixed(4)}${lStr}`);
  }
  console.log("  Shanghai real photographed AIGC menu crops (rect / +FFT):");
  for (const c of shanghaiRes) {
    console.log(
      `    ${c.label.padEnd(16)} rect=${c.rect.score.toFixed(4)} | +fft=${c.desc.score.toFixed(4)}`,
    );
  }
}

for (const spec of modelSpecs) {
  const sess = await ort.InferenceSession.create(spec.path, {
    executionProviders: ["cpu"],
    intraOpNumThreads: 8,
  });
  const inName = sess.inputNames[0];
  const outName = sess.outputNames[0];
  const scoreBuf = async (buf) => {
    const prep = preprocessRgbaToNchw(buf.data, buf.width, buf.height, PREPROCESS);
    const out = await sess.run({ [inName]: new ort.Tensor("float32", prep.data, prep.dims) });
    return scoreFromLogits(out[outName].data, spec.output);
  };

  const byBucket = { "ai-modern": [], "hard-real": [], "printed-real": [] };
  const artScores = {};
  for (const it of items) {
    if (!(it.bucket in byBucket)) continue;
    const r = await scoreBuf(it.raster);
    byBucket[it.bucket].push({ id: it.id, ...r });
    if (
      [
        "hard-real-met-death-of-socrates",
        "hard-real-met-the-oxbow",
        "hard-real-met-harvesters",
        "hard-real-digital-illustrated-avatar",
        "ai-modern-flux-sunset-valley-raw",
        "ai-modern-ideogram3-simulated-universe",
        "ai-modern-firefly-realistic-portrait",
      ].includes(it.id)
    ) {
      artScores[it.id] = r;
    }
  }
  const prModeScores = [];
  for (const pr of printedRealRect) prModeScores.push({ id: pr.id, ...(await scoreBuf(pr.desc)) });

  const psAiRaw = [],
    psRealRaw = [],
    psAiFft = [],
    psRealFft = [];
  for (const ps of printStressItems) {
    const rRaw = await scoreBuf(ps.raw);
    const rFft = await scoreBuf(ps.desc);
    if (ps.isAi) {
      psAiRaw.push(rRaw);
      psAiFft.push(rFft);
    } else {
      psRealRaw.push(rRaw);
      psRealFft.push(rFft);
    }
  }
  const shanghaiRes = [];
  for (const c of shanghaiCrops) {
    shanghaiRes.push({
      label: c.label,
      rect: await scoreBuf(c.rect),
      desc: await scoreBuf(c.desc),
    });
  }
  await sess.release();
  const data = {
    byBucket,
    artScores,
    prModeScores,
    psAiRaw,
    psRealRaw,
    psAiFft,
    psRealFft,
    shanghaiRes,
  };
  savedResults.set(spec.name, data);
  printReport(spec.name, data);
}

// Compute weighted score ensembles (matching production combineEnsembleScores in src/analysis/visualModel.ts!)
const blendArr = (arrays, weights) => {
  const wSum = weights.reduce((a, b) => a + b, 0);
  return arrays[0].map((item, idx) => {
    let s = 0;
    for (let k = 0; k < arrays.length; k++) s += arrays[k][idx].score * weights[k];
    return { ...item, score: s / wSum, rawLogit: null };
  });
};

for (const ens of ensembleSpecs) {
  const members = ens.parts.map((p) => {
    const d = savedResults.get(p.name);
    if (!d) throw new Error(`Unknown ensemble member: ${p.name}`);
    return { d, w: p.weight };
  });
  const ws = members.map((m) => m.w);
  const wSum = ws.reduce((a, b) => a + b, 0);
  const byBucket = {
    "ai-modern": blendArr(
      members.map((m) => m.d.byBucket["ai-modern"]),
      ws,
    ),
    "hard-real": blendArr(
      members.map((m) => m.d.byBucket["hard-real"]),
      ws,
    ),
    "printed-real": blendArr(
      members.map((m) => m.d.byBucket["printed-real"]),
      ws,
    ),
  };
  const artScores = {};
  for (const k of Object.keys(members[0].d.artScores)) {
    const score = members.reduce((acc, m) => acc + m.d.artScores[k].score * m.w, 0) / wSum;
    artScores[k] = { score, rawLogit: null };
  }
  const prModeScores = blendArr(
    members.map((m) => m.d.prModeScores),
    ws,
  );
  const psAiRaw = blendArr(
    members.map((m) => m.d.psAiRaw),
    ws,
  );
  const psRealRaw = blendArr(
    members.map((m) => m.d.psRealRaw),
    ws,
  );
  const psAiFft = blendArr(
    members.map((m) => m.d.psAiFft),
    ws,
  );
  const psRealFft = blendArr(
    members.map((m) => m.d.psRealFft),
    ws,
  );
  const shanghaiRes = members[0].d.shanghaiRes.map((c, idx) => ({
    label: c.label,
    rect: {
      score: members.reduce((acc, m) => acc + m.d.shanghaiRes[idx].rect.score * m.w, 0) / wSum,
      rawLogit: null,
    },
    desc: {
      score: members.reduce((acc, m) => acc + m.d.shanghaiRes[idx].desc.score * m.w, 0) / wSum,
      rawLogit: null,
    },
  }));
  printReport(ens.name, {
    byBucket,
    artScores,
    prModeScores,
    psAiRaw,
    psRealRaw,
    psAiFft,
    psRealFft,
    shanghaiRes,
  });
}
