#!/usr/bin/env node
/**
 * Empirically benchmarks native-resolution multi-crop strategies on the active
 * shipped FP16 ONNX model (`slop_check_vit384_v2_fp16.onnx`, 0 MB extra model
 * size!) across:
 *   1. Untouched 60-image real-world corpus (16 ai-modern, 22 hard-real, 20 printed-real, 2 uncropped printed-ai!)
 *   2. Matched physical print-and-recapture stress test (16 AI vs 22 hard-real, raw + FFT)
 *   3. Synthetic localized AI-insert / collage stress test (16 real canvases with 28% AI inset)
 */

import { realpathSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import { ACTIVE_VISUAL_PROFILE, scoreFromLogits } from "../../src/analysis/visualModel.ts";

const req = createRequire(realpathSync("node_modules/@huggingface/transformers/package.json"));
const ort = req("onnxruntime-node");
const sharp = req("sharp");

const SPEC = ACTIVE_VISUAL_PROFILE.models[0];
const MODEL_PATH =
  ".cache/visual-clues-eval/models/slop-check-vit384-v2-fp16/slop_check_vit384_v2_fp16.onnx";

function cropExact(raster, x0, y0, cw, ch) {
  const x = Math.max(0, Math.min(raster.width - cw, Math.round(x0)));
  const y = Math.max(0, Math.min(raster.height - ch, Math.round(y0)));
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let row = 0; row < ch; row++) {
    const srcOff = ((y + row) * raster.width + x) * 4;
    out.set(raster.data.subarray(srcOff, srcOff + cw * 4), row * cw * 4);
  }
  return { width: cw, height: ch, data: out };
}

/** Measures local edge energy + luma variance of a candidate patch so we skip flat sky/walls/borders. */
function patchDetailScore(raster, x0, y0, cw, ch) {
  const step = 12;
  let sum = 0;
  let sumSq = 0;
  let gradSum = 0;
  let n = 0;
  const xEnd = Math.min(raster.width - step, x0 + cw);
  const yEnd = Math.min(raster.height - step, y0 + ch);
  for (let y = y0; y < yEnd; y += step) {
    for (let x = x0; x < xEnd; x += step) {
      const i = (y * raster.width + x) * 4;
      const ir = (y * raster.width + x + step) * 4;
      const id = ((y + step) * raster.width + x) * 4;
      const l = 0.299 * raster.data[i] + 0.587 * raster.data[i + 1] + 0.114 * raster.data[i + 2];
      const lr =
        0.299 * raster.data[ir] + 0.587 * raster.data[ir + 1] + 0.114 * raster.data[ir + 2];
      const ld =
        0.299 * raster.data[id] + 0.587 * raster.data[id + 1] + 0.114 * raster.data[id + 2];
      sum += l;
      sumSq += l * l;
      gradSum += Math.abs(l - lr) + Math.abs(l - ld);
      n++;
    }
  }
  if (n === 0) return 0;
  const mean = sum / n;
  const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
  const grad = gradSum / n;
  return 0.4 * std + 0.6 * grad;
}

/**
 * Selects up to `maxPatches` non-overlapping native 1:1 384x384 (or 440->384)
 * detail-rich patches when the source image is substantially larger than 440px.
 */
function extractNativePatches(raster, patchSize = 440, maxPatches = 4) {
  const minDim = Math.min(raster.width, raster.height);
  const maxDim = Math.max(raster.width, raster.height);
  if (minDim < 560 || maxDim < 720) return [];
  const ps = Math.min(patchSize, minDim);
  // Candidate grid across interior + quadrants (skip extreme 4% margins)
  const mx = Math.floor(raster.width * 0.04);
  const my = Math.floor(raster.height * 0.04);
  const availW = Math.max(1, raster.width - 2 * mx - ps);
  const availH = Math.max(1, raster.height - 2 * my - ps);
  const cols = raster.width >= ps * 2.2 ? 3 : raster.width >= ps * 1.4 ? 2 : 1;
  const rows = raster.height >= ps * 2.2 ? 3 : raster.height >= ps * 1.4 ? 2 : 1;
  const cands = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const fx = cols === 1 ? 0.5 : c / (cols - 1);
      const fy = rows === 1 ? 0.5 : r / (rows - 1);
      const x = Math.round(mx + fx * availW);
      const y = Math.round(my + fy * availH);
      const detail = patchDetailScore(raster, x, y, ps, ps);
      cands.push({ x, y, ps, detail });
    }
  }
  // Always include exact native center patch if not already close
  const cx = Math.round((raster.width - ps) / 2);
  const cy = Math.round((raster.height - ps) / 2);
  if (!cands.some((c) => Math.abs(c.x - cx) < ps * 0.25 && Math.abs(c.y - cy) < ps * 0.25)) {
    cands.push({ x: cx, y: cy, ps, detail: patchDetailScore(raster, cx, cy, ps, ps) });
  }
  // Filter flat regions (detail < 8), sort by detail descending, pick diverse top K
  const ranked = cands.filter((c) => c.detail >= 8).sort((a, b) => b.detail - a.detail);
  const picked = [];
  for (const cand of ranked) {
    if (picked.length >= maxPatches) break;
    const tooClose = picked.some(
      (p) => Math.abs(p.x - cand.x) < ps * 0.45 && Math.abs(p.y - cand.y) < ps * 0.45,
    );
    if (!tooClose) picked.push(cand);
  }
  return picked.map((p) => ({ ...p, buffer: cropExact(raster, p.x, p.y, p.ps, p.ps) }));
}

function rocAuc(pos, neg) {
  let w = 0;
  for (const p of pos) for (const n of neg) w += p > n ? 1 : p === n ? 0.5 : 0;
  return w / (pos.length * neg.length);
}
function sigmoid(x) {
  return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}
function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

const manifest = JSON.parse(
  await readFile("experiments/visual-clues/realworld-manifest.json", "utf8"),
);
const items = [];
for (const item of manifest.items) {
  const safeId = item.id.replace(/[^a-zA-Z0-9_-]+/g, "_");
  for (const ext of ["jpg", "png", "webp"]) {
    try {
      const buf = await readFile(`.cache/realworld-eval/images/${safeId}.${ext}`);
      const dec = await sharp(buf)
        .rotate()
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });
      items.push({
        ...item,
        raster: {
          width: dec.info.width,
          height: dec.info.height,
          data: new Uint8ClampedArray(dec.data),
        },
      });
      break;
    } catch {}
  }
}

const sess = await ort.InferenceSession.create(MODEL_PATH, {
  executionProviders: ["cpu"],
  intraOpNumThreads: 8,
});
const scoreBuf = async (buf) => {
  const prep = preprocessRgbaToNchw(buf.data, buf.width, buf.height, SPEC.preprocess);
  const out = await sess.run({
    [sess.inputNames[0]]: new ort.Tensor("float32", prep.data, prep.dims),
  });
  return scoreFromLogits(out[sess.outputNames[0]].data, SPEC.output);
};

// Build 16 synthetic localized AI-insert collages (real photo canvas >=1200px + 28%-area AI inset in off-center quadrant)
const realCanvases = items.filter(
  (i) => i.bucket === "hard-real" && Math.min(i.raster.width, i.raster.height) >= 800,
);
const aiMods = items.filter((i) => i.bucket === "ai-modern");
const collages = [];
for (let k = 0; k < aiMods.length; k++) {
  const bg = realCanvases[k % realCanvases.length];
  const fg = aiMods[k];
  const cw = 1280;
  const ch = 960;
  const bgBuf = await sharp(Buffer.from(bg.raster.data.buffer), {
    raw: { width: bg.raster.width, height: bg.raster.height, channels: 4 },
  })
    .resize(cw, ch, { fit: "cover" })
    .raw()
    .toBuffer();
  const insetSize = 512;
  const fgBuf = await sharp(Buffer.from(fg.raster.data.buffer), {
    raw: { width: fg.raster.width, height: fg.raster.height, channels: 4 },
  })
    .resize(insetSize, insetSize, { fit: "cover" })
    .raw()
    .toBuffer();
  const merged = new Uint8ClampedArray(bgBuf);
  const ox = k % 2 === 0 ? 64 : cw - insetSize - 64;
  const oy = k % 3 === 0 ? 64 : ch - insetSize - 64;
  for (let row = 0; row < insetSize; row++) {
    merged.set(
      fgBuf.subarray(row * insetSize * 4, (row + 1) * insetSize * 4),
      ((oy + row) * cw + ox) * 4,
    );
  }
  collages.push({ id: `collage-${fg.id}`, raster: { width: cw, height: ch, data: merged } });
}

console.log(
  `Evaluating ${items.length} real-world items + ${collages.length} localized AI-inset collages...`,
);

const rawResults = [];
for (const it of items) {
  const g = await scoreBuf(it.raster);
  const patches = extractNativePatches(it.raster, 440, 4);
  const pScores = [];
  for (const p of patches) pScores.push(await scoreBuf(p.buffer));
  rawResults.push({
    id: it.id,
    bucket: it.bucket,
    w: it.raster.width,
    h: it.raster.height,
    g,
    pScores,
  });
}

const collageResults = [];
for (const c of collages) {
  const g = await scoreBuf(c.raster);
  const patches = extractNativePatches(c.raster, 440, 4);
  const pScores = [];
  for (const p of patches) pScores.push(await scoreBuf(p.buffer));
  collageResults.push({ id: c.id, g, pScores });
}
await sess.release();

const toCalScore = (logit) => sigmoid(SPEC.output.slope * logit + SPEC.output.intercept);

const strategies = [
  ["global-only (current)", (r) => r.g.score],
  [
    "logit-blend 0.65g + 0.35med(p)",
    (r) =>
      r.pScores.length === 0
        ? r.g.score
        : toCalScore(0.65 * r.g.rawLogit + 0.35 * median(r.pScores.map((x) => x.rawLogit))),
  ],
  [
    "logit-blend 0.50g + 0.50med(p)",
    (r) =>
      r.pScores.length === 0
        ? r.g.score
        : toCalScore(0.5 * r.g.rawLogit + 0.5 * median(r.pScores.map((x) => x.rawLogit))),
  ],
  [
    "score-blend 0.60g + 0.40mean(p)",
    (r) =>
      r.pScores.length === 0
        ? r.g.score
        : 0.6 * r.g.score + 0.4 * (r.pScores.reduce((a, b) => a + b.score, 0) / r.pScores.length),
  ],
  [
    "logit-blend 0.60g + 0.40top2mean(p)",
    (r) => {
      if (r.pScores.length === 0) return r.g.score;
      const top = [...r.pScores.map((x) => x.rawLogit)].sort((a, b) => b - a).slice(0, 2);
      const tMean = top.reduce((a, b) => a + b, 0) / top.length;
      return toCalScore(0.6 * r.g.rawLogit + 0.4 * tMean);
    },
  ],
  [
    "hybrid: 0.65g+0.35med + localSpike(max>=0.92)",
    (r) => {
      if (r.pScores.length === 0) return r.g.score;
      const base = toCalScore(
        0.65 * r.g.rawLogit + 0.35 * median(r.pScores.map((x) => x.rawLogit)),
      );
      const maxP = Math.max(...r.pScores.map((x) => x.score));
      // Only promote if a localized patch is very strongly synthetic AND average isn't clean real
      return maxP >= 0.92 ? Math.max(base, 0.5 * base + 0.5 * maxP) : base;
    },
  ],
  ["max(g, max(p))", (r) => Math.max(r.g.score, ...r.pScores.map((x) => x.score))],
];

console.log(
  "\nStrategy                                       | DigAUC | HardAUC | AI@78/85   | RealFPR@78/85  | Collage@78 | Shanghai | Truck",
);
console.log("-".repeat(138));
for (const [name, fn] of strategies) {
  const ai = rawResults.filter((r) => r.bucket === "ai-modern").map(fn);
  const hard = rawResults.filter((r) => r.bucket === "hard-real").map(fn);
  const prReal = rawResults.filter((r) => r.bucket === "printed-real").map(fn);
  const allReal = [...hard, ...prReal];
  const col = collageResults.map(fn);
  const shang = fn(rawResults.find((r) => r.id === "printed-ai-shanghai-stall-aigc-menu"));
  const truck = fn(rawResults.find((r) => r.id === "printed-ai-truck-side-rice-ad"));
  console.log(
    `${name.padEnd(46)} | ${rocAuc(ai, allReal).toFixed(4)} |  ${rocAuc(ai, hard).toFixed(4)} | ${String(ai.filter((x) => x >= 0.78).length).padStart(2)}/16 ${String(ai.filter((x) => x >= 0.85).length).padStart(2)}/16 | ${String(allReal.filter((x) => x >= 0.78).length).padStart(2)}/42  ${String(allReal.filter((x) => x >= 0.85).length).padStart(2)}/42  |    ${String(col.filter((x) => x >= 0.78).length).padStart(2)}/16   |  ${shang.toFixed(3)}   | ${truck.toFixed(3)}`,
  );
}

console.log("\n=== Local patch peak diagnostic (real items where max(p)>=0.90 vs global) ===");
for (const r of rawResults.filter((x) => !x.bucket.startsWith("ai") && x.pScores.length > 0)) {
  const maxP = Math.max(...r.pScores.map((x) => x.score));
  const medP = median(r.pScores.map((x) => x.score));
  if (maxP >= 0.85 || r.g.score >= 0.75) {
    console.log(
      `  ${r.bucket.padEnd(13)} ${r.id.padEnd(42)} ${r.w}x${r.h} g=${r.g.score.toFixed(3)} medP=${medP.toFixed(3)} maxP=${maxP.toFixed(3)} [${r.pScores.map((x) => x.score.toFixed(2)).join(",")}]`,
    );
  }
}
console.log("\n=== Uncropped printed-ai native patches ===");
for (const r of rawResults.filter((x) => x.bucket === "printed-ai")) {
  console.log(
    `  ${r.id.padEnd(42)} ${r.w}x${r.h} g=${r.g.score.toFixed(3)} patches=[${r.pScores.map((x) => x.score.toFixed(3)).join(", ")}]`,
  );
}
