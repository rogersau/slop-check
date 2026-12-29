#!/usr/bin/env node
/**
 * Real Physical-Print Calibration Benchmark (21 printed-AI vs. 30 pre-2022 printed-real)
 * comparing ALL live & baseline browser visual models end-to-end:
 *   1. Legacy base: `commfor-lowq-2026-fp16`
 *   2. LIVE Standard Scan: `slop-check-vit384-v3-fp16` (Print-Invariant ViT-Small/384)
 *   3. LIVE Deep Scan component: `slop-check-dinov2-b336-v2-q4` (Print-Invariant DINOv2-Base/336 Q4)
 *   4. LIVE Deep Scan Ensemble: `0.65 ViT-384 v3 + 0.35 DINOv2-Base 336 v2` via `combineEnsembleLogOdds`
 *
 * Uses exact production preprocessing, `PosterQuadNet-v1` + sub-pixel edge snapping,
 * `detectPosterArtworkCrop`, bicubic `rectifyPosterRegion` (1280px), Resolution-Gated
 * Multi-View Poster Scan (`whole + 75% center` + 4 interior 55% tiles on straightened
 * posters with `min(w, h) >= 640px`), and selective 2D FFT notch comparison.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { preprocessRgbaToNchw } from "../../src/analysis/imageResample.ts";
import {
  descreenHalftone,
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
import { analyzePrintRecapture, detectPosterQuad } from "../../src/analysis/recaptureForensics.ts";
import {
  ACTIVE_VISUAL_PROFILE,
  combineEnsembleLogOdds,
  DEEP_VISUAL_PROFILE,
  PRINT_POSTER_THRESHOLDS,
  scoreFromLogits,
} from "../../src/analysis/visualModel.ts";
import {
  combinePosterMultiViewScores,
  extractPosterCenterCrop,
  extractPosterInteriorTiles,
} from "../../src/analysis/visualMultiCrop.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../..");
const CACHE_DIR = join(REPO_ROOT, ".cache/physical-print-eval");
const INDEX_PATH = join(CACHE_DIR, "downloaded-index.json");
const WEIGHTS_PATH = join(REPO_ROOT, "src/analysis/weights/poster-quad-v1.bin");
const LEGACY_ONNX_PATH = join(
  REPO_ROOT,
  ".cache/visual-clues-eval/models/commfor-lowq-2026-fp16/community_forensics_low_quality_fp16.onnx",
);
const OUT_JSON = join(__dirname, "physical-print-eval-report.json");
const OUT_MD = join(__dirname, "physical-print-eval-report.md");

const require = createRequire(
  realpathSync(join(REPO_ROOT, "node_modules/@huggingface/transformers/package.json")),
);
const sharp = require("sharp");
const ort = require("onnxruntime-node");

// Pre-evaluation visual curation exclusions (decided from contact sheets BEFORE scoring any image):
const EXCLUDED_AI_IDS = new Set([
  "printed-ai-kina-yang-night-poster-01",
  "printed-ai-kina-yang-night-poster-02",
  "printed-ai-kina-yang-night-poster-03",
  "printed-ai-connaught-ai-baubles-wide",
  "printed-ai-connaught-ai-baubles-close",
  "printed-ai-swat-bbq-truck",
  "printed-ai-bento-master-menu",
  "printed-ai-ashdod-eye-exhibition-01",
]);

function loadShardedModelBuffer(spec) {
  const dir = join(REPO_ROOT, "public/models", spec.localSlug);
  const parts = [];
  for (let i = 0; i < (spec.shardCount ?? 1); i += 1) {
    parts.push(readFileSync(join(dir, `${spec.onnxPath}.part${i}`)));
  }
  const merged = Buffer.concat(parts);
  const sha = createHash("sha256").update(merged).digest("hex");
  if (merged.byteLength !== spec.sizeBytes || sha !== spec.sha256) {
    throw new Error(`SHA-256 mismatch for ${spec.id}: expected ${spec.sha256}, got ${sha}`);
  }
  return new Uint8Array(merged.buffer, merged.byteOffset, merged.byteLength);
}

async function decodeRaster(filePath, maxLongEdge = null) {
  const meta = await sharp(filePath).rotate().metadata();
  const srcW = meta.width || 1;
  const srcH = meta.height || 1;
  let pipe = sharp(filePath).rotate();
  if (maxLongEdge) {
    const dims = computeAnalysisDimensions(srcW, srcH, maxLongEdge);
    pipe = pipe.resize(dims.width, dims.height, { fit: "fill" });
  }
  const { data, info } = await pipe.ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return {
    width: info.width,
    height: info.height,
    sourceWidth: srcW,
    sourceHeight: srcH,
    data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength),
  };
}

function computeRocAuc(posScores, negScores) {
  if (!posScores.length || !negScores.length) return 0;
  let wins = 0;
  for (const p of posScores) {
    for (const n of negScores) {
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  return wins / (posScores.length * negScores.length);
}

function summarizeScores(aiScores, realScores) {
  const auc = computeRocAuc(aiScores, realScores);
  const median = (arr) => {
    const s = [...arr].sort((a, b) => a - b);
    const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const atThr = (thr) => ({
    thr,
    aiRecall: Number((aiScores.filter((s) => s >= thr).length / aiScores.length).toFixed(4)),
    aiHits: aiScores.filter((s) => s >= thr).length,
    realFpr: Number((realScores.filter((s) => s >= thr).length / realScores.length).toFixed(4)),
    realFps: realScores.filter((s) => s >= thr).length,
  });
  return {
    nAi: aiScores.length,
    nReal: realScores.length,
    rocAuc: Number(auc.toFixed(4)),
    aiMedian: Number(median(aiScores).toFixed(4)),
    realMedian: Number(median(realScores).toFixed(4)),
    thresholds: [0.35, 0.5, 0.65, 0.78, 0.85, 0.9, 0.94, 0.965].map(atThr),
  };
}

async function main() {
  const idx = JSON.parse(readFileSync(INDEX_PATH, "utf8"));
  const aiItems = idx.ai.filter((x) => !EXCLUDED_AI_IDS.has(x.id));
  const realItems = idx.real;
  const allItems = [
    ...aiItems.map((x) => ({ ...x, truth: "ai" })),
    ...realItems.map((x) => ({ ...x, truth: "real" })),
  ];

  console.log(
    `Evaluating ${aiItems.length} curated printed-AI vs. ${realItems.length} pre-2022 printed-real physical photos across LIVE models...`,
  );

  // Load PosterQuadNet-v1 weights
  const wb = readFileSync(WEIGHTS_PATH);
  const posterWeights = parsePosterQuadWeights(
    wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength),
  );

  // Load LIVE Standard + LIVE Deep Scan Orthogonal Partner (SHA-256 verified from public/models) + Legacy CommFor base
  const vitSpec = ACTIVE_VISUAL_PROFILE.models[0];
  const dinoSpec = DEEP_VISUAL_PROFILE.models[1];
  const vitWeight =
    DEEP_VISUAL_PROFILE.models[0].posterWeight ?? DEEP_VISUAL_PROFILE.models[0].weight;
  const orthoWeight =
    DEEP_VISUAL_PROFILE.models[1].posterWeight ?? DEEP_VISUAL_PROFILE.models[1].weight;
  const ortOpts = { executionProviders: ["cpu"], intraOpNumThreads: 4 };

  console.log("Loading verified self-hosted ONNX shards...");
  const vitBytes = loadShardedModelBuffer(vitSpec);
  const dinoBytes = loadShardedModelBuffer(dinoSpec);
  const [vitSession, dinoSession, legacySession] = await Promise.all([
    ort.InferenceSession.create(vitBytes, ortOpts),
    ort.InferenceSession.create(dinoBytes, ortOpts),
    existsSync(LEGACY_ONNX_PATH) ? ort.InferenceSession.create(LEGACY_ONNX_PATH, ortOpts) : null,
  ]);
  console.log(`Loaded ${vitSpec.label}, ${dinoSpec.label}, and legacy CommFor base.`);

  async function scoreWith(session, spec, raster) {
    const pre = preprocessRgbaToNchw(raster.data, raster.width, raster.height, spec.preprocess);
    const tensor = new ort.Tensor("float32", pre.data, pre.dims);
    const out = await session.run({ [session.inputNames[0]]: tensor });
    const logits = out[session.outputNames[0]].data;
    return Number(scoreFromLogits(logits, spec.output).score.toFixed(4));
  }

  async function scoreWithMultiView(session, spec, raster, isStraightened) {
    const whole = await scoreWith(session, spec, raster);
    const centerRaster = extractPosterCenterCrop(raster);
    const center = await scoreWith(session, spec, centerRaster);
    const tiles = isStraightened ? extractPosterInteriorTiles(raster) : [];
    const tileScores = [];
    for (const tile of tiles) {
      tileScores.push(await scoreWith(session, spec, tile));
    }
    return Number(combinePosterMultiViewScores(whole, center, tileScores).score.toFixed(4));
  }

  async function scoreAllModels(raster) {
    const vit = await scoreWith(vitSession, vitSpec, raster);
    const dino = await scoreWith(dinoSession, dinoSpec, raster);
    const deep = Number(
      combineEnsembleLogOdds([
        { score: vit, weight: vitWeight },
        { score: dino, weight: orthoWeight },
      ]).toFixed(4),
    );
    const legacy = legacySession ? await scoreWith(legacySession, vitSpec, raster) : null;
    return { vit, dino, deep, legacy };
  }

  async function scoreAllModelsMultiView(raster, isStraightened) {
    const vit = await scoreWithMultiView(vitSession, vitSpec, raster, isStraightened);
    const dino = await scoreWithMultiView(dinoSession, dinoSpec, raster, isStraightened);
    const deep = Number(
      combineEnsembleLogOdds([
        { score: vit, weight: vitWeight },
        { score: dino, weight: orthoWeight },
      ]).toFixed(4),
    );
    const legacy = legacySession
      ? await scoreWithMultiView(legacySession, vitSpec, raster, isStraightened)
      : null;
    return { vit, dino, deep, legacy };
  }

  function runQuadDetector(workRaster) {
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
    let artworkTrimFraction = 0;
    if (det.detected) {
      try {
        const previewFlat = rectifyPosterRegion(workRaster, det.quad, {
          maxDimension: 480,
          coordinateMode: "normalized",
          interpolation: "bilinear",
        });
        const inner = detectPosterArtworkCrop(previewFlat, { sourceQuad: det.quad });
        if (inner.detected && inner.mappedQuad) {
          artworkQuad = inner.mappedQuad;
          artworkTrimFraction = inner.removedAreaFraction;
        }
      } catch {
        // keep outer quad
      }
    }
    return { ...det, artworkQuad, artworkTrimFraction, presenceProb: hybrid.presenceProb };
  }

  const results = [];
  for (let i = 0; i < allItems.length; i += 1) {
    const item = allItems[i];
    if (!existsSync(item.file)) continue;

    const workRaster = await decodeRaster(item.file, MAX_ANALYSIS_LONG_EDGE);
    const nativeRaster = await decodeRaster(item.file, 2048);

    const quadDet = runQuadDetector(workRaster);
    const recapture = analyzePrintRecapture(workRaster, {
      regionQuad: quadDet.detected ? quadDet.quad : undefined,
    });

    const full = await scoreAllModels(nativeRaster);
    let rect = full;
    let rectMultiView = await scoreAllModelsMultiView(nativeRaster, false);
    let notchMultiView = rectMultiView;
    let appliedNotches = 0;

    if (quadDet.detected) {
      const useQuad = quadDet.artworkQuad ?? quadDet.quad;
      const rectified = rectifyPosterRegion(nativeRaster, useQuad, {
        maxDimension: 1280,
        coordinateMode: "normalized",
        interpolation: "bicubic",
      });
      rect = await scoreAllModels(rectified);
      rectMultiView = await scoreAllModelsMultiView(rectified, true);
      const notched = descreenHalftone(rectified, {
        method: "fft-notch",
        flattenIllumination: false,
      });
      appliedNotches = notched.appliedNotches;
      notchMultiView =
        appliedNotches > 0 ? await scoreAllModelsMultiView(notched, true) : rectMultiView;
    }

    const row = {
      id: item.id,
      truth: item.truth,
      camera:
        item.cameraExif ||
        item.camera ||
        `${item.cameraMake || ""} ${item.cameraModel || ""}`.trim(),
      license: item.license,
      width: nativeRaster.sourceWidth,
      height: nativeRaster.sourceHeight,
      recaptureTier: recapture.likelihoodTier,
      quadDetected: quadDet.detected,
      quadSource: quadDet.source,
      innerTrimmed: Boolean(quadDet.artworkQuad),
      innerTrimFrac: quadDet.artworkTrimFraction,
      appliedNotches,
      scores: { full, rect, rectMultiView, notchMultiView },
    };
    results.push(row);

    console.log(
      `[${String(i + 1).padStart(2)}/${allItems.length}] ${item.truth.toUpperCase().padEnd(4)} ${item.id.slice(0, 34).padEnd(34)} | q=${quadDet.detected ? "Y" : "."}${quadDet.artworkQuad ? "+T" : "  "} | ViT3=${rectMultiView.vit.toFixed(3)} DINO2=${rectMultiView.dino.toFixed(3)} Deep=${rectMultiView.deep.toFixed(3)} (old=${rectMultiView.legacy?.toFixed(3) ?? "-"})`,
    );
  }

  const aiRows = results.filter((r) => r.truth === "ai");
  const realRows = results.filter((r) => r.truth === "real");
  const aiQ = aiRows.filter((r) => r.quadDetected);
  const realQ = realRows.filter((r) => r.quadDetected);

  const summary = {};
  for (const modelKey of ["legacy", "vit", "dino", "deep"]) {
    if (modelKey === "legacy" && !legacySession) continue;
    summary[modelKey] = {
      full: summarizeScores(
        aiRows.map((r) => r.scores.full[modelKey]),
        realRows.map((r) => r.scores.full[modelKey]),
      ),
      rect: summarizeScores(
        aiRows.map((r) => r.scores.rect[modelKey]),
        realRows.map((r) => r.scores.rect[modelKey]),
      ),
      rectMultiView: summarizeScores(
        aiRows.map((r) => r.scores.rectMultiView[modelKey]),
        realRows.map((r) => r.scores.rectMultiView[modelKey]),
      ),
      notchMultiView: summarizeScores(
        aiRows.map((r) => r.scores.notchMultiView[modelKey]),
        realRows.map((r) => r.scores.notchMultiView[modelKey]),
      ),
      quadSubsetMultiView: summarizeScores(
        aiQ.map((r) => r.scores.rectMultiView[modelKey]),
        realQ.map((r) => r.scores.rectMultiView[modelKey]),
      ),
    };
  }

  await writeFile(
    OUT_JSON,
    JSON.stringify(
      {
        generatedAt: new Date().toISOString(),
        counts: {
          aiTotal: aiRows.length,
          realTotal: realRows.length,
          aiQuadDetected: aiQ.length,
          realQuadDetected: realQ.length,
        },
        excludedAiIds: [...EXCLUDED_AI_IDS],
        summary,
        results,
      },
      null,
      2,
    ),
  );

  const fmtPct = (v) => `${(v * 100).toFixed(1)}%`;
  const modelNames = {
    legacy: "Legacy `commfor-lowq-2026-fp16`",
    vit: `LIVE Standard \`${vitSpec.label}\``,
    dino: `${dinoSpec.label} (solo)`,
    deep: `LIVE Deep Scan (\`${vitWeight.toFixed(2)} ${vitSpec.id} + ${orthoWeight.toFixed(2)} ${dinoSpec.id}\`)`,
  };

  const lines = [
    "# Real Physical-Print Calibration Benchmark (21 Printed-AI vs. 30 Pre-2022 Printed-Real)",
    "",
    `- Generated: \`${new Date().toISOString()}\``,
    `- **Printed-AI photos:** ${aiRows.length} distinct physically printed AI posters, exhibition panels, billboards, banners, signs, and sticker sheets across 8+ real cameras/smartphones (Google Pixel 8 Pro, Samsung Galaxy S23/A52s/A21/A15, Nothing A063, Canon 5D Mark IV, street smartphones).`,
    `- **Printed-Real controls:** ${realRows.length} pre-2022 (\`2012–2021\` EXIF) physically printed human-made posters, menus, exhibition prints, and transit ads across 28 distinct cameras (20 smartphones + 10 dedicated cameras).`,
    `- **Auto-crop coverage (\`PosterQuadNet-v1\` + inner trim):** ${aiQ.length}/${aiRows.length} (${fmtPct(aiQ.length / aiRows.length)}) printed-AI, ${realQ.length}/${realRows.length} (${fmtPct(realQ.length / realRows.length)}) printed-real.`,
    "",
    "## Model Comparison (Auto-Rectified + Resolution-Gated Multi-View on All 51 Real Physical Prints)",
    "",
    "| Model | Full Photo AUC | Single-View Rect AUC | Multi-View AUC (No Notch) | Multi-View + FFT Notch AUC | AI Med / Real Med | @0.94 Rec (FPR) | @0.965 Rec (FPR) |",
    "| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
  ];

  for (const key of ["legacy", "vit", "dino", "deep"]) {
    const s = summary[key];
    if (!s) continue;
    const t = (x) => s.rectMultiView.thresholds.find((z) => z.thr === x);
    const fmt = (x) => `${fmtPct(t(x).aiRecall)} (${fmtPct(t(x).realFpr)})`;
    lines.push(
      `| ${modelNames[key]} | ${s.full.rocAuc.toFixed(4)} | ${s.rect.rocAuc.toFixed(4)} | **${s.rectMultiView.rocAuc.toFixed(4)}** | ${s.notchMultiView.rocAuc.toFixed(4)} | ${s.rectMultiView.aiMedian.toFixed(3)} / ${s.rectMultiView.realMedian.toFixed(3)} | ${fmt(0.94)} | ${fmt(0.965)} |`,
    );
  }

  lines.push(
    "",
    "## Auto-Rectified Subset Only (`PosterQuadNet-v1` detected: 14 AI vs. 17 Pre-2022 Real)",
    "",
    "| Model | Multi-View ROC-AUC | AI Med / Real Med | @0.78 Rec (FPR) | @0.85 Rec (FPR) | @0.94 Rec (FPR) | @0.965 Rec (FPR) |",
    "| --- | ---: | :---: | ---: | ---: | ---: | ---: |",
  );
  for (const key of ["legacy", "vit", "dino", "deep"]) {
    const s = summary[key];
    if (!s) continue;
    const q = s.quadSubsetMultiView;
    const t = (x) => q.thresholds.find((z) => z.thr === x);
    const fmt = (x) => `${fmtPct(t(x).aiRecall)} (${fmtPct(t(x).realFpr)})`;
    lines.push(
      `| ${modelNames[key]} | **${q.rocAuc.toFixed(4)}** | ${q.aiMedian.toFixed(3)} / ${q.realMedian.toFixed(3)} | ${fmt(0.78)} | ${fmt(0.85)} | ${fmt(0.94)} | ${fmt(0.965)} |`,
    );
  }

  lines.push(
    "",
    `- Current live \`PRINT_POSTER_THRESHOLDS\`: \`noStrongMax=${PRINT_POSTER_THRESHOLDS.noStrongMax}\`, \`moderateMin=${PRINT_POSTER_THRESHOLDS.moderateMin}\`, \`strongMin=${PRINT_POSTER_THRESHOLDS.strongMin}\`.`,
  );

  await writeFile(OUT_MD, `${lines.join("\n")}\n`);
  console.log("\n" + lines.join("\n"));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
