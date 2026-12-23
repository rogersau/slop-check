#!/usr/bin/env node
// Runs real in-browser ONNX Runtime Web inference across multiple candidate models
// on the frozen, SHA-256-verified local evaluation corpus.
// Zero image uploads, zero remote model fetches during evaluation, zero fabricated metrics.
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { cpus, homedir } from "node:os";
import { join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, firefox, webkit } from "@playwright/test";

const root = fileURLToPath(new URL("../", import.meta.url));
const dataRoot = join(root, ".cache/visual-clues-eval");
const modelPublicRoot = join(root, ".cache/visual-clues-model/public");
const VARIANTS = ["original", "jpeg-65", "resize-128", "center-crop-70"];

const argv = process.argv.slice(2);
const browserName = argv.find((a) => ["chromium", "firefox", "webkit"].includes(a)) ?? "chromium";
const filterArg = argv.find((a) => a.startsWith("--models="));
const filterIds = filterArg
  ? new Set(filterArg.slice("--models=".length).split(",").filter(Boolean))
  : null;
const variantsArg = argv.find((a) => a.startsWith("--variants="));
const activeVariants = variantsArg
  ? variantsArg
      .slice("--variants=".length)
      .split(",")
      .filter((v) => VARIANTS.includes(v))
  : VARIANTS;
const concArg = argv.find((a) => a.startsWith("--concurrency="));
const concurrency = Math.max(
  1,
  Math.min(6, Number(concArg?.slice("--concurrency=".length) ?? 3) || 3),
);

function findChromiumFallback() {
  const base = join(homedir(), ".cache/ms-playwright");
  if (!existsSync(base)) return undefined;
  for (const entry of readdirSync(base).sort().reverse()) {
    if (entry.startsWith("chromium-")) {
      const p = join(base, entry, "chrome-linux64/chrome");
      if (existsSync(p)) return p;
    }
  }
  return undefined;
}

async function launchBrowser(name) {
  const engine = { chromium, firefox, webkit }[name];
  if (!engine) throw new Error("Choose chromium, firefox, or webkit.");
  try {
    return await engine.launch();
  } catch (err) {
    if (name === "chromium") {
      const executablePath = findChromiumFallback();
      if (executablePath) return await chromium.launch({ executablePath });
    }
    throw err;
  }
}

async function isServerUp(url) {
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(1500) });
    return r.ok;
  } catch {
    return false;
  }
}

async function ensureDevServer() {
  const url = "http://127.0.0.1:4176/benchmark.html";
  if (await isServerUp(url)) return null;
  const child = spawn("pnpm", ["visual:dev"], {
    cwd: root,
    detached: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  for (let i = 0; i < 60; i++) {
    if (await isServerUp(url)) return child;
    await new Promise((r) => setTimeout(r, 250));
  }
  try {
    process.kill(-child.pid, "SIGTERM");
  } catch {
    child.kill("SIGTERM");
  }
  throw new Error("Timed out waiting for visual-clues Vite server on 127.0.0.1:4176");
}

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length / 2;
  return sorted.length % 2 === 1 ? sorted[Math.floor(mid)] : (sorted[mid - 1] + sorted[mid]) / 2;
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

function computeTprAtMaxFpr(posScores, negScores, maxFpr = 0.05) {
  if (!posScores.length || !negScores.length) return { tpr: 0, fpr: 0, threshold: 0.5 };
  const unique = [...new Set([...posScores, ...negScores, 0, 1])].sort((a, b) => a - b);
  const thresholds = [0];
  for (let i = 0; i < unique.length - 1; i++) {
    thresholds.push((unique[i] + unique[i + 1]) / 2);
  }
  thresholds.push(1.0001);

  let best = { tpr: 0, fpr: 0, threshold: 1 };
  for (const t of thresholds) {
    const fpr = negScores.filter((s) => s >= t).length / negScores.length;
    if (fpr <= maxFpr + 1e-12) {
      const tpr = posScores.filter((s) => s >= t).length / posScores.length;
      if (
        tpr > best.tpr ||
        (tpr === best.tpr && fpr < best.fpr) ||
        (tpr === best.tpr && fpr === best.fpr && Math.abs(t - 0.5) < Math.abs(best.threshold - 0.5))
      ) {
        best = { tpr, fpr, threshold: t };
      }
    }
  }
  return best;
}

function computeCalibratedOperatingPoint(origRows, jpegRows) {
  const validOrig = origRows.filter((r) => Number.isFinite(r.score));
  const posOrig = validOrig.filter((r) => r.label === "generated").map((r) => r.score);
  const negOrig = validOrig.filter((r) => r.label !== "generated").map((r) => r.score);
  const negJpeg = jpegRows
    .filter((r) => Number.isFinite(r.score) && r.label !== "generated")
    .map((r) => r.score);
  const combinedNeg = [...negOrig, ...negJpeg];

  // Primary threshold: maximize TPR while keeping FPR <= 6% on original negatives (at most 1/18 FP).
  const operating = computeTprAtMaxFpr(posOrig, negOrig, 0.06);
  // Strong threshold: keep FPR <= 5% across original + JPEG-65 negatives.
  const strong = computeTprAtMaxFpr(posOrig, combinedNeg.length ? combinedNeg : negOrig, 0.05);

  // Low threshold (no-strong-ai-visual): highest threshold below operating with <= 15% FNR on original AI.
  const sortedPos = [...posOrig].sort((a, b) => a - b);
  const lowIdx = Math.max(0, Math.floor(sortedPos.length * 0.15));
  const rawLow = sortedPos.length ? sortedPos[lowIdx] : 0.2;
  const threshold = Number(Math.min(0.95, Math.max(0.15, operating.threshold)).toFixed(3));
  const highBand = Number(Math.min(0.98, Math.max(threshold, strong.threshold)).toFixed(3));
  const lowBand = Number(Math.max(0.05, Math.min(threshold - 0.05, rawLow)).toFixed(3));

  return {
    threshold,
    abstentionBand: [lowBand, highBand],
  };
}

function evaluateVariantRows(rows, threshold) {
  const valid = rows.filter((r) => Number.isFinite(r.score));
  const pos = valid.filter((r) => r.label === "generated");
  const neg = valid.filter((r) => r.label !== "generated");
  const posScores = pos.map((r) => r.score);
  const negScores = neg.map((r) => r.score);

  const tp = pos.filter((r) => r.score >= threshold).length;
  const fn = pos.length - tp;
  const fp = neg.filter((r) => r.score >= threshold).length;
  const tn = neg.length - fp;

  const aiRecall = pos.length ? tp / pos.length : 0;
  const nonAiFpr = neg.length ? fp / neg.length : 0;
  const rocAuc = computeRocAuc(posScores, negScores);
  const tprAt5 = computeTprAtMaxFpr(posScores, negScores, 0.05);

  const byGenerator = {};
  for (const r of pos) {
    const fam = r.generatorFamily ?? r.generator ?? "Unknown";
    byGenerator[fam] ??= { detected: 0, total: 0, tpr: 0 };
    byGenerator[fam].total += 1;
    if (r.score >= threshold) byGenerator[fam].detected += 1;
  }
  for (const fam of Object.keys(byGenerator)) {
    byGenerator[fam].tpr = byGenerator[fam].total
      ? Number((byGenerator[fam].detected / byGenerator[fam].total).toFixed(4))
      : 0;
  }

  const byNegativeCategory = {};
  let worstSubgroupFpr = 0;
  for (const r of neg) {
    const cat = r.label;
    byNegativeCategory[cat] ??= { falsePositives: 0, total: 0, fpr: 0 };
    byNegativeCategory[cat].total += 1;
    if (r.score >= threshold) byNegativeCategory[cat].falsePositives += 1;
  }
  for (const cat of Object.keys(byNegativeCategory)) {
    const fpr = byNegativeCategory[cat].total
      ? byNegativeCategory[cat].falsePositives / byNegativeCategory[cat].total
      : 0;
    byNegativeCategory[cat].fpr = Number(fpr.toFixed(4));
    if (fpr > worstSubgroupFpr) worstSubgroupFpr = fpr;
  }

  const atHalfTp = pos.filter((r) => r.score >= 0.5).length;
  const atHalfFp = neg.filter((r) => r.score >= 0.5).length;

  return {
    samples: rows.length,
    errors: rows.length - valid.length,
    generated: pos.length,
    nonGenerated: neg.length,
    threshold,
    truePositive: tp,
    falseNegative: fn,
    falsePositive: fp,
    trueNegative: tn,
    aiRecall: Number(aiRecall.toFixed(4)),
    nonAiFpr: Number(nonAiFpr.toFixed(4)),
    worstSubgroupFpr: Number(worstSubgroupFpr.toFixed(4)),
    tprAt5Fpr: Number(tprAt5.tpr.toFixed(4)),
    rocAuc: Number(rocAuc.toFixed(4)),
    atHalf: {
      aiRecall: pos.length ? Number((atHalfTp / pos.length).toFixed(4)) : 0,
      nonAiFpr: neg.length ? Number((atHalfFp / neg.length).toFixed(4)) : 0,
      truePositive: atHalfTp,
      falsePositive: atHalfFp,
    },
    medianInferenceMs: median(valid.map((r) => r.inferenceMs))
      ? Number(median(valid.map((r) => r.inferenceMs)).toFixed(1))
      : null,
    byGenerator,
    byNegativeCategory,
  };
}

const manifest = JSON.parse(await readFile(join(dataRoot, "manifest.json"), "utf8"));
const samples = manifest.samples;
if (!Array.isArray(samples) || samples.length < 1 || samples.length > 60) {
  throw new Error("Expected 1–60 documented evaluation samples.");
}

// Pre-verify every corpus image SHA-256 hash.
const verifiedPaths = new Map();
for (const sample of samples) {
  if (!["photo", "generated", "artwork", "screenshot"].includes(sample.label)) {
    throw new Error(`Unknown ground-truth category for ${sample.id}`);
  }
  const fullPath = resolve(dataRoot, sample.path);
  if (!fullPath.startsWith(dataRoot + sep)) {
    throw new Error("Evaluation path escapes the local corpus");
  }
  const bytes = await readFile(fullPath);
  const actualSha = createHash("sha256").update(bytes).digest("hex");
  if (!sample.sha256 || sample.sha256 !== actualSha) {
    throw new Error(`Fixture hash mismatch: ${sample.id}`);
  }
  verifiedPaths.set(sample.id, fullPath);
}

const catalog = JSON.parse(
  await readFile(join(root, "experiments/visual-clues/candidates.json"), "utf8"),
);
const candidates = filterIds
  ? catalog.candidates.filter((c) => filterIds.has(c.id))
  : catalog.candidates;
if (!candidates.length) throw new Error("No candidates selected for benchmark.");

// Pre-verify every candidate ONNX file hash before starting browser.
for (const c of candidates) {
  const modelPath = join(modelPublicRoot, "models", c.localDir, c.onnxPath);
  const bytes = await readFile(modelPath);
  const actualSha = createHash("sha256").update(bytes).digest("hex");
  if (bytes.length !== c.bytes || actualSha !== c.sha256) {
    throw new Error(`Candidate model integrity mismatch for ${c.id}: ${modelPath}`);
  }
}

const serverChild = await ensureDevServer();
const browser = await launchBrowser(browserName);

try {
  const externalRequests = [];
  const modelReports = new Array(candidates.length);
  const rawRowsByModel = {};

  async function runCandidate(candidate, index) {
    const context = await browser.newContext();
    const page = await context.newPage();
    try {
      await context.route("**/*", (route) => {
        const request = route.request();
        const url = new URL(request.url());
        if (url.origin !== "http://127.0.0.1:4176" || request.method() !== "GET") {
          externalRequests.push({ url: url.href, method: request.method() });
          return route.abort();
        }
        return route.fallback();
      });

      await page.goto("http://127.0.0.1:4176/benchmark.html");
      await page.waitForFunction(() => typeof window.visualBenchmark?.loadCandidate === "function");

      console.log(
        `\n=== [${index + 1}/${candidates.length}] Benchmarking ${candidate.id} (${(candidate.bytes / 1048576).toFixed(1)} MiB) ===`,
      );
      let loaded;
      try {
        loaded = await page.evaluate((cfg) => window.visualBenchmark.loadCandidate(cfg), candidate);
      } catch (error) {
        console.error(
          `FAILED to load ${candidate.id}:`,
          error instanceof Error ? error.message : error,
        );
        modelReports[index] = {
          id: candidate.id,
          label: candidate.label,
          repoId: candidate.repoId,
          revision: candidate.revision,
          license: candidate.license,
          sizeBytes: candidate.bytes,
          backend: "wasm",
          preprocessing: `${candidate.preprocessingMode} (${candidate.preprocess.resample})`,
          status: "error",
          error: error instanceof Error ? error.message : String(error),
        };
        return;
      }

      console.log(
        `[${candidate.id}] Loaded in ${Math.round(loaded.loadMs)} ms (input=${loaded.inputName}, output=${loaded.outputName})`,
      );

      const rows = [];
      for (const sample of samples) {
        const filePath = verifiedPaths.get(sample.id);
        await page.setInputFiles("#image", filePath);
        const results = await page.evaluate(async (variants) => {
          const original = document.querySelector("#image").files[0];
          const out = [];
          for (const variant of variants) {
            let input = original;
            if (variant !== "original") {
              const bitmap = await createImageBitmap(original);
              let width = bitmap.width;
              let height = bitmap.height;
              if (variant === "resize-128") {
                const scale = Math.min(1, 128 / Math.max(width, height));
                width = Math.max(1, Math.round(width * scale));
                height = Math.max(1, Math.round(height * scale));
              }
              if (variant === "center-crop-70") {
                width = Math.max(1, Math.round(width * 0.7));
                height = Math.max(1, Math.round(height * 0.7));
              }
              const canvas = new OffscreenCanvas(width, height);
              const ctx = canvas.getContext("2d");
              ctx.fillStyle = "white";
              ctx.fillRect(0, 0, width, height);
              if (variant === "center-crop-70") {
                ctx.drawImage(
                  bitmap,
                  (bitmap.width - width) / 2,
                  (bitmap.height - height) / 2,
                  width,
                  height,
                  0,
                  0,
                  width,
                  height,
                );
              } else {
                ctx.drawImage(bitmap, 0, 0, width, height);
              }
              bitmap.close();
              input = await canvas.convertToBlob(
                variant === "jpeg-65"
                  ? { type: "image/jpeg", quality: 0.65 }
                  : { type: "image/png" },
              );
            }
            try {
              const res = await window.visualBenchmark.inferBlob(input);
              out.push({ variant, ...res });
            } catch (error) {
              out.push({
                variant,
                error: error instanceof Error ? error.message : "Inference failed",
              });
            }
          }
          return out;
        }, activeVariants);

        if (results[0]?.hashSha256 && results[0].hashSha256 !== sample.sha256) {
          throw new Error(`Browser original-byte mismatch for ${sample.id}`);
        }
        for (const r of results) {
          rows.push({
            id: sample.id,
            label: sample.label,
            generator: sample.generator ?? null,
            generatorFamily: sample.generatorFamily ?? null,
            ...r,
          });
        }
      }

      rawRowsByModel[candidate.id] = rows;

      const origRows = rows.filter((r) => r.variant === "original");
      const jpegRows = rows.filter((r) => r.variant === "jpeg-65");
      const { threshold, abstentionBand } = computeCalibratedOperatingPoint(origRows, jpegRows);

      const variantsSummary = {};
      for (const v of activeVariants) {
        variantsSummary[v] = evaluateVariantRows(
          rows.filter((r) => r.variant === v),
          threshold,
        );
      }

      const origMetrics = variantsSummary.original;
      console.log(
        `  [${candidate.id}] AUC=${origMetrics.rocAuc.toFixed(3)} | TPR@<=5%FPR=${(origMetrics.tprAt5Fpr * 100).toFixed(1)}% | @t=${threshold}: Recall=${(origMetrics.aiRecall * 100).toFixed(1)}% FPR=${(origMetrics.nonAiFpr * 100).toFixed(1)}% WorstSubFPR=${(origMetrics.worstSubgroupFpr * 100).toFixed(1)}% | JPEG65 AUC=${variantsSummary["jpeg-65"]?.rocAuc?.toFixed(3) ?? "n/a"} | resize128 AUC=${variantsSummary["resize-128"]?.rocAuc?.toFixed(3) ?? "n/a"} | crop70 AUC=${variantsSummary["center-crop-70"]?.rocAuc?.toFixed(3) ?? "n/a"} | med=${origMetrics.medianInferenceMs}ms`,
      );

      modelReports[index] = {
        id: candidate.id,
        label: candidate.label,
        repoId: candidate.repoId,
        revision: candidate.revision,
        onnxPath: candidate.onnxPath,
        sha256: candidate.sha256,
        license: candidate.license,
        sizeBytes: candidate.bytes,
        backend: loaded.backend,
        preprocessing: `${candidate.preprocessingMode} (${candidate.preprocess.resample})`,
        status: "experimental",
        variants: variantsSummary,
        overall: {
          aiRecall: origMetrics.aiRecall,
          nonAiFpr: origMetrics.nonAiFpr,
          worstSubgroupFpr: origMetrics.worstSubgroupFpr,
          tprAt5Fpr: origMetrics.tprAt5Fpr,
          rocAuc: origMetrics.rocAuc,
          threshold,
          abstentionBand,
          loadMs: Number(loaded.loadMs.toFixed(1)),
          medianInferenceMs: origMetrics.medianInferenceMs,
        },
        byGenerator: origMetrics.byGenerator,
        byNegativeCategory: origMetrics.byNegativeCategory,
      };
    } finally {
      await context.close();
    }
  }

  let nextIdx = 0;
  const workerCount = Math.min(concurrency, candidates.length);
  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (nextIdx < candidates.length) {
        const i = nextIdx++;
        await runCandidate(candidates[i], i);
      }
    }),
  );

  if (externalRequests.length > 0) {
    throw new Error(`Browser attempted external requests: ${JSON.stringify(externalRequests)}`);
  }

  // Evaluate candidate ensemble of top 2 distinct-repo valid models if >= 2 succeeded.
  const validModels = modelReports
    .filter((m) => m.overall && Number.isFinite(m.overall.rocAuc))
    .sort(
      (a, b) => b.overall.rocAuc - a.overall.rocAuc || b.overall.tprAt5Fpr - a.overall.tprAt5Fpr,
    );

  let ensembleCandidate = null;
  if (validModels.length >= 2) {
    const primary = validModels[0];
    const partner = validModels.find((m) => m.repoId !== primary.repoId);
    if (partner) {
      const pRows = rawRowsByModel[primary.id];
      const qRows = rawRowsByModel[partner.id];
      const qMap = new Map(qRows.map((r) => [`${r.id}::${r.variant}`, r]));
      // Test 0.65 / 0.35 weighted blend (primary heavier)
      const ensRows = pRows.map((r) => {
        const other = qMap.get(`${r.id}::${r.variant}`);
        const score =
          Number.isFinite(r.score) && other && Number.isFinite(other.score)
            ? 0.65 * r.score + 0.35 * other.score
            : r.score;
        return {
          ...r,
          score,
          inferenceMs: (r.inferenceMs ?? 0) + (other?.inferenceMs ?? 0),
        };
      });
      const { threshold, abstentionBand } = computeCalibratedOperatingPoint(
        ensRows.filter((r) => r.variant === "original"),
        ensRows.filter((r) => r.variant === "jpeg-65"),
      );
      const variantsSummary = {};
      for (const v of activeVariants) {
        variantsSummary[v] = evaluateVariantRows(
          ensRows.filter((r) => r.variant === v),
          threshold,
        );
      }
      const origMetrics = variantsSummary.original;
      ensembleCandidate = {
        id: `ensemble-${primary.id}+${partner.id}`,
        label: `Weighted Ensemble (0.65× ${primary.id} + 0.35× ${partner.id})`,
        repoId: `${primary.repoId} + ${partner.repoId}`,
        revision: `${primary.revision.slice(0, 8)}+${partner.revision.slice(0, 8)}`,
        license: `${primary.license}; ${partner.license}`,
        sizeBytes: primary.sizeBytes + partner.sizeBytes,
        backend: "wasm",
        preprocessing: "pil-parity (per-model exact kernel)",
        status: "experimental",
        members: [
          { id: primary.id, weight: 0.65 },
          { id: partner.id, weight: 0.35 },
        ],
        variants: variantsSummary,
        overall: {
          aiRecall: origMetrics.aiRecall,
          nonAiFpr: origMetrics.nonAiFpr,
          worstSubgroupFpr: origMetrics.worstSubgroupFpr,
          tprAt5Fpr: origMetrics.tprAt5Fpr,
          rocAuc: origMetrics.rocAuc,
          threshold,
          abstentionBand,
          loadMs: Number((primary.overall.loadMs + partner.overall.loadMs).toFixed(1)),
          medianInferenceMs: origMetrics.medianInferenceMs,
        },
        byGenerator: origMetrics.byGenerator,
        byNegativeCategory: origMetrics.byNegativeCategory,
      };
      modelReports.push(ensembleCandidate);
      console.log(
        `\n=== Ensemble (${primary.id} + ${partner.id}) ===\n  => AUC=${origMetrics.rocAuc.toFixed(3)} | TPR@<=5%FPR=${(origMetrics.tprAt5Fpr * 100).toFixed(1)}% | @t=${threshold}: Recall=${(origMetrics.aiRecall * 100).toFixed(1)}% FPR=${(origMetrics.nonAiFpr * 100).toFixed(1)}% | JPEG65 AUC=${variantsSummary["jpeg-65"]?.rocAuc?.toFixed(3) ?? "n/a"}`,
      );
    }
  }

  // Pick recommended model: balance original + JPEG-65 + resize-128 + crop-70 AUC,
  // TPR@<=5%FPR, low JPEG-65 FPR, and browser-practical download size (<=100 MiB).
  const ranked = modelReports
    .filter((m) => m.overall && m.sizeBytes <= 100 * 1024 * 1024)
    .sort((a, b) => {
      const composite = (m) =>
        m.overall.rocAuc * 0.3 +
        (m.variants["jpeg-65"]?.rocAuc ?? m.overall.rocAuc) * 0.2 +
        (m.variants["resize-128"]?.rocAuc ?? m.overall.rocAuc) * 0.15 +
        (m.variants["center-crop-70"]?.rocAuc ?? m.overall.rocAuc) * 0.1 +
        m.overall.tprAt5Fpr * 0.15 +
        (1 - (m.variants["jpeg-65"]?.nonAiFpr ?? m.overall.nonAiFpr)) * 0.05 +
        (1 - m.overall.worstSubgroupFpr) * 0.05;
      return composite(b) - composite(a);
    });

  const recommendedModelId = ranked[0]?.id ?? validModels[0]?.id ?? null;
  for (const m of modelReports) {
    if (m.id === recommendedModelId) {
      m.status = "recommended";
    } else if (m.id.startsWith("distilled-q8-canvas")) {
      m.status = "baseline-deprecated";
    }
  }

  const corpusByGenerator = {};
  const corpusByNegative = {};
  for (const s of samples) {
    if (s.label === "generated") {
      const fam = s.generatorFamily ?? s.generator ?? "Unknown";
      corpusByGenerator[fam] = (corpusByGenerator[fam] ?? 0) + 1;
    } else {
      corpusByNegative[s.label] = (corpusByNegative[s.label] ?? 0) + 1;
    }
  }

  const limitations = [
    `Measured on ${samples.length} independent public images (${samples.filter((s) => s.label === "generated").length} AI-generated across ${Object.keys(corpusByGenerator).length} generator families, ${samples.filter((s) => s.label !== "generated").length} non-AI across photos, historical artwork, and UI screenshots).`,
    "Transformed variants (JPEG-65, 128px resize, 70% center crop) are derived from the same source images and are not independent samples.",
    "Small-sample thresholds and ROC-AUC estimates carry meaningful confidence intervals; raw visual scores are not calibrated authorship probabilities.",
    "Severe downscaling (128px), heavy multi-hop re-encoding, partial AI inpainting/edits, and unseen future generators can degrade recall.",
    "Visual model clues never override cryptographic C2PA provenance and never prove human authorship when negative.",
  ];

  const benchmarkSummary = {
    schemaVersion: "1.0.0",
    evaluatedAt: new Date().toISOString(),
    browser: browserName,
    browserVersion: browser.version(),
    platform: process.platform,
    cpu: cpus()[0]?.model ?? "unknown",
    runtime:
      "@huggingface/transformers 4.3.0; onnxruntime-web WASM (single-threaded); local-only assets",
    corpus: {
      total: samples.length,
      generated: samples.filter((s) => s.label === "generated").length,
      nonGenerated: samples.filter((s) => s.label !== "generated").length,
      byGenerator: corpusByGenerator,
      byNegativeCategory: corpusByNegative,
    },
    recommendedModelId,
    models: modelReports,
    externalRequests,
    limitations,
  };

  // Write sanitized summary for git + Panel 07 fallback
  const latestPath = join(root, "experiments/visual-clues/results/latest-benchmark.json");
  await mkdir(join(root, "experiments/visual-clues/results"), { recursive: true });
  await writeFile(latestPath, JSON.stringify(benchmarkSummary, null, 2) + "\n");

  // Write full validation artifact for local validation dashboard
  const validationDir = join(root, ".cache/validation-results");
  await mkdir(validationDir, { recursive: true });
  await writeFile(
    join(validationDir, "ai-detection-benchmark.json"),
    JSON.stringify(benchmarkSummary, null, 2) + "\n",
  );

  // Write detailed per-sample observations into ignored visual-clues-results cache
  const rawDir = join(root, ".cache/visual-clues-results");
  await mkdir(rawDir, { recursive: true });
  await writeFile(
    join(rawDir, `${browserName}-multimodel.json`),
    JSON.stringify({ ...benchmarkSummary, rowsByModel: rawRowsByModel }, null, 2) + "\n",
  );

  console.log(`\n=== RECOMMENDED MODEL: ${recommendedModelId} ===`);
  console.log(`Wrote ${latestPath}`);
  console.log(`Wrote ${join(validationDir, "ai-detection-benchmark.json")}`);
} finally {
  await browser.close();
  if (serverChild?.pid) {
    try {
      process.kill(-serverChild.pid, "SIGTERM");
    } catch {
      serverChild.kill("SIGTERM");
    }
  }
}
