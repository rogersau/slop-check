// Runs the actual browser model against local, source-documented evaluation files.
// No image upload, provider API, remote model fetch, or generated labels.
import { chromium, firefox, webkit } from "@playwright/test";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { cpus } from "node:os";

const root = fileURLToPath(new URL("../", import.meta.url));
const dataRoot = join(root, ".cache/visual-clues-eval");
const manifest = JSON.parse(await readFile(join(dataRoot, "manifest.json"), "utf8"));
const model = JSON.parse(await readFile(join(root, "experiments/visual-clues/model.json"), "utf8"));
for (const file of model.files) {
  const bytes = await readFile(join(root, ".cache/visual-clues-model/public/models", model.localName, file.path));
  if (bytes.length !== file.bytes || createHash("sha256").update(bytes).digest("hex") !== file.sha256) {
    throw new Error(`Prepared model integrity mismatch: ${file.path}`);
  }
}
const samples = manifest.samples ?? manifest.images;
if (!Array.isArray(samples) || !samples.length || samples.length > 40) {
  throw new Error("Expected 1–40 documented evaluation samples.");
}
const browserName = process.argv[2] ?? "chromium";
const engine = { chromium, firefox, webkit }[browserName];
if (!engine) throw new Error("Choose chromium, firefox or webkit.");
const browser = await engine.launch();
const context = await browser.newContext();
const page = await context.newPage();
const externalRequests = [];
const requests = new Set();
await context.route("**/*", (route) => {
  const request = route.request();
  const url = new URL(request.url());
  requests.add(url.pathname);
  if (url.origin !== "http://127.0.0.1:4176" || request.method() !== "GET") {
    externalRequests.push({ url: url.href, method: request.method() });
    return route.abort();
  }
  return route.fallback();
});
const rows = [];
try {
  await page.goto("http://127.0.0.1:4176");
  await page.waitForFunction(() => typeof window.visualClues?.evaluate === "function");
  for (const sample of samples) {
    if (!["photo", "generated", "artwork", "screenshot"].includes(sample.label)) {
      throw new Error(`Unknown ground-truth category for ${sample.id}`);
    }
    const path = resolve(dataRoot, sample.path);
    if (!path.startsWith(dataRoot + sep)) throw new Error("Evaluation path escapes the local corpus");
    const bytes = await readFile(path);
    const sha256 = createHash("sha256").update(bytes).digest("hex");
    if (!sample.sha256 || sample.sha256 !== sha256) throw new Error(`Fixture hash mismatch: ${sample.id}`);
    await page.setInputFiles("#image", path);
    const results = await page.evaluate(async () => {
      const original = document.querySelector("#image").files[0];
      const result = [];
      for (const variant of ["original", "jpeg-65", "resize-128", "center-crop-70"]) {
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
            ctx.drawImage(bitmap, (bitmap.width - width) / 2, (bitmap.height - height) / 2,
              width, height, 0, 0, width, height);
          } else ctx.drawImage(bitmap, 0, 0, width, height);
          bitmap.close();
          input = await canvas.convertToBlob(variant === "jpeg-65"
            ? { type: "image/jpeg", quality: 0.65 } : { type: "image/png" });
        }
        try {
          result.push({ variant, ...await window.visualClues.evaluate(input) });
        } catch (error) {
          result.push({ variant, error: error instanceof Error ? error.message : "Inference failed" });
        }
      }
      return result;
    });
    if (results[0]?.hashSha256 && results[0].hashSha256 !== sha256) {
      throw new Error(`Browser original-byte mismatch: ${sample.id}`);
    }
    for (const result of results) rows.push({ id: sample.id, label: sample.label, ...result });
    console.log(`${sample.id}: ${results.map((value) => `${value.variant}=${value.error ? "error" : value.score.toFixed(3)}`).join(" ")}`);
  }
  if (externalRequests.length) throw new Error("Browser attempted external access or an upload");
  const summary = {};
  for (const variant of ["original", "jpeg-65", "resize-128", "center-crop-70"]) {
    const group = rows.filter((row) => row.variant === variant);
    const valid = group.filter((row) => Number.isFinite(row.score));
    const positive = valid.filter((row) => row.label === "generated");
    const negative = valid.filter((row) => row.label !== "generated");
    const timings = valid.map((row) => row.inferenceMs).sort((a, b) => a - b);
    summary[variant] = {
      samples: group.length, errors: group.length - valid.length,
      generated: positive.length, nonGenerated: negative.length,
      argmaxAtHalf: {
        truePositive: positive.filter((row) => row.score >= 0.5).length,
        falseNegative: positive.filter((row) => row.score < 0.5).length,
        falsePositive: negative.filter((row) => row.score >= 0.5).length,
        trueNegative: negative.filter((row) => row.score < 0.5).length,
      },
      exploratoryBands: {
        generatedStrongClue: positive.filter((row) => row.verdict === "visual-clue").length,
        nonGeneratedStrongClue: negative.filter((row) => row.verdict === "visual-clue").length,
        generatedNoStrongClue: positive.filter((row) => row.verdict === "no-strong-clue").length,
        inconclusive: valid.filter((row) => row.verdict === "inconclusive").length,
      },
      medianInferenceMs: timings.length
        ? (timings[Math.floor((timings.length - 1) / 2)] + timings[Math.floor(timings.length / 2)]) / 2
        : null,
    };
  }
  const report = {
    evaluatedAt: new Date().toISOString(), browser: browserName, browserVersion: browser.version(),
    platform: process.platform, cpu: cpus()[0]?.model, model,
    runtime: "@huggingface/transformers 4.3.0; WASM; one thread; browser canvas preprocessing",
    limitations: ["Small selected smoke corpus, not a representative accuracy estimate.",
      "Transformed variants are correlated; do not count them as independent source images.",
      "Possible training overlap is unknown. No probability calibration or production threshold validation.",
      "Timing is a single local run, not a mobile performance claim."],
    externalRequests, modelRequests: [...requests].filter((path) => /^\/(models|wasm)\//.test(path)),
    summary, rows,
  };
  const destination = join(root, ".cache/visual-clues-results");
  await mkdir(destination, { recursive: true });
  await writeFile(join(destination, `${browserName}.json`), JSON.stringify(report, null, 2) + "\n");
  console.log(JSON.stringify(summary, null, 2));
} finally {
  await browser.close();
}
