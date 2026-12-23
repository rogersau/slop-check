// Fetches public model assets only. It never reads or uploads evaluation images.
import { createHash } from "node:crypto";
import { readFile, writeFile, mkdir, copyFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const publicRoot = join(root, ".cache/visual-clues-model/public");
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
const args = new Set(process.argv.slice(2));
const includeAllCandidates = args.has("--all") || args.has("--candidates");

async function downloadAndVerify(
  repoId,
  revision,
  remotePath,
  destination,
  expectedBytes,
  expectedSha256,
) {
  const existing = await readFile(destination).catch(() => null);
  if (existing && existing.length === expectedBytes && hash(existing) === expectedSha256) {
    console.log(`Verified cached ${remotePath} (${expectedBytes} bytes)`);
    return;
  }
  const url = `https://huggingface.co/${repoId}/resolve/${revision}/${remotePath}`;
  console.log(
    `Downloading ${repoId}@${revision.slice(0, 8)}/${remotePath} (${(expectedBytes / 1048576).toFixed(1)} MiB)...`,
  );
  const response = await fetch(url, { signal: AbortSignal.timeout(180_000) });
  if (!response.ok || !response.body) {
    throw new Error(`Model download failed (${response.status}) for ${url}`);
  }
  const chunks = [];
  let size = 0;
  for await (const chunk of response.body) {
    size += chunk.byteLength;
    if (size > expectedBytes) throw new Error(`Unexpected model size: ${remotePath}`);
    chunks.push(chunk);
  }
  const bytes = Buffer.concat(chunks);
  if (size !== expectedBytes || hash(bytes) !== expectedSha256) {
    throw new Error(
      `Model integrity check failed for ${remotePath}: got ${size} bytes / ${hash(bytes)}`,
    );
  }
  await mkdir(dirname(destination), { recursive: true });
  await writeFile(destination, bytes);
  console.log(`Downloaded and verified ${remotePath} (${size} bytes)`);
}

// Always prepare the pinned single-model prototype assets for `experiments/visual-clues`.
const model = JSON.parse(await readFile(join(root, "experiments/visual-clues/model.json"), "utf8"));
for (const file of model.files) {
  const destination = join(publicRoot, "models", model.localName, file.path);
  await downloadAndVerify(
    model.id,
    model.revision,
    file.path,
    destination,
    file.bytes,
    file.sha256,
  );
}

// Optionally prepare all candidate ONNX models for multi-model benchmarking.
if (includeAllCandidates) {
  const catalog = JSON.parse(
    await readFile(join(root, "experiments/visual-clues/candidates.json"), "utf8"),
  );
  const seen = new Set();
  for (const candidate of catalog.candidates) {
    const key = `${candidate.localDir}/${candidate.onnxPath}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const destination = join(publicRoot, "models", candidate.localDir, candidate.onnxPath);
    await downloadAndVerify(
      candidate.repoId,
      candidate.revision,
      candidate.onnxPath,
      destination,
      candidate.bytes,
      candidate.sha256,
    );
    // Write minimal local config.json so Transformers.js PreTrainedModel loads without remote requests.
    const configPath = join(publicRoot, "models", candidate.localDir, "config.json");
    const existingCfg = await readFile(configPath).catch(() => null);
    if (!existingCfg) {
      await mkdir(dirname(configPath), { recursive: true });
      await writeFile(
        configPath,
        JSON.stringify(
          { model_type: "vit", architectures: ["ViTForImageClassification"] },
          null,
          2,
        ) + "\n",
      );
    }
  }
}

const require = createRequire(import.meta.resolve("@huggingface/transformers"));
const runtime = dirname(require.resolve("onnxruntime-web"));
await mkdir(join(publicRoot, "wasm"), { recursive: true });
for (const file of [
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]) {
  await copyFile(join(runtime, file), join(publicRoot, "wasm", file)).catch(() => {});
}
console.log("Browser runtime copied from the lockfile-pinned package. No image data was sent.");
