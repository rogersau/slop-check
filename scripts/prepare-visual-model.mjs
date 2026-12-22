// Fetches public model assets only. It never reads or uploads evaluation images.
import { createHash } from "node:crypto";
import { readFile, writeFile, mkdir, copyFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const model = JSON.parse(await readFile(join(root, "experiments/visual-clues/model.json"), "utf8"));
const publicRoot = join(root, ".cache/visual-clues-model/public");
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");

for (const file of model.files) {
  const destination = join(publicRoot, "models", model.localName, file.path);
  const existing = await readFile(destination).catch(() => null);
  if (existing && existing.length === file.bytes && hash(existing) === file.sha256) {
    console.log(`Verified cached ${file.path}`);
    continue;
  }
  const url = `https://huggingface.co/${model.id}/resolve/${model.revision}/${file.path}`;
  const response = await fetch(url, { signal: AbortSignal.timeout(60_000) });
  if (!response.ok || !response.body) throw new Error(`Model download failed (${response.status})`);
  const chunks = [];
  let size = 0;
  for await (const chunk of response.body) {
    size += chunk.byteLength;
    if (size > file.bytes) throw new Error(`Unexpected model size: ${file.path}`);
    chunks.push(chunk);
  }
  const bytes = Buffer.concat(chunks);
  if (size !== file.bytes || hash(bytes) !== file.sha256) {
    throw new Error(`Model integrity check failed: ${file.path}`);
  }
  await mkdir(dirname(destination), { recursive: true });
  await writeFile(destination, bytes);
  console.log(`Downloaded and verified ${file.path} (${size} bytes)`);
}

const require = createRequire(import.meta.resolve("@huggingface/transformers"));
const runtime = dirname(require.resolve("onnxruntime-web"));
await mkdir(join(publicRoot, "wasm"), { recursive: true });
for (const file of ["ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"]) {
  await copyFile(join(runtime, file), join(publicRoot, "wasm", file));
}
console.log("Browser runtime copied from the lockfile-pinned package. No image data was sent.");
