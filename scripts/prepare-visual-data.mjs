import { createHash } from "node:crypto";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const root = fileURLToPath(new URL("../", import.meta.url));
const manifest = JSON.parse(await readFile(join(root, "experiments/visual-clues/evaluation-manifest.json"), "utf8"));
const output = join(root, ".cache/visual-clues-eval");
const hash = (value) => createHash("sha256").update(value).digest("hex");
for (const sample of manifest.samples) {
  const destination = join(output, sample.path);
  const cached = await readFile(destination).catch(() => null);
  if (cached && hash(cached) === sample.sha256) {
    console.log(`Verified cached ${sample.id}`);
    continue;
  }
  let bytes;
  if (sample.label === "screenshot") {
    const browser = await chromium.launch();
    try {
      const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
      await page.route("**/*", (route) => route.abort());
      await page.setContent(await readFile(join(root, "experiments/visual-clues/fixtures/screenshot.html"), "utf8"));
      bytes = await page.screenshot();
    } finally { await browser.close(); }
  } else {
    const url = new URL(sample.downloadUrl);
    if (url.protocol !== "https:") throw new Error("Expected a public HTTPS fixture URL");
    const response = await fetch(url, { signal: AbortSignal.timeout(30_000) });
    if (!response.ok || !response.body) throw new Error(`${sample.id}: source returned ${response.status}; stop and respect its access limits.`);
    let size = 0;
    const chunks = [];
    for await (const chunk of response.body) {
      size += chunk.byteLength;
      if (size > sample.bytes) throw new Error(`Source bytes changed: ${sample.id}`);
      chunks.push(chunk);
    }
    bytes = Buffer.concat(chunks);
  }
  if (bytes.length !== sample.bytes || hash(bytes) !== sample.sha256) {
    throw new Error(`${sample.id}: source bytes or local screenshot rendering changed. Do not mix it into the recorded benchmark.`);
  }
  await mkdir(dirname(destination), { recursive: true });
  await writeFile(destination, bytes);
  console.log(`Prepared ${sample.id}`);
}
await mkdir(output, { recursive: true });
await writeFile(join(output, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
