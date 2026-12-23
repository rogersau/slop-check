import { createHash } from "node:crypto";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const root = fileURLToPath(new URL("../", import.meta.url));
const manifest = JSON.parse(
  await readFile(join(root, "experiments/visual-clues/evaluation-manifest.json"), "utf8"),
);
const output = join(root, ".cache/visual-clues-eval");
const hash = (value) => createHash("sha256").update(value).digest("hex");
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const USER_AGENT =
  "SlopCheckEvalCorpus/1.0 (https://github.com/rogersau/image-provenance; open-source evaluation benchmark)";

let browser = null;
try {
  for (const sample of manifest.samples) {
    const destination = join(output, sample.path);
    const cached = await readFile(destination).catch(() => null);
    if (cached && cached.length === sample.bytes && hash(cached) === sample.sha256) {
      console.log(`Verified cached ${sample.id}`);
      continue;
    }
    let bytes;
    if (sample.label === "screenshot") {
      const fixtureHtml = sample.fixtureHtml ?? "experiments/visual-clues/fixtures/screenshot.html";
      browser ??= await chromium.launch();
      const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
      try {
        await page.route("**/*", (route) => route.abort());
        await page.setContent(await readFile(join(root, fixtureHtml), "utf8"));
        bytes = await page.screenshot();
      } finally {
        await page.close();
      }
    } else {
      const url = new URL(sample.downloadUrl);
      if (url.protocol !== "https:") throw new Error("Expected a public HTTPS fixture URL");
      let response = null;
      for (let attempt = 1; attempt <= 3; attempt++) {
        response = await fetch(url, {
          headers: { "User-Agent": USER_AGENT },
          signal: AbortSignal.timeout(30_000),
        });
        if (response.status === 429 && attempt < 3) {
          await sleep(3000 * attempt);
          continue;
        }
        break;
      }
      if (!response || !response.ok || !response.body) {
        throw new Error(
          `${sample.id}: source returned ${response?.status ?? "error"}; stop and respect its access limits.`,
        );
      }
      let size = 0;
      const chunks = [];
      for await (const chunk of response.body) {
        size += chunk.byteLength;
        if (size > sample.bytes) throw new Error(`Source bytes changed: ${sample.id}`);
        chunks.push(chunk);
      }
      bytes = Buffer.concat(chunks);
      if (url.hostname.includes("wikimedia.org")) await sleep(600);
    }
    if (bytes.length !== sample.bytes || hash(bytes) !== sample.sha256) {
      throw new Error(
        `${sample.id}: source bytes or local screenshot rendering changed. Do not mix it into the recorded benchmark.`,
      );
    }
    await mkdir(dirname(destination), { recursive: true });
    await writeFile(destination, bytes);
    console.log(`Prepared ${sample.id}`);
  }
} finally {
  await browser?.close();
}

await mkdir(output, { recursive: true });
await writeFile(join(output, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
