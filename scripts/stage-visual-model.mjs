#!/usr/bin/env node
/**
 * Stages the pinned active browser visual model into `public/models/<slug>/`
 * as verified same-origin static shards (strictly < 25 MiB per file so
 * Cloudflare Workers Static Assets can serve the model with zero external CDN
 * or third-party model-host requests and zero binary blobs committed to git).
 *
 * Source lookup order (every candidate is strictly SHA-256 verified):
 *   1. Already-staged shards in `public/models/<slug>/` (instant no-op if valid)
 *   2. Local cache under `.cache/visual-clues-eval/models/`
 *   3. Pinned archival release asset (`spec.releaseAssetUrl`)
 */

import { createHash } from "node:crypto";
import { mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ACTIVE_VISUAL_PROFILE, DEEP_VISUAL_PROFILE } from "../src/analysis/visualModel.ts";

const ROOT = fileURLToPath(new URL("../", import.meta.url));
const PUBLIC_MODELS_DIR = join(ROOT, "public/models");
const MAX_WORKERS_ASSET_BYTES = 25 * 1024 * 1024;

function sha256Hex(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

async function readIfMatches(filePath, expectedBytes, expectedSha256) {
  const buf = await readFile(filePath).catch(() => null);
  if (!buf || buf.byteLength !== expectedBytes) return null;
  return sha256Hex(buf) === expectedSha256 ? buf : null;
}

async function verifyExistingShards(targetDir, spec) {
  const shardCount = spec.shardCount && spec.shardCount > 1 ? spec.shardCount : 1;
  const parts = [];
  let total = 0;
  for (let i = 0; i < shardCount; i++) {
    const fileName = shardCount > 1 ? `${spec.onnxPath}.part${i}` : spec.onnxPath;
    const buf = await readFile(join(targetDir, fileName)).catch(() => null);
    if (!buf || buf.byteLength >= MAX_WORKERS_ASSET_BYTES) return false;
    parts.push(buf);
    total += buf.byteLength;
  }
  if (total !== spec.sizeBytes) return false;
  const merged = Buffer.concat(parts, total);
  return sha256Hex(merged) === spec.sha256;
}

async function fetchReleaseAsset(url, expectedBytes, expectedSha256) {
  console.log(
    `[stage-visual-model] Downloading verified model archive (${(expectedBytes / 1048576).toFixed(2)} MiB) from ${url}...`,
  );
  const response = await fetch(url, {
    redirect: "follow",
    signal: AbortSignal.timeout(300_000),
  });
  if (!response.ok || !response.body) {
    throw new Error(`Model download failed (HTTP ${response.status}) for ${url}`);
  }
  const chunks = [];
  let loaded = 0;
  for await (const chunk of response.body) {
    loaded += chunk.byteLength;
    if (loaded > expectedBytes + 1024 * 1024) {
      throw new Error(`Model download exceeded expected size (${expectedBytes} bytes)`);
    }
    chunks.push(chunk);
  }
  const buf = Buffer.concat(chunks, loaded);
  const actualSha = sha256Hex(buf);
  if (buf.byteLength !== expectedBytes || actualSha !== expectedSha256) {
    throw new Error(
      `Downloaded model failed SHA-256 verification: got ${buf.byteLength} B / ${actualSha}`,
    );
  }
  return buf;
}

async function stageSpec(spec) {
  const targetDir = join(PUBLIC_MODELS_DIR, spec.localSlug);
  const shardCount = spec.shardCount && spec.shardCount > 1 ? spec.shardCount : 1;

  if (await verifyExistingShards(targetDir, spec)) {
    console.log(
      `[stage-visual-model] Verified ${spec.id} (${shardCount} shard${shardCount > 1 ? "s" : ""}, ${(spec.sizeBytes / 1048576).toFixed(2)} MiB, sha256=${spec.sha256.slice(0, 12)}…)`,
    );
    return;
  }

  const localCandidates = [
    join(ROOT, ".cache/visual-clues-eval/models", spec.localSlug, spec.onnxPath),
    join(ROOT, ".cache/visual-clues-eval/models/slop-check-vit384-v5/soup_v5_800_a50_fp16.onnx"),
    join(
      ROOT,
      ".cache/visual-clues-eval/models/slop-check-dinov2-b336-v2/dinov2_b336_v2_q4_bs32.onnx",
    ),
  ];

  let modelBytes = null;
  for (const candidate of localCandidates) {
    const matched = await readIfMatches(candidate, spec.sizeBytes, spec.sha256);
    if (matched) {
      modelBytes = matched;
      console.log(`[stage-visual-model] Using verified local cache: ${candidate}`);
      break;
    }
  }

  if (!modelBytes) {
    if (!spec.releaseAssetUrl) {
      throw new Error(
        `No local verified artifact and no releaseAssetUrl configured for ${spec.id}`,
      );
    }
    modelBytes = await fetchReleaseAsset(spec.releaseAssetUrl, spec.sizeBytes, spec.sha256);
    const cacheTarget = localCandidates[0];
    await mkdir(join(ROOT, ".cache/visual-clues-eval/models", spec.localSlug), { recursive: true });
    await writeFile(cacheTarget, modelBytes);
  }

  await rm(targetDir, { recursive: true, force: true });
  await mkdir(targetDir, { recursive: true });

  const partSize = Math.ceil(modelBytes.byteLength / shardCount);
  if (partSize >= MAX_WORKERS_ASSET_BYTES) {
    throw new Error(
      `Shard size (${partSize} B) exceeds Cloudflare Workers 25 MiB static asset limit; increase shardCount.`,
    );
  }

  for (let i = 0; i < shardCount; i++) {
    const start = i * partSize;
    const end = Math.min(modelBytes.byteLength, start + partSize);
    const slice = modelBytes.subarray(start, end);
    const fileName = shardCount > 1 ? `${spec.onnxPath}.part${i}` : spec.onnxPath;
    await writeFile(join(targetDir, fileName), slice);
  }

  if (!(await verifyExistingShards(targetDir, spec))) {
    throw new Error(`Post-write shard SHA-256 verification failed for ${spec.id}`);
  }
  console.log(
    `[stage-visual-model] Staged ${spec.id} -> ${shardCount} verified shards under public/models/${spec.localSlug}/`,
  );
}

const allSpecsMap = new Map();
for (const spec of ACTIVE_VISUAL_PROFILE.models) allSpecsMap.set(spec.id, spec);
if (DEEP_VISUAL_PROFILE) {
  for (const spec of DEEP_VISUAL_PROFILE.models) allSpecsMap.set(spec.id, spec);
}
const allSpecs = [...allSpecsMap.values()];
const activeSlugs = new Set(allSpecs.map((m) => m.localSlug));
await mkdir(PUBLIC_MODELS_DIR, { recursive: true });
const existingDirs = await readdir(PUBLIC_MODELS_DIR).catch(() => []);
for (const entry of existingDirs) {
  if (!activeSlugs.has(entry)) {
    await rm(join(PUBLIC_MODELS_DIR, entry), { recursive: true, force: true });
  }
}

for (const spec of allSpecs) {
  await stageSpec(spec);
}
