#!/usr/bin/env node
/**
 * Regenerates the checked-in C2PA test fixtures.
 *
 * The fixtures contain signatures but no private keys. Signing requires a
 * local c2patool distribution whose `sample/` directory holds the public
 * test-only certificates and keys:
 *
 *   C2PATOOL_DIR=/path/to/c2patool-v0.9.12-x86_64-unknown-linux-gnu \
 *     node scripts/generate-test-fixtures.mjs
 *
 * Regeneration changes manifest instance IDs and timestamps, so fixture
 * hashes change. `tests/fixtures/manifest.json` is rewritten with the new
 * hashes; commit it together with the images.
 */
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const FIXTURES = join(ROOT, "tests", "fixtures");
const IMAGES = join(FIXTURES, "images");

const C2PATOOL_DIR = process.env.C2PATOOL_DIR;
if (!C2PATOOL_DIR) {
  console.error("Set C2PATOOL_DIR to an extracted c2patool release directory.");
  process.exit(1);
}
const C2PATOOL = join(C2PATOOL_DIR, "c2patool");
const SAMPLE = join(C2PATOOL_DIR, "sample");
const SIGNING = {
  alg: "es256",
  private_key: join(SAMPLE, "es256_private.key"),
  sign_cert: join(SAMPLE, "es256_certs.pem"),
  claim_generator: "image-provenance-fixtures/0.1 c2patool/0.9.12",
};

function crc32(buf) {
  let c = ~0;
  for (const b of buf) {
    c ^= b;
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return ~c >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const typed = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(typed));
  return Buffer.concat([len, typed, crc]);
}

function makePng(width, height, offset, texts = []) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const rows = [];
  for (let y = 0; y < height; y++) {
    const row = Buffer.alloc(1 + width * 3);
    for (let x = 0; x < width; x++) {
      const i = 1 + x * 3;
      row[i] = (x * 5 + y * 3 + offset) % 256;
      row[i + 1] = (x * 2 + y * 7 + offset * 2) % 256;
      row[i + 2] = (x * 11 + y * 13 + offset * 3) % 256;
    }
    rows.push(row);
  }
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    ...texts.map(([keyword, value]) =>
      pngChunk(
        "tEXt",
        Buffer.concat([
          Buffer.from(keyword, "ascii"),
          Buffer.from([0]),
          Buffer.from(value, "utf8"),
        ]),
      ),
    ),
    pngChunk("IDAT", deflateSync(Buffer.concat(rows), { level: 9 })),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

function sign(input, manifestPath, output, extraArgs = []) {
  execFileSync(C2PATOOL, [input, "-m", manifestPath, "-o", output, "-f", ...extraArgs], {
    stdio: "pipe",
  });
}

function manifestObject(kind) {
  const ai = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia";
  const capture = "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture";
  const sourceType = kind === "capture" ? capture : ai;
  const actions =
    kind === "contradictory"
      ? [capture, ai].map((digitalSourceType) => ({ action: "c2pa.created", digitalSourceType }))
      : [{ action: "c2pa.created", digitalSourceType: sourceType }];
  return {
    ...SIGNING,
    title: `Synthetic ${kind} fixture`,
    assertions: [{ label: "c2pa.actions.v2", data: { actions } }],
  };
}

function sha256(file) {
  return createHash("sha256").update(readFileSync(file)).digest("hex");
}

mkdirSync(IMAGES, { recursive: true });
mkdirSync(join(FIXTURES, "trust"), { recursive: true });

const base = join(IMAGES, "no-manifest.png");
writeFileSync(base, makePng(64, 64, 0));
const aiManifest = join(tmpdir(), "image-provenance-ai.json");
const captureManifest = join(tmpdir(), "image-provenance-capture.json");
const contradictoryManifest = join(tmpdir(), "image-provenance-contradictory.json");
writeFileSync(aiManifest, JSON.stringify(manifestObject("ai")));
writeFileSync(captureManifest, JSON.stringify(manifestObject("capture")));
writeFileSync(contradictoryManifest, JSON.stringify(manifestObject("contradictory")));
sign(base, aiManifest, join(IMAGES, "ai-claim-test-root.png"));
sign(base, captureManifest, join(IMAGES, "capture-claim-test-root.png"));
sign(base, contradictoryManifest, join(IMAGES, "contradictory-claim-test-root.png"));
sign(base, aiManifest, join(IMAGES, "remote-manifest.png"), [
  "-s",
  "-r",
  "https://example.invalid/remote.c2pa",
]);
rmSync(join(IMAGES, "remote-manifest.c2pa"), { force: true });
rmSync(aiManifest);
rmSync(captureManifest);
rmSync(contradictoryManifest);

const corruptedSource = readFileSync(join(IMAGES, "ai-claim-test-root.png"));
const idat = corruptedSource.indexOf("IDAT");
if (idat < 0) throw new Error("IDAT chunk not found in generated fixture");
corruptedSource[idat + 8] ^= 0xff;
writeFileSync(join(IMAGES, "corrupted-asset.png"), corruptedSource);

const headOnly = (width, height) =>
  Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk(
      "IHDR",
      (() => {
        const ihdr = Buffer.alloc(13);
        ihdr.writeUInt32BE(width, 0);
        ihdr.writeUInt32BE(height, 4);
        ihdr[8] = 8;
        ihdr[9] = 2;
        return ihdr;
      })(),
    ),
    pngChunk("IDAT", Buffer.from([0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);

writeFileSync(
  join(IMAGES, "metadata-ai-tool.png"),
  makePng(64, 64, 3, [["Software", "DALL·E 3 (synthetic fixture)"]]),
);
writeFileSync(
  join(IMAGES, "metadata-edit-tool.png"),
  makePng(64, 64, 4, [["Software", "Adobe Photoshop 25.0 (synthetic fixture)"]]),
);
writeFileSync(
  join(IMAGES, "metadata-params.png"),
  makePng(64, 64, 5, [
    ["parameters", '{"prompt": "<script>window.__pwned=1</script>", "steps": 20}'],
  ]),
);
writeFileSync(
  join(IMAGES, "metadata-workflow.png"),
  makePng(64, 64, 6, [["workflow", '{"nodes":[{"type":"KSampler"}]}']]),
);
writeFileSync(
  join(IMAGES, "metadata-unsigned-software.png"),
  makePng(64, 64, 7, [["Software", "Synthetic Camera App <img src=x onerror=window.__pwned=1>"]]),
);
writeFileSync(join(IMAGES, "large-dimensions.png"), headOnly(6000, 3000));

writeFileSync(
  join(FIXTURES, "trust", "test-roots.pem"),
  readFileSync(join(SAMPLE, "trust_anchors.pem")),
);

const manifest = {
  generatedAt: new Date().toISOString().slice(0, 10),
  generator: "scripts/generate-test-fixtures.mjs",
  c2patool: "0.9.12",
  signingCertificates: "c2patool sample es256 test certificates (FOR TESTING_ONLY)",
  trustRoots: "c2patool sample trust_anchors.pem (test-only)",
  fixtures: [
    ["no-manifest.png", "no manifest present"],
    ["ai-claim-test-root.png", "valid AI generation claim; trusted only with test roots"],
    ["capture-claim-test-root.png", "valid camera capture claim; trusted only with test roots"],
    ["corrupted-asset.png", "asset binding mismatch after signing"],
    [
      "contradictory-claim-test-root.png",
      "trusted claim records both AI generation and camera capture",
    ],
    ["remote-manifest.png", "remote manifest reference; manifest data not embedded"],
    ["metadata-ai-tool.png", "unsigned AI tool name in a PNG text field"],
    ["metadata-edit-tool.png", "unsigned editing tool name; not an AI signal"],
    ["metadata-params.png", "generation parameters field; value redacted from findings"],
    ["metadata-workflow.png", "AI workflow field; value redacted from findings"],
    ["metadata-unsigned-software.png", "hostile string in an unsigned software field"],
    ["large-dimensions.png", "18 megapixels; preview skipped, byte checks still run"],
  ].map(([file, expected]) => ({
    file,
    expected,
    synthetic: true,
    sha256: sha256(join(IMAGES, file)),
    bytes: readFileSync(join(IMAGES, file)).length,
  })),
};
writeFileSync(join(FIXTURES, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
console.log(JSON.stringify(manifest, null, 2));
