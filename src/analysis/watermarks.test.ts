import { describe, expect, it } from "vite-plus/test";
import { buildStandardQuantTable } from "./jpegFingerprint";
import {
  detectLocalWatermarksFromRgba,
  embedSdDwtDctWatermarkForTest,
  embedStealthPngInfoForTest,
  type SdDwtDctPayloadId,
} from "./watermarks";

function createRng(seed: number) {
  let state = seed >>> 0;
  function nextU32(): number {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  }
  return {
    nextU32,
    nextFloat(): number {
      return nextU32() / 0x100000000;
    },
    nextByte(): number {
      return nextU32() & 0xff;
    },
  };
}

function makePhotographicGradient(width: number, height: number, seed = 1): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  const rng = createRng(seed);
  for (let y = 0; y < height; y += 1) {
    const ny = y / Math.max(1, height - 1);
    for (let x = 0; x < width; x += 1) {
      const nx = x / Math.max(1, width - 1);
      const wave = Math.sin(nx * Math.PI * 3 + seed) * Math.cos(ny * Math.PI * 2) * 18;
      const jitter = (rng.nextFloat() - 0.5) * 8;
      const idx = (y * width + x) * 4;
      rgba[idx] = Math.max(30, Math.min(225, Math.round(70 + nx * 110 + wave + jitter)));
      rgba[idx + 1] = Math.max(30, Math.min(225, Math.round(85 + ny * 95 - wave * 0.5 + jitter)));
      rgba[idx + 2] = Math.max(
        30,
        Math.min(225, Math.round(140 - nx * 50 + ny * 40 + wave * 0.6 + jitter)),
      );
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

/**
 * Simulates real 8x8 YCbCr block DCT quantization (standard JPEG Annex-K compression)
 * directly on RGBA pixels to verify genuine DwtDct robustness under lossy JPEG coding.
 */
function simulateJpeg8x8Quantization(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  quality: number,
): Uint8ClampedArray {
  const qY = buildStandardQuantTable("luminance", quality);
  const qC = buildStandardQuantTable("chrominance", quality);

  // Precompute 8x8 orthonormal DCT-II matrix
  const C = new Float64Array(64);
  for (let u = 0; u < 8; u += 1) {
    const alpha = u === 0 ? Math.sqrt(1 / 8) : Math.sqrt(2 / 8);
    for (let x = 0; x < 8; x += 1) {
      C[u * 8 + x] = alpha * Math.cos(((2 * x + 1) * u * Math.PI) / 16);
    }
  }

  const quantizeBlock = (block: Float64Array, qTable: Uint16Array): void => {
    const tmp = new Float64Array(64);
    const dct = new Float64Array(64);
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        let sum = 0;
        for (let k = 0; k < 8; k += 1) sum += C[r * 8 + k]! * block[k * 8 + c]!;
        tmp[r * 8 + c] = sum;
      }
    }
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        let sum = 0;
        for (let k = 0; k < 8; k += 1) sum += tmp[r * 8 + k]! * C[c * 8 + k]!;
        const step = qTable[r * 8 + c]!;
        dct[r * 8 + c] = Math.round(sum / step) * step;
      }
    }
    // IDCT: C^T * dct * C
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        let sum = 0;
        for (let k = 0; k < 8; k += 1) sum += C[k * 8 + r]! * dct[k * 8 + c]!;
        tmp[r * 8 + c] = sum;
      }
    }
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        let sum = 0;
        for (let k = 0; k < 8; k += 1) sum += tmp[r * 8 + k]! * C[k * 8 + c]!;
        block[r * 8 + c] = sum;
      }
    }
  };

  const out = new Uint8ClampedArray(rgba);
  const blockY = new Float64Array(64);
  const blockCb = new Float64Array(64);
  const blockCr = new Float64Array(64);

  for (let by = 0; by + 8 <= height; by += 8) {
    for (let bx = 0; bx + 8 <= width; bx += 8) {
      for (let r = 0; r < 8; r += 1) {
        for (let c = 0; c < 8; c += 1) {
          const idx = ((by + r) * width + (bx + c)) * 4;
          const R = out[idx]!;
          const G = out[idx + 1]!;
          const B = out[idx + 2]!;
          const bIdx = r * 8 + c;
          blockY[bIdx] = 0.299 * R + 0.587 * G + 0.114 * B - 128;
          blockCb[bIdx] = -0.168736 * R - 0.331264 * G + 0.5 * B;
          blockCr[bIdx] = 0.5 * R - 0.418688 * G - 0.081312 * B;
        }
      }
      quantizeBlock(blockY, qY);
      quantizeBlock(blockCb, qC);
      quantizeBlock(blockCr, qC);

      for (let r = 0; r < 8; r += 1) {
        for (let c = 0; c < 8; c += 1) {
          const idx = ((by + r) * width + (bx + c)) * 4;
          const bIdx = r * 8 + c;
          const y = blockY[bIdx]! + 128;
          const cb = blockCb[bIdx]!;
          const cr = blockCr[bIdx]!;
          out[idx] = Math.max(0, Math.min(255, Math.round(y + 1.402 * cr)));
          out[idx + 1] = Math.max(0, Math.min(255, Math.round(y - 0.344136 * cb - 0.714136 * cr)));
          out[idx + 2] = Math.max(0, Math.min(255, Math.round(y + 1.772 * cb)));
        }
      }
    }
  }
  return out;
}

function writeRawStealthBytes(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  wireBytes: Uint8Array,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba);
  let x = 0;
  let y = 0;
  for (let i = 0; i < wireBytes.byteLength; i += 1) {
    const byte = wireBytes[i]!;
    for (let shift = 7; shift >= 0; shift -= 1) {
      const bit = (byte >> shift) & 1;
      const pixelIndex = (y * width + x) * 4;
      out[pixelIndex + 3] = (out[pixelIndex + 3]! & 0xfe) | bit;
      y += 1;
      if (y >= height) {
        y = 0;
        x += 1;
      }
    }
  }
  return out;
}

describe("detectLocalWatermarksFromRgba", () => {
  describe("Stealth PNG Info (column-major Alpha/RGB LSB)", () => {
    const secretPrompt = "STEALTH_SECRET_PROMPT_CANARY_90210";
    const xssCanary = '<script>alert("stealth-xss")</script>';
    const gpsCanary = "33.8688,151.2093";

    it.each([
      { mode: "alpha" as const, compressed: true, expectedVariant: "stealth_pngcomp" },
      { mode: "alpha" as const, compressed: false, expectedVariant: "stealth_pnginfo" },
      { mode: "rgb" as const, compressed: true, expectedVariant: "stealth_rgbcomp" },
      { mode: "rgb" as const, compressed: false, expectedVariant: "stealth_rgbinfo" },
    ])(
      "recovers $expectedVariant JSON payload and never leaks prompt, XSS, or GPS",
      async ({ mode, compressed, expectedVariant }) => {
        const width = 128;
        const height = 128;
        const base = makePhotographicGradient(width, height, 42);
        const payload = JSON.stringify({
          Software: "NovelAI",
          Description: `${secretPrompt} ${xssCanary} ${gpsCanary}`,
          Comment: JSON.stringify({ steps: 28, sampler: "k_euler", scale: 5, uc: "lowres" }),
        });

        const embedded = await embedStealthPngInfoForTest(base, width, height, payload, {
          mode,
          compressed,
        });
        const report = await detectLocalWatermarksFromRgba(embedded, width, height);

        expect(report.checked).toEqual(["stealth-pnginfo", "sd-dwtdct"]);
        const hit = report.hits.find((h) => h.technique === "stealth-pnginfo");
        expect(hit).toBeDefined();
        expect(hit).toMatchObject({
          technique: "stealth-pnginfo",
          confidence: "strong",
          variant: expectedVariant,
          aiRelated: true,
          payloadBytes: new TextEncoder().encode(payload).byteLength,
        });

        const serialized = JSON.stringify(report);
        expect(serialized).not.toContain(secretPrompt);
        expect(serialized).not.toContain("<script>");
        expect(serialized).not.toContain(gpsCanary);
      },
    );

    it("detects A1111 parameter-block stealth payloads without leaking prompt text", async () => {
      const width = 128;
      const height = 128;
      const base = makePhotographicGradient(width, height, 9);
      const a1111 = `${secretPrompt}\nNegative prompt: blurry\nSteps: 30, Sampler: DPM++ 2M, CFG scale: 7, Seed: 123456`;

      const embedded = await embedStealthPngInfoForTest(base, width, height, a1111, {
        mode: "alpha",
        compressed: true,
      });
      const report = await detectLocalWatermarksFromRgba(embedded, width, height);
      const hit = report.hits.find((h) => h.technique === "stealth-pnginfo");
      expect(hit).toMatchObject({
        technique: "stealth-pnginfo",
        variant: "stealth_pngcomp",
        matchedPayload: "stealth_pngcomp (gzip, A1111 parameters)",
        aiRelated: true,
      });
      expect(JSON.stringify(report)).not.toContain(secretPrompt);
    });

    it("rejects corrupt gzip streams, gzip bombs exceeding 512 KiB, and non-metadata payloads", async () => {
      const width = 128;
      const height = 128;
      const base = makePhotographicGradient(width, height, 11);
      const enc = new TextEncoder();

      // 1. Corrupt gzip payload after valid stealth_pngcomp header
      const badGzip = new Uint8Array(15 + 4 + 16);
      badGzip.set(enc.encode("stealth_pngcomp"), 0);
      new DataView(badGzip.buffer).setUint32(15, 16 * 8, false);
      badGzip.set(Uint8Array.of(0xde, 0xad, 0xbe, 0xef), 19);
      const corruptRes = await detectLocalWatermarksFromRgba(
        writeRawStealthBytes(base, width, height, badGzip),
        width,
        height,
      );
      expect(corruptRes.hits).toHaveLength(0);
      expect(corruptRes.limitations.join(" ")).toMatch(/gzip/i);

      // 2. Gzip bomb (> 512 KiB decompressed, tiny compressed size)
      const bombPlain = new Uint8Array(600 * 1024).fill(0x20);
      const compressedStream = new Response(bombPlain).body!.pipeThrough(
        new CompressionStream("gzip"),
      );
      const bombGzip = new Uint8Array(await new Response(compressedStream).arrayBuffer());
      const bombWire = new Uint8Array(15 + 4 + bombGzip.byteLength);
      bombWire.set(enc.encode("stealth_pngcomp"), 0);
      new DataView(bombWire.buffer).setUint32(15, bombGzip.byteLength * 8, false);
      bombWire.set(bombGzip, 19);
      const bombRes = await detectLocalWatermarksFromRgba(
        writeRawStealthBytes(base, width, height, bombWire),
        width,
        height,
      );
      expect(bombRes.hits).toHaveLength(0);
      expect(bombRes.limitations.join(" ")).toMatch(/512 KiB/i);

      // 3. Valid header + non-JSON / non-A1111 random prose
      const proseEmbedded = await embedStealthPngInfoForTest(
        base,
        width,
        height,
        "just some ordinary prose with no json or diffusion settings",
        { mode: "alpha", compressed: false },
      );
      const proseRes = await detectLocalWatermarksFromRgba(proseEmbedded, width, height);
      expect(proseRes.hits).toHaveLength(0);
    });
  });

  describe("Stable Diffusion / Diffusers DwtDct frequency-domain watermark", () => {
    it.each<SdDwtDctPayloadId>(["SDV2", "StableDiffusionV1", "StableDiffusionV1-48", "SDV2-32"])(
      "performs bit-exact round-trip recovery for %s payload",
      async (payloadId) => {
        const width = 256;
        const height = 256;
        const base = makePhotographicGradient(width, height, 77);
        const snapshot = base.slice();

        const watermarked = embedSdDwtDctWatermarkForTest(base, width, height, {
          payload: payloadId,
        });
        // Input buffer must never be mutated
        expect(base.every((value, index) => value === snapshot[index])).toBe(true);

        const report = await detectLocalWatermarksFromRgba(watermarked, width, height);
        expect(report.checked).toContain("sd-dwtdct");
        const hit = report.hits.find((h) => h.technique === "sd-dwtdct");
        expect(hit).toBeDefined();
        expect(hit).toMatchObject({
          technique: "sd-dwtdct",
          confidence: "strong",
          variant: payloadId,
          matchedPayload: payloadId,
          bitAccuracy: 1,
          aiRelated: true,
        });
      },
    );

    it("survives mild pixel noise and simulated JPEG Q=85 8x8 DCT quantization", async () => {
      const width = 256;
      const height = 256;
      const base = makePhotographicGradient(width, height, 101);
      const watermarked = embedSdDwtDctWatermarkForTest(base, width, height, { payload: "SDV2" });

      // 1. Additive random noise +-5 across R, G, B
      const rng = createRng(0xbad_c0de);
      const noisy = new Uint8ClampedArray(watermarked);
      for (let i = 0; i < noisy.length; i += 4) {
        for (let ch = 0; ch < 3; ch += 1) {
          const delta = Math.round((rng.nextFloat() * 2 - 1) * 5);
          noisy[i + ch] = Math.max(0, Math.min(255, noisy[i + ch]! + delta));
        }
      }
      const noisyReport = await detectLocalWatermarksFromRgba(noisy, width, height);
      expect(noisyReport.hits).toContainEqual(
        expect.objectContaining({
          technique: "sd-dwtdct",
          variant: "SDV2",
          confidence: "strong",
          aiRelated: true,
        }),
      );

      // 2. Real 8x8 YCbCr DCT quantization simulating JPEG quality 85
      const jpegPerturbed = simulateJpeg8x8Quantization(watermarked, width, height, 85);
      const jpegReport = await detectLocalWatermarksFromRgba(jpegPerturbed, width, height);
      const jpegHit = jpegReport.hits.find((h) => h.technique === "sd-dwtdct");
      expect(jpegHit).toBeDefined();
      expect(jpegHit?.variant).toBe("SDV2");
      expect(jpegHit?.bitAccuracy ?? 0).toBeGreaterThanOrEqual(45 / 48);
    });

    it("handles undersized and invalid RGBA inputs cleanly without throwing", async () => {
      const tiny = new Uint8ClampedArray(32 * 32 * 4).fill(128);
      const tinyReport = await detectLocalWatermarksFromRgba(tiny, 32, 32);
      expect(tinyReport.checked).toEqual(["stealth-pnginfo"]);
      expect(tinyReport.hits).toEqual([]);
      expect(tinyReport.limitations.join(" ")).toMatch(/64×64/);

      const invalid = await detectLocalWatermarksFromRgba(new Uint8ClampedArray(10), 64, 64);
      expect(invalid.checked).toEqual([]);
      expect(invalid.hits).toEqual([]);
    });
  });

  describe("false-positive gate across 24 diverse unwatermarked test images", () => {
    function buildUnwatermarkedCorpus(): {
      name: string;
      width: number;
      height: number;
      rgba: Uint8ClampedArray;
    }[] {
      const cases: { name: string; width: number; height: number; rgba: Uint8ClampedArray }[] = [];

      // 8 seeded random noise images across varied dimensions
      const noiseDims: [number, number][] = [
        [128, 128],
        [128, 128],
        [192, 160],
        [256, 256],
        [256, 256],
        [320, 240],
        [256, 192],
        [512, 512],
      ];
      for (let i = 0; i < noiseDims.length; i += 1) {
        const [width, height] = noiseDims[i]!;
        const rng = createRng(0x1000 + i * 7919);
        const rgba = new Uint8ClampedArray(width * height * 4);
        for (let p = 0; p < rgba.length; p += 4) {
          rgba[p] = rng.nextByte();
          rgba[p + 1] = rng.nextByte();
          rgba[p + 2] = rng.nextByte();
          rgba[p + 3] = 255;
        }
        cases.push({ name: `random-noise-${i + 1}-${width}x${height}`, width, height, rgba });
      }

      // 6 photographic smooth gradients / bokeh scenes
      for (let i = 0; i < 6; i += 1) {
        const width = 256;
        const height = 256;
        cases.push({
          name: `photographic-gradient-${i + 1}`,
          width,
          height,
          rgba: makePhotographicGradient(width, height, 200 + i * 37),
        });
      }

      // 6 structured synthetic patterns (checkerboards, stripes, rings, edges)
      const makePattern = (
        name: string,
        fn: (x: number, y: number) => [number, number, number],
      ) => {
        const width = 256;
        const height = 256;
        const rgba = new Uint8ClampedArray(width * height * 4);
        for (let y = 0; y < height; y += 1) {
          for (let x = 0; x < width; x += 1) {
            const [r, g, b] = fn(x, y);
            const idx = (y * width + x) * 4;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = 255;
          }
        }
        cases.push({ name, width, height, rgba });
      };

      makePattern("checkerboard-4px", (x, y) =>
        ((x >> 2) ^ (y >> 2)) & 1 ? [220, 210, 200] : [40, 50, 65],
      );
      makePattern("checkerboard-8px", (x, y) =>
        ((x >> 3) ^ (y >> 3)) & 1 ? [230, 180, 120] : [30, 70, 140],
      );
      makePattern("checkerboard-16px", (x, y) =>
        ((x >> 4) ^ (y >> 4)) & 1 ? [240, 240, 240] : [20, 20, 20],
      );
      makePattern("diagonal-stripes", (x, y) => {
        const v = Math.round(128 + 90 * Math.sin((x + y) * 0.15));
        return [v, 255 - v, (v + 60) % 256];
      });
      makePattern("concentric-rings", (x, y) => {
        const dist = Math.hypot(x - 128, y - 128);
        const v = Math.round(128 + 100 * Math.cos(dist * 0.25));
        return [v, Math.round(v * 0.8), 255 - v];
      });
      makePattern("high-contrast-quadrants", (x, y) => [
        x < 128 ? 200 : 50,
        y < 128 ? 190 : 60,
        x < 128 === y < 128 ? 220 : 40,
      ]);

      // 4 flat solid canvases (gray, white, black, saturated blue)
      const solids: [string, [number, number, number]][] = [
        ["solid-mid-gray", [128, 128, 128]],
        ["solid-white", [255, 255, 255]],
        ["solid-black", [0, 0, 0]],
        ["solid-blue", [35, 95, 210]],
      ];
      for (const [name, [r, g, b]] of solids) {
        const width = 128;
        const height = 128;
        const rgba = new Uint8ClampedArray(width * height * 4);
        for (let i = 0; i < rgba.length; i += 4) {
          rgba[i] = r;
          rgba[i + 1] = g;
          rgba[i + 2] = b;
          rgba[i + 3] = 255;
        }
        cases.push({ name, width, height, rgba });
      }

      return cases;
    }

    it("produces 0 false positives across all 24 random, synthetic, and photographic-gradient images", async () => {
      const corpus = buildUnwatermarkedCorpus();
      expect(corpus.length).toBeGreaterThanOrEqual(24);

      for (const sample of corpus) {
        const report = await detectLocalWatermarksFromRgba(
          sample.rgba,
          sample.width,
          sample.height,
        );
        expect(report.checked).toEqual(["stealth-pnginfo", "sd-dwtdct"]);
        expect(report.hits, `unexpected false positive on ${sample.name}`).toEqual([]);
      }
    });
  });
});
