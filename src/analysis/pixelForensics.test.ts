import { afterEach, beforeEach, describe, expect, it, vi } from "vite-plus/test";
import { ForensicsClient } from "./forensicsClient";
import {
  planNativeRecapturePatches,
  RECAPTURE_NATIVE_PATCH_SIZE,
  type ForensicsWorkerRequest,
  type ForensicsWorkerResponse,
} from "./forensics.worker";
import { FULL_FRAME_QUAD, type PosterQuad } from "./perspectiveRectify";
import type { PosterQuadDetection, PrintRecaptureReport } from "./recaptureForensics";
import {
  analyzePixelForensics,
  computeAnalysisDimensions,
  computeCfaAnalysis,
  computeElaAnalysis,
  computeFftAnalysis,
  computeNoiseAnalysis,
  FFT_PATCH_SIZE,
  type PixelForensicsMetrics,
  type RasterBuffer,
} from "./pixelForensics";

/** Deterministic PRNG (Mulberry32) so tests are 100% reproducible. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Deterministic Box-Muller standard normal sample. */
function makeGaussianRng(seed: number): () => number {
  const rand = mulberry32(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val;
    }
    const u1 = Math.max(1e-9, rand());
    const u2 = rand();
    const mag = Math.sqrt(-2 * Math.log(u1));
    spare = mag * Math.sin(2 * Math.PI * u2);
    return mag * Math.cos(2 * Math.PI * u2);
  };
}

function clampByte(v: number): number {
  if (v <= 0) return 0;
  if (v >= 255) return 255;
  return Math.round(v);
}

function makeRaster(
  width: number,
  height: number,
  fill: (x: number, y: number) => readonly [number, number, number, number],
): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b, a] = fill(x, y);
      const p = (y * width + x) * 4;
      data[p] = clampByte(r);
      data[p + 1] = clampByte(g);
      data[p + 2] = clampByte(b);
      data[p + 3] = clampByte(a);
    }
  }
  return { width, height, data };
}

function buffersEqual(a: Uint8ClampedArray | undefined, b: Uint8ClampedArray | undefined): boolean {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function assertAllMetricsFinite(metrics: PixelForensicsMetrics): void {
  const nums = [
    metrics.width,
    metrics.height,
    metrics.ela.meanDiff,
    metrics.ela.p95Diff,
    metrics.ela.regionVarianceRatio,
    metrics.ela.hotspotFraction,
    metrics.noise.globalStd,
    metrics.noise.gridMinStd,
    metrics.noise.gridMaxStd,
    metrics.noise.varianceRatio,
    metrics.noise.chromaLumaRatio,
    metrics.fft.highFreqSlope,
    metrics.fft.periodicSpikeRatio,
    metrics.fft.midHighEnergyRatio,
    metrics.cfa.bayerScore,
    metrics.durationMs,
    ...metrics.indicators.map((ind) => ind.score),
  ];
  for (const n of nums) {
    expect(Number.isFinite(n)).toBe(true);
  }
  expect(metrics.indicators).toHaveLength(5);
}

describe("computeAnalysisDimensions", () => {
  it("preserves small images and caps longest edge cleanly", () => {
    expect(computeAnalysisDimensions(640, 480)).toEqual({ width: 640, height: 480, scaled: false });
    expect(computeAnalysisDimensions(4000, 3000)).toEqual({
      width: 1024,
      height: 768,
      scaled: true,
    });
    expect(computeAnalysisDimensions(1500, 3000)).toEqual({
      width: 512,
      height: 1024,
      scaled: true,
    });
    expect(computeAnalysisDimensions(5000, 10)).toEqual({
      width: 1024,
      height: 2,
      scaled: true,
    });
  });
});

describe("Error Level Analysis (ELA)", () => {
  it("reliably detects a synthetic spliced patch with elevated error energy vs uniform image", () => {
    const w = 256;
    const h = 256;
    const rng = mulberry32(101);

    // Base natural-like smooth textured image
    const original = makeRaster(w, h, (x, y) => {
      const base = 90 + (x / w) * 60 + (y / h) * 40;
      const jitter = (rng() - 0.5) * 6;
      return [base + jitter, base - 4 + jitter, base - 10 + jitter, 255];
    });

    // Uniform JPEG recompression delta (~2-3 levels everywhere)
    const rngUniform = mulberry32(202);
    const recompressedUniform = makeRaster(w, h, (x, y) => {
      const p = (y * w + x) * 4;
      const err = (rngUniform() - 0.5) * 5;
      return [
        original.data[p]! + err,
        original.data[p + 1]! + err,
        original.data[p + 2]! + err,
        255,
      ];
    });

    // Spliced patch: 64x64 region (6.25% of image) with much higher recompression error (~24 levels)
    const rngSplice = mulberry32(303);
    const recompressedSpliced = makeRaster(w, h, (x, y) => {
      const p = (y * w + x) * 4;
      const inSplice = x >= 96 && x < 160 && y >= 96 && y < 160;
      const err = inSplice ? 20 + rngSplice() * 8 : (rngSplice() - 0.5) * 4;
      return [
        original.data[p]! + err,
        original.data[p + 1]! + err,
        original.data[p + 2]! + err,
        255,
      ];
    });

    const uniformRes = computeElaAnalysis(original, recompressedUniform);
    const splicedRes = computeElaAnalysis(original, recompressedSpliced);

    expect(uniformRes.map).not.toBeNull();
    expect(splicedRes.map).not.toBeNull();

    expect(uniformRes.indicator.status).toBe("typical");
    expect(splicedRes.indicator.status).toBe("elevated");
    expect(splicedRes.metrics.regionVarianceRatio).toBeGreaterThan(
      uniformRes.metrics.regionVarianceRatio * 3,
    );
    expect(splicedRes.metrics.hotspotFraction).toBeGreaterThan(0.05);
    expect(uniformRes.metrics.hotspotFraction).toBeLessThan(0.01);

    // Visual heatmap inside the splice must be significantly brighter than outside
    const mapData = splicedRes.map!.data;
    const insideIdx = (128 * w + 128) * 4;
    const outsideIdx = (16 * w + 16) * 4;
    const insideLum = mapData[insideIdx]! + mapData[insideIdx + 1]! + mapData[insideIdx + 2]!;
    const outsideLum = mapData[outsideIdx]! + mapData[outsideIdx + 1]! + mapData[outsideIdx + 2]!;
    expect(insideLum).toBeGreaterThan(outsideLum * 2);
  });

  it("handles missing recompressed buffer cleanly without errors", () => {
    const original = makeRaster(128, 128, () => [120, 120, 120, 255]);
    const result = computeElaAnalysis(original, null);
    expect(result.map).toBeNull();
    expect(result.indicator.status).toBe("inconclusive");
    expect(result.limitation).toBeTruthy();
  });
});

describe("High-Pass / SRM Noise Residual", () => {
  it("distinguishes a smooth/spliced patch inside Gaussian camera noise vs uniform noise", () => {
    const w = 256;
    const h = 256;
    const gaussUniform = makeGaussianRng(404);
    const uniformNoisy = makeRaster(w, h, (x, y) => {
      const base = 100 + (x / w) * 40 + (y / h) * 30;
      const n = gaussUniform() * 8;
      return [base + n, base + n * 0.9, base + n * 1.1, 255];
    });

    const gaussSpliced = makeGaussianRng(505);
    // Smooth spliced 104x104 patch (~16.5% of image) embedded inside sigma=8 camera noise
    const splicedNoisy = makeRaster(w, h, (x, y) => {
      const base = 100 + (x / w) * 40 + (y / h) * 30;
      const inSmoothPatch = x >= 76 && x < 180 && y >= 76 && y < 180;
      const n = inSmoothPatch ? gaussSpliced() * 0.4 : gaussSpliced() * 8;
      return [base + n, base + n * 0.9, base + n * 1.1, 255];
    });

    const uniformRes = computeNoiseAnalysis(uniformNoisy);
    const splicedRes = computeNoiseAnalysis(splicedNoisy);

    expect(uniformRes.indicator.status).toBe("typical");
    expect(splicedRes.indicator.status).toBe("elevated");
    expect(uniformRes.metrics.globalStd).toBeGreaterThan(5);
    expect(uniformRes.metrics.varianceRatio).toBeLessThan(2.2);
    expect(splicedRes.metrics.varianceRatio).toBeGreaterThan(6.0);
    expect(splicedRes.metrics.varianceRatio).toBeGreaterThan(uniformRes.metrics.varianceRatio * 3);
    expect(splicedRes.map.width).toBe(w);
    expect(splicedRes.map.height).toBe(h);
  });

  it("also detects a completely smooth/flat mid-tone spliced patch inside noisy background", () => {
    const w = 256;
    const h = 256;
    const gauss = makeGaussianRng(515);
    const flatPatchNoisy = makeRaster(w, h, (x, y) => {
      const inPatch = x >= 80 && x < 176 && y >= 80 && y < 176;
      if (inPatch) return [128, 128, 128, 255];
      const n = gauss() * 7;
      return [128 + n, 128 + n, 128 + n, 255];
    });
    const res = computeNoiseAnalysis(flatPatchNoisy);
    expect(res.indicator.status).toBe("elevated");
    expect(res.metrics.varianceRatio).toBeGreaterThan(10);
  });
});

describe("2D Radix-2 FFT Frequency Spectrum", () => {
  it("detects an injected 2D periodic checkerboard and 2D sinusoid vs smooth natural gradient", () => {
    const w = 256;
    const h = 256;

    const smoothGradient = makeRaster(w, h, (x, y) => {
      const val = 60 + (x / w) * 100 + (y / h) * 60;
      return [val, val, val, 255];
    });

    const gauss = makeGaussianRng(606);
    const naturalNoisyGradient = makeRaster(w, h, (x, y) => {
      const val = 60 + (x / w) * 100 + (y / h) * 60 + gauss() * 6;
      return [val, val, val, 255];
    });

    const gaussCb = makeGaussianRng(607);
    const checkerboardArtifact = makeRaster(w, h, (x, y) => {
      const base = 60 + (x / w) * 100 + (y / h) * 60 + gaussCb() * 4;
      const periodic = ((x + y) & 1) === 0 ? 12 : -12;
      return [base + periodic, base + periodic, base + periodic, 255];
    });

    const gaussSin = makeGaussianRng(608);
    const sinusoidArtifact = makeRaster(w, h, (x, y) => {
      const base = 80 + (x / w) * 80 + (y / h) * 50 + gaussSin() * 4;
      const wave = 10 * Math.cos((2 * Math.PI * 24 * x) / w) * Math.cos((2 * Math.PI * 16 * y) / h);
      return [base + wave, base + wave, base + wave, 255];
    });

    const smoothRes = computeFftAnalysis(smoothGradient);
    const noisyRes = computeFftAnalysis(naturalNoisyGradient);
    const checkerRes = computeFftAnalysis(checkerboardArtifact);
    const sinRes = computeFftAnalysis(sinusoidArtifact);

    expect(smoothRes.periodicIndicator.status).toBe("typical");
    expect(noisyRes.periodicIndicator.status).toBe("typical");
    expect(checkerRes.periodicIndicator.status).toBe("elevated");
    expect(sinRes.periodicIndicator.status).toBe("elevated");

    expect(checkerRes.metrics.periodicSpikeRatio).toBeGreaterThan(15);
    expect(sinRes.metrics.periodicSpikeRatio).toBeGreaterThan(15);
    expect(smoothRes.metrics.periodicSpikeRatio).toBeLessThan(6);
    expect(noisyRes.metrics.periodicSpikeRatio).toBeLessThan(6);

    // Spectrum output is 256x256 with DC centered at (128, 128)
    expect(smoothRes.map.width).toBe(FFT_PATCH_SIZE);
    expect(smoothRes.map.height).toBe(FFT_PATCH_SIZE);
    const centerIdx = (128 * FFT_PATCH_SIZE + 128) * 4;
    const cornerIdx = (10 * FFT_PATCH_SIZE + 10) * 4;
    const centerBright =
      smoothRes.map.data[centerIdx]! +
      smoothRes.map.data[centerIdx + 1]! +
      smoothRes.map.data[centerIdx + 2]!;
    const cornerBright =
      smoothRes.map.data[cornerIdx]! +
      smoothRes.map.data[cornerIdx + 1]! +
      smoothRes.map.data[cornerIdx + 2]!;
    expect(centerBright).toBeGreaterThan(cornerBright);
  });
});

describe("Bayer CFA / Demosaicing Periodicity Check", () => {
  it("detects synthetic Bayer-interpolated pattern vs non-Bayer synthetic pattern", () => {
    const w = 160;
    const h = 160;
    const gauss1 = makeGaussianRng(707);

    // Non-Bayer synthetic pattern: independent pixel values on every lattice site
    const nonBayer = makeRaster(w, h, (x, y) => {
      const base = 110 + 30 * Math.sin(x * 0.05) + 30 * Math.cos(y * 0.05);
      const r = base + gauss1() * 14;
      const g = base + gauss1() * 14;
      const b = base + gauss1() * 14;
      return [r, g, b, 255];
    });

    // Synthetic Bayer sensor green channel: even lattice (x+y)%2===0 acquired, odd lattice bilinearly demosaiced
    const rawGreen = new Float32Array(w * h);
    const gauss2 = makeGaussianRng(808);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const base = 110 + 30 * Math.sin(x * 0.05) + 30 * Math.cos(y * 0.05);
        rawGreen[y * w + x] = clampByte(base + gauss2() * 14);
      }
    }
    const bayer = makeRaster(w, h, (x, y) => {
      let g = rawGreen[y * w + x]!;
      if (((x + y) & 1) === 1 && x > 0 && x < w - 1 && y > 0 && y < h - 1) {
        g =
          0.25 *
          (rawGreen[y * w + (x - 1)]! +
            rawGreen[y * w + (x + 1)]! +
            rawGreen[(y - 1) * w + x]! +
            rawGreen[(y + 1) * w + x]!);
      }
      return [g, g, g, 255];
    });

    const bayerRes = computeCfaAnalysis(bayer);
    const nonBayerRes = computeCfaAnalysis(nonBayer);

    expect(bayerRes.metrics.applicable).toBe(true);
    expect(nonBayerRes.metrics.applicable).toBe(true);
    expect(bayerRes.metrics.bayerScore).toBeGreaterThan(0.6);
    expect(bayerRes.indicator.status).toBe("typical");
    expect(nonBayerRes.metrics.bayerScore).toBeLessThan(0.12);
    expect(nonBayerRes.indicator.status).toBe("inconclusive");
  });

  it("honestly marks CFA inapplicable on tiny, downscaled, flat, or heavily compressed images", () => {
    const tiny = makeRaster(32, 32, (x, y) => [(x * 7) % 255, (y * 9) % 255, 120, 255]);
    const tinyRes = computeCfaAnalysis(tiny);
    expect(tinyRes.metrics.applicable).toBe(false);
    expect(tinyRes.indicator.status).toBe("inconclusive");

    const flat = makeRaster(128, 128, () => [128, 128, 128, 255]);
    const flatRes = computeCfaAnalysis(flat);
    expect(flatRes.metrics.applicable).toBe(false);
    expect(flatRes.indicator.status).toBe("inconclusive");

    const gauss = makeGaussianRng(909);
    const medium = makeRaster(128, 128, () => {
      const v = 120 + gauss() * 12;
      return [v, v, v, 255];
    });

    const scaledRes = computeCfaAnalysis(medium, { scaled: true });
    expect(scaledRes.metrics.applicable).toBe(false);
    expect(scaledRes.indicator.status).toBe("inconclusive");

    const heavyJpegRes = computeCfaAnalysis(medium, {
      sourceMime: "image/jpeg",
      sourceWidth: 1000,
      sourceHeight: 1000,
      sourceBytes: 60_000, // 0.06 bytes/pixel < 0.12 threshold
    });
    expect(heavyJpegRes.metrics.applicable).toBe(false);
    expect(heavyJpegRes.indicator.status).toBe("inconclusive");
  });
});

describe("analyzePixelForensics edge cases, determinism, and speed", () => {
  it("handles tiny, odd, monochrome, and flat images cleanly with zero NaN/Infinity", () => {
    const cases: RasterBuffer[] = [
      makeRaster(1, 1, () => [128, 128, 128, 255]),
      makeRaster(2, 2, (x, y) => [x * 100, y * 100, 50, 255]),
      makeRaster(7, 13, (x, y) => [(x * 37) % 256, (y * 23) % 256, 80, 255]),
      makeRaster(137, 193, (x, y) => {
        const g = clampByte(60 + ((x + y) % 140));
        return [g, g, g, 255];
      }),
      makeRaster(96, 96, () => [0, 0, 0, 255]),
      makeRaster(96, 96, () => [255, 255, 255, 255]),
      makeRaster(96, 96, () => [128, 128, 128, 255]),
    ];

    for (const raster of cases) {
      const out = analyzePixelForensics({ original: raster, recompressed: raster });
      assertAllMetricsFinite(out.metrics);
      expect(out.maps.noise.width).toBe(raster.width);
      expect(out.maps.noise.height).toBe(raster.height);
      expect(out.maps.fft.width).toBe(FFT_PATCH_SIZE);
      expect(out.maps.fft.height).toBe(FFT_PATCH_SIZE);
      expect(out.metrics.limitations.length).toBeGreaterThan(0);
    }
  });

  it("is deterministic and fast across repeated full runs", () => {
    const w = 320;
    const h = 240;
    const gauss = makeGaussianRng(1234);
    const original = makeRaster(w, h, (x, y) => {
      const base = 95 + (x / w) * 60 + (y / h) * 40;
      const n = gauss() * 7;
      return [base + n, base + n, base + n, 255];
    });
    const recompressed = makeRaster(w, h, (x, y) => {
      const p = (y * w + x) * 4;
      const inPatch = x >= 100 && x < 180 && y >= 70 && y < 150;
      const delta = inPatch ? 22 : 2;
      return [
        original.data[p]! + delta,
        original.data[p + 1]! + delta,
        original.data[p + 2]! + delta,
        255,
      ];
    });

    const start = performance.now();
    const first = analyzePixelForensics({ original, recompressed, sourceMime: "image/jpeg" });
    const second = analyzePixelForensics({ original, recompressed, sourceMime: "image/jpeg" });
    const elapsed = performance.now() - start;

    assertAllMetricsFinite(first.metrics);
    expect(elapsed).toBeLessThan(1500);
    expect(first.metrics.overallAnomalyLevel).toBe("notable");
    expect({ ...first.metrics, durationMs: 0 }).toEqual({ ...second.metrics, durationMs: 0 });
    expect(buffersEqual(first.maps.ela?.data, second.maps.ela?.data)).toBe(true);
    expect(buffersEqual(first.maps.noise.data, second.maps.noise.data)).toBe(true);
    expect(buffersEqual(first.maps.fft.data, second.maps.fft.data)).toBe(true);
  });

  it("executes a full 1024x768 working buffer cleanly within the fast local budget", () => {
    const w = 1024;
    const h = 768;
    const data = new Uint8ClampedArray(w * h * 4);
    const reData = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i += 1) {
      const v = (i * 17) & 255;
      const p = i * 4;
      data[p] = v;
      data[p + 1] = (v + 31) & 255;
      data[p + 2] = (v + 67) & 255;
      data[p + 3] = 255;
      reData[p] = v > 2 ? v - 2 : v;
      reData[p + 1] = (v + 29) & 255;
      reData[p + 2] = (v + 65) & 255;
      reData[p + 3] = 255;
    }
    const out = analyzePixelForensics({
      original: { width: w, height: h, data },
      recompressed: { width: w, height: h, data: reData },
      sourceWidth: 4000,
      sourceHeight: 3000,
      sourceMime: "image/jpeg",
    });
    assertAllMetricsFinite(out.metrics);
    expect(out.metrics.durationMs).toBeLessThan(1000);
    expect(out.metrics.cfa.applicable).toBe(false);
  });
});

class MockForensicsWorker extends EventTarget {
  static instances: MockForensicsWorker[] = [];
  static unavailable = false;
  requests: ForensicsWorkerRequest[] = [];
  terminate = vi.fn();
  postMessage = vi.fn((req: ForensicsWorkerRequest) => {
    this.requests.push(req);
  });

  constructor() {
    super();
    if (MockForensicsWorker.unavailable) {
      throw new Error("worker unavailable");
    }
    MockForensicsWorker.instances.push(this);
  }

  emit(response: ForensicsWorkerResponse): void {
    this.dispatchEvent(new MessageEvent("message", { data: response }));
  }
}

const SAMPLE_METRICS: PixelForensicsMetrics = {
  width: 256,
  height: 256,
  ela: { meanDiff: 2.1, p95Diff: 5.4, regionVarianceRatio: 1.2, hotspotFraction: 0.002 },
  noise: {
    globalStd: 4.5,
    gridMinStd: 3.1,
    gridMaxStd: 5.9,
    varianceRatio: 1.4,
    chromaLumaRatio: 0.42,
  },
  fft: { highFreqSlope: -2.4, periodicSpikeRatio: 3.1, midHighEnergyRatio: 0.08 },
  cfa: { bayerScore: 0.41, applicable: true },
  indicators: [
    { id: "ela-splice", label: "ELA", status: "typical", score: 0, summary: "Consistent" },
    { id: "noise-inconsistency", label: "Noise", status: "typical", score: 0, summary: "Even" },
    { id: "fft-periodic", label: "FFT", status: "typical", score: 0, summary: "No spikes" },
    { id: "fft-rolloff", label: "Roll-off", status: "typical", score: 0, summary: "Typical" },
    { id: "cfa-demosaic", label: "CFA", status: "typical", score: 0.41, summary: "Bayer found" },
  ],
  overallAnomalyLevel: "none",
  durationMs: 48,
  limitations: ["Visual inspection aid only."],
};

describe("ForensicsClient lifecycle", () => {
  const createdUrls: string[] = [];
  const revokedUrls: string[] = [];

  beforeEach(() => {
    vi.useFakeTimers();
    MockForensicsWorker.instances = [];
    MockForensicsWorker.unavailable = false;
    createdUrls.length = 0;
    revokedUrls.length = 0;
    vi.stubGlobal("Worker", MockForensicsWorker);
    vi.spyOn(URL, "createObjectURL").mockImplementation(() => {
      const url = `blob:forensics-${createdUrls.length + 1}`;
      createdUrls.push(url);
      return url;
    });
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => {
      revokedUrls.push(url);
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("creates object URLs on completion, reuses worker, and revokes URLs idempotently on dispose", async () => {
    const client = new ForensicsClient();
    const promise = client.run(new Blob(["img"], { type: "image/jpeg" }));
    const worker = MockForensicsWorker.instances[0]!;
    const req = worker.requests[0]!;

    worker.emit({
      type: "result",
      requestId: req.requestId,
      metrics: SAMPLE_METRICS,
      elaBlob: new Blob(["ela"], { type: "image/png" }),
      noiseBlob: new Blob(["noise"], { type: "image/png" }),
      fftBlob: new Blob(["fft"], { type: "image/png" }),
    });

    const result = await promise;
    expect(result.metrics).toEqual(SAMPLE_METRICS);
    expect(result.maps.elaUrl).toBe("blob:forensics-1");
    expect(result.maps.noiseUrl).toBe("blob:forensics-2");
    expect(result.maps.fftUrl).toBe("blob:forensics-3");

    result.dispose();
    result.dispose();
    expect(revokedUrls).toEqual(["blob:forensics-1", "blob:forensics-2", "blob:forensics-3"]);

    // Subsequent run reuses the warm worker
    const second = client.run(new Blob(["img2"], { type: "image/jpeg" }));
    expect(MockForensicsWorker.instances).toHaveLength(1);
    const req2 = worker.requests[1]!;
    worker.emit({
      type: "result",
      requestId: req2.requestId,
      metrics: SAMPLE_METRICS,
      elaBlob: null,
      noiseBlob: new Blob(["n"], { type: "image/png" }),
      fftBlob: new Blob(["f"], { type: "image/png" }),
    });
    const res2 = await second;
    expect(res2.maps.elaUrl).toBeNull();
    res2.dispose();
    client.dispose();
  });

  it("enforces timeout and terminates stuck worker cleanly", async () => {
    const client = new ForensicsClient();
    const promise = client.run(new Blob(["slow"]), { timeoutMs: 12_000 });
    const worker = MockForensicsWorker.instances[0]!;
    const rejection = expect(promise).rejects.toMatchObject({ name: "TimeoutError" });

    await vi.advanceTimersByTimeAsync(12_000);
    await rejection;
    expect(worker.terminate).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cancels cleanly via AbortSignal and spawns fresh worker for next image", async () => {
    const client = new ForensicsClient();
    const controller = new AbortController();
    const first = client.run(new Blob(["first"]), { signal: controller.signal });
    const firstWorker = MockForensicsWorker.instances[0]!;

    controller.abort();
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    expect(firstWorker.terminate).toHaveBeenCalledOnce();

    const next = client.run(new Blob(["next"]));
    expect(MockForensicsWorker.instances).toHaveLength(2);
    const secondWorker = MockForensicsWorker.instances[1]!;
    secondWorker.emit({
      type: "result",
      requestId: secondWorker.requests[0]!.requestId,
      metrics: SAMPLE_METRICS,
      elaBlob: null,
      noiseBlob: null,
      fftBlob: null,
    });
    const res = await next;
    res.dispose();
    client.dispose();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("handles worker crash, unavailable worker, and superseding an in-flight scan cleanly", async () => {
    MockForensicsWorker.unavailable = true;
    const client = new ForensicsClient();
    await expect(client.run(new Blob(["a"]))).rejects.toThrow(/worker/i);
    MockForensicsWorker.unavailable = false;

    const crashing = client.run(new Blob(["crash"]));
    const crashedWorker = MockForensicsWorker.instances[0]!;
    crashedWorker.dispatchEvent(new Event("error"));
    await expect(crashing).rejects.toThrow(/stopped unexpectedly/i);
    expect(crashedWorker.terminate).toHaveBeenCalledOnce();

    // Superseding a previous scan aborts the old request and isolates its old AbortController
    const oldCtrl = new AbortController();
    const first = client.run(new Blob(["old"]), { signal: oldCtrl.signal });
    const replacement = client.run(new Blob(["new"]));
    await expect(first).rejects.toMatchObject({ name: "AbortError" });

    // Aborting old controller after superseding must NOT cancel the replacement scan
    oldCtrl.abort();
    const activeWorker = MockForensicsWorker.instances[MockForensicsWorker.instances.length - 1]!;
    expect(activeWorker.terminate).not.toHaveBeenCalled();
    activeWorker.emit({
      type: "result",
      requestId: activeWorker.requests[0]!.requestId,
      metrics: SAMPLE_METRICS,
      elaBlob: null,
      noiseBlob: null,
      fftBlob: null,
    });
    const done = await replacement;
    done.dispose();
    client.dispose();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("exposes recapture and posterQuad on PixelForensicsResult while staying backward-compatible", async () => {
    const sampleQuad: PosterQuadDetection = {
      detected: true,
      quad: [
        { x: 0.15, y: 0.1 },
        { x: 0.85, y: 0.12 },
        { x: 0.88, y: 0.88 },
        { x: 0.12, y: 0.86 },
      ],
      confidence: 0.84,
      areaFraction: 0.56,
      sideSupport: [0.85, 0.82, 0.86, 0.81],
      fallbackReason: null,
    };
    const sampleRecapture: PrintRecaptureReport = {
      likelihoodTier: "likely-print-recapture",
      surfaceClassification: "likely-print",
      screenVsPrintNote: "Angled CMYK halftone periodicity favors a printed surface.",
      summary: "Likely photograph of a printed surface.",
      metrics: {
        width: 1024,
        height: 768,
        patchSize: 256,
        activePatches: 5,
        halftone: {
          rosetteScore: 0.78,
          lumaPeakRatio: 8.4,
          chromaPeakRatio: 7.9,
          maxDistinctAngles: 4,
          patchesWithRosette: 5,
          chromaLumaAngleOffsetDeg: 30,
          frequencyConsistency: 0.96,
          jpegAxialSuppressionRatio: 1.2,
        },
        moire: {
          score: 0.52,
          chromaBeatPeakRatio: 6.4,
          chromaToLumaRipple: 0.62,
          chromaExcessPeakRatio: 1.1,
        },
        tonalIllumination: {
          score: 0.64,
          blackFloorP02: 18,
          highlightCeilingP98: 238,
          dynamicRange: 220,
          clippedBlackFraction: 0,
          clippedWhiteFraction: 0.002,
          planarGradientSpan: 24,
          planarFitR2: 0.76,
        },
        screenVsPrint: {
          screenScore: 0.05,
          printScore: 0.72,
          axialGridPeakRatio: 1.3,
          blueSubpixelRatio: 1.02,
          classification: "likely-print",
        },
        patches: [],
        durationMs: 28,
      },
      indicators: [],
      limitations: [],
    };

    const client = new ForensicsClient();
    const promise = client.run(new Blob(["poster"], { type: "image/jpeg" }));
    const worker = MockForensicsWorker.instances[0]!;
    const req = worker.requests[0]!;
    worker.emit({
      type: "result",
      requestId: req.requestId,
      metrics: { ...SAMPLE_METRICS, recapture: sampleRecapture, posterQuad: sampleQuad },
      recapture: sampleRecapture,
      posterQuad: sampleQuad,
      elaBlob: null,
      noiseBlob: null,
      fftBlob: null,
    });

    const result = await promise;
    expect(result.recapture).toEqual(sampleRecapture);
    expect(result.posterQuad).toEqual(sampleQuad);
    expect(result.metrics.recapture).toEqual(sampleRecapture);
    expect(result.metrics.posterQuad).toEqual(sampleQuad);
    result.dispose();
    client.dispose();
  });
});

describe("planNativeRecapturePatches", () => {
  it("plans 5 unscaled 256x256 patches (center + 4 inner quadrants) for full-resolution photos", () => {
    const patches = planNativeRecapturePatches(4000, 3000);
    expect(patches).toHaveLength(5);
    expect(patches.map((p) => p.name)).toEqual([
      "center",
      "top-left",
      "top-right",
      "bottom-left",
      "bottom-right",
    ]);
    for (const p of patches) {
      expect(p.size).toBe(RECAPTURE_NATIVE_PATCH_SIZE);
      expect(p.sx).toBeGreaterThanOrEqual(0);
      expect(p.sy).toBeGreaterThanOrEqual(0);
      expect(p.sx + p.size).toBeLessThanOrEqual(4000);
      expect(p.sy + p.size).toBeLessThanOrEqual(3000);
    }
    expect(patches[0]).toMatchObject({ sx: 1872, sy: 1372, size: 256 });
  });

  it("scopes 5 unscaled 256x256 native patches inside a detected off-center poster regionQuad", () => {
    const rightHalfQuad: PosterQuad = [
      { x: 0.45, y: 0.1 },
      { x: 0.95, y: 0.12 },
      { x: 0.96, y: 0.9 },
      { x: 0.44, y: 0.88 },
    ];
    const patches = planNativeRecapturePatches(4000, 3000, rightHalfQuad);
    expect(patches).toHaveLength(5);
    for (const p of patches) {
      expect(p.size).toBe(256);
      // Every patch must lie inside the right-half poster ROI [1760..3840] x [300..2700]
      expect(p.sx).toBeGreaterThanOrEqual(1760);
      expect(p.sx + p.size).toBeLessThanOrEqual(3840);
      expect(p.sy).toBeGreaterThanOrEqual(300);
      expect(p.sy + p.size).toBeLessThanOrEqual(2700);
    }
  });

  it("adapts cleanly for smaller dimensions and full-frame quads", () => {
    const med = planNativeRecapturePatches(300, 300, FULL_FRAME_QUAD);
    expect(med).toHaveLength(5);
    expect(med.every((p) => p.size === 128)).toBe(true);

    const small = planNativeRecapturePatches(140, 140);
    expect(small).toHaveLength(1);
    expect(small[0]).toMatchObject({ name: "center", size: 128 });

    expect(planNativeRecapturePatches(48, 48)).toEqual([]);
  });
});
