import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import { VisualModelPanel } from "../app/VisualModelPanel";
import type { RasterBuffer } from "./pixelForensics";
import {
  buildHotspotGrid,
  HOTSPOT_GRID_COLS,
  HOTSPOT_GRID_ROWS,
  HOTSPOT_HONESTY_NOTE,
  HOTSPOT_REGION_LABELS,
  renderHotspotHeatmapBlobUrl,
  renderHotspotHeatmapRgba,
  sampleBilinearHotspotScore,
  scoreToHotspotRgba,
  sliceHotspotTile,
  summarizeHotspotPeak,
  type HotspotTileScore,
  type VisualHotspotResult,
} from "./visualHotspots";
import {
  ACTIVE_VISUAL_PROFILE,
  type VisualModelResult,
  type VisualScanProgress,
} from "./visualModel";
import { VisualModelCancelledError, VisualModelClient } from "./visualModelClient";
import type { VisualWorkerRequest, VisualWorkerResponse } from "./visualModel.worker";

class FakeVisualWorker {
  readonly sent: VisualWorkerRequest[] = [];
  terminated = false;
  #listeners = new Map<string, Set<EventListener>>();

  addEventListener(type: "message" | "error" | "messageerror", listener: EventListener): void {
    let set = this.#listeners.get(type);
    if (!set) {
      set = new Set();
      this.#listeners.set(type, set);
    }
    set.add(listener);
  }

  removeEventListener(type: "message" | "error" | "messageerror", listener: EventListener): void {
    this.#listeners.get(type)?.delete(listener);
  }

  postMessage(message: VisualWorkerRequest): void {
    this.sent.push(message);
  }

  emitMessage(data: VisualWorkerResponse): void {
    const event = { data } as MessageEvent<VisualWorkerResponse>;
    for (const listener of this.#listeners.get("message") ?? []) {
      listener(event);
    }
  }

  emitError(): void {
    const event = new Event("error");
    for (const listener of this.#listeners.get("error") ?? []) {
      listener(event);
    }
  }

  terminate(): void {
    this.terminated = true;
  }
}

function makeScoredGrid(scores: readonly number[], width = 800, height = 600): HotspotTileScore[] {
  const tiles = buildHotspotGrid(width, height);
  return tiles.map((tile, idx) => ({
    ...tile,
    score: scores[idx] ?? 0,
    rawLogit: null,
  }));
}

const SAMPLE_SCAN_RESULT: VisualModelResult = {
  modelId: ACTIVE_VISUAL_PROFILE.id,
  modelLabel: ACTIVE_VISUAL_PROFILE.label,
  revision: ACTIVE_VISUAL_PROFILE.revision,
  backend: "wasm",
  aiScore: 0.912,
  verdict: "strong-ai-visual",
  verdictLabel: "Strong visual AI pattern",
  summary: "Visual patterns strongly match AI-generated images. Heuristic signal — not proof.",
  inferenceMs: 980,
  loadMs: 1200,
  preprocessingParity: ACTIVE_VISUAL_PROFILE.preprocessingParity,
  benchmarkSummary: { ...ACTIVE_VISUAL_PROFILE.benchmarkSummary },
  limitations: [...ACTIVE_VISUAL_PROFILE.limitations],
};

function makeSampleHotspotResult(
  scores: readonly number[] = [0.94, 0.55, 0.2, 0.45, 0.91, 0.25, 0.18, 0.22, 0.15],
): VisualHotspotResult {
  const tiles = makeScoredGrid(scores, 800, 600);
  return {
    modelId: ACTIVE_VISUAL_PROFILE.id,
    modelLabel: ACTIVE_VISUAL_PROFILE.label,
    backend: "wasm",
    rows: HOTSPOT_GRID_ROWS,
    cols: HOTSPOT_GRID_COLS,
    imageWidth: 800,
    imageHeight: 600,
    tiles,
    peak: summarizeHotspotPeak(tiles),
    inferenceMs: 1450,
    loadMs: 0,
  };
}

describe("visualHotspots grid & slicing", () => {
  it("builds a 3×3 overlapping crop grid covering every edge smoothly", () => {
    const tiles = buildHotspotGrid(1000, 800);
    expect(tiles).toHaveLength(9);
    expect(tiles.map((t) => t.regionLabel)).toEqual(HOTSPOT_REGION_LABELS);

    // Every tile covers 50% width x 50% height with 25% stride -> 50% overlap between neighbors.
    expect(tiles[0]).toMatchObject({
      x: 0,
      y: 0,
      width: 500,
      height: 400,
      centerX: 0.25,
      centerY: 0.25,
    });
    expect(tiles[4]).toMatchObject({
      x: 250,
      y: 200,
      width: 500,
      height: 400,
      centerX: 0.5,
      centerY: 0.5,
    });
    expect(tiles[8]).toMatchObject({
      x: 500,
      y: 400,
      width: 500,
      height: 400,
      centerX: 0.75,
      centerY: 0.75,
    });

    // Outer edges cover full [0, width] and [0, height].
    expect(Math.min(...tiles.map((t) => t.x))).toBe(0);
    expect(Math.min(...tiles.map((t) => t.y))).toBe(0);
    expect(Math.max(...tiles.map((t) => t.x + t.width))).toBe(1000);
    expect(Math.max(...tiles.map((t) => t.y + t.height))).toBe(800);
  });

  it("handles portrait, narrow, and tiny dimensions and rejects invalid sizes", () => {
    const portrait = buildHotspotGrid(400, 1200);
    expect(portrait).toHaveLength(9);
    expect(portrait[0]?.width).toBe(200);
    expect(portrait[0]?.height).toBe(600);
    expect(portrait[8]?.x).toBe(200);
    expect(portrait[8]?.y).toBe(600);

    const tiny = buildHotspotGrid(4, 4);
    expect(tiny).toHaveLength(9);
    expect(tiny.every((t) => t.width >= 2 && t.height >= 2)).toBe(true);

    expect(() => buildHotspotGrid(1, 100)).toThrow(RangeError);
    expect(() => buildHotspotGrid(100, 0)).toThrow(RangeError);
    expect(() => buildHotspotGrid(100.5, 100)).toThrow(RangeError);
    expect(() => buildHotspotGrid(100, 100, { tileFraction: 0.1 })).toThrow(RangeError);
  });

  it("slices a dedicated contiguous RGBA tile without mutating or aliasing source pixels", () => {
    const width = 8;
    const height = 6;
    const data = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const idx = (y * width + x) * 4;
        data[idx] = x * 20;
        data[idx + 1] = y * 30;
        data[idx + 2] = 100;
        data[idx + 3] = 255;
      }
    }
    const source: RasterBuffer = { width, height, data };
    const snapshot = new Uint8ClampedArray(data);
    const tile = sliceHotspotTile(source, { x: 2, y: 1, width: 4, height: 3 });

    expect(tile.width).toBe(4);
    expect(tile.height).toBe(3);
    // First pixel of crop corresponds to source (2, 1).
    expect(Array.from(tile.data.slice(0, 4))).toEqual([40, 30, 100, 255]);
    // Mutating the slice never mutates source.
    tile.data[0] = 255;
    expect(source.data).toEqual(snapshot);
  });
});

describe("visualHotspots bilinear interpolation & RGBA rendering", () => {
  it("reproduces exact tile scores at every tile center and smoothly interpolates midpoints", () => {
    const scores = [0.9, 0.5, 0.1, 0.6, 0.4, 0.2, 0.3, 0.7, 0.8];
    const centers = [0.25, 0.5, 0.75];

    for (let r = 0; r < 3; r += 1) {
      for (let c = 0; c < 3; c += 1) {
        const sampled = sampleBilinearHotspotScore(scores, 3, 3, centers[c]!, centers[r]!);
        expect(sampled).toBeCloseTo(scores[r * 3 + c]!, 6);
      }
    }

    // Midpoint between Upper-left (0.9) and Upper-center (0.5) should be exactly 0.7.
    expect(sampleBilinearHotspotScore(scores, 3, 3, 0.375, 0.25)).toBeCloseTo(0.7, 6);
    // Center of top-left 4 tiles (0.9, 0.5, 0.6, 0.4) -> mean = 0.6.
    expect(sampleBilinearHotspotScore(scores, 3, 3, 0.375, 0.375)).toBeCloseTo(0.6, 6);
  });

  it("maps low scores to cool translucent blue (never falsely red) and high scores to vivid warm red", () => {
    const [lr, lg, lb, la] = scoreToHotspotRgba(0.05);
    const [hr, hg, hb, ha] = scoreToHotspotRgba(0.96);

    expect(lb).toBeGreaterThan(lr);
    expect(hr).toBeGreaterThan(hb);
    expect(ha).toBeGreaterThan(la);
    expect(lg).toBeGreaterThanOrEqual(0);
    expect(hg).toBeGreaterThanOrEqual(0);
  });

  it("renders aspect-preserved bilinear RGBA buffer capped at maxEdge and handles out-of-order tiles", () => {
    const tiles = makeScoredGrid([0.95, 0.2, 0.1, 0.2, 0.5, 0.2, 0.1, 0.2, 0.05], 1600, 800);
    const reversed = [...tiles].reverse();

    const rendered = renderHotspotHeatmapRgba(
      { tiles: reversed, rows: 3, cols: 3, imageWidth: 1600, imageHeight: 800 },
      { maxEdge: 128 },
    );

    expect(rendered.width).toBe(128);
    expect(rendered.height).toBe(64);
    expect(rendered.data.length).toBe(128 * 64 * 4);

    // Top-left corner (hot 0.95) should be warmer (R > B) than bottom-right corner (cool 0.05, B > R).
    const tl = rendered.data.slice(0, 4);
    const brOffset = ((64 - 1) * 128 + (128 - 1)) * 4;
    const br = rendered.data.slice(brOffset, brOffset + 4);
    expect(tl[0]!).toBeGreaterThan(tl[2]!);
    expect(br[2]!).toBeGreaterThan(br[0]!);
    expect(tl[3]!).toBeGreaterThan(br[3]!);
  });

  it("exports PNG blob URLs via canvas.toBlob + URL.createObjectURL (CSP-safe, zero fetch/toDataURL)", async () => {
    const sample = makeSampleHotspotResult();
    const toBlob = vi.fn((cb: BlobCallback, type?: string) => {
      cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: type ?? "image/png" }));
    });
    const toDataURL = vi.fn(() => "data:image/png;base64,FORBIDDEN");
    const putImageData = vi.fn();
    const createImageData = vi.fn((w: number, h: number) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(w * h * 4),
    }));
    const fakeCanvas = {
      width: 0,
      height: 0,
      getContext: vi.fn(() => ({ createImageData, putImageData })),
      toBlob,
      toDataURL,
    };

    const originalDoc = globalThis.document;
    const createObjectURL = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:hotspot-test-1");
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: { createElement: vi.fn(() => fakeCanvas) },
    });

    try {
      const url = await renderHotspotHeatmapBlobUrl(sample, { maxEdge: 64 });
      expect(url).toBe("blob:hotspot-test-1");
      expect(toBlob).toHaveBeenCalledOnce();
      expect(toBlob.mock.calls[0]?.[1]).toBe("image/png");
      expect(toDataURL).not.toHaveBeenCalled();
    } finally {
      createObjectURL.mockRestore();
      Object.defineProperty(globalThis, "document", {
        configurable: true,
        value: originalDoc,
      });
    }
  });
});

describe("visualHotspots peak summarization", () => {
  it("reports two closely tied peak regions cleanly (e.g. Upper-left & center)", () => {
    const tiles = makeScoredGrid([0.94, 0.35, 0.2, 0.4, 0.91, 0.25, 0.18, 0.22, 0.15]);
    const peak = summarizeHotspotPeak(tiles);
    expect(peak.uniform).toBe(false);
    expect(peak.peakRegions).toEqual(["Upper-left", "Center"]);
    expect(peak.description).toBe("Upper-left & center regions scored highest");
    expect(peak.maxScore).toBeCloseTo(0.94, 4);
    expect(peak.minScore).toBeCloseTo(0.15, 4);
  });

  it("reports a single clear peak region cleanly", () => {
    const tiles = makeScoredGrid([0.2, 0.22, 0.18, 0.25, 0.3, 0.21, 0.19, 0.24, 0.93]);
    const peak = summarizeHotspotPeak(tiles);
    expect(peak.uniform).toBe(false);
    expect(peak.peakRegions).toEqual(["Lower-right"]);
    expect(peak.description).toBe("Lower-right region scored highest");
  });

  it("annotates when all regions stayed low despite relative variation", () => {
    const tiles = makeScoredGrid([0.26, 0.08, 0.09, 0.1, 0.11, 0.07, 0.05, 0.06, 0.04]);
    const peak = summarizeHotspotPeak(tiles);
    expect(peak.uniform).toBe(false);
    expect(peak.description).toBe("Upper-left region scored highest (all regions stayed low)");
  });

  it("flags uniform low, uniform high, and uniform mid grids honestly", () => {
    const uniformLow = summarizeHotspotPeak(
      makeScoredGrid([0.08, 0.09, 0.1, 0.09, 0.11, 0.08, 0.09, 0.1, 0.08]),
    );
    expect(uniformLow.uniform).toBe(true);
    expect(uniformLow.description.toLowerCase()).toContain("similarly low");

    const uniformHigh = summarizeHotspotPeak(
      makeScoredGrid([0.92, 0.94, 0.91, 0.93, 0.95, 0.92, 0.91, 0.93, 0.94]),
    );
    expect(uniformHigh.uniform).toBe(true);
    expect(uniformHigh.description.toLowerCase()).toContain("similarly high");

    const uniformMid = summarizeHotspotPeak(
      makeScoredGrid([0.52, 0.54, 0.51, 0.53, 0.55, 0.52, 0.51, 0.53, 0.54]),
    );
    expect(uniformMid.uniform).toBe(true);
    expect(uniformMid.description.toLowerCase()).toContain("relatively even");
  });
});

describe("VisualModelClient hotspotMap lifecycle", () => {
  it("reuses the already-warm worker after scan() and streams hotspot progress & result", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const originalBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a]);
    const blob = new Blob([originalBytes], { type: "image/png" });

    // 1. Run normal scan to warm up the worker.
    const scanPromise = client.scan(blob);
    expect(workers).toHaveLength(1);
    const worker = workers[0]!;
    const scanReq = worker.sent[0]!;
    if (scanReq.type !== "scan") throw new Error("Expected scan request");
    worker.emitMessage({
      type: "result",
      requestId: scanReq.requestId,
      result: SAMPLE_SCAN_RESULT,
    });
    await scanPromise;

    // 2. Run hotspot map on the exact same warm worker (zero extra worker creation).
    const progressEvents: VisualScanProgress[] = [];
    const hotspotPromise = client.hotspotMap(blob, {
      onProgress: (p) => progressEvents.push(p),
    });
    expect(workers).toHaveLength(1);
    const hotspotReq = worker.sent[1]!;
    expect(hotspotReq.type).toBe("hotspot");
    if (hotspotReq.type !== "hotspot") throw new Error("Expected hotspot request");
    expect(hotspotReq.blob).toBe(blob);

    worker.emitMessage({
      type: "progress",
      requestId: hotspotReq.requestId,
      progress: {
        phase: "inferring",
        percent: 33,
        bytesLoaded: 0,
        bytesTotal: 0,
        detail: "Mapping region 4/9 (Middle-left)…",
      },
    });
    const expectedHotspot = makeSampleHotspotResult();
    worker.emitMessage({
      type: "hotspot-result",
      requestId: hotspotReq.requestId,
      result: expectedHotspot,
    });

    const actual = await hotspotPromise;
    expect(actual.tiles).toHaveLength(9);
    expect(actual.peak.description).toBe("Upper-left & center regions scored highest");
    expect(actual.loadMs).toBe(0);
    expect(progressEvents).toHaveLength(1);
    expect(progressEvents[0]?.percent).toBe(33);
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(originalBytes);

    client.dispose();
  });

  it("soft-cancels hotspotMap via AbortSignal without terminating the warm ViT-384 worker", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const blob = new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" });
    const controller = new AbortController();
    const promise = client.hotspotMap(blob, { signal: controller.signal });

    const worker = workers[0]!;
    const hotspotReq = worker.sent[0]!;
    if (hotspotReq.type !== "hotspot") throw new Error("Expected hotspot request");

    controller.abort();
    await expect(promise).rejects.toBeInstanceOf(VisualModelCancelledError);

    // Worker stays alive with loaded ViT-384 session and receives explicit cancel message!
    expect(worker.terminated).toBe(false);
    expect(worker.sent[1]).toEqual({ type: "cancel", requestId: hotspotReq.requestId });

    // Subsequent hotspot request reuses the exact same warm worker.
    const retry = client.hotspotMap(blob);
    expect(workers).toHaveLength(1);
    const retryReq = worker.sent[2]!;
    if (retryReq.type !== "hotspot") throw new Error("Expected second hotspot request");
    worker.emitMessage({
      type: "hotspot-result",
      requestId: retryReq.requestId,
      result: makeSampleHotspotResult(),
    });
    const res = await retry;
    expect(res.tiles).toHaveLength(9);

    client.dispose();
  });
});

describe("VisualModelPanel hotspot UI & E2E contracts", () => {
  it("renders opt-in Show AI hotspot map button after scan in both Technical and compact modes (and never before scan)", () => {
    const blob = new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" });

    const idleHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, { blob, scanId: "scan-idle" }),
    );
    expect(idleHtml).toContain("Run Visual AI Scan");
    expect(idleHtml).not.toContain("Show AI hotspot map");

    const techHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob,
        scanId: "scan-tech",
        result: SAMPLE_SCAN_RESULT,
      }),
    );
    expect(techHtml).toContain('id="visual-model-panel"');
    expect(techHtml).toContain("Show AI hotspot map");
    expect(techHtml).toContain("Run Deep Scan");
    expect(techHtml).toContain("visual-result-card");
    expect(techHtml).toContain("visual-details");

    const compactHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob,
        scanId: "scan-compact",
        compact: true,
        result: SAMPLE_SCAN_RESULT,
      }),
    );
    expect(compactHtml).toContain("Show AI hotspot map");
    expect(compactHtml).not.toContain('role="region"');
  });

  it("renders opened hotspot viewer with peak summary, opacity slider, legend, honesty note, Hide button, and zero inline styles", () => {
    const blob = new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" });
    const hotspot = makeSampleHotspotResult();

    const html = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob,
        scanId: "scan-hotspot-open",
        result: SAMPLE_SCAN_RESULT,
        hotspotResult: hotspot,
      }),
    );

    expect(html).toContain("Spatial AI hotspot map");
    expect(html).toContain("Upper-left &amp; center regions scored highest");
    expect(html).toContain("Lower model response");
    expect(html).toContain("Higher model response");
    expect(html).toContain(HOTSPOT_HONESTY_NOTE);
    expect(html).toContain('type="range"');
    expect(html).toContain("Hide");

    // Extract the hotspot section and verify strict CSP compliance: zero style="..." and zero <style>.
    const hotspotStart = html.indexOf('class="visual-hotspot-section"');
    expect(hotspotStart).toBeGreaterThan(0);
    const hotspotEnd = html.indexOf('class="visual-details"');
    const hotspotSlice = html.slice(
      hotspotStart,
      hotspotEnd > hotspotStart ? hotspotEnd : undefined,
    );
    expect(hotspotSlice).not.toContain("style=");
    expect(hotspotSlice).not.toContain("<style");
  });
});
