import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import { VisualModelPanel } from "../app/VisualModelPanel";
import {
  ACTIVE_VISUAL_PROFILE,
  buildModelUrls,
  combineEnsembleLogOdds,
  combineEnsembleScores,
  DEEP_VISUAL_PROFILE,
  formatModelSize,
  getDeepScanExtraBytes,
  getVisualBenchmarkSummaryForMode,
  getVisualProfileForTier,
  getVisualThresholdsForMode,
  interpretVisualScore,
  PRINT_POSTER_ANALOG_HOLE_CAVEAT,
  PRINT_POSTER_BENCHMARK_SUMMARY,
  PRINT_POSTER_LIMITATIONS,
  PRINT_POSTER_THRESHOLDS,
  scoreFromLogits,
  sigmoid,
  softmax,
  verdictMeterPercent,
  type VisualModelResult,
  type VisualScanProgress,
} from "./visualModel";
import { VisualModelCancelledError, VisualModelClient } from "./visualModelClient";
import type { VisualWorkerRequest, VisualWorkerResponse } from "./visualModel.worker";

class FakeVisualWorker {
  readonly sent: VisualWorkerRequest[] = [];
  readonly transfers: Array<Transferable[] | undefined> = [];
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

  postMessage(message: VisualWorkerRequest, transfer?: Transferable[]): void {
    this.sent.push(message);
    this.transfers.push(transfer);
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

const SAMPLE_RESULT: VisualModelResult = {
  modelId: ACTIVE_VISUAL_PROFILE.id,
  modelLabel: ACTIVE_VISUAL_PROFILE.label,
  revision: ACTIVE_VISUAL_PROFILE.revision,
  backend: "wasm",
  aiScore: 0.912,
  verdict: "strong-ai-visual",
  verdictLabel: "Strong visual AI pattern",
  summary:
    "Learned visual features strongly resemble AI-generated images from the benchmarked generator families.",
  inferenceMs: 1420,
  loadMs: 1550,
  preprocessingParity: ACTIVE_VISUAL_PROFILE.preprocessingParity,
  benchmarkSummary: { ...ACTIVE_VISUAL_PROFILE.benchmarkSummary },
  limitations: [...ACTIVE_VISUAL_PROFILE.limitations],
};

describe("visualModel math & calibration", () => {
  it("computes numerically stable sigmoid and rejects non-finite logits", () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 6);
    expect(sigmoid(100)).toBe(1);
    expect(sigmoid(-100)).toBeCloseTo(0, 12);
    expect(sigmoid(2) + sigmoid(-2)).toBeCloseTo(1, 6);
    expect(() => sigmoid(Number.NaN)).toThrow(RangeError);
    expect(() => sigmoid(Number.POSITIVE_INFINITY)).toThrow(RangeError);
  });

  it("computes shift-invariant softmax and rejects invalid vectors", () => {
    const p1 = softmax([1, 2, 3]);
    const p2 = softmax([1001, 1002, 1003]);
    expect(p1.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(p1[0]).toBeCloseTo(p2[0]!, 6);
    expect(p1[2]).toBeCloseTo(p2[2]!, 6);
    expect(() => softmax([])).toThrow(RangeError);
    expect(() => softmax([1, Number.NaN])).toThrow(RangeError);
  });

  it("maps single-logit sigmoid, 2-class softmax, and 3-class softmax accurately", () => {
    const sig = scoreFromLogits([2.0], { kind: "sigmoid", slope: 0.5, intercept: -0.5 });
    expect(sig.rawLogit).toBe(2.0);
    expect(sig.score).toBeCloseTo(sigmoid(0.5), 6);

    const bin = scoreFromLogits([3.0, 1.0], { kind: "softmax", aiIndices: [0], numClasses: 2 });
    expect(bin.rawLogit).toBeCloseTo(2.0, 6);
    expect(bin.score).toBeCloseTo(sigmoid(2.0), 6);

    const tri = scoreFromLogits([2.0, 1.0, 0.0], {
      kind: "softmax",
      aiIndices: [0, 1],
      numClasses: 3,
    });
    const probs = softmax([2.0, 1.0, 0.0]);
    expect(tri.score).toBeCloseTo((probs[0] ?? 0) + (probs[1] ?? 0), 6);
    expect(tri.rawLogit).toBeNull();

    expect(() => scoreFromLogits([], { kind: "sigmoid", slope: 1, intercept: 0 })).toThrow();
    expect(() =>
      scoreFromLogits([1.0], { kind: "softmax", aiIndices: [0], numClasses: 2 }),
    ).toThrow();
    expect(() =>
      scoreFromLogits([Number.NaN], { kind: "sigmoid", slope: 1, intercept: 0 }),
    ).toThrow();
  });

  it("combines weighted ensembles accurately and fails closed on bad inputs", () => {
    expect(
      combineEnsembleScores([
        { score: 0.9, weight: 0.65 },
        { score: 0.3, weight: 0.35 },
      ]),
    ).toBeCloseTo(0.69, 6);
    expect(() => combineEnsembleScores([])).toThrow(RangeError);
    expect(() => combineEnsembleScores([{ score: 1.5, weight: 1 }])).toThrow(RangeError);
    expect(() => combineEnsembleScores([{ score: 0.5, weight: 0 }])).toThrow(RangeError);

    // Clamped Bayesian log-odds preserves high-certainty AI detection when second model is mildly uncertain
    expect(combineEnsembleLogOdds([{ score: 0.82, weight: 1 }])).toBeCloseTo(0.82, 6);
    const logOddsHigh = combineEnsembleLogOdds([
      { score: 0.999, weight: 0.65 },
      { score: 0.25, weight: 0.35 },
    ]);
    expect(logOddsHigh).toBeGreaterThan(0.95);
    // And suppresses borderline false positives when the orthogonal model strongly sees real content
    const logOddsSuppressed = combineEnsembleLogOdds([
      { score: 0.79, weight: 0.65 },
      { score: 0.05, weight: 0.35 },
    ]);
    expect(logOddsSuppressed).toBeLessThan(0.5);
    expect(() => combineEnsembleLogOdds([])).toThrow(RangeError);
    expect(() => combineEnsembleLogOdds([{ score: 0.5, weight: 1 }], 0)).toThrow(RangeError);
  });

  it("interprets all 4 calibrated verdict tiers honestly with abstention band", () => {
    const thresholds = { noStrongMax: 0.3, moderateMin: 0.6, strongMin: 0.85 };
    const clean = interpretVisualScore(0.15, thresholds);
    expect(clean.verdict).toBe("no-strong-ai-visual");
    expect(clean.summary.toLowerCase()).toContain("does not prove");
    expect(clean.verdictLabel.toLowerCase()).not.toContain("authentic");
    expect(clean.verdictLabel.toLowerCase()).not.toContain("100%");

    const abstained = interpretVisualScore(0.45, thresholds);
    expect(abstained.verdict).toBe("inconclusive");
    expect(abstained.summary.toLowerCase()).toContain("abstention");

    const moderate = interpretVisualScore(0.72, thresholds);
    expect(moderate.verdict).toBe("moderate-ai-visual");

    const strong = interpretVisualScore(0.92, thresholds);
    expect(strong.verdict).toBe("strong-ai-visual");
    expect(strong.summary.toLowerCase()).not.toContain("100%");

    expect(() => interpretVisualScore(-0.01, thresholds)).toThrow(RangeError);
    expect(() => interpretVisualScore(1.01, thresholds)).toThrow(RangeError);
    expect(() =>
      interpretVisualScore(0.5, { noStrongMax: 0.7, moderateMin: 0.5, strongMin: 0.8 }),
    ).toThrow(RangeError);
  });

  it("validates ACTIVE_VISUAL_PROFILE pinning invariants and sharded same-origin URL builders", () => {
    expect(ACTIVE_VISUAL_PROFILE.models.length).toBeGreaterThanOrEqual(1);
    for (const spec of ACTIVE_VISUAL_PROFILE.models) {
      expect(spec.revision).toMatch(/^[a-f0-9]{40}$/);
      expect(spec.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(spec.sizeBytes).toBeGreaterThan(1_000_000);
      const urls = buildModelUrls(spec, "https://slopcheck.example");
      expect(urls.localUrl).toBe(
        `https://slopcheck.example/models/${spec.localSlug}/${spec.onnxPath}`,
      );
      expect(urls.cacheKey).toContain(spec.sha256);
      if (spec.shardCount && spec.shardCount > 1) {
        expect(urls.localPartUrls).toHaveLength(spec.shardCount);
        expect(urls.localPartUrls[0]).toBe(
          `https://slopcheck.example/models/${spec.localSlug}/${spec.onnxPath}.part0`,
        );
        expect(urls.localPartUrls[spec.shardCount - 1]).toBe(
          `https://slopcheck.example/models/${spec.localSlug}/${spec.onnxPath}.part${spec.shardCount - 1}`,
        );
      }
      if (spec.remoteFallback === "none") {
        expect(urls.hubUrl).toBeNull();
      } else {
        expect(urls.hubUrl).toBe(
          `https://huggingface.co/${spec.repoId}/resolve/${spec.revision}/${spec.onnxPath}`,
        );
      }
    }
    const hfSpec = { ...ACTIVE_VISUAL_PROFILE.models[0]!, remoteFallback: "huggingface" as const };
    const hfUrls = buildModelUrls(hfSpec, "https://slopcheck.example");
    expect(hfUrls.hubUrl).toBe(
      `https://huggingface.co/${hfSpec.repoId}/resolve/${hfSpec.revision}/${hfSpec.onnxPath}`,
    );
    expect(formatModelSize(43_772_290)).toBe("41.7 MB");
    expect(formatModelSize(512_000)).toBe("500 KB");
    expect(verdictMeterPercent(0.846)).toBe(85);

    // Validate opt-in Deep Scan 2-model orthogonal ensemble profile pinning
    expect(DEEP_VISUAL_PROFILE).not.toBeNull();
    expect(getVisualProfileForTier("deep")).toBe(DEEP_VISUAL_PROFILE);
    expect(DEEP_VISUAL_PROFILE!.models).toHaveLength(2);
    expect(DEEP_VISUAL_PROFILE!.ensembleMethod).toBe("log-odds");
    expect(getDeepScanExtraBytes()).toBe(67_328_955);
    const orthoSpec = DEEP_VISUAL_PROFILE!.models[1]!;
    expect(orthoSpec.revision).toMatch(/^[a-f0-9]{40}$/);
    expect(orthoSpec.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(orthoSpec.shardCount).toBe(3);
    expect(DEEP_VISUAL_PROFILE!.models[0]!.posterWeight).toBeCloseTo(0.3, 6);
    expect(orthoSpec.posterWeight).toBeCloseTo(0.7, 6);
    const orthoUrls = buildModelUrls(orthoSpec, "https://slopcheck.example");
    expect(orthoUrls.localPartUrls).toHaveLength(3);
    expect(orthoUrls.hubUrl).toBeNull();
  });

  it("enforces PRINT_POSTER_THRESHOLDS with wide 0.35–0.88 abstention, strong at >=0.94, honest caveats, and zero fake probabilities", () => {
    expect(PRINT_POSTER_THRESHOLDS).toEqual({
      noStrongMax: 0.35,
      moderateMin: 0.88,
      strongMin: 0.94,
    });
    expect(getVisualThresholdsForMode("standard")).toEqual(ACTIVE_VISUAL_PROFILE.thresholds);
    expect(getVisualThresholdsForMode("printed-poster")).toEqual(PRINT_POSTER_THRESHOLDS);
    expect(getVisualBenchmarkSummaryForMode("standard")).toEqual(
      ACTIVE_VISUAL_PROFILE.benchmarkSummary,
    );
    expect(getVisualBenchmarkSummaryForMode("printed-poster")).toEqual(
      PRINT_POSTER_BENCHMARK_SUMMARY,
    );
    // Poster Mode must expose measured real physical-print stats rather than digital-original stats
    expect(PRINT_POSTER_BENCHMARK_SUMMARY).toEqual({
      corpusSize: 51,
      aiRecall: 0.2857,
      nonAiFpr: 0.0,
      evaluatedAt: "2026-12-29T05:00:00.000Z",
      rocAuc: 0.8238,
      tprAt5Fpr: 0.381,
    });
    expect(PRINT_POSTER_BENCHMARK_SUMMARY.aiRecall).toBeLessThan(1.0);
    expect(PRINT_POSTER_BENCHMARK_SUMMARY.nonAiFpr).toBeGreaterThanOrEqual(0);
    expect(PRINT_POSTER_ANALOG_HOLE_CAVEAT.toLowerCase()).toContain("lower");
    expect(PRINT_POSTER_ANALOG_HOLE_CAVEAT.toLowerCase()).toContain("not proof");
    expect(PRINT_POSTER_LIMITATIONS.join(" ").toLowerCase()).toContain("51 real");

    const fakeProbRe = /\b\d+(?:\.\d+)?%\s*(?:human|real|authentic|likely\s+ai|ai-generated)\b/i;

    const clean = interpretVisualScore(0.35, undefined, "printed-poster");
    expect(clean.verdict).toBe("no-strong-ai-visual");
    expect(clean.summary.toLowerCase()).toContain("does not prove");
    expect(clean.summary).not.toMatch(fakeProbRe);

    // Scores that would trigger moderate/strong in standard mode (0.78 / 0.85 / 0.87) abstain in poster mode!
    for (const s of [0.36, 0.78, 0.85, 0.879]) {
      const abstained = interpretVisualScore(s, undefined, "printed-poster");
      expect(abstained.verdict, `score=${s}`).toBe("inconclusive");
      expect(abstained.summary.toLowerCase()).toContain("abstention");
      expect(abstained.summary.toLowerCase()).toContain("lower");
      expect(abstained.summary).not.toMatch(fakeProbRe);
    }

    const moderate = interpretVisualScore(0.88, undefined, "printed-poster");
    expect(moderate.verdict).toBe("moderate-ai-visual");
    expect(moderate.summary.toLowerCase()).toContain("lower");
    expect(moderate.summary.toLowerCase()).toContain("not proof");
    expect(moderate.summary).not.toMatch(fakeProbRe);

    const stillModerate = interpretVisualScore(0.939, undefined, "printed-poster");
    expect(stillModerate.verdict).toBe("moderate-ai-visual");

    const strong = interpretVisualScore(0.94, undefined, "printed-poster");
    expect(strong.verdict).toBe("strong-ai-visual");
    expect(strong.summary.toLowerCase()).toContain("lower");
    expect(strong.summary.toLowerCase()).toContain("not proof");
    expect(strong.summary).not.toMatch(fakeProbRe);
  });
});

describe("VisualModelClient worker lifecycle", () => {
  it("streams progress, returns result, and reuses the warm worker on subsequent scans", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const progressEvents: VisualScanProgress[] = [];
    const scan1 = client.scan(new Blob([new Uint8Array([1, 2, 3])]), {
      onProgress: (p) => progressEvents.push(p),
    });

    expect(workers).toHaveLength(1);
    const w = workers[0]!;
    expect(w.sent).toHaveLength(1);
    const req1 = w.sent[0]!;
    if (req1.type !== "scan") throw new Error("Expected scan request");

    w.emitMessage({
      type: "progress",
      requestId: req1.requestId,
      progress: {
        phase: "downloading",
        percent: 50,
        bytesLoaded: 21_000_000,
        bytesTotal: 42_000_000,
      },
    });
    w.emitMessage({
      type: "result",
      requestId: req1.requestId,
      result: SAMPLE_RESULT,
    });

    const res1 = await scan1;
    expect(res1.verdict).toBe("strong-ai-visual");
    expect(progressEvents).toHaveLength(1);
    expect(progressEvents[0]?.percent).toBe(50);

    // Second scan reuses the exact same warm worker instance.
    const scan2 = client.scan(new Blob([new Uint8Array([4, 5, 6])]));
    expect(workers).toHaveLength(1);
    const req2 = w.sent[1]!;
    if (req2.type !== "scan") throw new Error("Expected scan request");
    w.emitMessage({
      type: "result",
      requestId: req2.requestId,
      result: { ...SAMPLE_RESULT, loadMs: 0 },
    });
    const res2 = await scan2;
    expect(res2.loadMs).toBe(0);
    client.dispose();
    expect(w.terminated).toBe(true);
  });

  it("cancels cleanly via AbortSignal and terminates the worker", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const controller = new AbortController();
    const promise = client.scan(new Blob([new Uint8Array([1, 2])]), {
      signal: controller.signal,
    });
    controller.abort();
    await expect(promise).rejects.toBeInstanceOf(VisualModelCancelledError);
    expect(workers[0]?.terminated).toBe(true);
  });

  it("rejects on worker crash and timeout, then recovers cleanly", async () => {
    vi.useFakeTimers();
    try {
      const workers: FakeVisualWorker[] = [];
      const client = new VisualModelClient(() => {
        const w = new FakeVisualWorker();
        workers.push(w);
        return w;
      });

      const p1 = client.scan(new Blob([new Uint8Array([1])]), { timeoutMs: 5_000 });
      workers[0]!.emitError();
      await expect(p1).rejects.toThrow("stopped unexpectedly");
      expect(workers[0]?.terminated).toBe(true);

      const p2 = client.scan(new Blob([new Uint8Array([2])]), { timeoutMs: 5_000 });
      vi.advanceTimersByTime(5_100);
      await expect(p2).rejects.toThrow("timed out");
      expect(workers[1]?.terminated).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("transfers a copy of rectifiedBuffer for printed-poster scans without mutating caller buffer or original Blob", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const originalBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]);
    const blob = new Blob([originalBytes], { type: "image/jpeg" });
    const callerData = new Uint8ClampedArray(4 * 4 * 4).fill(123);
    const rectifiedBuffer = { width: 4, height: 4, data: callerData };

    const promise = client.scan(blob, {
      scanMode: "printed-poster",
      rectifiedBuffer,
      descreen: true,
    });

    const w = workers[0]!;
    expect(w.sent).toHaveLength(1);
    const req = w.sent[0]!;
    if (req.type !== "scan") throw new Error("Expected scan request");
    expect(req.blob).toBe(blob);
    expect(req.scanMode).toBe("printed-poster");
    expect(req.descreen).toBe(true);
    expect(req.rectifiedBuffer?.width).toBe(4);
    expect(req.rectifiedBuffer?.height).toBe(4);
    // Dedicated copy was transferred so caller buffer stays intact & unshared
    expect(req.rectifiedBuffer?.data).not.toBe(callerData);
    expect(req.rectifiedBuffer?.data.buffer).not.toBe(callerData.buffer);
    expect(w.transfers[0]).toEqual([req.rectifiedBuffer!.data.buffer]);
    expect(callerData[0]).toBe(123);

    w.emitMessage({
      type: "result",
      requestId: req.requestId,
      result: {
        ...SAMPLE_RESULT,
        aiScore: 0.972,
        scanMode: "printed-poster",
        descreened: true,
      },
    });

    const res = await promise;
    expect(res.scanMode).toBe("printed-poster");
    expect(res.descreened).toBe(true);
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(originalBytes);
    client.dispose();
  });

  it("forwards normalized cropRect and cropSource for screenshot auto-cropping without mutating original Blob", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const originalBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
    const blob = new Blob([originalBytes], { type: "image/png" });
    const cropRect = { x: 0, y: 0.14, width: 1, height: 0.56 };

    const promise = client.scan(blob, {
      cropRect,
      cropSource: "auto-screenshot",
    });

    const w = workers[0]!;
    const req = w.sent[0]!;
    if (req.type !== "scan") throw new Error("Expected scan request");
    expect(req.blob).toBe(blob);
    expect(req.cropRect).toEqual(cropRect);
    expect(req.cropRect).not.toBe(cropRect);
    expect(req.cropSource).toBe("auto-screenshot");
    expect(w.transfers[0]).toBeUndefined();

    w.emitMessage({
      type: "result",
      requestId: req.requestId,
      result: {
        ...SAMPLE_RESULT,
        croppedRegion: {
          rect: cropRect,
          source: "auto-screenshot",
          croppedWidth: 1170,
          croppedHeight: 1418,
          originalWidth: 1170,
          originalHeight: 2532,
        },
      },
    });

    const res = await promise;
    expect(res.croppedRegion?.croppedWidth).toBe(1170);
    expect(res.croppedRegion?.source).toBe("auto-screenshot");
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(originalBytes);
    client.dispose();
  });

  it("forwards posterQuad and autoTrimArtwork for 1-click auto-straightened poster scans without mutating original Blob or caller quad", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });

    const originalBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43]);
    const blob = new Blob([originalBytes], { type: "image/jpeg" });
    const posterQuad = [
      { x: 0.16, y: 0.12 },
      { x: 0.84, y: 0.15 },
      { x: 0.86, y: 0.86 },
      { x: 0.12, y: 0.82 },
    ] as const;

    const promise = client.scan(blob, {
      scanMode: "printed-poster",
      posterQuad,
      autoTrimArtwork: false,
      descreen: true,
    });

    const w = workers[0]!;
    const req = w.sent[0]!;
    if (req.type !== "scan") throw new Error("Expected scan request");
    expect(req.blob).toBe(blob);
    expect(req.scanMode).toBe("printed-poster");
    expect(req.posterQuad).toEqual(posterQuad);
    expect(req.posterQuad).not.toBe(posterQuad);
    expect(req.autoTrimArtwork).toBe(false);
    expect(req.descreen).toBe(true);
    expect(w.transfers[0]).toBeUndefined();

    w.emitMessage({
      type: "result",
      requestId: req.requestId,
      result: {
        ...SAMPLE_RESULT,
        aiScore: 0.971,
        scanMode: "printed-poster",
        descreened: true,
      },
    });

    const res = await promise;
    expect(res.scanMode).toBe("printed-poster");
    expect(res.descreened).toBe(true);
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(originalBytes);
    client.dispose();
  });
});

describe("VisualModelPanel markup", () => {
  it("renders opt-in scan controls with model size, on-device badge, and privacy note", () => {
    const html = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-1",
      }),
    );
    expect(html).toContain("Run Visual AI Scan");
    expect(html).toContain(`Run Deep Scan (+${formatModelSize(getDeepScanExtraBytes())} once)`);
    expect(html).toContain(formatModelSize(ACTIVE_VISUAL_PROFILE.totalSizeBytes));
    expect(html).toContain("On-device");
    expect(html).toContain("never uploads your image");
    expect(html).not.toContain("100% authentic");
  });

  it("renders calibrated qualitative verdict meter, per-model breakdown, and benchmark limitations", () => {
    const ensembleResult: VisualModelResult = {
      ...SAMPLE_RESULT,
      backend: "webgpu",
      perModel: [
        {
          modelId: "m1",
          modelLabel: "Model A",
          weight: 0.65,
          rawScore: 0.93,
          rawLogit: 2.5,
          inferenceMs: 410,
        },
        {
          modelId: "m2",
          modelLabel: "Model B",
          weight: 0.35,
          rawScore: 0.88,
          rawLogit: 1.9,
          inferenceMs: 280,
        },
      ],
    };
    const html = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-2",
        result: ensembleResult,
      }),
    );
    expect(html).toContain("Strong visual AI pattern");
    expect(html).toContain("WEBGPU");
    expect(html).toContain('role="meter"');
    expect(html).toContain("Per-model ensemble breakdown");
    expect(html).toContain("Model A (65% weight)");
    expect(html).toContain("not a calibrated probability");
    expect(html).not.toContain("100% authentic");
  });

  it("renders Poster-Mode meter zones (35% / 88% / 94%), mode badges, and real physical-print corpus label", () => {
    const posterUncertain = interpretVisualScore(0.84, undefined, "printed-poster");
    const posterUncertainResult: VisualModelResult = {
      ...SAMPLE_RESULT,
      aiScore: 0.84,
      verdict: posterUncertain.verdict,
      verdictLabel: posterUncertain.verdictLabel,
      summary: posterUncertain.summary,
      scanMode: "printed-poster",
      descreened: true,
      benchmarkSummary: { ...PRINT_POSTER_BENCHMARK_SUMMARY },
      limitations: [...PRINT_POSTER_LIMITATIONS],
    };
    const uncertainHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-poster-1",
        result: posterUncertainResult,
      }),
    );

    // Wide Poster-Mode meter bands: 0..35% clean, 35..88% (53% wide) abstain, 88..94% (6%) moderate, 94..100% (6%) strong
    expect(uncertainHtml).toContain('style="left:0%;width:35%"');
    expect(uncertainHtml).toContain('style="left:35%;width:53%"');
    expect(uncertainHtml).toContain('style="left:88%;width:6%"');
    expect(uncertainHtml).toContain('style="left:94%;width:6%"');
    // Score 0.84 sits at 84% inside the wide 35..88% Uncertain band, NOT Strong AI
    expect(uncertainHtml).toContain('aria-valuenow="84"');
    expect(uncertainHtml).toContain("Inconclusive (poster scan)");
    expect(uncertainHtml).toContain("Printed poster scan");
    expect(uncertainHtml).toContain("Halftone de-screened");
    expect(uncertainHtml).toContain("Measured real physical-print corpus (51 photographed prints)");
    expect(uncertainHtml).not.toContain("Measured corpus (58 public images)");

    // Score 0.96 -> 96% marker lands cleanly inside the >=94% Strong AI zone
    const posterStrong = interpretVisualScore(0.96, undefined, "printed-poster");
    const posterStrongResult: VisualModelResult = {
      ...posterUncertainResult,
      aiScore: 0.96,
      verdict: posterStrong.verdict,
      verdictLabel: posterStrong.verdictLabel,
      summary: posterStrong.summary,
      descreened: false,
    };
    const strongHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-poster-2",
        result: posterStrongResult,
      }),
    );
    expect(strongHtml).toContain('aria-valuenow="96"');
    expect(strongHtml).toContain("Strong visual AI pattern (poster scan)");
    expect(strongHtml).toContain("Printed poster scan");
    expect(strongHtml).not.toContain("Halftone de-screened");
  });

  it("renders Screenshot auto-cropped and Cropped region scanned badges when croppedRegion is present", () => {
    const autoHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-ss-auto",
        result: {
          ...SAMPLE_RESULT,
          croppedRegion: {
            rect: { x: 0, y: 0.14, width: 1, height: 0.56 },
            source: "auto-screenshot",
            croppedWidth: 1170,
            croppedHeight: 1418,
            originalWidth: 1170,
            originalHeight: 2532,
          },
        },
      }),
    );
    expect(autoHtml).toContain("Screenshot auto-cropped");
    expect(autoHtml).not.toContain("Printed poster scan");

    const manualHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-ss-manual",
        result: {
          ...SAMPLE_RESULT,
          croppedRegion: {
            rect: { x: 0.05, y: 0.2, width: 0.9, height: 0.5 },
            source: "manual-screenshot",
            croppedWidth: 1053,
            croppedHeight: 1266,
            originalWidth: 1170,
            originalHeight: 2532,
          },
        },
      }),
    );
    expect(manualHtml).toContain("Cropped region scanned");
  });

  it("renders native multi-crop badge, localized patch callout, and Deep Scan badge cleanly", () => {
    const html = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-mc-1",
        result: {
          ...SAMPLE_RESULT,
          scanTier: "deep",
          aiScore: 0.24,
          verdict: "no-strong-ai-visual",
          verdictLabel: "No strong AI pattern",
          multiCrop: {
            viewCount: 4,
            patchCount: 3,
            globalScore: 0.18,
            nativeMedianScore: 0.22,
            nativeMaxScore: 0.96,
            localizedPeak: {
              score: 0.96,
              rect: { x: 0.5, y: 0.1, width: 0.3, height: 0.3 },
            },
          },
        },
      }),
    );
    expect(html).toContain("Deep Scan (2 models)");
    expect(html).toContain("4 views · 1:1 patches");
    expect(html).toContain("Localized AI-like region detected");
    expect(html).toContain("0.96");
  });

  it("forwards scanTier='deep' through VisualModelClient without mutating original Blob", async () => {
    const workers: FakeVisualWorker[] = [];
    const client = new VisualModelClient(() => {
      const w = new FakeVisualWorker();
      workers.push(w);
      return w;
    });
    const originalBytes = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]);
    const blob = new Blob([originalBytes], { type: "image/jpeg" });
    const promise = client.scan(blob, { scanTier: "deep" });
    const w = workers[0]!;
    const req = w.sent[0]!;
    if (req.type !== "scan") throw new Error("Expected scan request");
    expect(req.scanTier).toBe("deep");
    w.emitMessage({
      type: "result",
      requestId: req.requestId,
      result: { ...SAMPLE_RESULT, scanTier: "deep" },
    });
    const res = await promise;
    expect(res.scanTier).toBe("deep");
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(originalBytes);
    client.dispose();
  });
});
