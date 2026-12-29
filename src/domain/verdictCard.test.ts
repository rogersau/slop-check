import { afterEach, describe, expect, it, vi } from "vite-plus/test";
import { NEGATIVE_CAVEAT } from "./headline";
import { fuseDetectionSignals } from "./signalFusion";
import {
  buildVerdictCardData,
  drawVerdictCard,
  renderVerdictCardBlob,
  triggerVerdictCardDownload,
  VERDICT_CARD_HEIGHT,
  VERDICT_CARD_WIDTH,
  wrapCanvasText,
  type VerdictCardCanvasContext,
} from "./verdictCard";

function createMockContext(): {
  ctx: VerdictCardCanvasContext;
  drawnText: string[];
  fillRects: [number, number, number, number][];
} {
  const drawnText: string[] = [];
  const fillRects: [number, number, number, number][] = [];
  const ctx: VerdictCardCanvasContext = {
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    font: "16px sans-serif",
    textAlign: "left",
    textBaseline: "top",
    beginPath: vi.fn(),
    closePath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    arc: vi.fn(),
    quadraticCurveTo: vi.fn(),
    rect: vi.fn(),
    fill: vi.fn(),
    stroke: vi.fn(),
    fillRect: vi.fn((x: number, y: number, w: number, h: number) => {
      fillRects.push([x, y, w, h]);
    }),
    fillText: vi.fn((text: string) => {
      drawnText.push(text);
    }),
    measureText: vi.fn((text: string) => ({ width: text.length * 8.5 })),
    save: vi.fn(),
    restore: vi.fn(),
  };
  return { ctx, drawnText, fillRects };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("buildVerdictCardData", () => {
  it("builds a privacy-safe unified card reflecting Layer 4 visual AI findings and 4 Proof vs Clue layers", () => {
    const fusion = fuseDetectionSignals({
      outcomes: [
        {
          checkerId: "local-c2pa",
          label: "Content Credentials",
          status: "completed",
          reasonCode: null,
          findings: [],
        },
        {
          checkerId: "local-metadata",
          label: "File details",
          status: "completed",
          reasonCode: null,
          findings: [],
        },
      ],
      visualResult: {
        modelId: "vit-384",
        modelLabel: "ViT-384",
        backend: "wasm",
        aiScore: 0.96,
        verdict: "strong-ai-visual",
        verdictLabel: "Strong visual AI clue",
        summary: "Strong visual AI patterns detected.",
      },
    });

    const data = buildVerdictCardData({
      explanationInput: {
        headline: {
          kind: "no-signals",
          title: "No background information found",
          detail: "No tags.",
        },
        fusion,
        visualResult: {
          modelId: "vit-384",
          modelLabel: "ViT-384",
          backend: "wasm",
          aiScore: 0.96,
          verdict: "strong-ai-visual",
          verdictLabel: "Strong visual AI clue",
          summary: "Strong visual AI patterns detected.",
        },
      },
      scannedAt: "2026-09-18T14:20:00.000Z",
    });

    expect(data.tone).toBe("ai");
    expect(data.heading).toMatch(/Strong clues suggest AI/i);
    expect(data.utcDate).toBe("2026-09-18 UTC");
    expect(data.layers).toHaveLength(4);
    expect(data.layers[0].trustTag).toBe("PROOF");
    expect(data.layers[1].trustTag).toBe("CLUE");
    expect(data.layers[2].trustTag).toBe("CLUE");
    expect(data.layers[3].trustTag).toBe("CLUE");
    expect(data.layers[3].badge).toBe("Strong visual AI clue");
    expect(data.caveat).toBe(NEGATIVE_CAVEAT);
    expect(data.privacyLine).toMatch(/Excludes photo, filename, source URL, GPS & prompts/i);
    expect(JSON.stringify(data)).not.toMatch(/\d+\s*%/);
    expect(JSON.stringify(data)).not.toMatch(/100%\s*authentic/i);
  });

  it("falls back cleanly to 4 Not run layers when fusion summary is absent", () => {
    const data = buildVerdictCardData({
      explanationInput: {
        headline: {
          kind: "no-signals",
          title: "No background information found",
          detail: "No tags.",
        },
      },
      generatedAt: new Date("2026-09-20T00:00:00Z"),
    });

    expect(data.utcDate).toBe("2026-09-20 UTC");
    expect(data.layers.every((layer) => layer.status === "not-run")).toBe(true);
    expect(data.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("strips any accidental percentages from badge or layer copy", () => {
    const data = buildVerdictCardData({
      explanation: {
        tone: "neutral",
        badgeLabel: "No labels 99%",
        heading: "No digital labels 100% found",
        meaning: "Check ran with 50% confidence text stripped.",
        whyBlankNote: null,
        caveat: NEGATIVE_CAVEAT,
        requiresNegativeCaveat: true,
        actionCards: [],
        suggestSpotterChecklist: true,
      },
    });

    expect(data.badgeLabel).not.toMatch(/\d+\s*%/);
    expect(data.heading).not.toMatch(/\d+\s*%/);
    expect(data.takeaway).not.toMatch(/\d+\s*%/);
  });
});

describe("drawVerdictCard & wrapCanvasText", () => {
  it("wraps long text within maxWidth and truncates cleanly at maxLines", () => {
    const { ctx } = createMockContext();
    const lines = wrapCanvasText(
      ctx,
      "This is a fairly long plain English explanation that should wrap neatly into at most two lines",
      200,
      2,
    );
    expect(lines).toHaveLength(2);
    expect(lines[1]?.endsWith("…")).toBe(true);
  });

  it("draws a 1200x630 editorial card with verdict, Proof vs Clue layers, UTC date, and caveat", () => {
    const { ctx, drawnText, fillRects } = createMockContext();
    const data = buildVerdictCardData({
      explanationInput: {
        headline: {
          kind: "no-signals",
          title: "No background information found",
          detail: "No tags.",
        },
      },
      scannedAt: "2026-09-18T10:00:00Z",
      theme: "dark",
    });

    drawVerdictCard(ctx, data);

    expect(fillRects[0]).toEqual([0, 0, VERDICT_CARD_WIDTH, VERDICT_CARD_HEIGHT]);
    expect(VERDICT_CARD_WIDTH).toBe(1200);
    expect(VERDICT_CARD_HEIGHT).toBe(630);
    const joined = drawnText.join(" ");
    expect(joined).toContain("Slop Check");
    expect(joined).toContain("2026-09-18 UTC");
    expect(joined).toContain("PROOF");
    expect(joined).toContain("CLUE");
    expect(joined).toContain("No detection does not prove");
    expect(joined).toContain("Excludes photo, filename, source URL, GPS & prompts");
    expect(joined).not.toMatch(/\d+\s*%/);
  });
});

describe("CSP-safe Canvas toBlob export & download", () => {
  it("exports via canvas.toBlob('image/png') without calling toDataURL or fetch", async () => {
    const { ctx } = createMockContext();
    const fakeBlob = new Blob(["png-bytes"], { type: "image/png" });
    const toBlob = vi.fn((cb: BlobCallback, type?: string) => {
      expect(type).toBe("image/png");
      cb(fakeBlob);
    });
    const toDataURL = vi.fn(() => {
      throw new Error("toDataURL must not be called");
    });
    const fetchSpy = vi.fn(() => {
      throw new Error("fetch must not be called");
    });

    vi.stubGlobal("fetch", fetchSpy);
    vi.stubGlobal("document", {
      createElement: vi.fn((tag: string) => {
        expect(tag).toBe("canvas");
        return {
          width: 0,
          height: 0,
          getContext: () => ctx,
          toBlob,
          toDataURL,
        };
      }),
    });

    const blob = await renderVerdictCardBlob({
      explanationInput: {
        headline: { kind: "no-signals", title: "No signals", detail: "None" },
      },
      generatedAt: new Date("2026-09-18T00:00:00Z"),
    });

    expect(blob).toBe(fakeBlob);
    expect(toBlob).toHaveBeenCalledOnce();
    expect(toDataURL).not.toHaveBeenCalled();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("downloads via URL.createObjectURL + anchor click and revokes blob URL cleanly", () => {
    vi.useFakeTimers();
    const click = vi.fn();
    const anchor = { href: "", download: "", click };
    const createObjectURL = vi.fn(() => "blob:slop-check/verdict-1");
    const revokeObjectURL = vi.fn();

    vi.stubGlobal("document", {
      createElement: vi.fn((tag: string) => {
        expect(tag).toBe("a");
        return anchor;
      }),
    });
    vi.stubGlobal("URL", {
      createObjectURL,
      revokeObjectURL,
    });

    const blob = new Blob(["png"], { type: "image/png" });
    const handle = triggerVerdictCardDownload(blob, "slop-check-verdict.png");

    expect(createObjectURL).toHaveBeenCalledWith(blob);
    expect(anchor.href).toBe("blob:slop-check/verdict-1");
    expect(anchor.download).toBe("slop-check-verdict.png");
    expect(click).toHaveBeenCalledOnce();

    handle.revoke();
    expect(revokeObjectURL).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:slop-check/verdict-1");

    // Subsequent timer tick or second revoke must be idempotent
    vi.advanceTimersByTime(5_000);
    handle.revoke();
    expect(revokeObjectURL).toHaveBeenCalledTimes(1);
  });
});
