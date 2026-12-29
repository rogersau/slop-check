import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vite-plus/test";
import { EmptyDiagnostic } from "../app/EmptyDiagnostic";
import { SignalBreakdown } from "../app/SignalBreakdown";
import { VisualModelPanel } from "../app/VisualModelPanel";
import type { VisualModelResult } from "../analysis/visualModel";
import type { Finding, RunStatus } from "./analysis";
import { NEGATIVE_CAVEAT, type CheckOutcome } from "./headline";
import {
  fuseDetectionSignals,
  type FusionJpegFingerprint,
  type FusionPixelMetrics,
  type FusionRecaptureContext,
  type FusionVisualResult,
  type FusionWatermarkReport,
  type SignalFusionSummary,
} from "./signalFusion";

function makeFinding(overrides: Partial<Finding>): Finding {
  return {
    kind: "c2pa",
    technique: "c2pa",
    detection: "detected",
    validation: "not_applicable",
    scope: "unknown",
    aiRelated: false,
    issuer: null,
    model: null,
    generatedAt: null,
    fieldPath: null,
    summary: "test finding",
    ...overrides,
  };
}

function makeOutcome(
  checkerId: string,
  status: RunStatus,
  findings: Finding[] = [],
  reasonCode: string | null = null,
): CheckOutcome {
  return { checkerId, label: checkerId, status, reasonCode, findings };
}

const cleanOutcomes: CheckOutcome[] = [
  makeOutcome("local-c2pa", "completed", []),
  makeOutcome("local-metadata", "completed", []),
  makeOutcome("remote-providers", "unavailable", [], "Not included in this version."),
];

const trustedAiGen = makeFinding({
  kind: "c2pa",
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "generation",
  aiRelated: true,
  issuer: "OpenAI",
  fieldPath: "c2pa.actions[0].digitalSourceType",
  summary: "Signed AI generation assertion.",
});

const trustedAiEdit = makeFinding({
  kind: "c2pa",
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "edit",
  aiRelated: true,
  issuer: "Adobe",
  fieldPath: "c2pa.actions[1].digitalSourceType",
  summary: "Signed AI generative fill edit.",
});

const trustedAiIngredient = makeFinding({
  kind: "c2pa",
  technique: "c2pa.ingredients",
  validation: "trusted",
  scope: "ingredient",
  aiRelated: true,
  fieldPath: "c2pa.ingredients[0]->manifest.actions[0].digitalSourceType",
  summary: "AI-generated source ingredient.",
});

const vendorWatermark = makeFinding({
  kind: "watermark",
  technique: "synthid",
  validation: "not_applicable",
  scope: "generation",
  aiRelated: true,
  issuer: "OpenAI",
  summary: "Authoritative provider watermark detected.",
});

const trustedCapture = makeFinding({
  kind: "c2pa",
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "capture",
  aiRelated: false,
  issuer: "Leica Camera AG",
  fieldPath: "c2pa.actions[0].digitalSourceType",
  summary: "Signed digital camera capture.",
});

const trustedNonAiEdit = makeFinding({
  kind: "c2pa",
  technique: "c2pa.actions",
  validation: "trusted",
  scope: "edit",
  aiRelated: false,
  issuer: "Adobe Photoshop",
  summary: "Signed non-AI colour edit.",
});

const untrustedAiClaim = makeFinding({
  kind: "c2pa",
  technique: "c2pa.actions",
  validation: "valid_untrusted",
  scope: "generation",
  aiRelated: true,
  summary: "Valid signature from untrusted root.",
});

const invalidC2pa = makeFinding({
  kind: "c2pa",
  technique: "c2pa",
  validation: "invalid",
  scope: "unknown",
  aiRelated: false,
  summary: "Asset hash mismatch.",
});

const aiMetadata = makeFinding({
  kind: "metadata",
  technique: "png-text",
  validation: "not_applicable",
  scope: "generation",
  aiRelated: true,
  fieldPath: "png-text:parameters",
  summary: "Automatic1111 generation parameters detected (redacted).",
});

const nonAiEditMetadata = makeFinding({
  kind: "metadata",
  technique: "exif",
  validation: "not_applicable",
  scope: "edit",
  aiRelated: false,
  fieldPath: "exif:Software",
  summary: "Adobe Lightroom Classic.",
});

const strongOpenWatermark: FusionWatermarkReport = {
  checked: ["sd-dwtdct", "stealth_pnginfo"],
  hits: [
    {
      technique: "sd-dwtdct",
      label: "Stable Diffusion DwtDct",
      confidence: "strong",
      bitAccuracy: 0.96,
      matchedPayload: "SDV2",
      summary: "Recovered 46/48 SDV2 watermark bits in Haar DWT+DCT blocks.",
      aiRelated: true,
    },
  ],
};

const moderateOpenWatermark: FusionWatermarkReport = {
  checked: ["sd-dwtdct"],
  hits: [
    {
      technique: "sd-dwtdct",
      label: "Stable Diffusion DwtDct",
      confidence: "moderate",
      bitAccuracy: 0.85,
      summary: "Partial open watermark correlation.",
      aiRelated: true,
    },
  ],
};

const stealthWatermark: FusionWatermarkReport = {
  checked: ["sd-dwtdct", "stealth_pnginfo"],
  hits: [
    {
      technique: "stealth_pngcomp",
      label: "Stealth PNG Info (alpha)",
      confidence: "strong",
      summary: "Redacted stealth PNG generation metadata detected in alpha LSBs.",
      aiRelated: true,
    },
  ],
};

const cleanWatermarks: FusionWatermarkReport = {
  checked: ["sd-dwtdct", "stealth_pnginfo"],
  hits: [],
};

const notablePixelSplice: FusionPixelMetrics = {
  overallAnomalyLevel: "notable",
  indicators: [
    {
      id: "ela-splice",
      label: "Error Level Analysis (ELA)",
      status: "elevated",
      score: 0.84,
      summary: "Localized high-error splice hotspot detected.",
    },
    {
      id: "noise-inconsistency",
      label: "Noise Residual Variance",
      status: "elevated",
      score: 0.78,
      summary: "Sharp noise-floor discontinuity across 8x8 regions.",
    },
    {
      id: "fft-periodic",
      label: "2D FFT Periodic Peaks",
      status: "typical",
      score: 0.14,
      summary: "No strong off-DC spectral peaks.",
    },
  ],
};

const mildPixelMetrics: FusionPixelMetrics = {
  overallAnomalyLevel: "mild",
  indicators: [
    {
      id: "ela-splice",
      label: "Error Level Analysis (ELA)",
      status: "typical",
      score: 0.25,
      summary: "Uniform JPEG compression error.",
    },
    {
      id: "fft-rolloff",
      label: "High-Frequency Rolloff",
      status: "elevated",
      score: 0.55,
      summary: "Slightly steep rolloff consistent with JPEG re-encoding.",
    },
  ],
};

const cleanPixelMetrics: FusionPixelMetrics = {
  overallAnomalyLevel: "none",
  indicators: [
    {
      id: "ela-splice",
      label: "Error Level Analysis (ELA)",
      status: "typical",
      score: 0.12,
      summary: "Uniform error distribution.",
    },
    {
      id: "noise-inconsistency",
      label: "Noise Residual Variance",
      status: "typical",
      score: 0.18,
      summary: "Consistent noise floor.",
    },
  ],
};

const strongVisualAi: FusionVisualResult = {
  modelId: "example/ai-detector-onnx",
  modelLabel: "Visual AI Detector",
  backend: "webgpu",
  aiScore: 0.94,
  verdict: "strong-ai-visual",
  verdictLabel: "Strong visual AI clue",
  summary: "High visual similarity to synthetic diffusion textures.",
  benchmarkSummary: { corpusSize: 32, aiRecall: 0.88, nonAiFpr: 0.04 },
};

const moderateVisualAi: FusionVisualResult = {
  modelId: "example/ai-detector-onnx",
  modelLabel: "Visual AI Detector",
  backend: "wasm",
  aiScore: 0.72,
  verdict: "moderate-ai-visual",
  verdictLabel: "Moderate visual AI clue",
  summary: "Moderate visual AI texture indicators.",
};

const inconclusiveVisual: FusionVisualResult = {
  modelId: "example/ai-detector-onnx",
  modelLabel: "Visual AI Detector",
  backend: "wasm",
  aiScore: 0.51,
  verdict: "inconclusive",
  verdictLabel: "Inconclusive",
  summary: "Score fell inside the calibrated abstention band.",
};

const cleanVisual: FusionVisualResult = {
  modelId: "example/ai-detector-onnx",
  modelLabel: "Visual AI Detector",
  backend: "webgpu",
  aiScore: 0.04,
  verdict: "no-strong-ai-visual",
  verdictLabel: "No strong visual AI signal",
  summary: "No strong synthetic texture indicators detected.",
};

const doubleCompressedJpeg: FusionJpegFingerprint = {
  estimatedQuality: 78,
  subsampling: "4:2:0",
  matchesStandardAnnexK: true,
  encoderHint: "recompressed-low-quality",
  doubleCompressionSuspected: true,
  notes: ["Quantization step pattern suggests re-encoding."],
};

const likelyPrintRecapture: FusionRecaptureContext = {
  likelihoodTier: "likely-print-recapture",
  surfaceClassification: "likely-print",
  summary:
    "Likely photograph of a printed surface: angled halftone screen periodicity and corroborating print cues were detected.",
  screenVsPrintNote:
    "Angled multi-axis halftone periodicity and ink tonal cues favor a printed paper surface over an electronic display.",
};

const possibleScreenRecapture: FusionRecaptureContext = {
  likelihoodTier: "possible-print-or-screen",
  surfaceClassification: "likely-screen",
  summary: "Possible photograph of an electronic display: axis-aligned pixel-grid periodicity.",
  screenVsPrintNote:
    "Strong axis-aligned pixel-grid spikes favor a photographed electronic screen (LCD/OLED).",
};

const strongPosterVisualAi: FusionVisualResult = {
  modelId: "commfor-lowq-2026-fp16",
  modelLabel: "CommunityForensics Low-Quality 2026",
  backend: "webgpu",
  aiScore: 0.978,
  verdict: "strong-ai-visual",
  verdictLabel: "Strong visual AI pattern (poster scan)",
  summary:
    "Visual patterns in the straightened poster strongly match AI-generated images. Accuracy is lower on photographed prints — treat as a screening clue, not proof.",
  scanMode: "printed-poster",
  descreened: true,
  benchmarkSummary: { corpusSize: 36, aiRecall: 0.889, nonAiFpr: 0.056 },
};

const cleanPosterVisual: FusionVisualResult = {
  modelId: "commfor-lowq-2026-fp16",
  modelLabel: "CommunityForensics Low-Quality 2026",
  backend: "wasm",
  aiScore: 0.09,
  verdict: "no-strong-ai-visual",
  verdictLabel: "No strong AI pattern",
  summary: "No strong AI visual patterns found in the straightened poster.",
  scanMode: "printed-poster",
  descreened: true,
};

const FAKE_PROBABILITY_RE =
  /\b\d+(?:\.\d+)?%\s*(?:human|real|authentic|likely\s+ai|ai-generated)\b/i;

function assertNoFakeProbabilities(result: SignalFusionSummary) {
  const texts = [
    result.title,
    result.subtitle,
    result.strengthLabel,
    result.caveat,
    ...result.layers.flatMap((l) => [
      l.title,
      l.badge,
      l.summary,
      l.caveat,
      ...l.details,
      ...l.detailRows.flatMap((row) => [row.label, row.tech ?? "", row.status, row.note]),
    ]),
  ];
  for (const text of texts) {
    expect(text).not.toMatch(FAKE_PROBABILITY_RE);
  }
}

describe("fuseDetectionSignals", () => {
  it("always returns all 4 layers in canonical order", () => {
    const result = fuseDetectionSignals({ outcomes: cleanOutcomes });
    expect(result.layers.map((l) => l.id)).toEqual([
      "provenance-watermarks",
      "metadata-container",
      "pixel-forensics",
      "visual-model",
    ]);
    assertNoFakeProbabilities(result);
  });

  describe("Invariant 1: Trusted C2PA AI or authoritative vendor watermark -> verified-ai", () => {
    it("maps trusted C2PA AI generation to verified-ai", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedAiGen]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(result.tier).toBe("verified-ai");
      expect(result.layers[0].status).toBe("ai-verified");
      expect(result.title).toContain("AI generation");
      assertNoFakeProbabilities(result);
    });

    it("maps trusted C2PA AI edit and ingredient to verified-ai with accurate scope", () => {
      const editResult = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedAiEdit]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(editResult.tier).toBe("verified-ai");
      expect(editResult.title).toContain("AI editing");
      expect(editResult.subtitle).toContain("does not mean the entire image was AI-generated");

      const ingredientResult = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedAiIngredient]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(ingredientResult.tier).toBe("verified-ai");
      expect(ingredientResult.title).toContain("source material");
      expect(ingredientResult.subtitle).toContain("does not mean the entire final image");
    });

    it("maps authoritative vendor watermark to verified-ai", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", []),
          makeOutcome("openai-provenance", "completed", [vendorWatermark]),
        ],
      });
      expect(result.tier).toBe("verified-ai");
      expect(result.layers[0].status).toBe("ai-verified");
      expect(result.title).toContain("watermark");
      assertNoFakeProbabilities(result);
    });

    it("marks trusted AI generation + trusted camera capture as conflicting", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedAiGen, trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(result.tier).toBe("conflicting");
      expect(result.layers[0].status).toBe("anomaly");
      expect(result.subtitle).toContain("camera capture");
      expect(result.subtitle).toContain("AI generation");
    });

    it("marks authoritative vendor watermark + trusted camera capture as conflicting", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
          makeOutcome("openai-provenance", "completed", [vendorWatermark]),
        ],
      });
      expect(result.tier).toBe("conflicting");
      expect(result.layers[0].status).toBe("anomaly");
    });

    it("treats trusted camera capture + trusted AI edit as verified-ai (camera photo edited with AI)", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture, trustedAiEdit]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(result.tier).toBe("verified-ai");
      expect(result.title).toContain("AI editing");
      expect(result.subtitle).toContain("camera-captured");
    });
  });

  describe("Invariant 2: Strong open watermark or corroborating independent AI layers -> strong-ai-signals", () => {
    it("maps strong sd-dwtdct open watermark alone to strong-ai-signals and NEVER calls it verified", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        watermarks: strongOpenWatermark,
      });
      expect(result.tier).toBe("strong-ai-signals");
      expect(result.layers[0].status).toBe("ai-clue");
      expect(result.layers[0].status).not.toBe("ai-verified");
      expect(result.strengthLabel.toLowerCase()).toContain("not signed proof");
      expect(result.strengthLabel.toLowerCase()).not.toContain("non-cryptographic");
      expect(result.subtitle).toContain("not a verified digital signature");
      expect(result.subtitle.toLowerCase()).not.toContain("non-cryptographic");
      assertNoFakeProbabilities(result);
    });

    it("maps unsigned AI metadata + strong visual model AI signal to strong-ai-signals", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", [aiMetadata]),
        ],
        visualResult: strongVisualAi,
      });
      expect(result.tier).toBe("strong-ai-signals");
      expect(result.layers[1].status).toBe("ai-clue");
      expect(result.layers[3].status).toBe("ai-clue");
      expect(result.strengthLabel).toBe("Visual clues · not signed proof");
      expect(result.subtitle).toContain("unsigned AI metadata");
      expect(result.subtitle).toContain("visual AI scan clue");
      assertNoFakeProbabilities(result);
    });

    it("maps stealth-pnginfo + strong visual model AI signal to strong-ai-signals", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        watermarks: stealthWatermark,
        visualResult: strongVisualAi,
      });
      expect(result.tier).toBe("strong-ai-signals");
      expect(result.layers[0].status).toBe("ai-clue");
      expect(result.layers[3].status).toBe("ai-clue");
      expect(result.subtitle).toContain("stealth PNG info");
      expect(result.subtitle).toContain("visual AI scan clue");
    });

    it("maps unsigned AI metadata + notable pixel splice anomaly to strong-ai-signals", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", [aiMetadata]),
        ],
        pixelMetrics: notablePixelSplice,
      });
      expect(result.tier).toBe("strong-ai-signals");
      expect(result.layers[1].status).toBe("ai-clue");
      expect(result.layers[2].status).toBe("anomaly");
    });

    it("maps notable pixel anomaly + strong visual AI signal to strong-ai-signals", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        visualResult: strongVisualAi,
      });
      expect(result.tier).toBe("strong-ai-signals");
      expect(result.layers[2].status).toBe("anomaly");
      expect(result.layers[3].status).toBe("ai-clue");
    });
  });

  describe("Invariant 3: Single non-cryptographic AI indicator -> possible-ai-signals", () => {
    it("maps unsigned AI metadata alone to possible-ai-signals and lists unrun layers", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", [aiMetadata]),
        ],
      });
      expect(result.tier).toBe("possible-ai-signals");
      expect(result.layers[1].status).toBe("ai-clue");
      expect(result.layers[2].status).toBe("not-run");
      expect(result.layers[3].status).toBe("not-run");
      expect(result.subtitle).toContain("unsigned AI metadata");
      expect(result.subtitle).toContain("Pixel Forensics");
      expect(result.subtitle).toContain("Visual AI Model");
    });

    it("maps single stealth-pnginfo alone to possible-ai-signals (not strong-ai-signals)", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        watermarks: stealthWatermark,
      });
      expect(result.tier).toBe("possible-ai-signals");
      expect(result.layers[0].status).toBe("ai-clue");
      expect(result.subtitle).toContain("stealth PNG info");
    });

    it("maps moderate open watermark alone to possible-ai-signals", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        watermarks: moderateOpenWatermark,
      });
      expect(result.tier).toBe("possible-ai-signals");
      expect(result.layers[0].status).toBe("ai-clue");
    });

    it("maps strong or moderate visual model signal alone to possible-ai-signals", () => {
      const strongAlone = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        visualResult: strongVisualAi,
      });
      expect(strongAlone.tier).toBe("possible-ai-signals");
      expect(strongAlone.layers[3].status).toBe("ai-clue");
      expect(strongAlone.layers[3].details.join(" ")).toContain("NOT an authorship probability");
      assertNoFakeProbabilities(strongAlone);

      const moderateAlone = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        visualResult: moderateVisualAi,
      });
      expect(moderateAlone.tier).toBe("possible-ai-signals");
      expect(moderateAlone.layers[3].status).toBe("ai-clue");
    });

    it("maps notable pixel-forensic splice anomaly alone to possible-ai-signals without nested parentheses", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
      });
      expect(result.tier).toBe("possible-ai-signals");
      expect(result.layers[2].status).toBe("anomaly");
      expect(result.subtitle).toContain("compression check");
      expect(result.subtitle).toContain("grain consistency");
      expect(result.subtitle).not.toContain("((");
      expect(result.subtitle).not.toContain("))");
    });

    it("maps untrusted C2PA AI claim alone to possible-ai-signals", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [untrustedAiClaim]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(result.tier).toBe("possible-ai-signals");
      expect(result.layers[0].status).toBe("ai-clue");
    });
  });

  describe("Invariant 4 & 5: Trusted camera capture conflicts and clean verification", () => {
    it("surfaces conflicting when trusted camera capture + strong visual AI signal coexist", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        visualResult: strongVisualAi,
      });
      expect(result.tier).toBe("conflicting");
      expect(result.layers[0].status).toBe("authentic-signal");
      expect(result.layers[3].status).toBe("ai-clue");
      expect(result.subtitle).toContain("camera capture");
      expect(result.subtitle).toContain("visual AI");
      assertNoFakeProbabilities(result);
    });

    it("surfaces conflicting when trusted camera capture + notable pixel splice anomaly coexist", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        pixelMetrics: notablePixelSplice,
      });
      expect(result.tier).toBe("conflicting");
      expect(result.layers[0].status).toBe("authentic-signal");
      expect(result.layers[2].status).toBe("anomaly");
      expect(result.subtitle).toContain("camera capture");
      expect(result.subtitle).toContain("pixel anomalies");
    });

    it("surfaces conflicting when trusted camera capture coexists with strong open watermark, stealth PNG info, or unsigned AI metadata", () => {
      const withWatermark = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        watermarks: strongOpenWatermark,
      });
      expect(withWatermark.tier).toBe("conflicting");
      expect(withWatermark.subtitle).toContain("open AI watermark");

      const withMetadata = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", [aiMetadata]),
        ],
      });
      expect(withMetadata.tier).toBe("conflicting");
      expect(withMetadata.layers[0].status).toBe("authentic-signal");
      expect(withMetadata.layers[1].status).toBe("ai-clue");

      const withStealth = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        watermarks: stealthWatermark,
      });
      expect(withStealth.tier).toBe("conflicting");
      expect(withStealth.subtitle).toContain("stealth AI parameters");
    });

    it("returns verified-camera when trusted camera capture has no conflicting signals", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        watermarks: cleanWatermarks,
        pixelMetrics: cleanPixelMetrics,
        visualResult: cleanVisual,
      });
      expect(result.tier).toBe("verified-camera");
      expect(result.layers[0].status).toBe("authentic-signal");
      expect(result.layers[2].status).toBe("clean");
      expect(result.layers[3].status).toBe("clean");
      assertNoFakeProbabilities(result);
    });

    it("preserves verified-camera when only mild pixel variations or moderate visual score appear", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        pixelMetrics: mildPixelMetrics,
        visualResult: moderateVisualAi,
      });
      expect(result.tier).toBe("verified-camera");
      expect(result.layers[0].status).toBe("authentic-signal");
      expect(result.layers[2].status).toBe("inconclusive");
      expect(result.layers[3].status).toBe("ai-clue");
      expect(result.subtitle).toContain("Minor heuristic note");
    });
  });

  describe("Invariant 6: Cryptographic precedence, no fake percentages, negative caveat & errors", () => {
    it("never lets clean visual ML or clean pixel forensics override verified AI provenance", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedAiGen]),
          makeOutcome("local-metadata", "completed", []),
        ],
        watermarks: cleanWatermarks,
        pixelMetrics: cleanPixelMetrics,
        visualResult: cleanVisual,
      });
      expect(result.tier).toBe("verified-ai");
      expect(result.layers[0].status).toBe("ai-verified");
      expect(result.layers[2].status).toBe("clean");
      expect(result.layers[3].status).toBe("clean");
      assertNoFakeProbabilities(result);
    });

    it("always preserves NEGATIVE_CAVEAT when no signals are found across all layers", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        watermarks: cleanWatermarks,
        pixelMetrics: cleanPixelMetrics,
        visualResult: cleanVisual,
      });
      expect(result.tier).toBe("no-signals");
      expect(result.caveat).toBe(NEGATIVE_CAVEAT);
      expect(result.layers[3].badge).not.toMatch(/human|authentic|real/i);
      assertNoFakeProbabilities(result);
    });

    it("does not raise false AI alerts for non-AI metadata, mild pixel noise, inconclusive visual score, or double-compressed JPEG", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", [nonAiEditMetadata]),
        ],
        jpegFingerprint: doubleCompressedJpeg,
        pixelMetrics: mildPixelMetrics,
        visualResult: inconclusiveVisual,
      });
      expect(result.tier).toBe("no-signals");
      expect(result.layers[1].status).toBe("anomaly");
      expect(result.layers[1].badge).toBe("Re-encoded JPEG");
      expect(result.layers[2].status).toBe("inconclusive");
      expect(result.layers[3].status).toBe("inconclusive");
      expect(result.caveat).toBe(NEGATIVE_CAVEAT);
      assertNoFakeProbabilities(result);
    });

    it("keeps verified non-AI Photoshop edit credentials distinct from verified-camera", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedNonAiEdit]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(result.tier).toBe("no-signals");
      expect(result.title).toContain("Verified edit record");
      expect(result.layers[0].status).toBe("authentic-signal");
      expect(result.caveat).toBe(NEGATIVE_CAVEAT);
    });

    it("maps invalid C2PA manifests without positive AI evidence to incomplete", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [invalidC2pa]),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(result.tier).toBe("incomplete");
      expect(result.layers[0].status).toBe("inconclusive");
      expect(result.subtitle).toContain("does not prove tampering");
    });

    it("maps check failures and errors to incomplete rather than no-signals", () => {
      const c2paFailed = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "error", [], "Worker timed out"),
          makeOutcome("local-metadata", "completed", []),
        ],
      });
      expect(c2paFailed.tier).toBe("incomplete");
      expect(c2paFailed.layers[0].status).toBe("error");

      const visualFailed = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        visualError: "WebGPU device lost",
      });
      expect(visualFailed.tier).toBe("incomplete");
      expect(visualFailed.layers[3].status).toBe("error");

      const pixelFailed = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelError: "OffscreenCanvas decode failed",
      });
      expect(pixelFailed.tier).toBe("incomplete");
      expect(pixelFailed.layers[2].status).toBe("error");
    });

    it("maps running/pending checks with no completed layers to incomplete", () => {
      const running = fuseDetectionSignals({
        outcomes: [makeOutcome("local-c2pa", "running"), makeOutcome("local-metadata", "queued")],
      });
      expect(running.tier).toBe("incomplete");
      expect(running.title).toContain("running");
      expect(running.layers[0].status).toBe("not-run");
      expect(running.layers[1].status).toBe("not-run");
    });

    it("formats benchmark rates accurately whether given as 0..1 fractions or 0..100 percentages", () => {
      const fractionResult = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        visualResult: {
          ...strongVisualAi,
          benchmarkSummary: { corpusSize: 30, aiRecall: 0.9, nonAiFpr: 0.05 },
        },
      });
      expect(fractionResult.layers[3].details.join(" ")).toContain("90.0% AI recall");
      expect(fractionResult.layers[3].details.join(" ")).toContain("5.0% non-AI false-positive");

      const pctResult = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        visualResult: {
          ...strongVisualAi,
          benchmarkSummary: { corpusSize: 30, aiRecall: 90, nonAiFpr: 5 },
        },
      });
      expect(pctResult.layers[3].details.join(" ")).toContain("90.0% AI recall");
      expect(pctResult.layers[3].details.join(" ")).toContain("5.0% non-AI false-positive");
    });

    it("populates structured detailRows and sorts flagged pixel indicators before normal and unclear ones", () => {
      const result = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: {
          overallAnomalyLevel: "notable",
          indicators: [
            {
              id: "ela-splice",
              label: "Compression check (ELA)",
              status: "typical",
              score: 0.02,
              summary: "Consistent compression across regions (1.4× ratio).",
            },
            {
              id: "cfa-demosaic",
              label: "Camera sensor (Bayer CFA)",
              status: "inconclusive",
              score: 0,
              summary: "No Bayer pattern found (0.00).",
            },
            {
              id: "noise-inconsistency",
              label: "Grain consistency (Noise)",
              status: "elevated",
              score: 1,
              summary: "Uneven noise floor (7.7× ratio).",
            },
          ],
        },
        visualResult: strongVisualAi,
      });

      const pixelRows = result.layers[2].detailRows;
      expect(pixelRows.map((row) => row.tone)).toEqual(["flagged", "ok", "muted"]);
      expect(pixelRows[0]).toMatchObject({
        label: "Grain consistency",
        tech: "Noise",
        status: "Flagged",
      });
      expect(pixelRows[1]).toMatchObject({
        label: "Compression check",
        tech: "ELA",
        status: "Normal",
      });
      expect(pixelRows[2]).toMatchObject({
        label: "Camera sensor",
        tech: "Bayer",
        status: "Unclear",
      });
      expect(result.layers[2].summary).toContain("Unusual grain consistency");

      const visualRows = result.layers[3].detailRows;
      expect(visualRows[0]).toMatchObject({
        label: "Pattern score",
        tech: "0–1 index",
        status: "0.940",
        tone: "flagged",
      });

      const html = renderToStaticMarkup(createElement(SignalBreakdown, { summary: result }));
      expect(html).toContain('class="signal-detail-rows"');
      expect(html).toContain('data-tone="flagged"');
      expect(html).toContain("Grain consistency");
      assertNoFakeProbabilities(result);
    });
  });

  describe("Invariant 7: Print/screen recapture capture context & Poster-Mode fusion guards", () => {
    it("treats recapture strictly as capture context and NEVER triggers Rules 2/3 AI alerts", () => {
      const printOnly = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: cleanPixelMetrics,
        recapture: likelyPrintRecapture,
      });
      expect(printOnly.tier).toBe("no-signals");
      expect(printOnly.caveat).toBe(NEGATIVE_CAVEAT);
      expect(printOnly.layers[2].status).toBe("clean");
      assertNoFakeProbabilities(printOnly);

      const screenOnly = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: cleanPixelMetrics,
        recapture: possibleScreenRecapture,
      });
      expect(screenOnly.tier).toBe("no-signals");
      expect(screenOnly.caveat).toBe(NEGATIVE_CAVEAT);
      assertNoFakeProbabilities(screenOnly);
    });

    it("guards Rules 2 & 3 so notable Layer 3 pixel anomalies on likely-print-recapture do NOT fire possible-ai-signals or double-count with Layer 4", () => {
      // Human-designed printed poster on a wall: halftone FFT spikes + wall-vs-poster ELA contrast -> notable pixelMetrics
      const humanPosterAlone = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        recapture: likelyPrintRecapture,
        visualResult: cleanPosterVisual,
      });
      expect(humanPosterAlone.tier).toBe("no-signals");
      expect(humanPosterAlone.caveat).toBe(NEGATIVE_CAVEAT);
      expect(humanPosterAlone.layers[2].status).toBe("inconclusive");
      expect(humanPosterAlone.layers[2].badge).toBe("Print context");
      assertNoFakeProbabilities(humanPosterAlone);

      // Same guard applies when recapture is nested inside pixelMetrics
      const nestedRecapture = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: { ...notablePixelSplice, recapture: likelyPrintRecapture },
      });
      expect(nestedRecapture.tier).toBe("no-signals");
      expect(nestedRecapture.caveat).toBe(NEGATIVE_CAVEAT);

      // Same guard applies when visualScanMode === "printed-poster" (e.g. FM/inkjet print without AM rosettes)
      const posterModeGuardAlone = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        visualScanMode: "printed-poster",
      });
      expect(posterModeGuardAlone.tier).toBe("no-signals");
      expect(posterModeGuardAlone.caveat).toBe(NEGATIVE_CAVEAT);

      // MUST NOT double-count Layer 3 notable pixel anomaly + Layer 4 strong visual clue into strong-ai-signals!
      const posterVisualPlusPixel = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        recapture: likelyPrintRecapture,
        visualResult: strongPosterVisualAi,
      });
      expect(posterVisualPlusPixel.tier).toBe("possible-ai-signals");
      expect(posterVisualPlusPixel.layers[2].status).toBe("inconclusive");
      expect(posterVisualPlusPixel.layers[3].status).toBe("ai-clue");
      assertNoFakeProbabilities(posterVisualPlusPixel);

      // Same non-double-counting guard via visualResult.scanMode === "printed-poster" even without AM recapture
      const fmPosterVisualPlusPixel = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        visualResult: strongPosterVisualAi,
      });
      expect(fmPosterVisualPlusPixel.tier).toBe("possible-ai-signals");
      assertNoFakeProbabilities(fmPosterVisualPlusPixel);

      // Independent non-pixel layers (e.g., Layer 2 unsigned AI metadata + Layer 4 visual) still corroborate into strong-ai-signals
      const metaPlusPosterVisual = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", [aiMetadata]),
        ],
        pixelMetrics: notablePixelSplice,
        recapture: likelyPrintRecapture,
        visualResult: strongPosterVisualAi,
      });
      expect(metaPlusPosterVisual.tier).toBe("strong-ai-signals");
      assertNoFakeProbabilities(metaPlusPosterVisual);
    });

    it("keeps tier 'conflicting' without overriding trusted camera C2PA on a strong Poster-Mode visual AI clue and explains camera vs poster cleanly", () => {
      const result = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        pixelMetrics: notablePixelSplice,
        recapture: likelyPrintRecapture,
        visualResult: strongPosterVisualAi,
      });
      expect(result.tier).toBe("conflicting");
      expect(result.layers[0].status).toBe("authentic-signal");
      expect(result.layers[3].status).toBe("ai-clue");
      expect(result.subtitle).toContain(
        "A trusted camera signed the photo you took — not how the printed poster inside it was made.",
      );
      expect(result.caveat.toLowerCase()).toContain("never overridden");
      assertNoFakeProbabilities(result);

      // Trusted camera photo of a real human printed poster (halftone pixel anomaly, clean visual scan) -> stays verified-camera!
      const realHumanPosterCamera = fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        pixelMetrics: notablePixelSplice,
        recapture: likelyPrintRecapture,
        visualResult: cleanPosterVisual,
      });
      expect(realHumanPosterCamera.tier).toBe("verified-camera");
      expect(realHumanPosterCamera.layers[0].status).toBe("authentic-signal");
      assertNoFakeProbabilities(realHumanPosterCamera);
    });

    it("adds structured capture-medium detailRows and context info on Layer 3 and Poster-Mode row on Layer 4", () => {
      const printResult = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: cleanPixelMetrics,
        recapture: likelyPrintRecapture,
        visualResult: strongPosterVisualAi,
      });
      const captureRow = printResult.layers[2].detailRows.find(
        (row) => row.label === "Capture medium",
      );
      expect(captureRow).toMatchObject({
        label: "Capture medium",
        tech: "Print recapture",
        status: "Likely print",
        tone: "info",
      });
      expect(captureRow?.note.toLowerCase()).toContain("printed surface");
      expect(printResult.layers[2].details.join(" ")).toContain("likely-print-recapture");
      expect(printResult.layers[2].caveat.toLowerCase()).toContain("capture medium");

      const scanModeRow = printResult.layers[3].detailRows.find((row) => row.label === "Scan mode");
      expect(scanModeRow).toMatchObject({
        label: "Scan mode",
        tech: "Poster · FFT notch",
        status: "Print mode",
        tone: "info",
      });

      const posterBenchmarkRow = printResult.layers[3].detailRows.find(
        (row) => row.label === "Benchmark",
      );
      expect(posterBenchmarkRow).toMatchObject({
        label: "Benchmark",
        tech: "36 real prints",
        status: "88.9% recall",
        tone: "info",
      });
      expect(posterBenchmarkRow?.note).toContain("5.6%");
      expect(posterBenchmarkRow?.note.toLowerCase()).toContain("real photographed");
      expect(printResult.layers[3].details.join(" ")).toContain(
        "Measured real physical-print benchmark (36 photographed prints)",
      );
      expect(printResult.layers[3].details.join(" ")).not.toContain("100.0% AI recall");

      const screenResult = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: cleanPixelMetrics,
        recapture: possibleScreenRecapture,
      });
      const screenRow = screenResult.layers[2].detailRows.find(
        (row) => row.label === "Capture medium",
      );
      expect(screenRow).toMatchObject({
        label: "Capture medium",
        tech: "Screen recapture",
        status: "Possible screen",
        tone: "info",
      });

      const screenWithAnomaly = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        recapture: possibleScreenRecapture,
      });
      expect(screenWithAnomaly.tier).toBe("no-signals");
      expect(screenWithAnomaly.layers[2].status).not.toBe("anomaly");

      const html = renderToStaticMarkup(createElement(SignalBreakdown, { summary: printResult }));
      expect(html).toContain("Capture medium");
      expect(html).toContain("Likely print");
      expect(html).toContain("Print mode");
      expect(html).not.toMatch(FAKE_PROBABILITY_RE);
    });

    it("suppresses Layer 3 UI-chrome pixel anomalies on detected phone screenshots and discloses auto-cropped visual scan metadata", () => {
      const screenshotContext = {
        detected: true,
        layoutKind: "social-feed" as const,
        removedAreaFraction: 0.44,
        summary: "Detected phone screenshot UI around the image (44% app bars/chrome trimmed).",
      };

      // Real photo inside a phone screenshot where UI text/bars trigger notable ELA/Noise anomalies -> stays no-signals!
      const cleanScreenshot = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        screenshotContext,
      });
      expect(cleanScreenshot.tier).toBe("no-signals");
      expect(cleanScreenshot.caveat).toBe(NEGATIVE_CAVEAT);
      expect(cleanScreenshot.layers[2].status).toBe("inconclusive");
      expect(cleanScreenshot.layers[2].badge).toBe("Screenshot context");
      expect(
        cleanScreenshot.layers[2].detailRows.find((r) => r.label === "Capture medium"),
      ).toMatchObject({
        label: "Capture medium",
        tech: "Phone screenshot",
        status: "44% UI bars",
        tone: "info",
      });
      assertNoFakeProbabilities(cleanScreenshot);

      // Must NOT double-count Layer 3 screenshot UI anomaly with Layer 4 visual AI into strong-ai-signals
      const aiScreenshot = fuseDetectionSignals({
        outcomes: cleanOutcomes,
        pixelMetrics: notablePixelSplice,
        screenshotContext,
        visualResult: {
          ...strongVisualAi,
          croppedRegion: {
            source: "auto-screenshot",
            croppedWidth: 1170,
            croppedHeight: 1418,
            originalWidth: 1170,
            originalHeight: 2532,
          },
        },
      });
      expect(aiScreenshot.tier).toBe("possible-ai-signals");
      expect(aiScreenshot.layers[2].status).toBe("inconclusive");
      expect(aiScreenshot.layers[3].status).toBe("ai-clue");
      expect(
        aiScreenshot.layers[3].detailRows.find((r) => r.label === "Cropped region"),
      ).toMatchObject({
        label: "Cropped region",
        tech: "Auto crop",
        status: "1170×1418",
        tone: "info",
      });
      assertNoFakeProbabilities(aiScreenshot);
    });
  });
});

describe("SignalBreakdown component", () => {
  it("renders all 4 layer cards with accessible icons, text badges, and unrun action cues", () => {
    const summary = fuseDetectionSignals({ outcomes: cleanOutcomes });
    const html = renderToStaticMarkup(
      createElement(SignalBreakdown, {
        summary,
        onRunPixelForensics: () => {},
        onRunVisualModel: () => {},
        onInspectLayer: () => {},
      }),
    );

    expect(html).toContain('data-tier="no-signals"');
    expect(html).toContain('data-layer="provenance-watermarks"');
    expect(html).toContain('data-layer="metadata-container"');
    expect(html).toContain('data-layer="pixel-forensics"');
    expect(html).toContain('data-layer="visual-model"');
    expect(html).toContain("Inspect Pixel Forensics");
    expect(html).toContain("Run Visual AI Scan");
    expect(html).toContain("<details");
    expect(html).toContain("<svg");
    expect(html).toContain(NEGATIVE_CAVEAT);
    expect(html).not.toMatch(FAKE_PROBABILITY_RE);
  });

  it("renders simple mode checklist and unified trust ladder without duplicate banner", () => {
    const summary = fuseDetectionSignals({ outcomes: cleanOutcomes });
    const html = renderToStaticMarkup(
      createElement(SignalBreakdown, {
        summary,
        mode: "simple",
        hideBanner: true,
        showTrustLadder: true,
        onRunVisualModel: () => {},
        onInspectLayer: () => {},
      }),
    );

    expect(html).toContain('data-mode="simple"');
    expect(html).not.toContain("signal-fusion-banner");
    expect(html).toContain("signal-simple-list");
    expect(html).toContain("Digital signature &amp; watermarks");
    expect(html).toContain("signal-trust-ladder");
    expect(html).toContain(NEGATIVE_CAVEAT);
    expect(html).not.toMatch(FAKE_PROBABILITY_RE);
  });

  it("renders running states cleanly and escapes hostile strings in findings", () => {
    const hostileMetadata = makeFinding({
      kind: "metadata",
      technique: "png-text",
      validation: "not_applicable",
      scope: "generation",
      aiRelated: true,
      fieldPath: "png-text:Software",
      summary: '<script>alert("xss")</script> generator',
    });
    const summary = fuseDetectionSignals({
      outcomes: [
        makeOutcome("local-c2pa", "completed", []),
        makeOutcome("local-metadata", "completed", [hostileMetadata]),
      ],
    });
    const html = renderToStaticMarkup(
      createElement(SignalBreakdown, {
        summary,
        pixelRunning: true,
        visualRunning: true,
      }),
    );

    expect(html).toContain('data-tier="possible-ai-signals"');
    expect(html).toContain("Running Pixel Forensics…");
    expect(html).toContain("Running Visual AI Scan…");
    expect(html).not.toContain("<script>");
    expect(html).toContain("&lt;script&gt;");
  });

  it("renders every fusion tier without fake probabilities", () => {
    const cases = [
      fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedAiGen]),
          makeOutcome("local-metadata", "completed", []),
        ],
        pixelMetrics: cleanPixelMetrics,
        visualResult: cleanVisual,
      }),
      fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", []),
          makeOutcome("local-metadata", "completed", [aiMetadata]),
        ],
        visualResult: strongVisualAi,
      }),
      fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        pixelMetrics: cleanPixelMetrics,
        visualResult: cleanVisual,
      }),
      fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "completed", [trustedCapture]),
          makeOutcome("local-metadata", "completed", []),
        ],
        visualResult: strongVisualAi,
      }),
      fuseDetectionSignals({
        outcomes: [
          makeOutcome("local-c2pa", "error", [], "Timed out"),
          makeOutcome("local-metadata", "completed", []),
        ],
      }),
    ];

    for (const summary of cases) {
      const html = renderToStaticMarkup(
        createElement(SignalBreakdown, {
          summary,
          onInspectLayer: () => {},
        }),
      );
      expect(html).toContain(`data-tier="${summary.tier}"`);
      expect(html).not.toMatch(FAKE_PROBABILITY_RE);
    }
  });

  it("surfaces Google Verify AI statistical findings in Layer 4 without ever claiming verified-ai or overriding C2PA", () => {
    const verifyAiHigh: Finding = {
      kind: "unknown",
      technique: "google-verify-ai",
      detection: "detected",
      validation: "not_applicable",
      scope: "generation",
      aiRelated: true,
      issuer: "Google Cloud Verify AI",
      model: "ai-content-detection@001",
      generatedAt: null,
      fieldPath: "aiGeneratedLikelihood:HIGH",
      summary:
        "Google Verify AI reported a high statistical AI-generation likelihood (HIGH). Statistical signal — not cryptographic proof.",
    };
    const verifyAiLow: Finding = {
      ...verifyAiHigh,
      detection: "not_detected",
      scope: "unknown",
      aiRelated: false,
      fieldPath: "aiGeneratedLikelihood:VERY_LOW",
      summary:
        "Google Verify AI reported minimal to no statistical AI-generation signal (VERY_LOW). Does not prove human authorship.",
    };

    // High statistical likelihood alone -> possible-ai-signals (NOT verified-ai), Layer 4 populated
    const highOnly = fuseDetectionSignals({
      outcomes: [
        makeOutcome("local-c2pa", "completed", []),
        makeOutcome("local-metadata", "completed", []),
        makeOutcome("google-watermark-check", "completed", [verifyAiHigh]),
      ],
    });
    expect(highOnly.tier).toBe("possible-ai-signals");
    expect(highOnly.layers[3].status).toBe("ai-clue");
    expect(highOnly.layers[3].detailRows.some((r) => r.label === "Google Verify AI")).toBe(true);
    assertNoFakeProbabilities(highOnly);

    // High statistical likelihood vs trusted camera C2PA -> conflicting (never overrides C2PA)
    const conflict = fuseDetectionSignals({
      outcomes: [
        makeOutcome("local-c2pa", "completed", [trustedCapture]),
        makeOutcome("local-metadata", "completed", []),
        makeOutcome("google-watermark-check", "completed", [verifyAiHigh]),
      ],
    });
    expect(conflict.tier).toBe("conflicting");
    expect(conflict.layers[0].status).toBe("authentic-signal");
    expect(conflict.layers[3].status).toBe("ai-clue");

    // Very low statistical likelihood -> no-signals with honest negative caveat
    const lowOnly = fuseDetectionSignals({
      outcomes: [
        makeOutcome("local-c2pa", "completed", []),
        makeOutcome("local-metadata", "completed", []),
        makeOutcome("google-watermark-check", "completed", [verifyAiLow]),
      ],
    });
    expect(lowOnly.tier).toBe("no-signals");
    expect(lowOnly.layers[3].status).toBe("clean");
    expect(lowOnly.caveat).toBe(NEGATIVE_CAVEAT);
  });

  it("never emits double parentheses when pixel indicator labels include parenthetical tech tags", () => {
    const result = fuseDetectionSignals({
      outcomes: cleanOutcomes,
      pixelMetrics: {
        overallAnomalyLevel: "notable",
        indicators: [
          {
            id: "noise-inconsistency",
            label: "Grain consistency (Noise)",
            status: "elevated",
            score: 0.91,
            summary: "Uneven grain.",
          },
        ],
      },
      visualResult: strongVisualAi,
    });

    expect(result.subtitle).toContain("grain consistency");
    expect(result.subtitle).not.toContain("((");
    expect(result.subtitle).not.toContain("))");
    expect(result.subtitle.toLowerCase()).not.toContain("non-cryptographic");
    expect(result.strengthLabel.toLowerCase()).not.toContain("non-cryptographic");
  });

  it("renders beginner-friendly EmptyDiagnostic copy in simple mode and technical details in technical mode", () => {
    const clues = [
      {
        id: "stripped-reencode" as const,
        title: "Metadata appears stripped or re-saved",
        detail: "No EXIF, XMP or Content Credentials blocks remain in this WEBP file.",
      },
    ];
    const simpleHtml = renderToStaticMarkup(createElement(EmptyDiagnostic, { clues }));
    expect(simpleHtml).toContain("No camera or app tags are inside this file");
    expect(simpleHtml).not.toContain("EXIF, XMP");

    const techHtml = renderToStaticMarkup(
      createElement(EmptyDiagnostic, { clues, detailMode: "technical" }),
    );
    expect(techHtml).toContain(
      "No EXIF, XMP or Content Credentials blocks remain in this WEBP file.",
    );
  });

  it("fixes nested landmark region, hides developer jargon, and offers Deep Scan CTA in compact VisualModelPanel", () => {
    const sampleResult: VisualModelResult = {
      modelId: "vit-384",
      modelLabel: "Slop Check ViT-384",
      revision: "6cada4651a1a1234",
      backend: "wasm",
      scanTier: "standard",
      aiScore: 0.912,
      verdict: "strong-ai-visual",
      verdictLabel: "Strong visual AI pattern",
      summary: "Visual patterns strongly match AI-generated images.",
      loadMs: 0,
      inferenceMs: 240,
      preprocessingParity: "384x384 center",
      multiCrop: {
        viewCount: 4,
        patchCount: 3,
        globalScore: 0.91,
        nativeMedianScore: 0.9,
        nativeMaxScore: 0.95,
      },
      benchmarkSummary: {
        corpusSize: 58,
        aiRecall: 0.95,
        nonAiFpr: 0.03,
        evaluatedAt: "2026-09-18",
      },
      limitations: ["Heuristic model."],
    };

    const compactHtml = renderToStaticMarkup(
      createElement(VisualModelPanel, {
        blob: new Blob([new Uint8Array([1, 2, 3])]),
        scanId: "scan-compact",
        compact: true,
        result: sampleResult,
      }),
    );

    // No nested role="region" inside <section aria-label="Visual AI scan result">
    expect(compactHtml).toContain('aria-label="Visual AI scan result"');
    expect(compactHtml).not.toContain('role="region"');
    // Hides developer jargon in compact Simple mode
    expect(compactHtml).not.toContain("4 views · 1:1 patches");
    expect(compactHtml).not.toContain("0.912");
    // Keeps qualitative meter + friendly second-opinion Deep Scan CTA
    expect(compactHtml).toContain('role="meter"');
    expect(compactHtml).toContain("Get a second AI opinion (Run Deep Scan)");
  });
});
