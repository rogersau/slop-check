import { describe, expect, it } from "vite-plus/test";
import type { ForensicContext } from "../analysis/forensicContext";
import { NEGATIVE_CAVEAT } from "./headline";
import {
  buildChatSummary,
  buildPlainExplanation,
  type PlainExplanationInput,
} from "./plainExplainer";
import { fuseDetectionSignals, type FusionVisualResult } from "./signalFusion";

const JARGON_RE =
  /\b(?:C2PA|EXIF|XMP|IPTC|DwtDct|FFT|Bayer|Annex-K|non-cryptographic|quantization|Q75|make_test_images)\b/i;
const PERCENT_RE = /\d+\s*%/;

function baseForensics(overrides: Partial<ForensicContext> = {}): ForensicContext {
  return {
    camera: null,
    software: [],
    digitalSourceType: null,
    privacy: { hasGps: false, redactedFieldCount: 0 },
    colorProfile: null,
    dpi: null,
    deliveryClues: [],
    jpegFingerprint: null,
    ...overrides,
  };
}

function visualResult(overrides: Partial<FusionVisualResult> = {}): FusionVisualResult {
  return {
    modelId: "vit-384",
    modelLabel: "ViT-384 Visual Model",
    backend: "wasm",
    scanTier: "standard",
    aiScore: 0.94,
    verdict: "strong-ai-visual",
    verdictLabel: "Strong visual AI clue",
    summary: "Strong visual AI patterns detected in this image.",
    ...overrides,
  };
}

describe("buildPlainExplanation", () => {
  it("explains unmarked no-signals images plainly and recommends visual scan + stripped tip", () => {
    const input: PlainExplanationInput = {
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No signed record or AI metadata found.",
      },
      forensics: baseForensics({
        deliveryClues: [
          {
            id: "stripped-reencode",
            title: "Metadata appears stripped or re-saved",
            detail: "No EXIF, XMP or Content Credentials blocks remain in this WEBP file.",
          },
        ],
      }),
    };

    const result = buildPlainExplanation(input);
    expect(result.tone).toBe("neutral");
    expect(result.whyBlankNote).toMatch(/messaging apps/i);
    expect(result.whyBlankNote).not.toMatch(JARGON_RE);
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
    expect(result.requiresNegativeCaveat).toBe(true);
    expect(result.suggestSpotterChecklist).toBe(true);
    expect(result.actionCards.map((c) => c.id)).toEqual([
      "run-visual-scan",
      "messaging-stripped-tip",
    ]);
    expect(result.meaning).not.toMatch(JARGON_RE);
    expect(result.meaning).not.toMatch(PERCENT_RE);
  });

  it("hides whyBlankNote and offers Deep Scan once Visual AI scan finds strong clues", () => {
    const visual = visualResult({ verdict: "strong-ai-visual", scanTier: "standard" });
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
      visualResult: visual,
    });

    const result = buildPlainExplanation({
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No tags.",
      },
      fusion,
      visualResult: visual,
      forensics: baseForensics({
        deliveryClues: [
          {
            id: "stripped-reencode",
            title: "Stripped",
            detail: "No EXIF, XMP or Content Credentials blocks remain.",
          },
        ],
      }),
    });

    expect(result.tone).toBe("ai");
    expect(result.whyBlankNote).toBeNull();
    expect(result.badgeLabel).toBe("Strong AI clue");
    expect(result.badgeLabel).not.toMatch(/non-cryptographic/i);
    expect(result.actionCards.some((c) => c.id === "run-deep-scan")).toBe(true);
    expect(result.actionCards.some((c) => c.id === "run-visual-scan")).toBe(false);
    expect(result.actionCards.some((c) => c.id === "messaging-stripped-tip")).toBe(false);
  });

  it("uses amber caution tone — NEVER green verified — for signed records with unverified signers", () => {
    const result = buildPlainExplanation({
      headline: {
        kind: "credentials",
        title: "Image history found",
        detail: "Signed record found, but the signer is not confirmed by the trust list.",
      },
      evidence: {
        kind: "untrusted-credentials",
        strength: "limited",
        label: "Signed record, signer unverified",
        explanation: "Signed record found, but the signer is outside the current trust policy.",
        nextStep: "Use as context only; check the original source.",
      },
    });

    expect(result.tone).toBe("caution");
    expect(result.tone).not.toBe("verified");
    expect(result.badgeLabel).toMatch(/not verified/i);
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
    expect(result.suggestSpotterChecklist).toBe(true);
  });

  it("prioritizes phone screenshot crop without duplicating a separate visual scan card", () => {
    const result = buildPlainExplanation({
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No tags.",
      },
      screenshotCrop: {
        detected: true,
        layoutKind: "social-feed",
        removedAreaFraction: 0.32,
        summary: "Social feed chrome detected.",
      },
    });

    expect(result.actionCards[0]?.id).toBe("crop-screenshot");
    expect(result.actionCards.some((c) => c.id === "run-visual-scan")).toBe(false);
    expect(result.whyBlankNote).toMatch(/screenshots/i);
  });

  it("prioritizes printed poster auto-straighten when recapture + quad are detected", () => {
    const result = buildPlainExplanation({
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No tags.",
      },
      recapture: {
        likelihoodTier: "likely-print-recapture",
        surfaceClassification: "likely-print",
        summary: "Likely print recapture.",
        screenVsPrintNote: "Halftone pattern found.",
      },
      posterQuadDetected: true,
    });

    expect(result.actionCards[0]?.id).toBe("straighten-poster");
    expect(result.actionCards[0]?.ctaLabel).toBe("Auto-straighten & scan poster");
    expect(result.actionCards.some((c) => c.id === "run-visual-scan")).toBe(false);
  });

  it("always keeps the GPS privacy scrubber alert within the 3-card cap", () => {
    const result = buildPlainExplanation({
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No tags.",
      },
      screenshotCrop: {
        detected: true,
        layoutKind: "social-feed",
        removedAreaFraction: 0.28,
        summary: "Phone screenshot.",
      },
      forensics: baseForensics({
        privacy: { hasGps: true, redactedFieldCount: 2 },
        deliveryClues: [
          {
            id: "stripped-reencode",
            title: "Stripped",
            detail: "Stripped.",
          },
        ],
      }),
    });

    expect(result.actionCards.length).toBeGreaterThanOrEqual(1);
    expect(result.actionCards.length).toBeLessThanOrEqual(3);
    expect(result.actionCards.some((c) => c.id === "gps-privacy-scrubber")).toBe(true);
  });

  it("returns 1 fallback tip card for verified AI images without GPS", () => {
    const result = buildPlainExplanation({
      headline: {
        kind: "ai-provenance",
        title: "Made with AI",
        detail: "A trusted signed record says AI generated this image.",
      },
    });

    expect(result.tone).toBe("ai");
    expect(result.actionCards).toHaveLength(1);
    expect(result.actionCards[0]?.id).toBe("verify-source-tip");
    expect(result.suggestSpotterChecklist).toBe(false);
  });

  it("handles camera-vs-visual-AI conflicts honestly without dropping the caveat", () => {
    const visual = visualResult({ verdict: "strong-ai-visual", scanMode: "printed-poster" });
    const result = buildPlainExplanation({
      headline: {
        kind: "review",
        title: "Conflicting information found",
        detail: "Conflict.",
      },
      visualResult: visual,
    });

    expect(result.tone).toBe("warning");
    expect(result.badgeLabel).toMatch(/Mixed signals/i);
    expect(result.meaning).toMatch(/photographed prints are less accurate/i);
    expect(result.caveat).toBe(NEGATIVE_CAVEAT);
  });
});

describe("buildChatSummary", () => {
  it("produces a 3-5 line plain-English summary with NEGATIVE_CAVEAT and no jargon or hashes", () => {
    const summary = buildChatSummary({
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No signed record or AI metadata found.",
      },
      scannedAt: "2026-09-18T12:30:00Z",
    });

    const lines = summary.split("\n").filter((l) => l.trim().length > 0);
    expect(lines.length).toBeGreaterThanOrEqual(3);
    expect(lines.length).toBeLessThanOrEqual(5);
    expect(summary).toContain(NEGATIVE_CAVEAT);
    expect(summary).not.toMatch(JARGON_RE);
    expect(summary).not.toMatch(PERCENT_RE);
    expect(summary).not.toMatch(/[a-f0-9]{64}/i);
    expect(summary).not.toMatch(/100%\s*authentic/i);
  });

  it("reflects unified Visual AI scan verdict in family chat summary when Visual AI ran", () => {
    const summary = buildChatSummary({
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No signed record or AI metadata found.",
      },
      visualResult: visualResult({ verdict: "strong-ai-visual" }),
      scannedAt: "2026-09-18T12:30:00Z",
    });

    const lines = summary.split("\n").filter((l) => l.trim().length > 0);
    expect(lines.length).toBeGreaterThanOrEqual(3);
    expect(lines.length).toBeLessThanOrEqual(5);
    expect(summary).toMatch(/Strong clues suggest AI/i);
    expect(summary).not.toMatch(/No digital labels or tool tags/i);
    expect(summary).toContain(NEGATIVE_CAVEAT);
    expect(summary).not.toMatch(JARGON_RE);
    expect(summary).not.toMatch(PERCENT_RE);
  });

  it("never leaks filenames, URLs, GPS coordinates, or prompt text", () => {
    const summary = buildChatSummary({
      headline: {
        kind: "ai-related",
        title: "Possible AI involvement",
        detail: "Unverified AI clues found.",
      },
      forensics: baseForensics({
        software: ["Midjourney"],
        privacy: { hasGps: true, redactedFieldCount: 3 },
      }),
    });

    expect(summary).not.toMatch(/https?:\/\/|latitude|longitude|prompt|\.png|\.jpg/i);
    expect(summary).toContain(NEGATIVE_CAVEAT);
  });
});
