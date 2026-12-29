import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vite-plus/test";
import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import type { VisualModelResult } from "../analysis/visualModel";
import type { LocalWatermarkReport } from "../analysis/watermarks";
import { GeneratorAttributionCard } from "../app/GeneratorAttributionCard";
import type { Finding } from "./analysis";
import { deriveGeneratorAttribution } from "./generatorAttribution";

function makeC2pa(overrides: Partial<C2paReport> = {}): C2paReport {
  return {
    manifestPresent: true,
    activeLabel: "urn:uuid:test",
    validationState: "Trusted",
    validationCodes: { success: ["claimSignature.validated"], informational: [], failure: [] },
    signature: {
      issuer: "OpenAI",
      commonName: "Truepic Lens CLI in Sora / ChatGPT",
      time: "2026-08-01T00:00:00Z",
      alg: "es256",
    },
    claimGenerator: ["ChatGPT/1.0"],
    actions: [
      {
        action: "c2pa.created",
        digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        aiRelated: true,
        scope: "generation",
      },
    ],
    ingredients: [],
    findings: [],
    trustSnapshot: {
      source: "c2pa-trust-list",
      retrievedAt: "2026-09-01T00:00:00Z",
      sha256: "abc",
    },
    limitations: [],
    ...overrides,
  };
}

function makeVisual(verdict: VisualModelResult["verdict"], aiScore = 0.94): VisualModelResult {
  return {
    modelId: "slop-check-vit384-v8-fp16",
    modelLabel: "Slop Check ViT-384 v8 (Distilled · FP16)",
    revision: "6cada4651a1a11ad9e944cc59cc25f14f17ffc74",
    backend: "wasm",
    aiScore,
    verdict,
    verdictLabel:
      verdict === "strong-ai-visual"
        ? "Strong visual AI pattern"
        : verdict === "moderate-ai-visual"
          ? "Moderate visual AI pattern"
          : verdict === "inconclusive"
            ? "Inconclusive"
            : "No strong AI pattern",
    summary: "Visual clue summary.",
    inferenceMs: 900,
    loadMs: 0,
    preprocessingParity: "bicubic",
    benchmarkSummary: {
      corpusSize: 58,
      aiRecall: 0.9375,
      nonAiFpr: 0.0714,
      evaluatedAt: "2026-12-28",
    },
    limitations: [],
  };
}

function makeMetadata(entries: MetadataReport["entries"]): MetadataReport {
  return { entries, limitsHit: [], skippedReason: null };
}

function makeForensics(software: string[]): ForensicContext {
  return {
    camera: null,
    software,
    digitalSourceType: null,
    privacy: { hasGps: false, redactedFieldCount: 0 },
    colorProfile: null,
    dpi: null,
    deliveryClues: [],
  };
}

describe("deriveGeneratorAttribution — C2PA provenance", () => {
  it("attributes Trusted C2PA OpenAI / Adobe Firefly / Google Imagen / Microsoft Designer as verified", () => {
    const openai = deriveGeneratorAttribution({ c2pa: makeC2pa() });
    expect(openai.status).toBe("attributed-verified");
    expect(openai.entries).toHaveLength(1);
    expect(openai.entries[0]).toMatchObject({
      toolName: "OpenAI ChatGPT / GPT Image",
      family: "OpenAI",
      trustLevel: "verified",
      evidenceLabel: "Verified C2PA credential",
    });

    const firefly = deriveGeneratorAttribution({
      c2pa: makeC2pa({
        claimGenerator: ["Adobe Firefly/3.0"],
        signature: { issuer: "Adobe Inc.", commonName: "Adobe Firefly", time: null, alg: "es256" },
      }),
    });
    expect(firefly.status).toBe("attributed-verified");
    expect(firefly.entries[0]).toMatchObject({
      toolName: "Adobe Firefly",
      family: "Adobe",
      trustLevel: "verified",
    });

    const imagen = deriveGeneratorAttribution({
      c2pa: makeC2pa({
        claimGenerator: ["Google Imagen 3"],
        signature: { issuer: "Google LLC", commonName: "Google C2PA", time: null, alg: "es256" },
      }),
    });
    expect(imagen.status).toBe("attributed-verified");
    expect(imagen.entries[0]).toMatchObject({
      toolName: "Google Imagen",
      family: "Google",
      trustLevel: "verified",
    });

    const msDesigner = deriveGeneratorAttribution({
      c2pa: makeC2pa({
        claimGenerator: ["Microsoft Designer/1.2"],
        signature: { issuer: "Microsoft Corporation", commonName: null, time: null, alg: "es256" },
      }),
    });
    expect(msDesigner.status).toBe("attributed-verified");
    expect(msDesigner.entries[0]).toMatchObject({
      toolName: "Microsoft Designer",
      family: "Microsoft",
      trustLevel: "verified",
    });
  });

  it("downgrades Valid-untrusted and Invalid C2PA manifests to clue (never verified)", () => {
    const untrusted = deriveGeneratorAttribution({
      c2pa: makeC2pa({ validationState: "Valid" }),
    });
    expect(untrusted.status).toBe("attributed-clue");
    expect(untrusted.entries[0]?.trustLevel).toBe("clue");
    expect(untrusted.entries[0]?.evidenceLabel).toContain("untrusted");

    const invalid = deriveGeneratorAttribution({
      c2pa: makeC2pa({ validationState: "Invalid" }),
    });
    expect(invalid.status).toBe("attributed-clue");
    expect(invalid.entries[0]?.trustLevel).toBe("clue");
    expect(invalid.entries[0]?.detail.toLowerCase()).toContain("failed verification");
  });

  it("distinguishes AI-assisted edits and ingredients without overclaiming full generation", () => {
    const aiEdit = deriveGeneratorAttribution({
      c2pa: makeC2pa({
        claimGenerator: ["Adobe Photoshop 26.0"],
        signature: { issuer: "Adobe Inc.", commonName: null, time: null, alg: "es256" },
        actions: [
          {
            action: "c2pa.edited",
            digitalSourceType:
              "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
            aiRelated: true,
            scope: "edit",
          },
        ],
      }),
    });
    expect(aiEdit.status).toBe("attributed-verified");
    expect(aiEdit.entries[0]?.toolName).toBe("Adobe Photoshop (Generative AI)");
    expect(aiEdit.entries[0]?.detail).toContain("AI-assisted editing");
  });

  it("never attributes non-AI cameras or non-AI Adobe Photoshop C2PA edits as AI generators", () => {
    const pixelCamera = deriveGeneratorAttribution({
      c2pa: makeC2pa({
        claimGenerator: ["Google Pixel 10 Pro"],
        signature: { issuer: "Google LLC", commonName: "Pixel Camera", time: null, alg: "es256" },
        actions: [
          {
            action: "c2pa.created",
            digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
            aiRelated: false,
            scope: "capture",
          },
        ],
      }),
    });
    expect(pixelCamera.status).toBe("none");
    expect(pixelCamera.entries).toHaveLength(0);

    const photoshopNonAi = deriveGeneratorAttribution({
      c2pa: makeC2pa({
        claimGenerator: ["Adobe Photoshop 25.9"],
        signature: { issuer: "Adobe Inc.", commonName: null, time: null, alg: "es256" },
        actions: [
          {
            action: "c2pa.edited",
            digitalSourceType: null,
            aiRelated: false,
            scope: "edit",
          },
        ],
      }),
    });
    expect(photoshopNonAi.status).toBe("none");
    expect(photoshopNonAi.entries).toHaveLength(0);
  });
});

describe("deriveGeneratorAttribution — watermarks, metadata & remote findings", () => {
  it("attributes Stable Diffusion DwtDct and Stealth PNG watermarks strictly as clues", () => {
    const watermarks: LocalWatermarkReport = {
      checked: ["sd-dwtdct", "stealth-pnginfo"],
      hits: [
        {
          technique: "sd-dwtdct",
          label: "Stable Diffusion / Diffusers (48-bit SDV2)",
          confidence: "strong",
          bitAccuracy: 0.979,
          variant: "SDV2",
          summary: "Matched SDV2 DwtDct watermark.",
          aiRelated: true,
        },
        {
          technique: "stealth-pnginfo",
          label: "Stealth PNG metadata",
          confidence: "strong",
          variant: "stealth_pngcomp",
          payloadBytes: 420,
          summary: "Matched stealth_pngcomp payload.",
          aiRelated: true,
        },
      ],
      limitations: [],
    };

    const res = deriveGeneratorAttribution({ watermarks });
    expect(res.status).toBe("attributed-clue");
    expect(res.entries).toHaveLength(2);
    expect(res.entries[0]).toMatchObject({
      family: "Stable Diffusion",
      trustLevel: "clue",
      evidenceLabel: "DwtDct watermark",
    });
    expect(res.entries[1]).toMatchObject({
      family: "NovelAI",
      trustLevel: "clue",
      evidenceLabel: "Stealth PNG watermark",
    });
  });

  it("attributes Midjourney, ComfyUI, AUTOMATIC1111/Forge, InvokeAI, SwarmUI, Flux, and SDXL metadata as clues", () => {
    const cases: Array<{
      name: string;
      metadata: MetadataReport;
      expectedTool: string;
      expectedFamily: string;
    }> = [
      {
        name: "Midjourney Job ID",
        metadata: makeMetadata([
          { source: "png-text", field: "Description:midjourney-job", value: null, bytes: 180 },
        ]),
        expectedTool: "Midjourney",
        expectedFamily: "Midjourney",
      },
      {
        name: "ComfyUI graph",
        metadata: makeMetadata([
          { source: "png-text", field: "prompt:comfyui-graph", value: null, bytes: 2048 },
        ]),
        expectedTool: "ComfyUI",
        expectedFamily: "ComfyUI",
      },
      {
        name: "AUTOMATIC1111 parameters",
        metadata: makeMetadata([
          { source: "png-text", field: "parameters", value: null, bytes: 512 },
        ]),
        expectedTool: "AUTOMATIC1111 / Forge",
        expectedFamily: "Stable Diffusion",
      },
      {
        name: "InvokeAI metadata",
        metadata: makeMetadata([
          { source: "png-text", field: "invokeai_metadata", value: null, bytes: 640 },
        ]),
        expectedTool: "InvokeAI",
        expectedFamily: "InvokeAI",
      },
      {
        name: "SwarmUI metadata",
        metadata: makeMetadata([
          { source: "png-text", field: "sui_image_params", value: null, bytes: 420 },
        ]),
        expectedTool: "SwarmUI",
        expectedFamily: "SwarmUI",
      },
      {
        name: "Flux Software tag",
        metadata: makeMetadata([
          {
            source: "jpeg-exif",
            field: "Software",
            value: "Black Forest Labs Flux.1 Dev",
            bytes: 28,
          },
        ]),
        expectedTool: "Black Forest Labs Flux",
        expectedFamily: "Black Forest Labs",
      },
      {
        name: "SDXL CreatorTool tag",
        metadata: makeMetadata([
          { source: "png-xmp", field: "xmp:CreatorTool", value: "SDXL 1.0 Base", bytes: 13 },
        ]),
        expectedTool: "Stable Diffusion XL (SDXL)",
        expectedFamily: "Stable Diffusion",
      },
    ];

    for (const tc of cases) {
      const res = deriveGeneratorAttribution({ metadata: tc.metadata });
      expect(res.status, tc.name).toBe("attributed-clue");
      expect(res.entries[0]?.toolName, tc.name).toBe(tc.expectedTool);
      expect(res.entries[0]?.family, tc.name).toBe(tc.expectedFamily);
      expect(res.entries[0]?.trustLevel, tc.name).toBe("clue");
    }
  });

  it("ignores non-AI editing tools and deduplicates metadata vs forensics.software", () => {
    const editorsOnly = deriveGeneratorAttribution({
      metadata: makeMetadata([
        {
          source: "jpeg-exif",
          field: "Software",
          value: "Adobe Photoshop Lightroom 13.0",
          bytes: 30,
        },
      ]),
      forensics: makeForensics(["Adobe Photoshop Lightroom 13.0", "Apple Photos 9.0"]),
    });
    expect(editorsOnly.status).toBe("none");
    expect(editorsOnly.entries).toHaveLength(0);

    const deduped = deriveGeneratorAttribution({
      metadata: makeMetadata([
        { source: "png-text", field: "Software", value: "ComfyUI", bytes: 7 },
      ]),
      forensics: makeForensics(["ComfyUI"]),
    });
    expect(deduped.entries).toHaveLength(1);
    expect(deduped.entries[0]?.toolName).toBe("ComfyUI");
  });

  it("maps remote authoritative watermarks/C2PA honestly and never misattributes statistical remote checks", () => {
    const remoteFindings: Finding[] = [
      {
        kind: "watermark",
        technique: "synthid",
        detection: "detected",
        validation: "not_applicable",
        scope: "generation",
        aiRelated: true,
        issuer: "OpenAI",
        model: "gpt-image-1",
        generatedAt: "2026-10-01T12:00:00Z",
        fieldPath: null,
        summary: "OpenAI's SynthID watermark was detected.",
      },
    ];

    const res = deriveGeneratorAttribution({ remoteFindings });
    expect(res.status).toBe("attributed-verified");
    expect(res.entries[0]).toMatchObject({
      toolName: "OpenAI ChatGPT / GPT Image (gpt-image-1)",
      family: "OpenAI",
      trustLevel: "verified",
      evidenceLabel: "Remote provider watermark",
    });

    // Preserves null model honestly without guessing a specific model name.
    const nullModelRes = deriveGeneratorAttribution({
      remoteFindings: [{ ...remoteFindings[0]!, model: null, generatedAt: null }],
    });
    expect(nullModelRes.status).toBe("attributed-verified");
    expect(nullModelRes.entries[0]).toMatchObject({
      toolName: "OpenAI (ChatGPT / DALL-E)",
      family: "OpenAI",
      trustLevel: "verified",
      evidenceLabel: "Remote provider watermark",
    });

    // Statistical Google Verify AI likelihood must NEVER claim Google generated the image.
    const googleStatOnly: Finding[] = [
      {
        kind: "unknown",
        technique: "google-verify-ai",
        detection: "detected",
        validation: "not_applicable",
        scope: "generation",
        aiRelated: true,
        issuer: "Google Cloud Verify AI",
        model: "v1",
        generatedAt: null,
        fieldPath: "aiGeneratedLikelihood:VERY_HIGH",
        summary: "Google Verify AI reported VERY_HIGH statistical likelihood.",
      },
    ];
    const statRes = deriveGeneratorAttribution({ remoteFindings: googleStatOnly });
    expect(statRes.status).toBe("none");
    expect(statRes.entries).toHaveLength(0);
  });
});

describe("deriveGeneratorAttribution — unmarked visual AI honesty & UI card", () => {
  it("returns status='unknown-unmarked' when Visual AI flags an unmarked image with zero tool tags", () => {
    for (const verdict of ["strong-ai-visual", "moderate-ai-visual"] as const) {
      const res = deriveGeneratorAttribution({
        c2pa: makeC2pa({
          manifestPresent: false,
          validationState: null,
          actions: [],
          claimGenerator: [],
        }),
        metadata: makeMetadata([]),
        visualResult: makeVisual(verdict, verdict === "strong-ai-visual" ? 0.94 : 0.81),
      });
      expect(res.status).toBe("unknown-unmarked");
      expect(res.entries).toHaveLength(0);
      expect(res.summary.toLowerCase()).toContain("binary visual scan");
      expect(res.summary.toLowerCase()).toContain("cannot reliably guess");
      expect(res.caveat.toLowerCase()).toContain("not proof");
    }

    // Inconclusive / low visual scores with zero tags stay "none".
    expect(
      deriveGeneratorAttribution({ visualResult: makeVisual("no-strong-ai-visual", 0.12) }).status,
    ).toBe("none");
    expect(
      deriveGeneratorAttribution({ visualResult: makeVisual("inconclusive", 0.52) }).status,
    ).toBe("none");
  });

  it("renders GeneratorAttributionCard cleanly for verified, clue, unknown-unmarked, and none states with zero inline styles", () => {
    const verified = deriveGeneratorAttribution({ c2pa: makeC2pa() });
    const verifiedHtml = renderToStaticMarkup(
      createElement(GeneratorAttributionCard, { attribution: verified }),
    );
    expect(verifiedHtml).toContain("OpenAI ChatGPT / GPT Image");
    expect(verifiedHtml).toContain("Verified provenance");
    expect(verifiedHtml).toContain("Verified C2PA credential");
    expect(verifiedHtml).not.toContain("style=");
    expect(verifiedHtml).not.toContain("<style");

    const unmarked = deriveGeneratorAttribution({
      visualResult: makeVisual("strong-ai-visual", 0.95),
    });
    const unmarkedHtml = renderToStaticMarkup(
      createElement(GeneratorAttributionCard, { attribution: unmarked }),
    );
    expect(unmarkedHtml).toContain("Unmarked · Brand unknown");
    expect(unmarkedHtml).toContain("cannot reliably guess");
    expect(unmarkedHtml).toContain("Why can&#x27;t the visual scan identify the generator brand?");
    expect(unmarkedHtml).not.toContain("style=");

    const none = deriveGeneratorAttribution({});
    expect(
      renderToStaticMarkup(createElement(GeneratorAttributionCard, { attribution: none })),
    ).toBe("");
    const visibleNoneHtml = renderToStaticMarkup(
      createElement(GeneratorAttributionCard, { attribution: none, hideWhenNone: false }),
    );
    expect(visibleNoneHtml).toContain("No generator or AI tool attribution found");
  });
});
