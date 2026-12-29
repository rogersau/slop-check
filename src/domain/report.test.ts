import { describe, expect, it } from "vite-plus/test";
import {
  APP_VERSION,
  buildSanitisedReport,
  REPORT_SCHEMA_VERSION,
  type ReportInput,
} from "./report";
import type { Finding } from "./analysis";
import { fuseDetectionSignals, type SignalFusionSummary } from "./signalFusion";

const AI_FINDING: Finding = {
  kind: "c2pa",
  technique: "c2pa.actions",
  detection: "detected",
  validation: "trusted",
  scope: "generation",
  aiRelated: true,
  issuer: "Example Signer",
  model: "Example Model",
  generatedAt: "2026-09-15T00:00:00Z",
  fieldPath: "c2pa.actions[].digitalSourceType",
  summary: "Signed claim records an AI generation source type.",
};

const REMOTE_FINDING: Finding = {
  kind: "watermark",
  technique: "synthid",
  detection: "detected",
  validation: "not_applicable",
  scope: "generation",
  aiRelated: true,
  issuer: null,
  model: null,
  generatedAt: null,
  fieldPath: "provider.watermark",
  summary: "A provider watermark was detected.",
};

describe("buildSanitisedReport", () => {
  it("includes schema, app version, UTC time, hash, findings, coverage and caveats", () => {
    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-15T10:00:00Z"),
      inputMethod: "file",
      image: { format: "png", mime: "image/png", width: 64, height: 64, bytes: 1234 },
      sha256: "a".repeat(64),
      headline: { kind: "ai-provenance", title: "Made with AI", detail: "detail" },
      findings: [AI_FINDING],
      coverage: {
        completed: ["Content Credentials", "File details"],
        failed: [],
        unavailable: [{ label: "Extra services", reason: "Not included in this version." }],
        notRun: [],
      },
      limitations: ["Local verification does not fetch remote manifests."],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "b".repeat(64) },
    });

    expect(report.schemaVersion).toBe(REPORT_SCHEMA_VERSION);
    expect(report.appVersion).toBe(APP_VERSION);
    expect(report.generatedAt).toBe("2026-09-15T10:00:00.000Z");
    expect(report.inputMethod).toBe("file");
    expect(report.image).toMatchObject({ width: 64, height: 64, sha256: "a".repeat(64) });
    expect(report.headline.kind).toBe("ai-provenance");
    expect(report.findings).toHaveLength(1);
    expect(report.caveats.join(" ")).toMatch(/does not prove/i);
  });

  it("never includes filenames, URLs, GPS, prompts or raw payloads", () => {
    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-15T10:00:00Z"),
      inputMethod: "url",
      image: { format: "jpeg", mime: "image/jpeg", width: 10, height: 10, bytes: 99 },
      sha256: null,
      headline: { kind: "no-signals", title: "No background information found", detail: "d" },
      findings: [],
      coverage: { completed: ["Content Credentials"], failed: [], unavailable: [], notRun: [] },
      limitations: [],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "c".repeat(64) },
    });
    const serialised = JSON.stringify(report);
    expect(serialised).not.toMatch(/photo\.jpg|users\.example|GPS|latitude|prompt/i);
    expect(report.inputMethod).toBe("url");
    expect(serialised).not.toContain("https://");
  });

  it("includes remote findings while preserving the report allowlist", () => {
    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-15T10:00:00Z"),
      inputMethod: "file",
      image: null,
      sha256: null,
      headline: { kind: "ai-provenance", title: "Made with AI", detail: "d" },
      findings: [{ ...REMOTE_FINDING, providerPayload: "do not copy" } as Finding],
      coverage: { completed: ["OpenAI"], failed: [], unavailable: [], notRun: [] },
      limitations: ["Provider limitation."],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "e".repeat(64) },
    });
    expect(report.findings).toEqual([REMOTE_FINDING]);
    expect(JSON.stringify(report)).not.toContain("providerPayload");
  });

  it("does not copy arbitrary extra fields from finding objects", () => {
    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-15T10:00:00Z"),
      inputMethod: "paste",
      image: null,
      sha256: null,
      headline: { kind: "incomplete", title: "Checks incomplete", detail: "d" },
      findings: [
        { ...AI_FINDING, rawProviderPayload: { secret: "provider-internals" } } as Finding,
      ],
      coverage: {
        completed: [],
        failed: [{ label: "Local check", reason: "Failed", rawPayload: "private-raw-coverage" }],
        unavailable: [],
        notRun: [],
        sourceUrl: "https://private-source.invalid/image.png",
      } as unknown as ReportInput["coverage"],
      limitations: [],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "d".repeat(64) },
    });
    expect(JSON.stringify(report)).not.toContain("provider-internals");
    expect(JSON.stringify(report)).not.toContain("private-raw-coverage");
    expect(JSON.stringify(report)).not.toContain("private-source.invalid");
  });

  it("unifies Layer 4 visual AI verdicts into headline, evidence, and sanitised signalSummary", () => {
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
      pixelMetrics: {
        overallAnomalyLevel: "notable",
        indicators: [
          {
            id: "noise-inconsistency",
            label: "Noise",
            status: "elevated",
            score: 0.88,
            summary: "Uneven grain.",
          },
        ],
      },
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

    const poisonedFusion = {
      ...fusion,
      secretFilename: "family-photo.jpg",
      layers: fusion.layers.map((layer) => ({
        ...layer,
        rawGps: "37.7749,-122.4194",
      })),
    } as unknown as SignalFusionSummary;

    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-18T10:00:00Z"),
      inputMethod: "file",
      image: { format: "webp", mime: "image/webp", width: 1024, height: 1024, bytes: 80_000 },
      sha256: "a".repeat(64),
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No signed record or AI metadata found.",
      },
      evidence: {
        kind: "no-signals",
        strength: "none",
        label: "No supported signal found",
        explanation: "No provenance or metadata signals found.",
        nextStep: "Try visual scan.",
      },
      signalSummary: poisonedFusion,
      findings: [],
      coverage: {
        completed: ["Content Credentials", "File details"],
        failed: [],
        unavailable: [],
        notRun: [],
      },
      limitations: [],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "b".repeat(64) },
    });

    expect(report.headline.kind).toBe("ai-related");
    expect(report.headline.title).toBe("Strong AI signals found");
    expect(report.evidence?.kind).toBe("unverified-ai");
    expect(report.evidence?.strength).toBe("limited");
    expect(report.signalSummary?.tier).toBe("strong-ai-signals");
    expect(report.signalSummary?.layers).toHaveLength(4);
    expect(report.caveats.join(" ")).toMatch(/does not prove/i);

    const serialised = JSON.stringify(report);
    expect(serialised).not.toContain("family-photo.jpg");
    expect(serialised).not.toContain("37.7749");
    expect(serialised).not.toContain("detailRows");
  });

  it("keeps headline as no-signals when only Layer 3 pixel forensics ran, while recording signalSummary", () => {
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
      pixelMetrics: {
        overallAnomalyLevel: "notable",
        indicators: [
          {
            id: "ela-splice",
            label: "ELA",
            status: "elevated",
            score: 0.85,
            summary: "Compression difference detected.",
          },
        ],
      },
    });

    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-18T10:00:00Z"),
      inputMethod: "file",
      image: { format: "jpeg", mime: "image/jpeg", width: 800, height: 600, bytes: 45_000 },
      sha256: null,
      headline: {
        kind: "no-signals",
        title: "No background information found",
        detail: "No tags.",
      },
      signalSummary: fusion,
      findings: [],
      coverage: {
        completed: ["Content Credentials", "File details"],
        failed: [],
        unavailable: [],
        notRun: [],
      },
      limitations: [],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "b".repeat(64) },
    });

    expect(report.headline.kind).toBe("no-signals");
    expect(report.signalSummary?.layers.find((l) => l.id === "pixel-forensics")?.status).toBe(
      "anomaly",
    );
  });

  it("elevates trusted camera credential conflicting with strong visual AI into review", () => {
    const captureFinding: Finding = {
      kind: "c2pa",
      technique: "c2pa.actions",
      detection: "detected",
      validation: "trusted",
      scope: "capture",
      aiRelated: false,
      issuer: "Camera Maker",
      model: null,
      generatedAt: null,
      fieldPath: "c2pa.actions",
      summary: "Trusted camera capture.",
    };
    const fusion = fuseDetectionSignals({
      outcomes: [
        {
          checkerId: "local-c2pa",
          label: "Content Credentials",
          status: "completed",
          reasonCode: null,
          findings: [captureFinding],
        },
      ],
      visualResult: {
        modelId: "vit-384",
        modelLabel: "ViT-384",
        backend: "wasm",
        aiScore: 0.97,
        verdict: "strong-ai-visual",
        verdictLabel: "Strong visual AI clue",
        summary: "Strong visual AI patterns detected.",
      },
    });

    const report = buildSanitisedReport({
      generatedAt: new Date("2026-09-18T10:00:00Z"),
      inputMethod: "file",
      image: null,
      sha256: null,
      headline: {
        kind: "credentials",
        title: "Image history found",
        detail: "Verified digital record found.",
      },
      evidence: {
        kind: "trusted-credentials",
        strength: "supporting",
        label: "Verified content record",
        explanation: "Trusted camera capture record.",
        nextStep: "Review below.",
      },
      signalSummary: fusion,
      findings: [captureFinding],
      coverage: { completed: ["Content Credentials"], failed: [], unavailable: [], notRun: [] },
      limitations: [],
      trustSnapshot: { retrievedAt: "2026-09-15", sha256: "b".repeat(64) },
    });

    expect(report.headline.kind).toBe("review");
    expect(report.evidence?.kind).toBe("conflicting");
    expect(report.evidence?.strength).toBe("conflicting");
  });
});
