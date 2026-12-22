import { describe, expect, it } from "vite-plus/test";
import {
  APP_VERSION,
  buildSanitisedReport,
  REPORT_SCHEMA_VERSION,
  type ReportInput,
} from "./report";
import type { Finding } from "./analysis";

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
});
