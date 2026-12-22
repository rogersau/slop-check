import { describe, expect, it } from "vite-plus/test";
import { buildSanitisedReport } from "./report";
import { buildReadableReport, buildSummaryText } from "./readableReport";

function report() {
  return buildSanitisedReport({
    generatedAt: new Date("2026-09-18T11:00:00Z"),
    scannedAt: "2026-09-18T10:59:00.000Z",
    inputMethod: "file",
    image: { format: "png", mime: "image/png", width: 64, height: 64, bytes: 100 },
    sha256: "a".repeat(64),
    headline: {
      kind: "ai-related",
      title: "Possible AI involvement",
      detail: "An editable clue was found.",
    },
    evidence: {
      kind: "unverified-ai",
      strength: "limited",
      label: "Unverified AI clue",
      explanation: "Metadata can be edited.",
      nextStep: "Check the original file.",
    },
    checks: [
      {
        checkerId: "local-metadata",
        label: "File details",
        status: "completed",
        reasonCode: null,
        findings: [],
      },
    ],
    findings: [],
    coverage: {
      completed: ["File details"],
      failed: [{ label: "Content Credentials", reason: "Timed out" }],
      unavailable: [],
      notRun: ["OpenAI"],
    },
    limitations: ["The signature check did not finish."],
    trustSnapshot: { retrievedAt: "2026-09-15", sha256: "b".repeat(64) },
  });
}

describe("readable reports", () => {
  it("clipboard summaries retain caveats, incomplete coverage and the next step without fingerprints", () => {
    const value = buildSummaryText(report());
    expect(value).toContain("Unverified AI clue");
    expect(value).toContain("Next step: Check the original file.");
    expect(value).toContain("Content Credentials: failed — Timed out");
    expect(value).toContain("OpenAI: not run");
    expect(value).toContain("does not prove");
    expect(value).not.toContain("a".repeat(64));
    expect(value).toContain("2026-09-18T10:59:00.000Z");
  });

  it("produces a self-contained report with no image, script or external resources", () => {
    const html = buildReadableReport(report());
    expect(html).toContain("default-src 'none'");
    expect(html).toContain("@media print");
    expect(html).toContain("a".repeat(64));
    expect(html).toContain("Report time (UTC)");
    expect(html).toContain("does not prove");
    expect(html).not.toMatch(/<(?:img|script|iframe|link)\b|\b(?:src|href)=/i);
  });

  it("escapes malicious strings in every rendered evidence field", () => {
    const input = report();
    input.headline.title = '</h1><script src="https://attacker.invalid/x">';
    input.findings = [
      {
        kind: "metadata",
        technique: '<img src=x onerror="alert(1)">',
        detection: "detected",
        validation: "not_applicable",
        scope: "unknown",
        aiRelated: true,
        issuer: "A & B",
        model: null,
        generatedAt: null,
        fieldPath: '</dd><iframe src="https://attacker.invalid">',
        summary: "<style>body{display:none}</style>",
      },
    ];
    input.limitations = ['</li><script>alert("x")</script>'];
    const html = buildReadableReport(input);
    expect(html).not.toContain("<script");
    expect(html).not.toContain("<img");
    expect(html).not.toContain("<iframe");
    expect(html).toContain("&lt;script");
    expect(html).toContain("A &amp; B");
    expect(html).toContain("&lt;style&gt;");
  });

  it("includes explicit checker identities while retaining only the report allowlist", () => {
    const value = report();
    expect(value.checks).toEqual([
      { checkerId: "local-metadata", label: "File details", status: "completed", reason: null },
    ]);
    expect(value.evidence?.strength).toBe("limited");
  });

  it("retains verification and history limitations in the readable report", () => {
    const value = report();
    value.credentialChecks = [
      {
        id: "asset-binding",
        label: "Image binding",
        status: "not-established",
        explanation: "No supported binding result was available.",
      },
    ];
    value.history = {
      verification: "Unverified record",
      disclosure: "Not a complete history.",
      entries: [{ label: "Image cropped", description: "Does not establish AI." }],
      omittedActions: 2,
      sourceCount: 1,
      aiSourceCount: 0,
    };
    const html = buildReadableReport(value);
    expect(html).toContain("Image binding: Not established");
    expect(html).toContain("Not a complete history.");
    expect(html).toContain("Image cropped");
    expect(html).toContain("2 additional action declarations were omitted");
    expect(html).toContain("Source files were not downloaded");
  });
});
