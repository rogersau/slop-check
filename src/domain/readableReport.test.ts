import { describe, expect, it } from "vite-plus/test";
import { buildSanitisedReport } from "./report";
import { buildMarkdownReport, buildReadableReport, buildSummaryText } from "./readableReport";
import { fuseDetectionSignals } from "./signalFusion";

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

function visualAiFusion() {
  return fuseDetectionSignals({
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
          score: 0.85,
          summary: "Uneven noise profile.",
        },
      ],
    },
    visualResult: {
      modelId: "vit-384",
      modelLabel: "ViT-384",
      backend: "wasm",
      aiScore: 0.95,
      verdict: "strong-ai-visual",
      verdictLabel: "Strong visual AI clue",
      summary: "Strong visual AI patterns detected.",
    },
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

  it("reflects unified Layer 3/4 verdicts in text, HTML, and Markdown exports without leaking hashes", () => {
    const fusion = visualAiFusion();
    const baseNoSignals = buildSanitisedReport({
      generatedAt: new Date("2026-09-18T11:00:00Z"),
      scannedAt: "2026-09-18T10:59:00.000Z",
      inputMethod: "file",
      image: { format: "webp", mime: "image/webp", width: 1024, height: 1024, bytes: 95_000 },
      sha256: "f".repeat(64),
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

    // Passing signalSummary directly to readableReport helpers unifies on the fly
    const text = buildSummaryText(baseNoSignals, fusion);
    expect(text).toContain("Slop Check — Strong AI signals found");
    expect(text).not.toContain("Slop Check — No background information found");
    expect(text).toContain("Visual AI Model (Clue): Strong visual AI clue");
    expect(text).toContain("Pixel Forensics (Clue): Notable anomalies");
    expect(text).toContain("does not prove");
    expect(text).not.toContain("f".repeat(64));

    const html = buildReadableReport(baseNoSignals, fusion);
    expect(html).toContain("<h1>Strong AI signals found</h1>");
    expect(html).toContain("Multi-layer check summary");
    expect(html).toContain("Strong visual AI clue");
    expect(html).toContain("does not prove");
    expect(html).not.toMatch(/<(?:img|script|iframe|link)\b|\b(?:src|href)=/i);

    const md = buildMarkdownReport(baseNoSignals, {
      signalSummary: fusion,
      forensics: {
        camera: null,
        software: [],
        digitalSourceType: null,
        privacy: { hasGps: true, redactedFieldCount: 1 },
        colorProfile: null,
        dpi: null,
        deliveryClues: [],
      },
    });
    expect(md).toContain("### Slop Check — Strong AI signals found");
    expect(md).toContain("Visual AI Model");
    expect(md).toContain("coordinates omitted");
    expect(md).toContain("does not prove");
    expect(md).not.toContain("f".repeat(64));
  });

  it("escapes malicious strings inside signalSummary in the offline HTML report", () => {
    const fusion = visualAiFusion();
    fusion.title = '<script>alert("xss")</script>';
    fusion.layers[3].badge = '<img src=x onerror="evil()">';
    fusion.layers[3].summary = '<iframe src="https://evil.invalid"></iframe>';

    const html = buildReadableReport(report(), fusion);
    expect(html).not.toContain("<script");
    expect(html).not.toContain("<img");
    expect(html).not.toContain("<iframe");
    expect(html).not.toContain("<link");
    expect(html).toContain("&lt;script&gt;alert");
    expect(html).toContain("&lt;img src=x");
    expect(html).toContain("&lt;iframe src=");
  });
});
