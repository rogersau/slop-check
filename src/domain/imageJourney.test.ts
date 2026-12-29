import { describe, expect, it } from "vite-plus/test";
import { buildC2paReport, type C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import { deriveImageJourney, NON_CHRONOLOGY_DISCLAIMER } from "./imageJourney";

function baseSignedReport(overrides: Partial<C2paReport> = {}): C2paReport {
  return {
    ...buildC2paReport(null),
    manifestPresent: true,
    activeLabel: "urn:uuid:active",
    validationState: "Trusted",
    signature: {
      issuer: "Leica Camera AG",
      commonName: "M11-P Hardware Signer",
      time: "2026-12-20T14:22:00Z",
      alg: "es256",
    },
    claimGenerator: ["Leica/2.1"],
    actions: [
      {
        action: "c2pa.created",
        digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
        aiRelated: false,
        scope: "capture",
      },
      {
        action: "c2pa.cropped",
        digitalSourceType: null,
        aiRelated: false,
        scope: "edit",
      },
    ],
    ingredients: [],
    findings: [
      {
        kind: "c2pa",
        technique: "c2pa",
        detection: "detected",
        validation: "trusted",
        scope: "unknown",
        aiRelated: false,
        issuer: "Leica Camera AG",
        model: null,
        generatedAt: null,
        fieldPath: null,
        summary: "Verified",
      },
    ],
    ...overrides,
  };
}

describe("deriveImageJourney", () => {
  it("strictly separates verified C2PA steps from unverified EXIF/software/JPEG clues and preserves non-chronology disclaimer", () => {
    const c2pa = baseSignedReport();
    const forensics: ForensicContext = {
      camera: {
        make: "Leica Camera AG",
        model: "LEICA M11-P",
        lens: "Summilux-M 35mm",
        capturedAt: "2026-12-20 14:22",
        exposure: "1/250 s · f/2 · ISO 100",
      },
      software: ["Leica/2.1", "Adobe Lightroom 7"],
      digitalSourceType: null,
      privacy: { hasGps: false, redactedFieldCount: 0 },
      colorProfile: "Display P3",
      dpi: 300,
      deliveryClues: [],
      jpegFingerprint: {
        estimatedQuality: 85,
        subsampling: "4:2:0",
        progressive: true,
        dqtTableCount: 2,
        matchesStandardAnnexK: true,
        encoderHint: "software-libjpeg-pillow",
        doubleCompressionSuspected: true,
        notes: [],
      },
    };

    const journey = deriveImageJourney({ c2pa, forensics, metadata: null });

    expect(journey.nonChronologyDisclaimer).toBe(NON_CHRONOLOGY_DISCLAIMER);
    expect(journey.signedSection.present).toBe(true);
    expect(journey.signedSection.status).toBe("verified-trusted");
    expect(journey.signedSection.steps.every((s) => s.group === "signed")).toBe(true);
    expect(journey.signedSection.steps.map((s) => s.kind)).toEqual([
      "c2pa-signer",
      "c2pa-action",
      "c2pa-action",
    ]);

    expect(journey.unverifiedSection.steps.every((s) => s.group === "unverified")).toBe(true);
    expect(journey.unverifiedSection.steps.map((s) => s.kind)).toEqual([
      "exif-camera",
      "software-clue",
      "jpeg-clue",
    ]);

    // C2PA claimGenerator ("Leica/2.1") must not be duplicated into unverified software clues
    const softwareStep = journey.unverifiedSection.steps.find((s) => s.kind === "software-clue");
    expect(softwareStep?.meta).toEqual(["Adobe Lightroom 7"]);
  });

  it("distinguishes untrusted signers and failed verification from trusted signatures", () => {
    const untrusted = deriveImageJourney({
      c2pa: baseSignedReport({
        validationState: "Valid",
        findings: [
          {
            kind: "c2pa",
            technique: "c2pa",
            detection: "detected",
            validation: "valid_untrusted",
            scope: "unknown",
            aiRelated: false,
            issuer: "Self-Signed Dev CA",
            model: null,
            generatedAt: null,
            fieldPath: null,
            summary: "Untrusted",
          },
        ],
      }),
    });
    expect(untrusted.signedSection.status).toBe("verified-untrusted");
    expect(untrusted.signedSection.statusLabel).toMatch(/signer not trusted/i);

    const invalid = deriveImageJourney({
      c2pa: baseSignedReport({
        validationState: "Invalid",
        findings: [
          {
            kind: "c2pa",
            technique: "c2pa",
            detection: "detected",
            validation: "invalid",
            scope: "unknown",
            aiRelated: false,
            issuer: null,
            model: null,
            generatedAt: null,
            fieldPath: null,
            summary: "Invalid",
          },
        ],
      }),
    });
    expect(invalid.signedSection.status).toBe("verification-failed");
    expect(invalid.signedSection.statusLabel).toMatch(/Treat as unverified/i);
  });

  it("keeps AI-ingredient scope distinct, omits ingredient filenames, and bounds actions to 20", () => {
    const secretIngredientTitle = "private-family-photo-2026.jpg";
    const untrustedActionUri = "https://attacker.invalid/custom-action";

    const c2pa = baseSignedReport({
      actions: [
        { action: "c2pa.created", digitalSourceType: null, aiRelated: true, scope: "generation" },
        { action: "c2pa.edited", digitalSourceType: null, aiRelated: true, scope: "edit" },
        ...Array.from({ length: 22 }, () => ({
          action: untrustedActionUri,
          digitalSourceType: null,
          aiRelated: false,
          scope: "unknown" as const,
        })),
      ],
      ingredients: [
        {
          title: secretIngredientTitle,
          relationship: "componentOf",
          digitalSourceType:
            "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
          aiRelated: true,
        },
      ],
    });

    const journey = deriveImageJourney({ c2pa });
    const actionSteps = journey.signedSection.steps.filter((s) => s.kind === "c2pa-action");
    expect(actionSteps).toHaveLength(20);
    expect(journey.signedSection.omittedActions).toBe(4);
    expect(actionSteps[0]?.scopeLabel).toBe("AI generation");
    expect(actionSteps[1]?.scopeLabel).toBe("AI-assisted edit");
    expect(actionSteps[2]?.title).toBe("Other recorded action");

    const ingStep = journey.signedSection.steps.find((s) => s.kind === "c2pa-ingredients");
    expect(ingStep?.scopeLabel).toBe("AI ingredient only");
    expect(ingStep?.description).toMatch(/does not prove the whole final image was AI-generated/i);

    const serialized = JSON.stringify(journey);
    expect(serialized).not.toContain(secretIngredientTitle);
    expect(serialized).not.toContain("attacker.invalid");
  });

  it("handles absent/remote C2PA honestly and surfaces unverified AI metadata & delivery clues", () => {
    const remoteC2pa = buildC2paReport(null, { remoteManifestReferenced: true });
    const remoteJourney = deriveImageJourney({ c2pa: remoteC2pa });
    expect(remoteJourney.signedSection.present).toBe(false);
    expect(remoteJourney.signedSection.remoteReferenced).toBe(true);
    expect(remoteJourney.signedSection.statusLabel).toMatch(/Not fetched locally/i);

    const metadata: MetadataReport = {
      entries: [
        { source: "png-text", field: "Software", value: "ComfyUI 0.3", bytes: 11 },
        { source: "png-text", field: "workflow", value: null, bytes: 950 },
      ],
      limitsHit: [],
      skippedReason: null,
    };
    const forensics: ForensicContext = {
      camera: null,
      software: ["ComfyUI 0.3"],
      digitalSourceType: {
        code: "trainedAlgorithmicMedia",
        label: "AI-generated media (IPTC)",
        category: "ai",
      },
      privacy: { hasGps: false, redactedFieldCount: 1 },
      colorProfile: null,
      dpi: null,
      deliveryClues: [
        {
          id: "stripped-reencode",
          title: "Metadata appears stripped or re-saved",
          detail: "No EXIF, XMP or Content Credentials blocks remain.",
        },
      ],
    };

    const journey = deriveImageJourney({ c2pa: buildC2paReport(null), forensics, metadata });
    expect(journey.signedSection.present).toBe(false);
    expect(journey.signedSection.verificationSummary).toMatch(
      /does not prove the image is human-made/i,
    );
    expect(journey.unverifiedSection.steps.map((s) => s.kind)).toEqual([
      "iptc-source",
      "software-clue",
      "ai-metadata-clue",
      "delivery-clue",
    ]);
  });
});
