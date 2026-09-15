import { describe, expect, it } from "vite-plus/test";
import type { ManifestStore } from "@contentauth/c2pa-web";
import { buildC2paReport } from "./c2paReport";

const TRUSTED_CODES = [
  "signingCredential.trusted",
  "claimSignature.validated",
  "assertion.dataHash.match",
];

function makeStore(options: {
  state: "Trusted" | "Valid" | "Invalid";
  success?: string[];
  failure?: string[];
  sourceType?: string | null;
  action?: string;
  issuer?: string;
  ingredientDescription?: string;
}): ManifestStore {
  const label = "urn:uuid:test";
  return {
    active_manifest: label,
    validation_state: options.state,
    validation_status: [],
    validation_results: {
      activeManifest: {
        success: (options.success ?? []).map((code) => ({ code, success: true })),
        informational: [],
        failure: (options.failure ?? []).map((code) => ({ code, success: false })),
      },
    },
    manifests: {
      [label]: {
        label,
        claim_generator: "fixture/1.0",
        signature_info: { issuer: options.issuer ?? "Test Issuer", alg: "Es256" },
        ...(options.ingredientDescription
          ? {
              ingredients: [
                {
                  title: "source.png",
                  relationship: "parentOf" as const,
                  description: options.ingredientDescription,
                },
              ],
            }
          : {}),
        assertions:
          options.sourceType === undefined && options.action === undefined
            ? []
            : [
                {
                  label: "c2pa.actions",
                  data: {
                    actions: [
                      {
                        action: options.action ?? "c2pa.created",
                        ...(options.sourceType ? { digitalSourceType: options.sourceType } : {}),
                      },
                    ],
                  },
                },
              ],
      },
    },
  };
}

describe("buildC2paReport", () => {
  it("reports an absent manifest as not present, never as negative provenance", () => {
    const report = buildC2paReport(null);
    expect(report.manifestPresent).toBe(false);
    expect(report.findings).toHaveLength(1);
    expect(report.findings[0]).toMatchObject({
      technique: "c2pa",
      detection: "not_detected",
      validation: "not_present",
    });
    expect(report.limitations.join(" ")).toMatch(/does not prove/i);
  });

  it("reports a referenced remote manifest as incomplete, not absent", () => {
    const report = buildC2paReport(null, { remoteManifestReferenced: true });
    expect(report.manifestPresent).toBe(false);
    expect(report.findings[0]).toMatchObject({
      detection: "inconclusive",
      validation: "incomplete",
    });
    expect(report.limitations.join(" ")).toMatch(/remote C2PA manifest/i);
  });

  it("reports a trusted AI generation claim as trusted and AI-related", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(report.validationState).toBe("Trusted");
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        technique: "c2pa.actions",
        detection: "detected",
        validation: "trusted",
        scope: "generation",
      }),
    );
  });

  it("keeps AI evidence visible when the signer is not trusted", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Valid",
        success: [...TRUSTED_CODES, "signingCredential.untrusted"],
        failure: ["signingCredential.untrusted"],
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(report.validationState).toBe("Valid");
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        detection: "detected",
        validation: "valid_untrusted",
        scope: "generation",
      }),
    );
  });

  it("maps an asset-binding mismatch to invalid", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Invalid",
        success: TRUSTED_CODES,
        failure: ["assertion.dataHash.mismatch"],
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(report.validationState).toBe("Invalid");
    expect(report.findings[0]).toMatchObject({ validation: "invalid" });
  });

  it("treats a trusted camera capture claim as capture, not AI generation", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
      }),
    );
    expect(report.findings).toContainEqual(expect.objectContaining({ scope: "capture" }));
    expect(report.findings.some((finding) => finding.scope === "generation")).toBe(false);
  });

  it("distinguishes an AI edit/ingredient from full-image generation", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        action: "c2pa.opened",
      }),
    );
    expect(report.actions[0]?.aiRelated).toBe(false);
    expect(report.findings).toContainEqual(
      expect.objectContaining({ scope: "edit", detection: "detected" }),
    );
  });

  it("attributes an AI ingredient to that ingredient, not the whole image", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        ingredientDescription: "synthetic source from trainedAlgorithmicMedia",
      }),
    );
    expect(report.findings).toContainEqual(
      expect.objectContaining({ scope: "ingredient", aiRelated: true, validation: "trusted" }),
    );
    expect(report.findings.some((finding) => finding.scope === "generation")).toBe(false);
  });

  it("emits both capture and AI findings for a contradictory trusted claim", () => {
    const report = buildC2paReport({
      active_manifest: "urn:uuid:test",
      validation_state: "Trusted",
      validation_results: {
        activeManifest: {
          success: TRUSTED_CODES.map((code) => ({ code, success: true })),
          informational: [],
          failure: [],
        },
      },
      manifests: {
        "urn:uuid:test": {
          claim_generator: "fixture/1.0",
          assertions: [
            {
              label: "c2pa.actions.v2",
              data: {
                actions: [
                  {
                    action: "c2pa.created",
                    digitalSourceType:
                      "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
                  },
                  {
                    action: "c2pa.created",
                    digitalSourceType:
                      "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                  },
                ],
              },
            },
          ],
        },
      },
    });
    expect(report.findings).toContainEqual(expect.objectContaining({ scope: "capture" }));
    expect(report.findings).toContainEqual(
      expect.objectContaining({ scope: "generation", aiRelated: true }),
    );
  });
});
