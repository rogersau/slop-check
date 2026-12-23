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
  ingredientSourceType?: string;
  ingredientDataType?: string;
  ingredientActiveManifest?: string;
  signatureTime?: string;
  actions?: { action: string; sourceType?: string | null }[];
}): ManifestStore {
  const label = "urn:uuid:test";
  const actionEntries =
    options.actions ??
    (options.sourceType === undefined && options.action === undefined
      ? []
      : [{ action: options.action ?? "c2pa.created", sourceType: options.sourceType }]);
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
        signature_info: {
          issuer: options.issuer ?? "Test Issuer",
          alg: "Es256",
          ...(options.signatureTime === undefined ? {} : { time: options.signatureTime }),
        },
        ...(options.ingredientDescription !== undefined ||
        options.ingredientSourceType !== undefined ||
        options.ingredientDataType !== undefined ||
        options.ingredientActiveManifest !== undefined
          ? {
              ingredients: [
                {
                  title: "source.png",
                  relationship: "parentOf" as const,
                  ...(options.ingredientDescription !== undefined
                    ? { description: options.ingredientDescription }
                    : {}),
                  ...(options.ingredientSourceType !== undefined
                    ? { digitalSourceType: options.ingredientSourceType }
                    : {}),
                  ...(options.ingredientDataType !== undefined
                    ? { data_types: [{ type: options.ingredientDataType }] }
                    : {}),
                  ...(options.ingredientActiveManifest !== undefined
                    ? { active_manifest: options.ingredientActiveManifest }
                    : {}),
                },
              ],
            }
          : {}),
        assertions:
          actionEntries.length === 0
            ? []
            : [
                {
                  label: "c2pa.actions",
                  data: {
                    actions: actionEntries.map((entry) => ({
                      action: entry.action,
                      ...(entry.sourceType ? { digitalSourceType: entry.sourceType } : {}),
                    })),
                  },
                },
              ],
      },
    },
  };
}

describe("buildC2paReport", () => {
  it("reads AI source types from v2 templates with wildcard, named and explicit precedence", () => {
    const source = "http://cv.iptc.org/newscodes/digitalsourcetype/";
    const store = makeStore({ state: "Trusted", success: TRUSTED_CODES });
    store.manifests![store.active_manifest!]!.assertions = [
      {
        label: "c2pa.actions.v2",
        data: {
          actions: [
            { action: "c2pa.created" },
            { action: "c2pa.edited" },
            { action: "c2pa.cropped", digitalSourceType: `${source}humanEdits` },
            { action: "c2pa.resized", digitalSourceType: null },
          ],
          templates: [
            { action: "c2pa.edited", digitalSourceType: `${source}digitalCapture` },
            {
              action: "c2pa.edited",
              digitalSourceType: `${source}compositeWithTrainedAlgorithmicMedia`,
            },
            { action: "*", digitalSourceType: `${source}trainedAlgorithmicMedia` },
          ],
        },
      },
    ];
    const report = buildC2paReport(store);
    expect(report.actions.map((action) => [action.scope, action.aiRelated])).toEqual([
      ["generation", true],
      ["edit", true],
      ["edit", false],
      ["unknown", false],
    ]);
    expect(
      report.findings.filter((finding) => finding.aiRelated).map((finding) => finding.fieldPath),
    ).toEqual([
      "c2pa.actions.v2.templates[2].digitalSourceType",
      "c2pa.actions.v2.templates[1].digitalSourceType",
    ]);
  });

  it("does not apply v2 templates to v1 actions or infer AI from template descriptions", () => {
    const store = makeStore({ state: "Trusted", success: TRUSTED_CODES });
    store.manifests![store.active_manifest!]!.assertions = [
      {
        label: "c2pa.actions",
        data: {
          actions: [{ action: "c2pa.created" }],
          templates: [
            {
              action: "*",
              digitalSourceType:
                "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            },
          ],
        },
      },
      {
        label: "c2pa.actions.v2",
        data: {
          actions: [{ action: "c2pa.edited" }],
          templates: [{ action: "*", description: "AI generated with a model" }],
        },
      },
    ];
    expect(buildC2paReport(store).findings.some((finding) => finding.aiRelated)).toBe(false);
  });

  it("reports an absent manifest as not present, never as negative provenance", () => {
    const report = buildC2paReport(null);
    expect(report.manifestPresent).toBe(false);
    expect(report.findings).toHaveLength(1);
    expect(report.findings[0]).toMatchObject({
      technique: "c2pa",
      detection: "not_detected",
      validation: "not_present",
    });
    expect(report.limitations.join(" ")).toMatch(/doesn'?t prove/i);
  });

  it("reports a referenced remote manifest as incomplete, not absent", () => {
    const report = buildC2paReport(null, { remoteManifestReferenced: true });
    expect(report.manifestPresent).toBe(false);
    expect(report.findings[0]).toMatchObject({
      detection: "inconclusive",
      validation: "incomplete",
    });
    expect(report.limitations.join(" ")).toMatch(/online record/i);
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

  it("does not treat a signature time as the image generation time", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        signatureTime: "2026-09-18T01:02:03Z",
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        ingredientSourceType:
          "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
      }),
    );
    expect(report.signature?.time).toBe("2026-09-18T01:02:03Z");
    expect(report.findings.every((finding) => finding.generatedAt === null)).toBe(true);
  });

  it("maps AI edit source types to edit scope instead of generation", () => {
    for (const sourceType of [
      "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
      "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
    ]) {
      const report = buildC2paReport(
        makeStore({ state: "Trusted", success: TRUSTED_CODES, sourceType }),
      );
      expect(report.findings).toContainEqual(
        expect.objectContaining({
          technique: "c2pa.actions",
          detection: "detected",
          validation: "trusted",
          scope: "edit",
          aiRelated: true,
        }),
      );
      expect(report.findings.some((finding) => finding.scope === "generation")).toBe(false);
    }
  });

  it("keeps an AI edit separate from a camera capture", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        actions: [
          {
            action: "c2pa.created",
            sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
          },
          {
            action: "c2pa.edited",
            sourceType:
              "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
          },
        ],
      }),
    );
    expect(report.findings).toContainEqual(expect.objectContaining({ scope: "capture" }));
    expect(report.findings).toContainEqual(
      expect.objectContaining({ scope: "edit", aiRelated: true }),
    );
    expect(report.findings.some((finding) => finding.scope === "generation")).toBe(false);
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
        ingredientSourceType:
          "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(report.ingredients[0]).toMatchObject({
      digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      aiRelated: true,
    });
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        technique: "c2pa.ingredients",
        scope: "ingredient",
        aiRelated: true,
        validation: "trusted",
        fieldPath: "c2pa.ingredients[0].digitalSourceType",
      }),
    );
    expect(report.findings.some((finding) => finding.scope === "generation")).toBe(false);
  });

  it("does not infer an AI ingredient from description or arbitrary data type text", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        ingredientDescription: "not algorithmic; copied from a human source",
        ingredientDataType: "not-trainedAlgorithmicMedia",
      }),
    );
    expect(report.ingredients[0]).toMatchObject({ digitalSourceType: null, aiRelated: false });
    expect(report.findings.some((finding) => finding.scope === "ingredient")).toBe(false);
  });

  it("keeps every action scope and its precise assertion path", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        actions: [
          {
            action: "c2pa.created",
            sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
          },
          {
            action: "c2pa.edited",
            sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
          },
          {
            action: "c2pa.created",
            sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
          },
        ],
      }),
    );
    expect(
      report.findings
        .filter((finding) => finding.technique === "c2pa.actions")
        .map((finding) => [finding.scope, finding.fieldPath]),
    ).toEqual([
      ["capture", "c2pa.actions.actions[0].digitalSourceType"],
      ["edit", "c2pa.actions.actions[1].digitalSourceType"],
      ["generation", "c2pa.actions.actions[2].digitalSourceType"],
    ]);
  });

  it("does not use the first manifest when the SDK gives no active label", () => {
    const store = makeStore({
      state: "Trusted",
      success: TRUSTED_CODES,
      sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    });
    store.active_manifest = null;
    const report = buildC2paReport(store);
    expect(report.activeLabel).toBeNull();
    expect(report.validationState).toBeNull();
    expect(report.actions).toHaveLength(0);
    expect(report.findings[0]).toMatchObject({
      detection: "inconclusive",
      validation: "incomplete",
    });
    expect(report.limitations.join(" ")).toMatch(/active manifest/i);
  });

  it("does not use the first manifest when the active label is unknown", () => {
    const store = makeStore({
      state: "Trusted",
      success: TRUSTED_CODES,
      sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
    });
    store.active_manifest = "urn:uuid:not-in-store";
    const report = buildC2paReport(store);
    expect(report.activeLabel).toBeNull();
    expect(report.actions).toHaveLength(0);
    expect(report.findings[0]).toMatchObject({
      detection: "inconclusive",
      validation: "incomplete",
    });
  });

  it("does not treat a trusted state as trusted when a hard validation failure is present", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        failure: ["assertion.dataHash.mismatch"],
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(report.validationState).toBe("Invalid");
    expect(report.findings[0]).toMatchObject({ validation: "invalid" });
  });

  it("uses active-manifest validation results instead of aggregate legacy statuses", () => {
    const store = makeStore({ state: "Trusted", success: TRUSTED_CODES });
    store.validation_status = [{ code: "ingredient.claimSignature.mismatch", success: false }];
    const report = buildC2paReport(store);
    expect(report.validationCodes.failure).not.toContain("ingredient.claimSignature.mismatch");
    expect(report.validationState).toBe("Trusted");
    expect(report.findings[0]).toMatchObject({ validation: "trusted" });
  });

  it("uses legacy validation statuses only when active-manifest results are absent", () => {
    const store = makeStore({ state: "Trusted", success: TRUSTED_CODES });
    store.validation_results = null;
    store.validation_status = [{ code: "assertion.dataHash.mismatch", success: false }];
    const report = buildC2paReport(store);
    expect(report.validationCodes.failure).toContain("assertion.dataHash.mismatch");
    expect(report.validationState).toBe("Invalid");
    expect(report.findings[0]).toMatchObject({ validation: "invalid" });
  });

  it("treats validation statuses without a success flag as informational", () => {
    const store = makeStore({ state: "Trusted", success: TRUSTED_CODES });
    store.validation_results = null;
    store.validation_status = [{ code: "credential.unknown" }];
    const report = buildC2paReport(store);
    expect(report.validationCodes.informational).toContain("credential.unknown");
    expect(report.validationCodes.success).not.toContain("credential.unknown");
    expect(report.validationState).toBeNull();
    expect(report.findings[0]).toMatchObject({ validation: "incomplete" });
  });

  it("discloses ingredient history that was referenced but not expanded locally", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        ingredientActiveManifest: "urn:uuid:ingredient",
        ingredientSourceType:
          "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(report.ingredients[0]).toMatchObject({ digitalSourceType: null, aiRelated: false });
    expect(report.findings.some((finding) => finding.scope === "ingredient")).toBe(false);
    expect(report.limitations.join(" ")).toMatch(/ingredient history.*not expanded/i);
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

  it("never elevates a vendor-spoofing untrusted issuer to trusted", () => {
    const validUntrusted = buildC2paReport(
      makeStore({
        state: "Valid",
        issuer: "OpenAI OpCo, LLC",
        success: ["claimSignature.validated", "assertion.dataHash.match"],
        failure: ["signingCredential.untrusted"],
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(validUntrusted.validationState).toBe("Valid");
    expect(validUntrusted.signature?.issuer).toBe("OpenAI OpCo, LLC");
    expect(validUntrusted.findings[0]).toMatchObject({
      technique: "c2pa",
      validation: "valid_untrusted",
      issuer: "OpenAI OpCo, LLC",
    });
    expect(validUntrusted.findings).toContainEqual(
      expect.objectContaining({
        technique: "c2pa.actions",
        validation: "valid_untrusted",
        scope: "generation",
        aiRelated: true,
        issuer: "OpenAI OpCo, LLC",
      }),
    );

    // Even if SDK reports state "Trusted" alongside signingCredential.untrusted, downgrade to Valid.
    const downgraded = buildC2paReport(
      makeStore({
        state: "Trusted",
        issuer: "OpenAI OpCo, LLC",
        success: ["claimSignature.validated", "assertion.dataHash.match"],
        failure: ["signingCredential.untrusted"],
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(downgraded.validationState).toBe("Valid");
    expect(downgraded.findings[0]).toMatchObject({ validation: "valid_untrusted" });
    expect(downgraded.limitations.join(" ")).toMatch(/prevented treating this record as trusted/i);
  });

  it("maps expired or outside-validity signatures (claimSignature.outsideValidity) to invalid", () => {
    for (const reportedState of ["Invalid", "Valid", "Trusted"] as const) {
      const report = buildC2paReport(
        makeStore({
          state: reportedState,
          success: ["assertion.dataHash.match"],
          failure: ["claimSignature.outsideValidity"],
          sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
        }),
      );
      expect(report.validationState).toBe("Invalid");
      expect(report.validationCodes.failure).toContain("claimSignature.outsideValidity");
      expect(report.findings[0]).toMatchObject({ validation: "invalid" });
      expect(report.findings[1]).toMatchObject({
        technique: "c2pa.actions",
        validation: "invalid",
        scope: "generation",
        aiRelated: true,
      });
    }
  });

  it("maps assertion.hashedURI.mismatch to invalid both in activeManifest and legacy fallback", () => {
    const activeMismatch = buildC2paReport(
      makeStore({
        state: "Invalid",
        success: ["claimSignature.validated"],
        failure: ["assertion.hashedURI.mismatch"],
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
      }),
    );
    expect(activeMismatch.validationState).toBe("Invalid");
    expect(activeMismatch.validationCodes.failure).toContain("assertion.hashedURI.mismatch");
    expect(activeMismatch.findings[0]).toMatchObject({ validation: "invalid" });

    // Legacy fallback when validation_results is absent
    const legacyStore = makeStore({
      state: "Trusted",
      success: TRUSTED_CODES,
      sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
    });
    legacyStore.validation_results = null;
    legacyStore.validation_status = [{ code: "assertion.hashedURI.mismatch", success: false }];
    const legacyReport = buildC2paReport(legacyStore);
    expect(legacyReport.validationState).toBe("Invalid");
    expect(legacyReport.findings[0]).toMatchObject({ validation: "invalid" });
  });

  it("preserves separate findings across combined capture, non-AI edit, AI edit, and AI ingredient chains", () => {
    const source = "http://cv.iptc.org/newscodes/digitalsourcetype/";
    const store = makeStore({
      state: "Trusted",
      success: TRUSTED_CODES,
      actions: [
        { action: "c2pa.created", sourceType: `${source}digitalCapture` },
        { action: "c2pa.cropped" },
        { action: "c2pa.edited", sourceType: `${source}compositeWithTrainedAlgorithmicMedia` },
        { action: "c2pa.edited", sourceType: `${source}algorithmicallyEnhanced` },
      ],
    });
    store.manifests![store.active_manifest!]!.ingredients = [
      {
        title: "camera-base.jpg",
        relationship: "parentOf",
        ...({ digitalSourceType: `${source}digitalCapture` } as Record<string, unknown>),
      },
      {
        title: "ai-sky-layer.png",
        relationship: "componentOf",
        ...({ digitalSourceType: `${source}trainedAlgorithmicMedia` } as Record<string, unknown>),
      },
    ];

    const report = buildC2paReport(store);
    expect(report.validationState).toBe("Trusted");
    expect(report.ingredients).toEqual([
      {
        title: "camera-base.jpg",
        relationship: "parentOf",
        digitalSourceType: `${source}digitalCapture`,
        aiRelated: false,
      },
      {
        title: "ai-sky-layer.png",
        relationship: "componentOf",
        digitalSourceType: `${source}trainedAlgorithmicMedia`,
        aiRelated: true,
      },
    ]);
    expect(
      report.findings.slice(1).map((f) => ({
        technique: f.technique,
        scope: f.scope,
        aiRelated: f.aiRelated,
        fieldPath: f.fieldPath,
      })),
    ).toEqual([
      {
        technique: "c2pa.actions",
        scope: "capture",
        aiRelated: false,
        fieldPath: "c2pa.actions.actions[0].digitalSourceType",
      },
      {
        technique: "c2pa.actions",
        scope: "edit",
        aiRelated: false,
        fieldPath: "c2pa.actions.actions[1].action",
      },
      {
        technique: "c2pa.actions",
        scope: "edit",
        aiRelated: true,
        fieldPath: "c2pa.actions.actions[2].digitalSourceType",
      },
      {
        technique: "c2pa.actions",
        scope: "edit",
        aiRelated: true,
        fieldPath: "c2pa.actions.actions[3].digitalSourceType",
      },
      {
        technique: "c2pa.ingredients",
        scope: "ingredient",
        aiRelated: true,
        fieldPath: "c2pa.ingredients[1].digitalSourceType",
      },
    ]);
    // AI edits + AI ingredient must never collapse into full-image AI generation.
    expect(report.findings.some((f) => f.scope === "generation")).toBe(false);
  });

  it("treats computationalCapture as non-AI capture evidence", () => {
    const report = buildC2paReport(
      makeStore({
        state: "Trusted",
        success: TRUSTED_CODES,
        action: "c2pa.created",
        sourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture",
      }),
    );

    expect(report.actions).toEqual([
      expect.objectContaining({
        action: "c2pa.created",
        digitalSourceType: "http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture",
        aiRelated: false,
        scope: "capture",
      }),
    ]);
    expect(report.findings).toContainEqual(
      expect.objectContaining({
        technique: "c2pa.actions",
        detection: "detected",
        validation: "trusted",
        scope: "capture",
        aiRelated: false,
      }),
    );
    expect(report.findings.some((finding) => finding.aiRelated)).toBe(false);
  });

  it("handles c2pa.actions.v2 template edge cases (null overrides, missing properties, malformed entries, assertion isolation)", () => {
    const source = "http://cv.iptc.org/newscodes/digitalsourcetype/";
    const store = makeStore({ state: "Trusted", success: TRUSTED_CODES });
    store.manifests![store.active_manifest!]!.assertions = [
      {
        label: "c2pa.actions.v2",
        data: {
          templates: [
            null,
            { action: "*", digitalSourceType: `${source}trainedAlgorithmicMedia` },
            // Later template for same action without digitalSourceType must not erase earlier source default
            { action: "*", softwareAgent: "OtherTool/2.0" },
            // Specific action template setting non-string null clears wildcard AI default for c2pa.edited
            { action: "c2pa.edited", digitalSourceType: null },
            // Specific action template setting capture overrides wildcard AI default
            { action: "c2pa.created", digitalSourceType: `${source}computationalCapture` },
          ],
          actions: [
            null,
            { action: "" },
            { action: "c2pa.created" },
            { action: "c2pa.edited" },
            { action: "c2pa.watermarked" },
            { action: "c2pa.watermarked", digitalSourceType: `${source}humanEdits` },
          ],
        },
      },
      // Second v2 assertion has no templates — templates from the first assertion must not bleed across
      {
        label: "c2pa.actions.v2",
        data: {
          actions: [{ action: "c2pa.created" }],
        },
      },
    ];

    const report = buildC2paReport(store);
    expect(
      report.actions.map((a) => ({
        action: a.action,
        scope: a.scope,
        aiRelated: a.aiRelated,
        sourceFieldPath: a.sourceFieldPath,
        actionFieldPath: a.actionFieldPath,
      })),
    ).toEqual([
      {
        action: "c2pa.created",
        scope: "capture",
        aiRelated: false,
        sourceFieldPath: "c2pa.actions.v2.templates[4].digitalSourceType",
        actionFieldPath: "c2pa.actions.v2.actions[2].action",
      },
      {
        action: "c2pa.edited",
        scope: "edit",
        aiRelated: false,
        sourceFieldPath: "c2pa.actions.v2.templates[3].digitalSourceType",
        actionFieldPath: "c2pa.actions.v2.actions[3].action",
      },
      {
        action: "c2pa.watermarked",
        scope: "generation",
        aiRelated: true,
        sourceFieldPath: "c2pa.actions.v2.templates[1].digitalSourceType",
        actionFieldPath: "c2pa.actions.v2.actions[4].action",
      },
      {
        action: "c2pa.watermarked",
        scope: "edit",
        aiRelated: false,
        sourceFieldPath: "c2pa.actions.v2.actions[5].digitalSourceType",
        actionFieldPath: "c2pa.actions.v2.actions[5].action",
      },
      {
        action: "c2pa.created",
        scope: "unknown",
        aiRelated: false,
        sourceFieldPath: undefined,
        actionFieldPath: "c2pa.actions.v2.actions[0].action",
      },
    ]);
  });
});
