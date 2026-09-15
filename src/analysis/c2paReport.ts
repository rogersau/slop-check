import type { ManifestStore, ValidationStatus } from "@contentauth/c2pa-web";
import type { CredentialValidation, Finding, FindingScope } from "../domain/analysis";
import { TRUST_SNAPSHOT } from "./trust/snapshot";

const AI_SOURCE_TYPES = new Set([
  "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
  "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
  "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
]);

export type C2paAction = {
  action: string;
  digitalSourceType: string | null;
  aiRelated: boolean;
};

export type C2paIngredient = {
  title: string | null;
  relationship: string | null;
  aiRelated: boolean;
};

export type C2paReport = {
  manifestPresent: boolean;
  activeLabel: string | null;
  validationState: "Invalid" | "Valid" | "Trusted" | null;
  validationCodes: {
    success: string[];
    informational: string[];
    failure: string[];
  };
  signature: {
    issuer: string | null;
    commonName: string | null;
    time: string | null;
    alg: string | null;
  } | null;
  claimGenerator: string[];
  actions: C2paAction[];
  ingredients: C2paIngredient[];
  findings: Finding[];
  trustSnapshot: {
    source: string;
    retrievedAt: string;
    sha256: string;
  };
  limitations: string[];
};

const NO_MANIFEST_LIMITATIONS = [
  "No C2PA manifest was found. This does not prove the image is unedited or human-made.",
  "Absent provenance is not evidence of absence.",
];

const OFFLINE_LIMITATIONS = [
  "Local verification does not fetch remote manifests, ingredient assets or revocation endpoints.",
  "A cryptographically valid signature is not proof that the signer is who they claim to be.",
];

function readCodes(statuses: ValidationStatus[] | null | undefined): string[] {
  if (!statuses) return [];
  return statuses
    .map((s) => s.code)
    .filter((code): code is string => typeof code === "string" && code.length > 0);
}

function normaliseState(state: unknown): C2paReport["validationState"] {
  if (state === "Invalid" || state === "Valid" || state === "Trusted") return state;
  return null;
}

function readActions(store: ManifestStore): C2paAction[] {
  const manifests = store.manifests ?? {};
  const label = store.active_manifest;
  const active = label ? manifests[label] : Object.values(manifests)[0];
  const assertions = active?.assertions ?? [];
  const actions: C2paAction[] = [];

  for (const assertion of assertions) {
    if (assertion.label !== "c2pa.actions" && assertion.label !== "c2pa.actions.v2") continue;
    const data = assertion.data as { actions?: unknown } | null;
    if (!data || !Array.isArray(data.actions)) continue;
    for (const raw of data.actions) {
      if (typeof raw !== "object" || raw === null) continue;
      const entry = raw as { action?: unknown; digitalSourceType?: unknown };
      const action = typeof entry.action === "string" ? entry.action : "";
      const sourceType =
        typeof entry.digitalSourceType === "string" ? entry.digitalSourceType : null;
      if (!action) continue;
      actions.push({
        action,
        digitalSourceType: sourceType,
        aiRelated: sourceType !== null && AI_SOURCE_TYPES.has(sourceType),
      });
    }
  }

  return actions;
}

function readIngredients(store: ManifestStore): C2paIngredient[] {
  const manifests = store.manifests ?? {};
  const label = store.active_manifest;
  const active = label ? manifests[label] : Object.values(manifests)[0];
  const ingredients = active?.ingredients ?? [];

  return ingredients.map((ingredient) => {
    const dataTypes = ingredient.data_types ?? [];
    const description = typeof ingredient.description === "string" ? ingredient.description : "";
    const aiHint =
      /trainedAlgorithmicMedia|algorithmic/i.test(description) ||
      dataTypes.some((t) => /trainedAlgorithmicMedia/i.test(t.type ?? ""));
    return {
      title: ingredient.title ?? null,
      relationship: ingredient.relationship ?? null,
      aiRelated: aiHint,
    };
  });
}

function deriveValidation(
  state: C2paReport["validationState"],
  codes: C2paReport["validationCodes"],
): CredentialValidation {
  if (state === "Trusted") return "trusted";
  if (state === "Invalid") return "invalid";
  if (state === "Valid") {
    const incomplete = [...codes.success, ...codes.informational, ...codes.failure].some((code) =>
      /remote|external|incomplete|missing/i.test(code),
    );
    return incomplete ? "incomplete" : "valid_untrusted";
  }
  if (codes.failure.length > 0) return "invalid";
  return "incomplete";
}

function primaryScope(
  actions: C2paAction[],
  ingredients: C2paIngredient[],
): { scope: FindingScope; aiRelated: boolean; detail: string | null } {
  const aiAction = actions.find((a) => a.aiRelated);
  if (aiAction) {
    return {
      scope: "generation",
      aiRelated: true,
      detail: aiAction.digitalSourceType,
    };
  }
  if (ingredients.some((i) => i.aiRelated)) {
    return { scope: "ingredient", aiRelated: true, detail: null };
  }
  const capture = actions.find((a) => a.digitalSourceType?.includes("digitalCapture"));
  if (capture) {
    return { scope: "capture", aiRelated: false, detail: capture.digitalSourceType };
  }
  if (actions.length > 0) {
    return { scope: "edit", aiRelated: false, detail: actions[0]?.action ?? null };
  }
  return { scope: "unknown", aiRelated: false, detail: null };
}

function baseFindings(report: Omit<C2paReport, "findings">): Finding[] {
  const findings: Finding[] = [];
  const validation: CredentialValidation = deriveValidation(
    report.validationState,
    report.validationCodes,
  );

  findings.push({
    kind: "c2pa",
    technique: "c2pa",
    detection: report.manifestPresent ? "detected" : "not_detected",
    validation: report.manifestPresent ? validation : "not_present",
    scope: "unknown",
    aiRelated: false,
    issuer: report.signature?.issuer ?? null,
    model: null,
    generatedAt: report.signature?.time ?? null,
    fieldPath: null,
    summary: report.manifestPresent
      ? `C2PA manifest present (validation state: ${report.validationState ?? "unknown"}).`
      : "No C2PA manifest present.",
  });

  const { scope, aiRelated } = primaryScope(report.actions, report.ingredients);
  const captureAction = report.actions.find((action) =>
    action.digitalSourceType?.includes("digitalCapture"),
  );

  if (aiRelated) {
    findings.push({
      kind: "c2pa",
      technique: "c2pa.actions",
      detection: "detected",
      validation,
      scope,
      aiRelated: true,
      issuer: report.signature?.issuer ?? null,
      model: null,
      generatedAt: report.signature?.time ?? null,
      fieldPath: "c2pa.actions[].digitalSourceType",
      summary:
        scope === "generation"
          ? "Signed claim records an AI generation source type."
          : "Signed claim uses an AI-related ingredient.",
    });
  }

  if (captureAction) {
    findings.push({
      kind: "c2pa",
      technique: "c2pa.actions",
      detection: "detected",
      validation,
      scope: "capture",
      aiRelated: false,
      issuer: report.signature?.issuer ?? null,
      model: null,
      generatedAt: report.signature?.time ?? null,
      fieldPath: "c2pa.actions[].digitalSourceType",
      summary: "Signed claim records a camera capture source type.",
    });
  } else if (!aiRelated && report.actions.length > 0) {
    findings.push({
      kind: "c2pa",
      technique: "c2pa.actions",
      detection: "detected",
      validation,
      scope,
      aiRelated: false,
      issuer: report.signature?.issuer ?? null,
      model: null,
      generatedAt: report.signature?.time ?? null,
      fieldPath: "c2pa.actions[].action",
      summary: "Signed claim records editing actions without an AI source type.",
    });
  }

  return findings;
}

export type C2paReportOptions = {
  /** The asset references a remote manifest that local mode does not fetch. */
  remoteManifestReferenced?: boolean;
};

export function buildC2paReport(
  store: ManifestStore | null,
  options: C2paReportOptions = {},
): C2paReport {
  if (!store) {
    if (options.remoteManifestReferenced) {
      const remote: Omit<C2paReport, "findings"> = {
        manifestPresent: false,
        activeLabel: null,
        validationState: null,
        validationCodes: { success: [], informational: [], failure: [] },
        signature: null,
        claimGenerator: [],
        actions: [],
        ingredients: [],
        trustSnapshot: TRUST_SNAPSHOT,
        limitations: [
          "A remote C2PA manifest is referenced but was not fetched: local mode never contacts external hosts.",
          "External material that was not fetched makes this credential incomplete, not absent.",
          ...OFFLINE_LIMITATIONS,
        ],
      };
      return {
        ...remote,
        findings: [
          {
            kind: "c2pa",
            technique: "c2pa",
            detection: "inconclusive",
            validation: "incomplete",
            scope: "unknown",
            aiRelated: false,
            issuer: null,
            model: null,
            generatedAt: null,
            fieldPath: null,
            summary: "Remote C2PA manifest referenced but not fetched in local mode.",
          },
        ],
      };
    }

    const empty: Omit<C2paReport, "findings"> = {
      manifestPresent: false,
      activeLabel: null,
      validationState: null,
      validationCodes: { success: [], informational: [], failure: [] },
      signature: null,
      claimGenerator: [],
      actions: [],
      ingredients: [],
      trustSnapshot: TRUST_SNAPSHOT,
      limitations: [...NO_MANIFEST_LIMITATIONS, ...OFFLINE_LIMITATIONS],
    };
    return { ...empty, findings: baseFindings(empty) };
  }

  const manifests = store.manifests ?? {};
  const label = store.active_manifest ?? Object.keys(manifests)[0] ?? null;
  const active = label ? manifests[label] : undefined;

  const results = store.validation_results?.activeManifest;
  const validationCodes = {
    success: readCodes(results?.success),
    informational: readCodes(results?.informational),
    failure: readCodes(results?.failure),
  };
  for (const status of store.validation_status ?? []) {
    const list = status.success === false ? validationCodes.failure : validationCodes.success;
    if (typeof status.code === "string" && status.code.length > 0) list.push(status.code);
  }

  const signature = active?.signature_info
    ? {
        issuer: active.signature_info.issuer ?? null,
        commonName: active.signature_info.common_name ?? null,
        time: active.signature_info.time ?? null,
        alg: active.signature_info.alg ?? null,
      }
    : null;

  const claimGenerator: string[] = [];
  if (active?.claim_generator) claimGenerator.push(active.claim_generator);
  for (const info of active?.claim_generator_info ?? []) {
    if (typeof info.name === "string") {
      claimGenerator.push(info.version ? `${info.name}/${info.version}` : info.name);
    }
  }

  const partial: Omit<C2paReport, "findings"> = {
    manifestPresent: true,
    activeLabel: label,
    validationState: normaliseState(store.validation_state),
    validationCodes,
    signature,
    claimGenerator,
    actions: readActions(store),
    ingredients: readIngredients(store),
    trustSnapshot: TRUST_SNAPSHOT,
    limitations: [...OFFLINE_LIMITATIONS],
  };

  if (partial.validationState === null) {
    partial.limitations = [
      "The SDK reported no overall validation state; treat this credential as incompletely validated.",
      ...partial.limitations,
    ];
  }

  return { ...partial, findings: baseFindings(partial) };
}
