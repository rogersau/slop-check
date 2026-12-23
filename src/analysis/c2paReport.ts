import type { ManifestStore, ValidationStatus } from "@contentauth/c2pa-web";
import type { CredentialValidation, Finding, FindingScope } from "../domain/analysis";
import { TRUST_SNAPSHOT } from "./trust/snapshot";

const AI_GENERATION_SOURCE_TYPE =
  "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia";
const AI_EDIT_SOURCE_TYPES = new Set([
  "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
  "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
]);
const AI_SOURCE_TYPES = new Set([AI_GENERATION_SOURCE_TYPE, ...AI_EDIT_SOURCE_TYPES]);
const CAPTURE_SOURCE_TYPES = new Set([
  "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
  "http://cv.iptc.org/newscodes/digitalsourcetype/computationalCapture",
]);
const EDIT_ACTIONS = new Set([
  "c2pa.opened",
  "c2pa.edited",
  "c2pa.cropped",
  "c2pa.placed",
  "c2pa.removed",
  "c2pa.styled",
  "c2pa.watermarked",
]);
const NON_FATAL_TRUST_FAILURES = new Set(["signingCredential.untrusted"]);
const MAX_INGREDIENT_DEPTH = 8;

export type C2paAction = {
  action: string;
  digitalSourceType: string | null;
  aiRelated: boolean;
  scope: FindingScope;
  sourceFieldPath?: string;
  actionFieldPath?: string;
};

export type C2paIngredient = {
  title: string | null;
  relationship: string | null;
  digitalSourceType: string | null;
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
  "No signed record was found in this image. That doesn't prove it wasn't edited or that it's human-made.",
  "Missing information isn't proof of anything.",
];

const OFFLINE_LIMITATIONS = [
  "This check runs on your device and doesn't download anything from the internet, including online records or certificate updates.",
  "A valid signature shows the record hasn't changed. It doesn't prove who created it.",
];

function readCodes(statuses: ValidationStatus[] | null | undefined): string[] {
  if (!statuses) return [];
  return statuses
    .map((s) => s.code)
    .filter((code): code is string => typeof code === "string" && code.length > 0);
}

function dedupeValidationCodes(
  codes: C2paReport["validationCodes"],
): C2paReport["validationCodes"] {
  return {
    success: [...new Set(codes.success)],
    informational: [...new Set(codes.informational)],
    failure: [...new Set(codes.failure)],
  };
}

function readValidationCodes(store: ManifestStore): C2paReport["validationCodes"] {
  const activeResults = store.validation_results?.activeManifest;
  const validationCodes = {
    success: readCodes(activeResults?.success),
    informational: readCodes(activeResults?.informational),
    failure: readCodes(activeResults?.failure),
  };

  // `validation_results.activeManifest` is scoped to the active manifest.
  // The legacy `validation_status` list is aggregate and may include
  // ingredient failures, so use it only when the scoped result is absent.
  if (activeResults === null || activeResults === undefined) {
    for (const status of store.validation_status ?? []) {
      const list =
        status.success === false
          ? validationCodes.failure
          : status.success === true
            ? validationCodes.success
            : validationCodes.informational;
      if (typeof status.code === "string" && status.code.length > 0) list.push(status.code);
    }
  }

  return dedupeValidationCodes(validationCodes);
}

function normaliseState(state: unknown): C2paReport["validationState"] {
  if (state === "Invalid" || state === "Valid" || state === "Trusted") return state;
  return null;
}

type ManifestMap = NonNullable<ManifestStore["manifests"]>;

function hasOwn(record: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(record, key);
}

function activeManifest(store: ManifestStore): {
  label: string | null;
  manifest: ManifestMap[string] | undefined;
} {
  const manifests = store.manifests;
  const requestedLabel =
    typeof store.active_manifest === "string" && store.active_manifest.length > 0
      ? store.active_manifest
      : null;
  if (!manifests || requestedLabel === null || !hasOwn(manifests, requestedLabel)) {
    return { label: null, manifest: undefined };
  }
  const manifest = manifests[requestedLabel];
  if (!manifest || typeof manifest !== "object") {
    return { label: null, manifest: undefined };
  }
  return { label: requestedLabel, manifest };
}

function actionScope(action: string, digitalSourceType: string | null): FindingScope {
  if (digitalSourceType === AI_GENERATION_SOURCE_TYPE) return "generation";
  if (digitalSourceType !== null && AI_EDIT_SOURCE_TYPES.has(digitalSourceType)) return "edit";
  if (digitalSourceType !== null && CAPTURE_SOURCE_TYPES.has(digitalSourceType)) return "capture";
  if (EDIT_ACTIONS.has(action)) return "edit";
  return "unknown";
}

function readManifestActions(manifest: ManifestMap[string] | undefined): C2paAction[] {
  const assertions = manifest?.assertions ?? [];
  const actions: C2paAction[] = [];

  for (const assertion of assertions) {
    if (assertion.label !== "c2pa.actions" && assertion.label !== "c2pa.actions.v2") continue;
    const data = assertion.data as { actions?: unknown; templates?: unknown } | null;
    if (!data || !Array.isArray(data.actions)) continue;
    // C2PA v2 applies wildcard templates first, then matching templates in
    // declaration order, then explicit action fields. Only read the one
    // supported source-type field; descriptions and software names are not AI signals.
    const templates =
      assertion.label === "c2pa.actions.v2" && Array.isArray(data.templates) ? data.templates : [];
    const sourceDefaults = new Map<string, { value: unknown; path: string }>();
    for (const [templateIndex, template] of templates.entries()) {
      if (typeof template !== "object" || template === null) continue;
      const fields = template as { action?: unknown; digitalSourceType?: unknown };
      if (typeof fields.action === "string" && hasOwn(fields, "digitalSourceType")) {
        sourceDefaults.set(fields.action, {
          value: fields.digitalSourceType,
          path: `${assertion.label}.templates[${templateIndex}].digitalSourceType`,
        });
      }
    }
    for (const [actionIndex, raw] of data.actions.entries()) {
      if (typeof raw !== "object" || raw === null) continue;
      const entry = raw as { action?: unknown; digitalSourceType?: unknown };
      const action = typeof entry.action === "string" ? entry.action : "";
      if (!action) continue;
      let sourceValue: unknown;
      let sourceFieldPath: string | undefined;
      const defaultSource = sourceDefaults.get(action) ?? sourceDefaults.get("*");
      if (defaultSource) {
        sourceValue = defaultSource.value;
        sourceFieldPath = defaultSource.path;
      }
      if (hasOwn(entry, "digitalSourceType")) {
        sourceValue = entry.digitalSourceType;
        sourceFieldPath = `${assertion.label}.actions[${actionIndex}].digitalSourceType`;
      }
      const sourceType = typeof sourceValue === "string" ? sourceValue : null;
      const scope = actionScope(action, sourceType);
      actions.push({
        action,
        digitalSourceType: sourceType,
        aiRelated:
          scope === "generation" || scope === "edit"
            ? sourceType !== null && AI_SOURCE_TYPES.has(sourceType)
            : false,
        scope,
        sourceFieldPath,
        actionFieldPath: `${assertion.label}.actions[${actionIndex}].action`,
      });
    }
  }

  return actions;
}

function readActions(store: ManifestStore): C2paAction[] {
  const { manifest: active } = activeManifest(store);
  return readManifestActions(active);
}

type IngredientFindingEntry = {
  fieldPath: string;
  summary: string;
};

type IngredientInspection = {
  ingredients: C2paIngredient[];
  ingredientFindings: IngredientFindingEntry[];
  ingredientHistoryIsPartial: boolean;
};

function ingredientManifestLabel(ingredient: unknown): string | null {
  if (typeof ingredient !== "object" || ingredient === null) return null;
  const value = ingredient as {
    active_manifest?: unknown;
    activeManifest?: unknown;
  };
  const raw = value.active_manifest ?? value.activeManifest;
  return typeof raw === "string" && raw.length > 0 ? raw : null;
}

function hasOpaqueHistoryReference(ingredient: unknown): boolean {
  if (typeof ingredient !== "object" || ingredient === null) return false;
  const value = ingredient as {
    manifest_data?: unknown;
    manifestData?: unknown;
    c2pa_manifest?: unknown;
    c2paManifest?: unknown;
    validation_results?: unknown;
    validationResults?: unknown;
  };
  return [
    value.manifest_data,
    value.manifestData,
    value.c2pa_manifest,
    value.c2paManifest,
    value.validation_results,
    value.validationResults,
  ].some((reference) => reference !== null && reference !== undefined);
}

function lookupLocalManifest(
  manifests: ManifestStore["manifests"],
  label: string,
): ManifestMap[string] | undefined {
  if (!manifests || !hasOwn(manifests, label)) return undefined;
  const manifest = manifests[label];
  return manifest && typeof manifest === "object" ? manifest : undefined;
}

function inspectIngredients(store: ManifestStore): IngredientInspection {
  const { label: activeLabel, manifest: active } = activeManifest(store);
  const rawIngredients = active?.ingredients ?? [];
  const manifests = store.manifests;
  const ingredients: C2paIngredient[] = [];
  const ingredientFindings: IngredientFindingEntry[] = [];
  let ingredientHistoryIsPartial = false;

  for (const [ingredientIndex, ingredient] of rawIngredients.entries()) {
    const refLabel = ingredientManifestLabel(ingredient);

    if (refLabel !== null) {
      const localTarget = lookupLocalManifest(manifests, refLabel);
      if (!localTarget) {
        ingredientHistoryIsPartial = true;
        ingredients.push({
          title: ingredient.title ?? null,
          relationship: ingredient.relationship ?? null,
          digitalSourceType: null,
          aiRelated: false,
        });
        continue;
      }

      // Traverse locally embedded ancestor manifests offline (cycle-guarded, bounded depth).
      const visited = new Set<string>();
      if (activeLabel !== null) visited.add(activeLabel);
      let firstAiSourceType: string | null = null;
      const seenPaths = new Set<string>();

      const walk = (manifestLabel: string, depth: number): void => {
        if (depth > MAX_INGREDIENT_DEPTH || visited.has(manifestLabel)) return;
        const ancestor = lookupLocalManifest(manifests, manifestLabel);
        if (!ancestor) {
          ingredientHistoryIsPartial = true;
          return;
        }
        visited.add(manifestLabel);

        const ancestorActions = readManifestActions(ancestor);
        for (const [actionIndex, action] of ancestorActions.entries()) {
          if (!action.aiRelated || action.digitalSourceType === null) continue;
          if (firstAiSourceType === null) {
            firstAiSourceType = action.digitalSourceType;
          }
          const fieldPath = `c2pa.ingredients[${ingredientIndex}]->manifest.actions[${actionIndex}].digitalSourceType`;
          if (!seenPaths.has(fieldPath)) {
            seenPaths.add(fieldPath);
            ingredientFindings.push({
              fieldPath,
              summary:
                action.scope === "generation"
                  ? "An embedded source ingredient's signed record declares AI generation; that does not establish the whole image was AI-generated."
                  : "An embedded source ingredient's signed record declares AI-assisted editing; that does not establish the whole image was AI-generated.",
            });
          }
        }

        if (depth >= MAX_INGREDIENT_DEPTH) return;
        for (const childIngredient of ancestor.ingredients ?? []) {
          const childLabel = ingredientManifestLabel(childIngredient);
          if (childLabel !== null) {
            if (lookupLocalManifest(manifests, childLabel)) {
              walk(childLabel, depth + 1);
            } else {
              ingredientHistoryIsPartial = true;
            }
          } else if (hasOpaqueHistoryReference(childIngredient)) {
            ingredientHistoryIsPartial = true;
          }
        }
      };

      walk(refLabel, 1);

      ingredients.push({
        title: ingredient.title ?? null,
        relationship: ingredient.relationship ?? null,
        digitalSourceType: firstAiSourceType,
        aiRelated: firstAiSourceType !== null,
      });
      continue;
    }

    if (hasOpaqueHistoryReference(ingredient)) {
      ingredientHistoryIsPartial = true;
      ingredients.push({
        title: ingredient.title ?? null,
        relationship: ingredient.relationship ?? null,
        digitalSourceType: null,
        aiRelated: false,
      });
      continue;
    }

    const rawSourceType = (ingredient as { digitalSourceType?: unknown }).digitalSourceType;
    const digitalSourceType = typeof rawSourceType === "string" ? rawSourceType : null;
    const aiRelated = digitalSourceType !== null && AI_SOURCE_TYPES.has(digitalSourceType);
    ingredients.push({
      title: ingredient.title ?? null,
      relationship: ingredient.relationship ?? null,
      digitalSourceType,
      aiRelated,
    });
    if (aiRelated) {
      ingredientFindings.push({
        fieldPath: `c2pa.ingredients[${ingredientIndex}].digitalSourceType`,
        summary:
          "The signed record identifies an AI-related source ingredient; that does not establish the whole image was AI-generated.",
      });
    }
  }

  return { ingredients, ingredientFindings, ingredientHistoryIsPartial };
}

function deriveValidation(
  state: C2paReport["validationState"],
  codes: C2paReport["validationCodes"],
): CredentialValidation {
  const hardFailures = codes.failure.filter((code) => !NON_FATAL_TRUST_FAILURES.has(code));
  if (hardFailures.length > 0 || state === "Invalid") return "invalid";
  const incomplete = [...codes.success, ...codes.informational, ...codes.failure].some((code) =>
    /remote|external|incomplete|missing|unknown/i.test(code),
  );
  if (incomplete) return "incomplete";
  if (state === "Trusted") {
    return codes.failure.some((code) => NON_FATAL_TRUST_FAILURES.has(code))
      ? "valid_untrusted"
      : "trusted";
  }
  if (state === "Valid") return "valid_untrusted";
  if (codes.failure.some((code) => NON_FATAL_TRUST_FAILURES.has(code))) return "incomplete";
  if (codes.failure.length > 0) return "invalid";
  return "incomplete";
}

function effectiveValidationState(
  state: C2paReport["validationState"],
  activeManifestAvailable: boolean,
  codes: C2paReport["validationCodes"],
): C2paReport["validationState"] {
  if (!activeManifestAvailable) return null;
  switch (deriveValidation(state, codes)) {
    case "trusted":
      return "Trusted";
    case "valid_untrusted":
      return "Valid";
    case "invalid":
      return "Invalid";
    default:
      return null;
  }
}

function baseFindings(
  report: Omit<C2paReport, "findings">,
  ingredientFindings: IngredientFindingEntry[] = [],
): Finding[] {
  const findings: Finding[] = [];
  const validation: CredentialValidation = !report.manifestPresent
    ? "not_present"
    : report.activeLabel === null
      ? "incomplete"
      : deriveValidation(report.validationState, report.validationCodes);

  const manifestSummary = (() => {
    if (!report.manifestPresent) return "No signed digital record was found in this image.";
    if (report.activeLabel === null)
      return "A signed record was found, but its active manifest could not be identified.";
    if (validation === "trusted")
      return "This image has a signed digital record, and it checks out.";
    if (validation === "valid_untrusted")
      return "This image has a signed digital record, but the signer isn't confirmed.";
    if (validation === "invalid")
      return "This image has a signed digital record, but it failed verification.";
    return "This image has a signed digital record, but it couldn't be fully checked.";
  })();

  findings.push({
    kind: "c2pa",
    technique: "c2pa",
    detection: !report.manifestPresent
      ? "not_detected"
      : report.activeLabel === null
        ? "inconclusive"
        : "detected",
    validation,
    scope: "unknown",
    aiRelated: false,
    issuer: report.signature?.issuer ?? null,
    model: null,
    generatedAt: null,
    fieldPath: null,
    summary: manifestSummary,
  });

  for (const [index, action] of report.actions.entries()) {
    if (action.aiRelated) {
      const scope =
        action.scope === "generation" || action.scope === "edit" ? action.scope : "unknown";
      findings.push({
        kind: "c2pa",
        technique: "c2pa.actions",
        detection: "detected",
        validation,
        scope,
        aiRelated: true,
        issuer: report.signature?.issuer ?? null,
        model: null,
        generatedAt: null,
        fieldPath: action.sourceFieldPath ?? `c2pa.actions[${index}].digitalSourceType`,
        summary:
          scope === "generation"
            ? "The signed record says AI was used to create this image."
            : "The signed record says AI changed part of this image.",
      });
      continue;
    }

    if (action.scope === "capture") {
      findings.push({
        kind: "c2pa",
        technique: "c2pa.actions",
        detection: "detected",
        validation,
        scope: "capture",
        aiRelated: false,
        issuer: report.signature?.issuer ?? null,
        model: null,
        generatedAt: null,
        fieldPath: action.sourceFieldPath ?? `c2pa.actions[${index}].digitalSourceType`,
        summary: "The signed record says this image came from a capture device.",
      });
      continue;
    }

    if (action.scope === "edit") {
      findings.push({
        kind: "c2pa",
        technique: "c2pa.actions",
        detection: "detected",
        validation,
        scope: "edit",
        aiRelated: false,
        issuer: report.signature?.issuer ?? null,
        model: null,
        generatedAt: null,
        fieldPath: action.digitalSourceType
          ? (action.sourceFieldPath ?? `c2pa.actions[${index}].digitalSourceType`)
          : (action.actionFieldPath ?? `c2pa.actions[${index}].action`),
        summary: "The signed record shows an edit, but doesn't mention AI.",
      });
    }
  }

  for (const item of ingredientFindings) {
    findings.push({
      kind: "c2pa",
      technique: "c2pa.ingredients",
      detection: "detected",
      validation,
      scope: "ingredient",
      aiRelated: true,
      issuer: report.signature?.issuer ?? null,
      model: null,
      generatedAt: null,
      fieldPath: item.fieldPath,
      summary: item.summary,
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
          "This image points to an online record. Local checks don't download anything from the internet, so that record wasn't read.",
          "Because the record wasn't read, we can't say the image has no history — only that we couldn't check it.",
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
            summary:
              "This image points to an online record that wasn't downloaded, so its history couldn't be checked.",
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

  const { label, manifest: active } = activeManifest(store);

  const validationCodes = readValidationCodes(store);

  const validationState = effectiveValidationState(
    normaliseState(store.validation_state),
    active !== undefined,
    validationCodes,
  );
  const { ingredients, ingredientFindings, ingredientHistoryIsPartial } = inspectIngredients(store);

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
    validationState,
    validationCodes,
    signature,
    claimGenerator,
    actions: readActions(store),
    ingredients,
    trustSnapshot: TRUST_SNAPSHOT,
    limitations: [...OFFLINE_LIMITATIONS],
  };

  if (label === null) {
    partial.limitations = [
      "The local SDK returned a manifest store without a usable active manifest, so its history could not be interpreted.",
      ...partial.limitations,
    ];
  } else if (partial.validationState === null) {
    partial.limitations = [
      "The checker couldn't confirm whether this image's record is valid, so treat it as unchecked.",
      ...partial.limitations,
    ];
  }
  if (ingredientHistoryIsPartial) {
    partial.limitations = [
      "Some ingredient history was referenced but was not expanded or fetched by this local check.",
      ...partial.limitations,
    ];
  }
  if (
    normaliseState(store.validation_state) === "Trusted" &&
    partial.validationState !== "Trusted"
  ) {
    partial.limitations = [
      "The SDK reported a trust state, but other validation information prevented treating this record as trusted.",
      ...partial.limitations,
    ];
  }

  return { ...partial, findings: baseFindings(partial, ingredientFindings) };
}
