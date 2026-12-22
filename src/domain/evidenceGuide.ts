import type { Finding, FindingScope } from "./analysis";
import { deriveHeadline, type CheckOutcome, type HeadlineKind } from "./headline";

/**
 * A qualitative description of what the available evidence can support.
 *
 * These labels describe the evidence type and validation state. They are not
 * probabilities that an image was made with AI.
 */
export type EvidenceStrength =
  | "strong"
  | "supporting"
  | "limited"
  | "none"
  | "incomplete"
  | "conflicting";

export type EvidenceGuideKind =
  | "trusted-ai"
  | "provider-ai"
  | "unverified-ai"
  | "trusted-credentials"
  | "untrusted-credentials"
  | "invalid-or-incomplete"
  | "incomplete"
  | "no-signals"
  | "conflicting";

export type EvidenceGuide = {
  kind: EvidenceGuideKind;
  strength: EvidenceStrength;
  label: string;
  explanation: string;
  nextStep: string;
};

type GuideCopy = Pick<EvidenceGuide, "strength" | "label" | "nextStep">;

const GUIDE_COPY: Record<EvidenceGuideKind, GuideCopy> = {
  "trusted-ai": {
    strength: "strong",
    label: "Trusted AI provenance",
    nextStep:
      "Review the recorded scope and history; provenance does not verify that the depicted event is true.",
  },
  "provider-ai": {
    strength: "strong",
    label: "Provider AI signal",
    nextStep:
      "Review the provider's result and recorded scope; a provenance signal does not verify that the depicted event is true.",
  },
  "unverified-ai": {
    strength: "limited",
    label: "Unverified AI clue",
    nextStep: "Treat this as a lead and check the original file or a trusted content record.",
  },
  "trusted-credentials": {
    strength: "supporting",
    label: "Verified content record",
    nextStep: "Review the recorded capture or edit history and compare it with the source context.",
  },
  "untrusted-credentials": {
    strength: "limited",
    label: "Signed record, signer unverified",
    nextStep: "Use the record as context only and seek the original file or a recognised signer.",
  },
  "invalid-or-incomplete": {
    strength: "incomplete",
    label: "Could not verify the record",
    nextStep:
      "Check the original file and try again; a failed validation is not the same as a clean result.",
  },
  incomplete: {
    strength: "incomplete",
    label: "Checks incomplete",
    nextStep:
      "Retry with the original image; a failed or unavailable check is not a negative result.",
  },
  "no-signals": {
    strength: "none",
    label: "No supported signal found",
    nextStep:
      "Treat this as unknown, not proof of human authorship. Try the original file or an available provider check when the source matters.",
  },
  conflicting: {
    strength: "conflicting",
    label: "Conflicting signals",
    nextStep: "Review each finding and the image's source before relying on it.",
  },
};

function findingsFrom(outcomes: readonly CheckOutcome[]): Finding[] {
  return outcomes.flatMap((outcome) => (outcome.status === "completed" ? outcome.findings : []));
}

function scopes(
  findings: readonly Finding[],
  predicate: (finding: Finding) => boolean,
): FindingScope[] {
  return [...new Set(findings.filter(predicate).map((finding) => finding.scope))];
}

function scopeExplanation(
  scopesFound: readonly FindingScope[],
  subject: "trusted" | "unverified",
): string {
  const hasGeneration = scopesFound.includes("generation");
  const hasEdit = scopesFound.includes("edit");
  const hasIngredient = scopesFound.includes("ingredient");
  const hasCapture = scopesFound.includes("capture");
  const prefix =
    subject === "trusted"
      ? "A trusted record or provider check"
      : "The file details or signed claim";
  const statements: string[] = [];

  if (hasGeneration) statements.push(`${prefix} says AI was used to generate this image`);
  if (hasEdit) statements.push(`${prefix} says AI changed part of this image`);
  if (hasIngredient) {
    statements.push(
      subject === "trusted"
        ? `${prefix} identifies an AI-generated source ingredient; this does not mean the whole final image was AI-generated`
        : `${prefix} points to an AI-related source ingredient; this does not establish the whole final image's origin`,
    );
  }
  if (hasCapture)
    statements.push(`${prefix} records a camera capture alongside the other findings`);

  if (statements.length === 0) {
    return subject === "trusted"
      ? "A trusted signed record or provider watermark says that AI created or changed part of this image."
      : "The file contains AI-related metadata or a claim from an untrusted signer. These details can be changed or copied.";
  }

  const sentence = `${statements.join("; ")}.`;
  if (subject === "unverified") {
    return `${sentence} These details can be changed or copied.`;
  }
  return `${sentence} This is provenance evidence, not proof that the depicted event is true.`;
}

function providerAiExplanation(findings: readonly Finding[]): string {
  const providerScopes = scopes(
    findings,
    (finding) =>
      finding.kind === "watermark" &&
      finding.aiRelated &&
      finding.detection === "detected" &&
      finding.validation === "not_applicable",
  );
  const knownScope = providerScopes.some((scope) =>
    ["generation", "edit", "ingredient", "capture"].includes(scope),
  );
  if (knownScope) return scopeExplanation(providerScopes, "trusted");
  return "A provider check reported an AI provenance signal, but the result does not identify which part of the image it covers. This is provenance evidence, not proof that the depicted event is true.";
}

function trustedCredentialExplanation(findings: readonly Finding[]): string {
  const credentialScopes = scopes(
    findings,
    (finding) =>
      finding.kind === "c2pa" &&
      finding.detection !== "not_detected" &&
      finding.validation === "trusted" &&
      !finding.aiRelated,
  );

  if (credentialScopes.includes("capture")) {
    return "A trusted signed record supports a camera capture history for this image. It does not establish AI use or that the image is true.";
  }
  if (credentialScopes.includes("edit")) {
    return "A trusted signed record supports an edit history for this image. It does not establish AI use or that the image is true.";
  }
  if (credentialScopes.includes("ingredient")) {
    return "A trusted signed record records a source ingredient. It does not establish the final image's origin or that it is true.";
  }
  return "A signed content record passed integrity and trust checks, but it does not establish AI use or that the image is true.";
}

function explanation(kind: EvidenceGuideKind, findings: readonly Finding[]): string {
  switch (kind) {
    case "trusted-ai":
      return scopeExplanation(
        scopes(
          findings,
          (finding) =>
            finding.aiRelated &&
            finding.detection === "detected" &&
            (finding.validation === "trusted" ||
              (finding.kind === "watermark" && finding.validation === "not_applicable")),
        ),
        "trusted",
      );
    case "provider-ai":
      return providerAiExplanation(findings);
    case "unverified-ai":
      return scopeExplanation(
        scopes(
          findings,
          (finding) =>
            finding.aiRelated &&
            finding.detection === "detected" &&
            finding.validation !== "invalid" &&
            finding.validation !== "incomplete" &&
            finding.validation !== "trusted",
        ),
        "unverified",
      );
    case "trusted-credentials":
      return trustedCredentialExplanation(findings);
    case "untrusted-credentials":
      return "The image has a signed content record, but its signer is outside the current trust policy, so the identity is unconfirmed.";
    case "invalid-or-incomplete":
      return "A content record was present, but validation failed or needed information was missing. This does not establish tampering.";
    case "incomplete":
      return "The checks did not finish, so this scan cannot support a clear conclusion.";
    case "no-signals":
      return "The completed checks found no supported AI provenance or signed content record.";
    case "conflicting":
      return "Different trusted parts of the image history make incompatible claims.";
  }
}

function hasTrustedCredential(findings: readonly Finding[]): boolean {
  return findings.some(
    (finding) =>
      finding.kind === "c2pa" &&
      finding.detection !== "not_detected" &&
      finding.validation === "trusted" &&
      !finding.aiRelated,
  );
}

function hasUntrustedCredential(findings: readonly Finding[]): boolean {
  return findings.some(
    (finding) =>
      finding.kind === "c2pa" &&
      finding.detection !== "not_detected" &&
      finding.validation === "valid_untrusted" &&
      !finding.aiRelated,
  );
}

function hasTrustedAi(findings: readonly Finding[]): boolean {
  return findings.some(
    (finding) =>
      finding.aiRelated && finding.detection === "detected" && finding.validation === "trusted",
  );
}

function hasProviderAi(findings: readonly Finding[]): boolean {
  return findings.some(
    (finding) =>
      finding.kind === "watermark" &&
      finding.aiRelated &&
      finding.detection === "detected" &&
      finding.validation === "not_applicable",
  );
}

function guide(kind: EvidenceGuideKind, findings: readonly Finding[]): EvidenceGuide {
  return { kind, ...GUIDE_COPY[kind], explanation: explanation(kind, findings) };
}

function classify(headline: HeadlineKind, findings: readonly Finding[]): EvidenceGuideKind {
  switch (headline) {
    case "review":
      return "conflicting";
    case "ai-provenance":
      return hasTrustedAi(findings) || !hasProviderAi(findings) ? "trusted-ai" : "provider-ai";
    case "ai-related":
      return "unverified-ai";
    case "credentials":
      return hasUntrustedCredential(findings) && !hasTrustedCredential(findings)
        ? "untrusted-credentials"
        : "trusted-credentials";
    case "unverified-credentials":
      return "invalid-or-incomplete";
    case "incomplete":
      return "incomplete";
    case "no-signals":
      return "no-signals";
  }
}

/**
 * Turns the canonical headline and completed findings into short copy for a
 * result summary. `deriveHeadline` remains the source of truth for precedence.
 */
export function deriveEvidenceGuide(outcomes: readonly CheckOutcome[]): EvidenceGuide {
  const headline = deriveHeadline([...outcomes]);
  const findings = findingsFrom(outcomes);
  if (
    headline.kind === "incomplete" &&
    outcomes.some((outcome) => outcome.status === "running" || outcome.status === "queued")
  ) {
    return {
      kind: "incomplete",
      strength: "incomplete",
      label: "Checks in progress",
      explanation:
        "Some checks are still running. The findings below may change as more evidence arrives.",
      nextStep: "Wait for the remaining checks, or cancel to clear the image.",
    };
  }
  return guide(classify(headline.kind, findings), findings);
}
