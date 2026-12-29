import type { Finding, FindingScope } from "./analysis";
import { deriveHeadline, type CheckOutcome, type HeadlineKind, type VerdictTone } from "./headline";

export type { VerdictTone };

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
  /** True when a signed record is present but its signer is outside the trust list. */
  isUntrustedSigner?: boolean;
  /** Semantic color tone so untrusted/unverified signers style as amber caution, never green. */
  verdictTone?: VerdictTone;
};

type GuideCopy = Pick<
  EvidenceGuide,
  "strength" | "label" | "nextStep" | "isUntrustedSigner" | "verdictTone"
>;

const GUIDE_COPY: Record<EvidenceGuideKind, GuideCopy> = {
  "trusted-ai": {
    strength: "strong",
    label: "Trusted AI provenance",
    nextStep: "Review the recorded scope and history below.",
    isUntrustedSigner: false,
    verdictTone: "ai",
  },
  "provider-ai": {
    strength: "strong",
    label: "Provider AI signal",
    nextStep: "Review the provider finding and scope below.",
    isUntrustedSigner: false,
    verdictTone: "ai",
  },
  "unverified-ai": {
    strength: "limited",
    label: "Unverified AI clue",
    nextStep: "Treat as a lead and check the original file.",
    isUntrustedSigner: false,
    verdictTone: "ai",
  },
  "trusted-credentials": {
    strength: "supporting",
    label: "Verified content record",
    nextStep: "Review the capture or edit history below.",
    isUntrustedSigner: false,
    verdictTone: "verified",
  },
  "untrusted-credentials": {
    strength: "limited",
    label: "Signed record, signer unverified",
    nextStep: "Use as context only; check the original source.",
    isUntrustedSigner: true,
    verdictTone: "caution",
  },
  "invalid-or-incomplete": {
    strength: "incomplete",
    label: "Could not verify the record",
    nextStep: "Retry with the original file.",
    isUntrustedSigner: false,
    verdictTone: "caution",
  },
  incomplete: {
    strength: "incomplete",
    label: "Checks incomplete",
    nextStep: "Retry with the original image.",
    isUntrustedSigner: false,
    verdictTone: "caution",
  },
  "no-signals": {
    strength: "none",
    label: "No supported signal found",
    nextStep:
      "Treat as unknown, not proof of human authorship. Try the pixel or visual scans below.",
    isUntrustedSigner: false,
    verdictTone: "neutral",
  },
  conflicting: {
    strength: "conflicting",
    label: "Conflicting signals",
    nextStep: "Review each finding and check the original source.",
    isUntrustedSigner: false,
    verdictTone: "conflict",
  },
};

export function getEvidenceVerdictTone(evidence: EvidenceGuide): VerdictTone {
  if (evidence.verdictTone) return evidence.verdictTone;
  return GUIDE_COPY[evidence.kind].verdictTone ?? "neutral";
}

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
      ? "A trusted record or watermark notes AI involvement."
      : "Unsigned AI metadata or an untrusted signer (can be changed or copied).";
  }

  const sentence = `${statements.join("; ")}.`;
  if (subject === "unverified") {
    return `${sentence} Can be changed or copied.`;
  }
  return sentence;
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
  return "A provider check reported an AI signal, but does not identify which part it covers.";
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
    return "Trusted camera capture record (does not establish AI use).";
  }
  if (credentialScopes.includes("edit")) {
    return "Trusted edit record (does not establish AI use).";
  }
  if (credentialScopes.includes("ingredient")) {
    return "Trusted source ingredient record (does not establish final origin).";
  }
  return "Signed record passed verification (does not establish AI use).";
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
      return "Signed record found, but the signer is outside the current trust policy.";
    case "invalid-or-incomplete":
      return "Record couldn't be verified (does not establish tampering).";
    case "incomplete":
      return "Checks did not finish.";
    case "no-signals":
      return "No provenance or metadata signals found.";
    case "conflicting":
      return "Trusted records make incompatible claims.";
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
      explanation: "Some checks are still running.",
      nextStep: "Wait for remaining checks, or cancel.",
      isUntrustedSigner: false,
      verdictTone: "caution",
    };
  }
  return guide(classify(headline.kind, findings), findings);
}
