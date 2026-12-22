import type { C2paReport } from "../analysis/c2paReport";

export type CredentialCheckId =
  | "asset-binding"
  | "signature-integrity"
  | "signer-trust"
  | "timestamp";

export type CredentialCheckStatus = "passed" | "failed" | "not-established";

export type CredentialCheck = {
  id: CredentialCheckId;
  label: string;
  status: CredentialCheckStatus;
  explanation: string;
};

const ASSET_BINDING_SUCCESS_CODES = new Set([
  "assertion.bmffHash.match",
  "assertion.boxesHash.match",
  "assertion.collectionHash.match",
  "assertion.dataHash.match",
  "assertion.alternativeContentRepresentation.match",
  "assertion.multiAssetHash.match",
]);

const ASSET_BINDING_FAILURE_CODES = new Set([
  "assertion.bmffHash.malformed",
  "assertion.bmffHash.mismatch",
  "assertion.boxesHash.malformed",
  "assertion.boxesHash.mismatch",
  "assertion.boxesHash.unknownBox",
  "assertion.collectionHash.incorrectFileCount",
  "assertion.collectionHash.invalidURI",
  "assertion.collectionHash.malformed",
  "assertion.collectionHash.mismatch",
  "assertion.dataHash.malformed",
  "assertion.dataHash.mismatch",
  "assertion.dataHash.redacted",
  "assertion.hardBinding.redacted",
  "assertion.alternativeContentRepresentation.malformed",
  "assertion.alternativeContentRepresentation.hashMismatch",
  "assertion.alternativeContentRepresentation.missing",
  "assertion.multiAssetHash.malformed",
  "assertion.multiAssetHash.missingPart",
  "assertion.multiAssetHash.mismatch",
  "assertion.multipleHardBindings",
  "claim.hardBindings.missing",
]);

const SIGNATURE_SUCCESS_CODES = new Set(["claimSignature.validated"]);

const SIGNATURE_FAILURE_CODES = new Set([
  "claimSignature.missing",
  "claimSignature.mismatch",
  "claimSignature.outsideValidity",
]);

const SIGNER_SUCCESS_CODES = new Set(["signingCredential.trusted"]);

const SIGNER_FAILURE_CODES = new Set([
  "signingCredential.invalid",
  "signingCredential.ocsp.revoked",
  "signingCredential.untrusted",
]);

const REFERENCED_ASSERTION_FAILURE_CODES = new Set([
  "assertion.hashedURI.mismatch",
  "assertion.hashedURI.missing",
  "hashedURI.missing",
  "hashedURI.mismatch",
]);

const TIMESTAMP_SUCCESS_CODES = new Set(["timeStamp.trusted", "timeStamp.validated"]);

const TIMESTAMP_FAILURE_CODES = new Set([
  "timeStamp.credentialInvalid",
  "timeStamp.malformed",
  "timeStamp.mismatch",
  "timeStamp.outsideValidity",
  "timeStamp.untrusted",
]);

const SUPPORTED_FAILURE_CODES = new Set([
  ...ASSET_BINDING_FAILURE_CODES,
  ...SIGNATURE_FAILURE_CODES,
  ...SIGNER_FAILURE_CODES,
  ...TIMESTAMP_FAILURE_CODES,
  ...REFERENCED_ASSERTION_FAILURE_CODES,
]);

const BASE_CHECKS: readonly [CredentialCheckId, string][] = [
  ["asset-binding", "Image binding"],
  ["signature-integrity", "Signature"],
  ["signer-trust", "Trusted signer"],
];

function hasAny(codes: readonly string[], allowed: ReadonlySet<string>): boolean {
  return codes.some((code) => allowed.has(code));
}

function hasUnexplainedFailure(report: C2paReport): boolean {
  const failure = report.validationCodes.failure;
  return (
    (report.validationState === "Invalid" && failure.length === 0) ||
    failure.some((code) => !SUPPORTED_FAILURE_CODES.has(code))
  );
}

function makeCheck(
  id: CredentialCheckId,
  label: string,
  status: CredentialCheckStatus,
  explanation: string,
): CredentialCheck {
  return { id, label, status, explanation };
}

function baseChecks(report: C2paReport): CredentialCheck[] {
  const success = report.validationCodes.success;
  const failure = report.validationCodes.failure;
  const hasUsableActiveManifest = report.manifestPresent && report.activeLabel !== null;
  const globallyInvalid = hasUnexplainedFailure(report);

  if (!hasUsableActiveManifest) {
    return BASE_CHECKS.map(([id, label]) =>
      makeCheck(
        id,
        label,
        "not-established",
        "This record did not provide a usable active manifest.",
      ),
    );
  }

  const assetFailed = hasAny(failure, ASSET_BINDING_FAILURE_CODES);
  const assetPassed = hasAny(success, ASSET_BINDING_SUCCESS_CODES);
  const assetStatus: CredentialCheckStatus = assetFailed
    ? "failed"
    : globallyInvalid
      ? "not-established"
      : assetPassed
        ? "passed"
        : "not-established";

  const signatureFailed = hasAny(failure, SIGNATURE_FAILURE_CODES);
  const signaturePassed = hasAny(success, SIGNATURE_SUCCESS_CODES);
  const signatureStatus: CredentialCheckStatus = signatureFailed
    ? "failed"
    : globallyInvalid
      ? "not-established"
      : signaturePassed
        ? "passed"
        : "not-established";

  const signerFailed = hasAny(failure, SIGNER_FAILURE_CODES);
  const signerPassed = hasAny(success, SIGNER_SUCCESS_CODES);
  const signerStatus: CredentialCheckStatus = signerFailed
    ? "failed"
    : globallyInvalid
      ? "not-established"
      : signerPassed
        ? "passed"
        : "not-established";

  return [
    makeCheck(
      "asset-binding",
      "Image binding",
      assetStatus,
      assetStatus === "passed"
        ? "A supported signed binding check passed for this asset."
        : assetStatus === "failed"
          ? "A supported signed binding check failed or was malformed."
          : "No supported asset-binding result was established for this record.",
    ),
    makeCheck(
      "signature-integrity",
      "Signature",
      signatureStatus,
      signatureStatus === "passed"
        ? "The claim signature validated."
        : signatureStatus === "failed"
          ? "The claim signature failed validation or its validity period check."
          : "No supported claim-signature result was established for this record.",
    ),
    makeCheck(
      "signer-trust",
      "Trusted signer",
      signerStatus,
      signerStatus === "passed"
        ? "The signer credential was trusted by the local C2PA trust policy."
        : signerStatus === "failed"
          ? "The signer credential was rejected or was not trusted by the local policy."
          : "The record does not establish a trusted signer.",
    ),
  ];
}

function timestampCheck(report: C2paReport): CredentialCheck | null {
  const codes = [
    ...report.validationCodes.success,
    ...report.validationCodes.informational,
    ...report.validationCodes.failure,
  ];
  const hasTimestampEvidence =
    hasAny(codes, TIMESTAMP_SUCCESS_CODES) || hasAny(codes, TIMESTAMP_FAILURE_CODES);
  if (!hasTimestampEvidence) return null;

  const hasUsableActiveManifest = report.manifestPresent && report.activeLabel !== null;
  const globallyInvalid = hasUnexplainedFailure(report);
  const hasTimestampFailure = hasAny(codes, TIMESTAMP_FAILURE_CODES);
  const timestampValidated = report.validationCodes.success.includes("timeStamp.validated");
  const timestampTrusted = report.validationCodes.success.includes("timeStamp.trusted");
  const status: CredentialCheckStatus =
    !hasUsableActiveManifest || globallyInvalid
      ? hasTimestampFailure
        ? "failed"
        : "not-established"
      : hasTimestampFailure
        ? "failed"
        : timestampValidated && timestampTrusted
          ? "passed"
          : "not-established";

  return makeCheck(
    "timestamp",
    "Timestamp",
    status,
    status === "passed"
      ? "The record includes a validated, trusted timestamp."
      : status === "failed"
        ? "The record's timestamp was malformed, mismatched, outside validity, or untrusted."
        : "Timestamp evidence was present but was not fully established.",
  );
}

export function deriveCredentialChecks(report: C2paReport): CredentialCheck[] {
  const checks = baseChecks(report);
  const timestamp = timestampCheck(report);
  if (timestamp) checks.push(timestamp);
  return checks;
}
