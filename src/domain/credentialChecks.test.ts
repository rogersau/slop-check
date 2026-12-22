import { describe, expect, it } from "vite-plus/test";
import type { C2paReport } from "../analysis/c2paReport";
import { deriveCredentialChecks, type CredentialCheckId } from "./credentialChecks";

const TRUSTED_SUCCESS = [
  "assertion.dataHash.match",
  "claimSignature.validated",
  "signingCredential.trusted",
];

function makeReport(
  options: {
    manifestPresent?: boolean;
    activeLabel?: string | null;
    validationState?: C2paReport["validationState"];
    success?: string[];
    informational?: string[];
    failure?: string[];
  } = {},
): C2paReport {
  return {
    manifestPresent: options.manifestPresent ?? true,
    activeLabel: options.activeLabel === undefined ? "urn:uuid:test" : options.activeLabel,
    validationState: options.validationState === undefined ? "Trusted" : options.validationState,
    validationCodes: {
      success: options.success ?? [],
      informational: options.informational ?? [],
      failure: options.failure ?? [],
    },
    signature: null,
    claimGenerator: [],
    actions: [],
    ingredients: [],
    findings: [],
    trustSnapshot: {
      source: "test",
      retrievedAt: "2026-09-18",
      sha256: "a".repeat(64),
    },
    limitations: [],
  };
}

function check(report: C2paReport, id: CredentialCheckId) {
  return deriveCredentialChecks(report).find((item) => item.id === id);
}

describe("deriveCredentialChecks", () => {
  it("requires the exact validation successes for each passed row", () => {
    const checks = deriveCredentialChecks(makeReport({ success: TRUSTED_SUCCESS }));
    expect(checks).toMatchObject([
      { id: "asset-binding", status: "passed" },
      { id: "signature-integrity", status: "passed" },
      { id: "signer-trust", status: "passed" },
    ]);
    expect(checks.map((item) => item.label)).toEqual([
      "Image binding",
      "Signature",
      "Trusted signer",
    ]);
    expect(checks.every((item) => item.explanation.length > 0)).toBe(true);
  });

  it("does not infer every check from a Trusted state", () => {
    const checks = deriveCredentialChecks(makeReport({ validationState: "Trusted" }));
    expect(checks).toMatchObject([
      { id: "asset-binding", status: "not-established" },
      { id: "signature-integrity", status: "not-established" },
      { id: "signer-trust", status: "not-established" },
    ]);
  });

  it("keeps a partial validation result precise", () => {
    expect(
      check(makeReport({ success: ["assertion.dataHash.match"] }), "asset-binding"),
    ).toMatchObject({
      status: "passed",
    });
    expect(
      check(makeReport({ success: ["assertion.dataHash.match"] }), "signature-integrity"),
    ).toMatchObject({
      status: "not-established",
    });
    expect(
      check(makeReport({ success: ["assertion.dataHash.match"] }), "signer-trust"),
    ).toMatchObject({
      status: "not-established",
    });
  });

  it("does not treat hashed URI references as image binding evidence", () => {
    const matchedReference = deriveCredentialChecks(
      makeReport({ success: ["assertion.hashedURI.match"] }),
    );
    expect(matchedReference.find((item) => item.id === "asset-binding")).toMatchObject({
      status: "not-established",
    });

    const mismatchedReference = deriveCredentialChecks(
      makeReport({
        validationState: "Valid",
        success: ["claimSignature.validated"],
        failure: ["assertion.hashedURI.mismatch"],
      }),
    );
    expect(mismatchedReference.find((item) => item.id === "asset-binding")).toMatchObject({
      status: "not-established",
    });
    expect(mismatchedReference.find((item) => item.id === "signature-integrity")).toMatchObject({
      status: "passed",
    });
  });

  it("reports explicit binding and signer failures without turning other exact results into guesses", () => {
    const report = makeReport({
      validationState: "Valid",
      success: ["claimSignature.validated"],
      failure: ["assertion.dataHash.mismatch", "signingCredential.untrusted"],
    });
    expect(check(report, "asset-binding")).toMatchObject({ status: "failed" });
    expect(check(report, "signature-integrity")).toMatchObject({ status: "passed" });
    expect(check(report, "signer-trust")).toMatchObject({ status: "failed" });
  });

  it("does not pass any row from an invalid store", () => {
    const checks = deriveCredentialChecks(
      makeReport({
        validationState: "Invalid",
        success: TRUSTED_SUCCESS,
      }),
    );
    expect(checks.every((item) => item.status === "not-established")).toBe(true);
  });

  it("keeps an independently validated signature separate from a failed image binding", () => {
    const checks = deriveCredentialChecks(
      makeReport({
        validationState: "Invalid",
        success: ["claimSignature.validated", "signingCredential.trusted"],
        failure: ["assertion.dataHash.mismatch"],
      }),
    );
    expect(checks).toMatchObject([
      { id: "asset-binding", status: "failed" },
      { id: "signature-integrity", status: "passed" },
      { id: "signer-trust", status: "passed" },
    ]);
  });

  it("keeps missing records and active manifests unestablished", () => {
    for (const report of [
      makeReport({
        manifestPresent: false,
        activeLabel: null,
        validationState: null,
        success: TRUSTED_SUCCESS,
      }),
      makeReport({ activeLabel: null, validationState: "Trusted", success: TRUSTED_SUCCESS }),
    ]) {
      expect(
        deriveCredentialChecks(report).every((item) => item.status === "not-established"),
      ).toBe(true);
    }
  });

  it("ignores unknown validation codes", () => {
    const checks = deriveCredentialChecks(makeReport({ success: ["credential.customUnknown"] }));
    expect(checks.every((item) => item.status === "not-established")).toBe(true);
  });

  it("does not pass rows when an unsupported failure could invalidate the store", () => {
    const checks = deriveCredentialChecks(
      makeReport({ success: TRUSTED_SUCCESS, failure: ["credential.customFailure"] }),
    );
    expect(checks.every((item) => item.status === "not-established")).toBe(true);
  });

  it("shows timestamp only when timestamp evidence is present and requires both trusted and validated", () => {
    expect(
      deriveCredentialChecks(
        makeReport({
          success: [...TRUSTED_SUCCESS, "timeStamp.trusted", "timeStamp.validated"],
        }),
      ),
    ).toContainEqual(expect.objectContaining({ id: "timestamp", status: "passed" }));

    expect(deriveCredentialChecks(makeReport({ success: ["timeStamp.validated"] }))).toContainEqual(
      expect.objectContaining({ id: "timestamp", status: "not-established" }),
    );

    expect(
      deriveCredentialChecks(makeReport({ informational: ["timeStamp.mismatch"] })),
    ).toContainEqual(expect.objectContaining({ id: "timestamp", status: "failed" }));

    expect(deriveCredentialChecks(makeReport())).toHaveLength(3);
  });
});
