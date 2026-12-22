import type { C2paReport } from "../analysis/c2paReport";
import { deriveCredentialChecks, type CredentialCheckStatus } from "../domain/credentialChecks";

type CredentialChecksProps = {
  report: C2paReport;
};

const STATUS_LABELS: Record<CredentialCheckStatus, string> = {
  passed: "Passed",
  failed: "Failed",
  "not-established": "Not established",
};

export function CredentialChecks({ report }: CredentialChecksProps) {
  const checks = deriveCredentialChecks(report);
  const snapshotDate = report.trustSnapshot.retrievedAt || "Unavailable";

  return (
    <details className="credential-checks">
      <summary>Credential verification</summary>
      <div className="credential-checks-body">
        {report.validationState === "Invalid" ? (
          <p className="credential-check-snapshot">
            This record failed verification overall. Individual checks can still pass.
          </p>
        ) : null}
        <ul className="credential-check-list">
          {checks.map((check) => (
            <li key={check.id} className={`credential-check credential-check-${check.status}`}>
              <div className="credential-check-heading">
                <strong>{check.label}</strong>
                <span aria-label={`${check.label}: ${STATUS_LABELS[check.status]}`}>
                  {STATUS_LABELS[check.status]}
                </span>
              </div>
              <p>{check.explanation}</p>
            </li>
          ))}
        </ul>
        <p className="credential-check-snapshot">
          Local trust policy snapshot: <time>{snapshotDate}</time>
        </p>
      </div>
    </details>
  );
}
