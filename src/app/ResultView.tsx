import { useMemo } from "react";
import { TRUST_SNAPSHOT } from "../analysis/trust/snapshot";
import type { CredentialValidation, Detection, Finding, FindingScope } from "../domain/analysis";
import {
  deriveHeadline,
  NEGATIVE_CAVEAT,
  summarizeCoverage,
  type HeadlineKind,
} from "../domain/headline";
import { localEvidence } from "../domain/localEvidence";
import { buildSanitisedReport } from "../domain/report";
import type { ScanState } from "../domain/scan";
import {
  AlertIcon,
  CheckIcon,
  DownloadIcon,
  FileIcon,
  InfoIcon,
  QuestionIcon,
  RefreshIcon,
} from "./icons";
import "./App.css";

type ResultViewProps = {
  state: ScanState;
  onReset: () => void;
};

const DETECTION_LABELS: Record<Detection, string> = {
  detected: "Detected",
  not_detected: "Not detected",
  inconclusive: "Inconclusive",
};

const VALIDATION_LABELS: Record<CredentialValidation, string> = {
  trusted: "Trusted",
  valid_untrusted: "Valid · untrusted signer",
  invalid: "Invalid",
  not_present: "Not present",
  incomplete: "Incomplete",
  not_applicable: "Not applicable",
};

const SCOPE_LABELS: Record<FindingScope, string> = {
  generation: "Generation",
  edit: "Edit",
  ingredient: "Ingredient",
  capture: "Capture",
  unknown: "Unknown",
};

function HeadlineIcon({ kind }: { kind: HeadlineKind }) {
  if (kind === "credentials") return <CheckIcon />;
  if (kind === "review") return <QuestionIcon />;
  if (kind === "no-signals" || kind === "incomplete") return <InfoIcon />;
  return <AlertIcon />;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatDimensions(width: number, height: number): string {
  return `${width.toLocaleString()} × ${height.toLocaleString()}`;
}

function sourceKindLabel(kind: string | undefined): string {
  if (kind === "paste") return "Pasted image";
  if (kind === "url") return "Downloaded link";
  return "Selected file";
}

function checkerLabel(finding: Finding): string {
  if (finding.kind === "c2pa") return "Local C2PA";
  if (finding.kind === "metadata") return "Local metadata";
  return finding.kind;
}

export function ResultView({ state, onReset }: ResultViewProps) {
  const { info, localCheck } = state;
  const local = localCheck?.status === "completed" ? localCheck.local : null;
  const evidence = useMemo(() => (local ? localEvidence(local) : null), [local]);

  const headline = useMemo(() => (evidence ? deriveHeadline(evidence.outcomes) : null), [evidence]);
  const coverage = useMemo(
    () => (evidence ? summarizeCoverage(evidence.outcomes) : null),
    [evidence],
  );

  const limitations = useMemo(() => {
    if (!local) return [];
    const list = [
      ...(local.c2paError ? [`Local C2PA check failed: ${local.c2paError}`] : []),
      ...(local.c2pa?.limitations ?? []),
      ...(local.metadataError ? [`Metadata inspection failed: ${local.metadataError}`] : []),
      ...(local.metadata?.limitsHit.map((reason) => `Metadata limit reached: ${reason}`) ?? []),
      ...(local.metadata?.skippedReason
        ? [`Metadata inspection incomplete: ${local.metadata.skippedReason}`]
        : []),
    ];
    return [...new Set(list)];
  }, [local]);

  function onDownloadReport() {
    if (!evidence || !headline || !coverage) return;
    const report = buildSanitisedReport({
      generatedAt: new Date(),
      inputMethod:
        state.source?.kind === "paste" ? "paste" : state.source?.kind === "url" ? "url" : "file",
      image: info
        ? {
            format: info.format,
            mime: info.mime,
            width: info.width,
            height: info.height,
            bytes: info.bytes,
          }
        : null,
      sha256: state.hashSha256,
      headline,
      findings: evidence.findings,
      coverage,
      limitations,
      trustSnapshot: local?.c2pa?.trustSnapshot ?? {
        retrievedAt: TRUST_SNAPSHOT.retrievedAt,
        sha256: TRUST_SNAPSHOT.sha256,
      },
    });
    const blob = new Blob([`${JSON.stringify(report, null, 2)}\n`], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "image-provenance-report.json";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  return (
    <article
      className="result"
      data-scan-id={state.scanId ?? undefined}
      data-outcome={state.status}
    >
      <div className="result-head">
        <div className="preview-frame">
          {state.previewUrl ? (
            <img src={state.previewUrl} alt="Preview of the checked image" width="160" />
          ) : (
            <p className="preview-skipped">Preview skipped for this image size.</p>
          )}
        </div>
        <div className="result-meta">
          <p className="source-label">
            <FileIcon />
            {sourceKindLabel(state.source?.kind)}
          </p>
          {info ? (
            <dl className="image-facts">
              <dt>Format</dt>
              <dd>{info.mime}</dd>
              <dt>Dimensions</dt>
              <dd>{formatDimensions(info.width, info.height)}</dd>
              <dt>Size</dt>
              <dd>{formatBytes(info.bytes)}</dd>
              <dt>Local SHA-256</dt>
              <dd>
                <code>{state.hashSha256 ?? "hashing…"}</code>
              </dd>
            </dl>
          ) : null}
        </div>
      </div>

      {headline ? (
        <div className={`headline headline-${headline.kind}`}>
          <span className="headline-icon" aria-hidden="true">
            <HeadlineIcon kind={headline.kind} />
          </span>
          <div>
            <h3>{headline.title}</h3>
            <p>{headline.detail}</p>
          </div>
        </div>
      ) : null}

      {evidence ? (
        <table className="findings">
          <caption className="visually-hidden">Evidence found by local checks</caption>
          <thead>
            <tr>
              <th scope="col">Checker</th>
              <th scope="col">Technique</th>
              <th scope="col">Result</th>
              <th scope="col">Validation</th>
              <th scope="col">Scope</th>
              <th scope="col">Summary</th>
            </tr>
          </thead>
          <tbody>
            {evidence.findings.map((finding, index) => (
              <tr key={index}>
                <td data-label="Checker">{checkerLabel(finding)}</td>
                <td data-label="Technique">
                  <code>{finding.technique}</code>
                </td>
                <td data-label="Result">
                  <span className={`badge badge-${finding.detection}`}>
                    {DETECTION_LABELS[finding.detection]}
                  </span>
                </td>
                <td data-label="Validation">
                  <span className={`badge badge-${finding.validation}`}>
                    {VALIDATION_LABELS[finding.validation]}
                  </span>
                </td>
                <td data-label="Scope">{SCOPE_LABELS[finding.scope]}</td>
                <td data-label="Summary">{finding.summary}</td>
              </tr>
            ))}
            {evidence.findings.length === 0 ? (
              <tr>
                <td colSpan={6}>No evidence rows were produced by the completed checks.</td>
              </tr>
            ) : null}
          </tbody>
        </table>
      ) : null}

      {coverage ? (
        <section className="coverage" aria-labelledby="coverage-heading">
          <h4 id="coverage-heading">Coverage</h4>
          <ul>
            {coverage.completed.map((label) => (
              <li key={`done-${label}`} className="coverage-completed">
                <span className="coverage-dot" aria-hidden="true" />
                <span>{label}: completed</span>
              </li>
            ))}
            {coverage.failed.map((item) => (
              <li key={`fail-${item.label}`} className="coverage-failed">
                <span className="coverage-dot" aria-hidden="true" />
                <span>
                  {item.label}: failed ({item.reason})
                </span>
              </li>
            ))}
            {coverage.unavailable.map((item) => (
              <li key={`unavailable-${item.label}`} className="coverage-unavailable">
                <span className="coverage-dot" aria-hidden="true" />
                <span>
                  {item.label}: unavailable ({item.reason})
                </span>
              </li>
            ))}
            {coverage.notRun.map((label) => (
              <li key={`notrun-${label}`} className="coverage-notRun">
                <span className="coverage-dot" aria-hidden="true" />
                <span>{label}: not run</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}

      {local || localCheck?.status !== "completed" ? (
        <details className="technical-details">
          <summary>Raw local verification report</summary>
          <pre>
            {JSON.stringify(
              localCheck?.status === "completed"
                ? localCheck.local
                : {
                    status: localCheck?.status,
                    code: localCheck?.code,
                    message: localCheck?.message,
                  },
              null,
              2,
            )}
          </pre>
        </details>
      ) : null}

      <ul className="limitations">
        {limitations.map((limitation, index) => (
          <li key={index}>{limitation}</li>
        ))}
      </ul>

      <p className="caveat">{NEGATIVE_CAVEAT}</p>

      <div className="actions">
        <button type="button" className="button-primary" onClick={onReset}>
          <RefreshIcon />
          Check another image
        </button>
        {evidence && headline && coverage ? (
          <button type="button" onClick={onDownloadReport}>
            <DownloadIcon />
            Download report
          </button>
        ) : null}
      </div>
    </article>
  );
}
