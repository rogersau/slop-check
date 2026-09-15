import { useMemo } from "react";
import { TRUST_SNAPSHOT } from "../analysis/trust/snapshot";
import type { Finding } from "../domain/analysis";
import { deriveHeadline, NEGATIVE_CAVEAT, summarizeCoverage } from "../domain/headline";
import { localEvidence } from "../domain/localEvidence";
import { buildSanitisedReport } from "../domain/report";
import type { ScanState } from "../domain/scan";
import "./App.css";

type ResultViewProps = {
  state: ScanState;
  onReset: () => void;
};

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
        {state.previewUrl ? (
          <img src={state.previewUrl} alt="Preview of the checked image" width="160" />
        ) : (
          <p className="preview-skipped">Preview skipped for this image size.</p>
        )}
        <div>
          <p className="source-label">{sourceKindLabel(state.source?.kind)}</p>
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
          <h3>{headline.title}</h3>
          <p>{headline.detail}</p>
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
                <td>{checkerLabel(finding)}</td>
                <td>{finding.technique}</td>
                <td>{finding.detection}</td>
                <td>{finding.validation}</td>
                <td>{finding.scope}</td>
                <td>{finding.summary}</td>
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
              <li key={`done-${label}`}>{label}: completed</li>
            ))}
            {coverage.failed.map((item) => (
              <li key={`fail-${item.label}`}>
                {item.label}: failed ({item.reason})
              </li>
            ))}
            {coverage.unavailable.map((item) => (
              <li key={`unavailable-${item.label}`}>
                {item.label}: unavailable ({item.reason})
              </li>
            ))}
            {coverage.notRun.map((label) => (
              <li key={`notrun-${label}`}>{label}: not run</li>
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
        <button type="button" onClick={onReset}>
          Check another image
        </button>
        {evidence && headline && coverage ? (
          <button type="button" onClick={onDownloadReport}>
            Download report
          </button>
        ) : null}
      </div>
    </article>
  );
}
