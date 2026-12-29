import { useEffect, useId, useMemo, useRef, useState, type SyntheticEvent } from "react";
import {
  extractPrintableStrings,
  formatOffsetHex,
  inspectContainerStructure,
  type ContainerFormat,
  type ContainerStructureReport,
  type PrintableStringsReport,
} from "../analysis/containerInspector";
import { AlertIcon, EyeIcon, FileIcon, LockIcon } from "./icons";
import "./ContainerExplorer.css";

export type ContainerExplorerProps = {
  /** Original immutable image Blob (read-only; NEVER mutated). */
  blob: Blob | null;
};

type StructureUiState = {
  forBlob: Blob | null;
  status: "idle" | "loading" | "ready" | "error";
  report: ContainerStructureReport | null;
  error: string | null;
};

type StringsUiState = {
  forBlob: Blob | null;
  status: "idle" | "scanning" | "ready" | "error";
  visible: boolean;
  report: PrintableStringsReport | null;
  error: string | null;
};

type QueryUiState = {
  forBlob: Blob | null;
  value: string;
};

const FORMAT_LABELS: Record<ContainerFormat, string> = {
  jpeg: "JPEG",
  png: "PNG",
  webp: "WebP",
  avif: "AVIF",
  unknown: "Unknown",
};

const UNIT_LABELS: Record<ContainerFormat, [string, string]> = {
  jpeg: ["segment", "segments"],
  png: ["chunk", "chunks"],
  webp: ["chunk", "chunks"],
  avif: ["box", "boxes"],
  unknown: ["entry", "entries"],
};

function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function depthClassName(depth: number): string {
  if (depth <= 0) return "container-depth-0";
  if (depth === 1) return "container-depth-1";
  if (depth === 2) return "container-depth-2";
  return "container-depth-3";
}

export function ContainerExplorer({ blob }: ContainerExplorerProps) {
  const detailsRef = useRef<HTMLDetailsElement>(null);
  const structureRunRef = useRef(0);
  const stringsRunRef = useRef(0);
  const searchInputId = useId();
  const stringsHeadingId = useId();

  const [structureState, setStructureState] = useState<StructureUiState>({
    forBlob: blob,
    status: "idle",
    report: null,
    error: null,
  });

  const [stringsState, setStringsState] = useState<StringsUiState>({
    forBlob: blob,
    status: "idle",
    visible: false,
    report: null,
    error: null,
  });

  const [queryState, setQueryState] = useState<QueryUiState>({
    forBlob: blob,
    value: "",
  });

  // Reset the native <details> disclosure and cancel stale async reads whenever the image changes.
  useEffect(() => {
    structureRunRef.current += 1;
    stringsRunRef.current += 1;
    if (detailsRef.current) {
      detailsRef.current.open = false;
    }
  }, [blob]);

  const activeStructure: StructureUiState =
    structureState.forBlob === blob
      ? structureState
      : { forBlob: blob, status: "idle", report: null, error: null };

  const activeStrings: StringsUiState =
    stringsState.forBlob === blob
      ? stringsState
      : { forBlob: blob, status: "idle", visible: false, report: null, error: null };

  const query = queryState.forBlob === blob ? queryState.value : "";

  const filteredStrings = useMemo(() => {
    const items = activeStrings.report?.items ?? [];
    const needle = query.trim().toLowerCase();
    if (needle.length === 0) return items;
    return items.filter(
      (item) =>
        item.text.toLowerCase().includes(needle) ||
        item.offsetHex.toLowerCase().includes(needle) ||
        item.encoding.toLowerCase().includes(needle),
    );
  }, [activeStrings.report, query]);

  if (!blob) {
    return null;
  }

  async function runStructureInspection(targetBlob: Blob): Promise<void> {
    const runId = ++structureRunRef.current;
    setStructureState({
      forBlob: targetBlob,
      status: "loading",
      report: null,
      error: null,
    });
    try {
      const buffer = await targetBlob.arrayBuffer();
      if (runId !== structureRunRef.current) return;
      const report = inspectContainerStructure(buffer);
      setStructureState({
        forBlob: targetBlob,
        status: "ready",
        report,
        error: null,
      });
    } catch {
      if (runId !== structureRunRef.current) return;
      setStructureState({
        forBlob: targetBlob,
        status: "error",
        report: null,
        error: "Could not read container structure from the local image bytes.",
      });
    }
  }

  function handleToggle(event: SyntheticEvent<HTMLDetailsElement>): void {
    const isOpen = event.currentTarget.open;
    if (!isOpen || !blob) return;
    if (activeStructure.status === "idle") {
      void runStructureInspection(blob);
    }
  }

  async function handleScanStrings(): Promise<void> {
    if (!blob) return;
    if (activeStrings.status === "ready" && activeStrings.report) {
      setStringsState({
        ...activeStrings,
        forBlob: blob,
        visible: !activeStrings.visible,
      });
      return;
    }

    const targetBlob = blob;
    const runId = ++stringsRunRef.current;
    setStringsState({
      forBlob: targetBlob,
      status: "scanning",
      visible: true,
      report: null,
      error: null,
    });

    try {
      const buffer = await targetBlob.arrayBuffer();
      if (runId !== stringsRunRef.current) return;
      const report = extractPrintableStrings(buffer);
      setStringsState({
        forBlob: targetBlob,
        status: "ready",
        visible: true,
        report,
        error: null,
      });
    } catch {
      if (runId !== stringsRunRef.current) return;
      setStringsState({
        forBlob: targetBlob,
        status: "error",
        visible: true,
        report: null,
        error: "Could not scan printable strings from the local image bytes.",
      });
    }
  }

  const structureReport = activeStructure.report;
  const stringsReport = activeStrings.report;
  const unitLabels = structureReport ? UNIT_LABELS[structureReport.format] : UNIT_LABELS.unknown;
  const liveStatus =
    activeStructure.status === "loading"
      ? "Inspecting container structure locally."
      : activeStrings.status === "scanning"
        ? "Scanning printable strings locally."
        : activeStrings.status === "ready" && activeStrings.visible && stringsReport
          ? `Found ${stringsReport.items.length} printable strings. Showing ${filteredStrings.length}.`
          : "";

  return (
    <details ref={detailsRef} className="container-explorer" onToggle={handleToggle}>
      <summary className="container-explorer-summary">
        <span className="container-explorer-summary-label">File structure &amp; strings</span>
        {structureReport ? (
          <span className="container-explorer-summary-badges">
            <span className="container-pill">{FORMAT_LABELS[structureReport.format]}</span>
            {structureReport.trailingBytes > 0 ? (
              <span className="container-pill container-pill-caution">
                +{formatByteSize(structureReport.trailingBytes)} trailing
              </span>
            ) : null}
          </span>
        ) : null}
      </summary>

      <div className="container-explorer-body">
        <p className="visually-hidden" aria-live="polite">
          {liveStatus}
        </p>

        {activeStructure.status === "loading" ? (
          <p className="container-status-note">Reading container segments locally…</p>
        ) : null}

        {activeStructure.status === "error" && activeStructure.error ? (
          <p className="container-error-note" role="alert">
            {activeStructure.error}
          </p>
        ) : null}

        {structureReport ? (
          <>
            <div className="container-overview-bar">
              <span className="container-pill">
                <FileIcon className="container-inline-icon" />
                {FORMAT_LABELS[structureReport.format]} container
              </span>
              <span className="container-pill">
                {formatByteSize(structureReport.totalBytes)} (
                {structureReport.totalBytes.toLocaleString()} B)
              </span>
              <span className="container-pill">
                {structureReport.segments.length}{" "}
                {structureReport.segments.length === 1 ? unitLabels[0] : unitLabels[1]}
                {structureReport.truncated ? " (capped)" : ""}
              </span>
            </div>

            {structureReport.trailingBytes > 0 ? (
              <div
                className="container-trailing-callout"
                role="note"
                aria-label="Trailing bytes warning"
              >
                <div className="container-trailing-head">
                  <AlertIcon className="container-trailing-icon" />
                  <p className="container-trailing-title">
                    {structureReport.trailingBytes.toLocaleString()} trailing{" "}
                    {structureReport.trailingBytes === 1 ? "byte" : "bytes"} found after
                    end-of-image marker — unusual appended data, may indicate embedded files or
                    steganography (clue, not proof)
                  </p>
                </div>
                <div className="container-trailing-meta">
                  {structureReport.trailingOffset !== null ? (
                    <span>
                      Starts at <code>{formatOffsetHex(structureReport.trailingOffset)}</code>
                    </span>
                  ) : null}
                  {structureReport.trailingPreviewSignature ? (
                    <span>
                      Signature hint: <strong>{structureReport.trailingPreviewSignature}</strong>
                    </span>
                  ) : null}
                </div>
              </div>
            ) : null}

            {structureReport.notes.length > 0 ? (
              <ul className="container-notes-list">
                {structureReport.notes.map((note, idx) => (
                  <li key={idx}>{note}</li>
                ))}
              </ul>
            ) : null}

            {structureReport.segments.length > 0 ? (
              <div className="container-table-wrap">
                <table className="container-table">
                  <thead>
                    <tr>
                      <th scope="col" className="container-col-offset">
                        Offset
                      </th>
                      <th scope="col" className="container-col-type">
                        Type
                      </th>
                      <th scope="col" className="container-col-size">
                        Size
                      </th>
                      <th scope="col" className="container-col-role">
                        Role
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {structureReport.segments.map((seg, index) => (
                      <tr key={`${seg.offset}-${seg.type}-${index}`} data-kind={seg.kind}>
                        <td className="container-cell-offset" data-label="Offset">
                          <code className="container-offset-code">{seg.offsetHex}</code>
                        </td>
                        <th scope="row" className="container-cell-type" data-label="Type">
                          <span className={`container-type-wrap ${depthClassName(seg.depth)}`}>
                            {seg.depth > 0 ? (
                              <span className="container-depth-glyph" aria-hidden="true">
                                ↳
                              </span>
                            ) : null}
                            <code className="container-type-code">{seg.type}</code>
                            {seg.subtype ? (
                              <span className="container-subtype-badge" data-kind={seg.kind}>
                                {seg.subtype}
                              </span>
                            ) : null}
                          </span>
                        </th>
                        <td
                          className="container-cell-size"
                          data-label="Size"
                          title={`${seg.size.toLocaleString()} bytes`}
                        >
                          <span className="container-size-value">{formatByteSize(seg.size)}</span>
                        </td>
                        <td className="container-cell-role" data-label="Role">
                          {seg.role}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="container-empty-note">
                No recognized JPEG, PNG, WebP, or AVIF container segments were parsed.
              </p>
            )}

            {structureReport.truncated ? (
              <p className="container-truncated-note">
                Segment display capped to keep inspection fast; trailing-byte checks still scanned
                ahead to the end-of-image marker.
              </p>
            ) : null}
          </>
        ) : null}

        <section className="container-strings-section" aria-labelledby={stringsHeadingId}>
          <div className="container-strings-head">
            <h4 id={stringsHeadingId} className="container-strings-title">
              Printable strings (opt-in)
            </h4>
            <p className="container-privacy-note">
              <LockIcon className="container-inline-icon" />
              <span>
                May reveal hidden comments, filenames, or prompts embedded inside the file. Never
                included in exported reports.
              </span>
            </p>
          </div>

          <div className="container-strings-actions">
            <button
              type="button"
              className="button container-scan-btn"
              onClick={() => void handleScanStrings()}
              disabled={activeStrings.status === "scanning"}
            >
              <EyeIcon />
              {activeStrings.status === "scanning"
                ? "Scanning printable strings…"
                : activeStrings.status === "ready" && activeStrings.visible
                  ? "Hide printable strings"
                  : activeStrings.status === "ready"
                    ? "Show printable strings"
                    : "Scan printable strings (local only)"}
            </button>
          </div>

          {activeStrings.status === "error" && activeStrings.error ? (
            <p className="container-error-note" role="alert">
              {activeStrings.error}
            </p>
          ) : null}

          {activeStrings.status === "ready" && activeStrings.visible && stringsReport ? (
            <div className="container-strings-results">
              <div className="container-strings-meta">
                <span>
                  {stringsReport.items.length}{" "}
                  {stringsReport.items.length === 1 ? "string" : "strings"} found across{" "}
                  {formatByteSize(stringsReport.totalScannedBytes)} scanned
                  {stringsReport.truncated ? " (bounded cap reached)" : ""}
                </span>
              </div>

              {stringsReport.items.length > 0 ? (
                <>
                  <div className="container-strings-filter-row">
                    <label htmlFor={searchInputId} className="visually-hidden">
                      Filter printable strings
                    </label>
                    <input
                      id={searchInputId}
                      type="search"
                      className="container-strings-input"
                      value={query}
                      onChange={(e) => setQueryState({ forBlob: blob, value: e.target.value })}
                      placeholder="Filter strings by text or hex offset…"
                      autoComplete="off"
                      spellCheck={false}
                    />
                    {query.length > 0 ? (
                      <button
                        type="button"
                        className="button container-clear-btn"
                        onClick={() => setQueryState({ forBlob: blob, value: "" })}
                      >
                        Clear
                      </button>
                    ) : null}
                  </div>

                  {filteredStrings.length > 0 ? (
                    <ol className="container-strings-list">
                      {filteredStrings.map((item, idx) => (
                        <li
                          key={`${item.offset}-${item.encoding}-${idx}`}
                          className="container-string-item"
                        >
                          <div className="container-string-item-meta">
                            <span className="container-offset-badge">{item.offsetHex}</span>
                            {item.encoding !== "ascii" ? (
                              <span className="container-encoding-badge">
                                {item.encoding.toUpperCase()}
                              </span>
                            ) : null}
                            <span className="container-length-badge">{item.length} chars</span>
                          </div>
                          <pre className="container-string-pre">{item.text}</pre>
                        </li>
                      ))}
                    </ol>
                  ) : (
                    <div className="container-empty-filter">
                      <span>No extracted strings match &ldquo;{query.trim()}&rdquo;.</span>
                      <button
                        type="button"
                        className="button container-clear-btn"
                        onClick={() => setQueryState({ forBlob: blob, value: "" })}
                      >
                        Clear filter
                      </button>
                    </div>
                  )}
                </>
              ) : (
                <p className="container-empty-note">
                  No printable strings of 6 or more characters were found in the scanned bytes.
                </p>
              )}
            </div>
          ) : null}
        </section>
      </div>
    </details>
  );
}
