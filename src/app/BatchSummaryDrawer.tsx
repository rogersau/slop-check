import { useMemo, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import {
  BATCH_PRIVACY_NOTICE,
  buildBatchExportSummary,
  compareItemToBatchInput,
  downloadBatchCsv,
  downloadBatchJson,
  queueItemToBatchInput,
  type BatchVerdictOverride,
} from "../domain/batchExport";
import type { CompareItem, CompareLayerSummariesMap } from "../domain/compare";
import { DownloadIcon } from "./icons";
import "./BatchSummaryDrawer.css";

export type BatchSummaryQueueItem = {
  id: string;
  name: string;
  thumbUrl: string | null;
  status: "checking" | "done" | "error";
  kind?: CompareItem["headline"]["kind"];
  title?: string;
};

export type BatchSummaryDrawerProps = {
  id?: string;
  items: BatchSummaryQueueItem[];
  compareItems?: CompareItem[];
  layerSummaries?: CompareLayerSummariesMap;
  verdictOverrides?: Record<string, BatchVerdictOverride | undefined>;
  activeId?: string | null;
  onSelect?: (id: string) => void;
  onClose: () => void;
};

function fmtCompactBytes(bytes: number | null): string {
  if (bytes === null) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function BatchSummaryDrawer({
  id,
  items,
  compareItems,
  layerSummaries,
  verdictOverrides,
  activeId,
  onSelect,
  onClose,
}: BatchSummaryDrawerProps) {
  const [exportNotice, setExportNotice] = useState<string | null>(null);

  const compareById = useMemo(() => {
    const map = new Map<string, CompareItem>();
    for (const item of compareItems ?? []) {
      map.set(item.id, item);
    }
    return map;
  }, [compareItems]);

  const batchSummary = useMemo(() => {
    const inputs = items.map((item, idx) => {
      const oneBased = idx + 1;
      const override = verdictOverrides?.[item.id] ?? null;
      const rich = compareById.get(item.id);
      if (rich) {
        return compareItemToBatchInput(rich, oneBased, layerSummaries?.[item.id] ?? null, override);
      }
      return queueItemToBatchInput(item, oneBased, override);
    });
    return buildBatchExportSummary(inputs);
  }, [items, compareById, layerSummaries, verdictOverrides]);

  function handleExportCsv() {
    downloadBatchCsv(batchSummary);
    setExportNotice("Batch CSV downloaded (filenames, URLs, GPS, and prompts omitted).");
  }

  function handleExportJson() {
    downloadBatchJson(batchSummary);
    setExportNotice("Batch JSON downloaded (filenames, URLs, GPS, and prompts omitted).");
  }

  function handleKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      event.stopPropagation();
      onClose();
    }
  }

  const { counts } = batchSummary;
  const allCountPills: readonly {
    label: string;
    count: number;
    tone: "ai" | "ok" | "warn" | "unk";
  }[] = [
    { label: "Verified AI", count: counts.aiProvenance, tone: "ai" },
    { label: "AI clues", count: counts.aiRelated, tone: "ai" },
    { label: "Verified record", count: counts.credentials, tone: "ok" },
    { label: "Conflicting", count: counts.review, tone: "warn" },
    { label: "Unverified", count: counts.unverifiedCredentials, tone: "warn" },
    { label: "No signals", count: counts.noSignals, tone: "unk" },
    { label: "Checking", count: counts.checking, tone: "unk" },
    { label: "Incomplete / error", count: counts.incompleteOrError, tone: "warn" },
  ];
  const countPills = allCountPills.filter((entry) => entry.count > 0);

  return (
    <div
      id={id}
      className="batch-drawer"
      role="region"
      aria-label="Session batch summary and export"
      onKeyDown={handleKeyDown}
    >
      <div className="batch-drawer-head">
        <div className="batch-drawer-title-group">
          <span className="batch-drawer-eyebrow">Session overview</span>
          <h3>Batch summary ({batchSummary.totalCount} images)</h3>
        </div>
        <div className="batch-drawer-actions">
          <button type="button" className="button batch-export-btn" onClick={handleExportCsv}>
            <DownloadIcon />
            Export CSV
          </button>
          <button type="button" className="button batch-export-btn" onClick={handleExportJson}>
            <DownloadIcon />
            Export JSON
          </button>
          <button
            type="button"
            className="button batch-close-btn"
            onClick={onClose}
            aria-label="Close batch summary"
          >
            Close
          </button>
        </div>
      </div>

      {countPills.length > 0 ? (
        <div className="batch-counts" aria-label="Session verdict totals">
          {countPills.map((pill) => (
            <span key={pill.label} className="batch-count-pill" data-tone={pill.tone}>
              {pill.label}: {pill.count}
            </span>
          ))}
        </div>
      ) : null}

      {exportNotice ? (
        <p className="batch-export-status" role="status">
          {exportNotice}
        </p>
      ) : null}

      <div className="batch-table-wrap">
        <table className="batch-table">
          <caption className="visually-hidden">
            All checked images in the current browser session
          </caption>
          <thead>
            <tr>
              <th scope="col">Image</th>
              <th scope="col">Verdict</th>
              <th scope="col">Credentials &amp; Watermarks</th>
              <th scope="col">Metadata &amp; File</th>
              <th scope="col">Pixel &amp; Visual AI</th>
            </tr>
          </thead>
          <tbody>
            {batchSummary.items.map((row, idx) => {
              const queueItem = items[idx];
              const itemId = queueItem?.id ?? String(row.itemIndex);
              const displayName = queueItem?.name ?? row.specimen;
              const isActive = Boolean(activeId && itemId === activeId);
              const dotKind =
                row.status === "done"
                  ? row.verdictKind !== "unknown"
                    ? row.verdictKind
                    : "no-signals"
                  : row.status;

              const fileBits = [row.format, row.dimensions, fmtCompactBytes(row.bytes)]
                .filter(Boolean)
                .join(" · ");
              const hasWatermark =
                row.watermarkStatus !== "None found" &&
                row.watermarkStatus !== "Not checked" &&
                row.watermarkStatus !== "Checking" &&
                row.watermarkStatus !== "Error";
              const visualSummary =
                row.visualAiScore !== null
                  ? `${row.visualAiVerdict} (${row.visualAiScore.toFixed(3)})`
                  : row.visualAiVerdict;

              return (
                <tr key={itemId} data-active={isActive ? "true" : undefined}>
                  <th scope="row">
                    {onSelect && queueItem ? (
                      <button
                        type="button"
                        className="batch-specimen-btn"
                        onClick={() => onSelect(queueItem.id)}
                      >
                        <span className="batch-specimen-meta">
                          <span className="batch-specimen-id">{row.specimen}</span>
                          <span className="batch-specimen-name">{displayName}</span>
                        </span>
                      </button>
                    ) : (
                      <span className="batch-specimen-static">
                        <span className="batch-specimen-meta">
                          <span className="batch-specimen-id">{row.specimen}</span>
                          <span className="batch-specimen-name">{displayName}</span>
                        </span>
                      </span>
                    )}
                  </th>
                  <td data-label="Verdict">
                    <span className="batch-verdict-cell">
                      <span className="verdict-dot" data-kind={dotKind} aria-hidden="true" />
                      {row.verdict}
                    </span>
                  </td>
                  <td data-label="Credentials & Watermarks">
                    <span>C2PA: {row.c2paStatus}</span>
                    {hasWatermark ? (
                      <span className="batch-sub-line">Watermark: {row.watermarkStatus}</span>
                    ) : null}
                  </td>
                  <td data-label="Metadata & File">
                    <span>{fileBits || "—"}</span>
                    {row.metadataClues ? (
                      <span className="batch-sub-line">{row.metadataClues}</span>
                    ) : null}
                    {row.jpegFingerprint ? (
                      <span className="batch-sub-line">JPEG: {row.jpegFingerprint}</span>
                    ) : null}
                    {row.hasGpsTags ? (
                      <span className="batch-sub-line">GPS tags present (omitted)</span>
                    ) : null}
                  </td>
                  <td data-label="Pixel & Visual AI">
                    <span>Pixels: {row.pixelForensics}</span>
                    <span className="batch-sub-line">Visual AI: {visualSummary}</span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <footer className="batch-drawer-foot">
        <p className="batch-privacy-note">{BATCH_PRIVACY_NOTICE}</p>
        <p>{batchSummary.caveat}</p>
      </footer>
    </div>
  );
}
