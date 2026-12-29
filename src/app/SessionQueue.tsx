import { useId, useState } from "react";
import type { BatchVerdictOverride } from "../domain/batchExport";
import type { CompareItem, CompareLayerSummariesMap } from "../domain/compare";
import type { HeadlineKind } from "../domain/headline";
import { BatchSummaryDrawer } from "./BatchSummaryDrawer";
import { CompareIcon, FileIcon, PlusIcon } from "./icons";

export type QueueItem = {
  id: string;
  name: string;
  thumbUrl: string | null;
  status: "checking" | "done" | "error";
  kind?: HeadlineKind;
  title?: string;
};

export type QueueVerdictOverride = BatchVerdictOverride;

export type SessionQueueProps = {
  items: QueueItem[];
  activeId: string | null;
  view: "dossier" | "compare";
  onSelect: (id: string) => void;
  onView: (view: "dossier" | "compare") => void;
  onAdd: () => void;
  onClear: () => void;
  /** Optional count of queued images still waiting to be checked in the active batch. */
  pendingCount?: number;
  /** Optional per-item removal callback. */
  onRemove?: (id: string) => void;
  /** Optional live verdict overrides (e.g. from Layer 4 Visual AI results). */
  verdictOverrides?: Record<string, QueueVerdictOverride | undefined>;
  /** Optional CompareItem list for rich Batch Summary & CSV/JSON exports. */
  compareItems?: CompareItem[];
  /** Optional L1–L4 session layer summaries map for Batch Summary & CSV/JSON exports. */
  layerSummaries?: CompareLayerSummariesMap;
};

export function SessionQueue({
  items,
  activeId,
  view,
  onSelect,
  onView,
  onAdd,
  onClear,
  pendingCount = 0,
  onRemove,
  verdictOverrides,
  compareItems,
  layerSummaries,
}: SessionQueueProps) {
  const drawerId = useId();
  const [summaryOpen, setSummaryOpen] = useState(false);

  const safePending =
    typeof pendingCount === "number" && Number.isFinite(pendingCount) && pendingCount > 0
      ? Math.floor(pendingCount)
      : 0;

  if (items.length === 0 || (items.length < 2 && safePending === 0)) return null;

  const done = items.filter((item) => item.status === "done").length;
  const canShowSummary = items.length >= 2;
  const isSummaryVisible = summaryOpen && canShowSummary;

  return (
    <section className="session-queue" aria-labelledby="queue-heading">
      <div className="queue-head">
        <h2 id="queue-heading" className="queue-title">
          <span>{view === "compare" ? "Comparing" : "Checked images"}</span>{" "}
          <span className="queue-count">
            {`${items.length} ${items.length === 1 ? "image" : "images"}`}
          </span>
          {safePending > 0 ? (
            <span className="queue-pending-badge" role="status">
              +{safePending} queued
            </span>
          ) : null}
        </h2>
        <div className="queue-actions">
          <div className="view-switch" role="group" aria-label="View">
            <button
              type="button"
              aria-pressed={view === "dossier"}
              onClick={() => onView("dossier")}
            >
              Result
            </button>
            <button
              type="button"
              aria-pressed={view === "compare"}
              disabled={done < 2}
              onClick={() => onView("compare")}
            >
              <CompareIcon /> Compare
            </button>
          </div>
          {canShowSummary ? (
            <button
              type="button"
              className="queue-summary-btn"
              aria-expanded={isSummaryVisible}
              aria-controls={drawerId}
              onClick={() => setSummaryOpen((open) => !open)}
            >
              <FileIcon />
              Summary &amp; Export
            </button>
          ) : null}
          <button type="button" className="button-quiet" onClick={onClear}>
            Clear
          </button>
        </div>
      </div>
      <ol className="queue-strip" role="list">
        {items.map((item, index) => {
          const override = item.status === "done" ? verdictOverrides?.[item.id] : undefined;
          const dotKind =
            item.status === "done" ? (override?.kind ?? item.kind ?? "no-signals") : item.status;
          const statusTitle =
            item.status === "checking"
              ? "Checking"
              : item.status === "error"
                ? "Check failed"
                : (override?.title ?? item.title ?? "Checked");

          return (
            <li key={item.id} className="queue-frame" data-status={item.status}>
              <button
                type="button"
                className="queue-thumb"
                aria-current={item.id === activeId && view === "dossier" ? "true" : undefined}
                aria-label={`Image ${index + 1}: ${item.name}. ${statusTitle}`}
                onClick={() => onSelect(item.id)}
              >
                {item.thumbUrl ? (
                  <img src={item.thumbUrl} alt="" />
                ) : (
                  <span className="queue-thumb-empty">{index + 1}</span>
                )}
                <span className="verdict-dot" data-kind={dotKind} aria-hidden="true" />
              </button>
              {onRemove ? (
                <button
                  type="button"
                  className="queue-remove-btn"
                  aria-label={`Remove ${item.name} from session`}
                  onClick={() => onRemove(item.id)}
                >
                  ×
                </button>
              ) : null}
            </li>
          );
        })}
        <li className="queue-frame queue-add">
          <button type="button" className="queue-thumb" onClick={onAdd} aria-label="Add images">
            <PlusIcon />
          </button>
        </li>
      </ol>
      {isSummaryVisible ? (
        <BatchSummaryDrawer
          id={drawerId}
          items={items}
          compareItems={compareItems}
          layerSummaries={layerSummaries}
          verdictOverrides={verdictOverrides}
          activeId={activeId}
          onSelect={onSelect}
          onClose={() => setSummaryOpen(false)}
        />
      ) : null}
    </section>
  );
}
