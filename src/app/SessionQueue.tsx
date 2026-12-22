import type { HeadlineKind } from "../domain/headline";
import { CompareIcon, PlusIcon } from "./icons";

export type QueueItem = {
  id: string;
  name: string;
  thumbUrl: string | null;
  status: "checking" | "done" | "error";
  kind?: HeadlineKind;
  title?: string;
};

type SessionQueueProps = {
  items: QueueItem[];
  activeId: string | null;
  view: "dossier" | "compare";
  onSelect: (id: string) => void;
  onView: (view: "dossier" | "compare") => void;
  onAdd: () => void;
  onClear: () => void;
};

export function SessionQueue({
  items,
  activeId,
  view,
  onSelect,
  onView,
  onAdd,
  onClear,
}: SessionQueueProps) {
  if (items.length === 0) return null;
  const done = items.filter((item) => item.status === "done").length;

  return (
    <section
      className="session-queue"
      data-count={items.length > 1 ? "many" : "one"}
      aria-labelledby="queue-heading"
    >
      <div className="queue-head">
        <h2 id="queue-heading" className="queue-title">
          Session{" "}
          <span className="queue-count">
            {items.length} {items.length === 1 ? "image" : "images"}
          </span>
        </h2>
        <p className="queue-note">Kept in memory only, cleared when you close this tab.</p>
        <div className="queue-actions">
          <div className="view-switch" role="group" aria-label="View">
            <button
              type="button"
              aria-pressed={view === "dossier"}
              onClick={() => onView("dossier")}
            >
              Dossier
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
          <button type="button" className="button-quiet" onClick={onClear}>
            Clear session
          </button>
        </div>
      </div>
      <ol className="queue-strip" role="list">
        {items.map((item, index) => (
          <li key={item.id} className="queue-frame" data-status={item.status}>
            <button
              type="button"
              className="queue-thumb"
              aria-current={item.id === activeId && view === "dossier" ? "true" : undefined}
              aria-label={`Image ${index + 1}: ${item.name}. ${
                item.status === "checking"
                  ? "Checking"
                  : item.status === "error"
                    ? "Check failed"
                    : (item.title ?? "Checked")
              }`}
              onClick={() => onSelect(item.id)}
            >
              {item.thumbUrl ? (
                <img src={item.thumbUrl} alt="" />
              ) : (
                <span className="queue-thumb-empty" />
              )}
              <span
                className="verdict-dot"
                data-kind={item.status === "done" ? (item.kind ?? "no-signals") : item.status}
                aria-hidden="true"
              />
            </button>
            <span className="frame-no" aria-hidden="true">
              {String(index + 1).padStart(2, "0")} ▸
            </span>
          </li>
        ))}
        <li className="queue-frame queue-add">
          <button type="button" className="queue-thumb" onClick={onAdd} aria-label="Add images">
            <PlusIcon />
          </button>
        </li>
      </ol>
    </section>
  );
}
