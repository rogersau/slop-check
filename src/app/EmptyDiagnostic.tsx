import type { ForensicDeliveryClue } from "../analysis/forensicContext";
import { InfoIcon } from "./icons";

export type EmptyDiagnosticProps = {
  clues: ForensicDeliveryClue[];
  detailMode?: "simple" | "technical";
};

function formatClueCopy(clue: ForensicDeliveryClue, detailMode: "simple" | "technical"): string {
  if (detailMode === "technical") return clue.detail;
  if (clue.id === "retina-screenshot") {
    return "This looks like a screenshot — screenshots don't keep original camera details or digital history.";
  }
  return "No camera or app tags are inside this file — messaging apps and social media usually strip them.";
}

export function EmptyDiagnostic({ clues, detailMode = "simple" }: EmptyDiagnosticProps) {
  if (clues.length === 0) return null;
  return (
    <aside
      className="empty-diagnostic"
      aria-labelledby="empty-diagnostic-heading"
      data-detail-mode={detailMode}
    >
      <div className="diagnostic-head">
        <InfoIcon />
        <h4 id="empty-diagnostic-heading">Why is this blank?</h4>
      </div>
      <p className="diagnostic-lede">
        Screenshots and social apps usually strip image metadata and history.
      </p>
      <ul className="diagnostic-clues" role="list">
        {clues.map((clue) => (
          <li key={clue.id}>{formatClueCopy(clue, detailMode)}</li>
        ))}
      </ul>
    </aside>
  );
}
