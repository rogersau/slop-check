import type { ForensicDeliveryClue } from "../analysis/forensicContext";
import { InfoIcon } from "./icons";

const CLUE_TAG: Record<ForensicDeliveryClue["id"], string> = {
  "retina-screenshot": "SCREEN CAPTURE",
  "stripped-reencode": "STRIPPED COPY",
};

export function EmptyDiagnostic({ clues }: { clues: ForensicDeliveryClue[] }) {
  if (clues.length === 0) return null;
  return (
    <aside className="empty-diagnostic" aria-labelledby="empty-diagnostic-heading">
      <div className="diagnostic-head">
        <InfoIcon />
        <h4 id="empty-diagnostic-heading">Why might this be empty?</h4>
      </div>
      <p className="diagnostic-lede">
        This file looks like a copy. Screenshots, chat apps and social platforms usually strip
        provenance, while the original may still carry it.
      </p>
      <ul className="diagnostic-clues" role="list">
        {clues.map((clue) => (
          <li key={clue.id}>
            <span className="clue-tag">{CLUE_TAG[clue.id]}</span>
            <span>{clue.detail}</span>
          </li>
        ))}
      </ul>
      <p className="diagnostic-next">
        <strong>Try the original.</strong> Download it straight from the source, or ask the sender
        for the camera or export file.
      </p>
    </aside>
  );
}
