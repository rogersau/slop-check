import type { ForensicDeliveryClue } from "../analysis/forensicContext";
import { InfoIcon } from "./icons";

export function EmptyDiagnostic({ clues }: { clues: ForensicDeliveryClue[] }) {
  if (clues.length === 0) return null;
  return (
    <aside className="empty-diagnostic" aria-labelledby="empty-diagnostic-heading">
      <div className="diagnostic-head">
        <InfoIcon />
        <h4 id="empty-diagnostic-heading">Why might it be blank?</h4>
      </div>
      <p className="diagnostic-lede">
        This file looks like a screenshot or reposted copy — apps like Facebook, Instagram and
        WhatsApp usually wipe image history.
      </p>
      <ul className="diagnostic-clues" role="list">
        {clues.map((clue) => (
          <li key={clue.id}>{clue.detail}</li>
        ))}
      </ul>
    </aside>
  );
}
