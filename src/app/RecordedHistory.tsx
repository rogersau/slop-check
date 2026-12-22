import type { RecordedHistory as RecordedHistoryData } from "../domain/recordedHistory";

export function RecordedHistory({ history }: { history: RecordedHistoryData }) {
  return (
    <details className="recorded-history">
      <summary>Recorded image history</summary>
      <p className="history-verification">{history.verification}</p>
      <p>{history.disclosure}</p>
      <ul className="history-actions">
        {history.entries.map((entry, index) => (
          <li key={index}>
            <strong>{entry.label}</strong>
            <p>{entry.description}</p>
          </li>
        ))}
      </ul>
      {history.omittedActions > 0 ? (
        <p>
          Showing the first 20 declarations. {history.omittedActions} additional actions are omitted
          from this history summary.
        </p>
      ) : null}
      {history.sourceCount > 0 ? (
        <p>
          {history.sourceCount} source {history.sourceCount === 1 ? "item is" : "items are"} listed
          in this record.
          {history.aiSourceCount > 0
            ? ` ${history.aiSourceCount} explicitly ${history.aiSourceCount === 1 ? "declares" : "declare"} AI-related material.`
            : " Their presence does not establish AI involvement."}{" "}
          Source files are not downloaded.
        </p>
      ) : null}
    </details>
  );
}
