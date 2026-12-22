import {
  buildComparison,
  type CompareDiff,
  type CompareGroup,
  type CompareItem,
} from "../domain/compare";

const DIFF_TEXT: Record<CompareDiff, string> = {
  kept: "✓ Kept",
  stripped: "↘ Stripped",
  changed: "≠ Changed",
  added: "+ Added",
  absent: "— Not in either",
};

const GROUPS: readonly CompareGroup[] = ["Content Credentials", "Metadata", "File"];

function fmtFacts(item: CompareItem): string {
  const bytes =
    item.info.bytes < 1024
      ? `${item.info.bytes} B`
      : item.info.bytes < 1024 * 1024
        ? `${Math.round(item.info.bytes / 1024)} KB`
        : `${(item.info.bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${item.info.width.toLocaleString()} × ${item.info.height.toLocaleString()} · ${bytes}`;
}

type CompareViewProps = {
  a: CompareItem;
  b: CompareItem;
  allItems: CompareItem[];
  onPick: (slot: "a" | "b", id: string) => void;
  onSwap: () => void;
};

export function CompareView({ a, b, allItems, onPick, onSwap }: CompareViewProps) {
  const comparison = buildComparison(a, b);
  const options = allItems.map((item, idx) => (
    <option key={item.id} value={item.id}>
      {String(idx + 1).padStart(2, "0")} · {item.label}
    </option>
  ));

  return (
    <section className="compare" aria-labelledby="compare-heading">
      <header className="compare-head">
        <p className="eyebrow">Side by side</p>
        <h3 id="compare-heading">What survived between these copies</h3>
        <div className="compare-pickers">
          <label>
            Original (A)
            <select value={a.id} onChange={(e) => onPick("a", e.target.value)}>
              {options}
            </select>
          </label>
          <button
            type="button"
            className="button button-small"
            onClick={onSwap}
            aria-label="Swap A and B"
          >
            ⇄
          </button>
          <label>
            Copy (B)
            <select value={b.id} onChange={(e) => onPick("b", e.target.value)}>
              {options}
            </select>
          </label>
        </div>
      </header>

      <div className="compare-plates">
        {[a, b].map((item, i) => (
          <figure key={item.id} className="compare-plate" data-slot={i ? "B" : "A"}>
            <div className="compare-mat">
              {item.previewUrl ? (
                <img
                  src={item.previewUrl}
                  alt={`Specimen ${i ? "B" : "A"}`}
                  className={item.info.width < 256 ? "pixelated" : undefined}
                />
              ) : (
                <p className="preview-skipped">Preview skipped (large image)</p>
              )}
              <span className="slot-badge" aria-hidden="true">
                {i ? "B" : "A"}
              </span>
            </div>
            <figcaption>
              <span className="compare-name">{item.label}</span>
              <span className="compare-facts">{fmtFacts(item)}</span>
              <span className="compare-verdict">
                <span className="verdict-dot" data-kind={item.headline.kind} aria-hidden="true" />
                {item.headline.title}
              </span>
            </figcaption>
          </figure>
        ))}
      </div>

      <p className="compare-summary" role="status">
        {comparison.takeaway}
      </p>

      <table className="compare-table">
        <caption className="visually-hidden">Provenance signals in image A and image B</caption>
        <thead>
          <tr>
            <th scope="col">Signal</th>
            <th scope="col">A · Original</th>
            <th scope="col">B · Copy</th>
            <th scope="col">Result</th>
          </tr>
        </thead>
        {GROUPS.map((group) => (
          <tbody key={group}>
            <tr className="compare-group">
              <th colSpan={4} scope="colgroup">
                {group}
              </th>
            </tr>
            {comparison.rows
              .filter((r) => r.group === group)
              .map((r) => (
                <tr key={r.id} data-diff={r.diff}>
                  <th scope="row">{r.label}</th>
                  <td data-label="A">{r.a ?? "—"}</td>
                  <td data-label="B">
                    {r.b ?? "—"}
                    {r.delta ? <span className="diff-delta">{r.delta}</span> : null}
                  </td>
                  <td>
                    <span className="diff-chip" data-diff={r.diff}>
                      {r.id === "sha256" && !comparison.identicalBytes
                        ? "Different bytes"
                        : DIFF_TEXT[r.diff]}
                    </span>
                  </td>
                </tr>
              ))}
          </tbody>
        ))}
      </table>
    </section>
  );
}
