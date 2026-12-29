import { useId } from "react";
import type {
  GeneratorAttributionResult,
  GeneratorAttributionStatus,
} from "../domain/generatorAttribution";
import "./GeneratorAttributionCard.css";

export type GeneratorAttributionCardProps = {
  attribution: GeneratorAttributionResult;
  /** Compact visual presentation (e.g. for overview cards). */
  compact?: boolean;
  /** When true (default), renders nothing when `attribution.status === "none"`. */
  hideWhenNone?: boolean;
};

const STATUS_BADGE_LABELS: Record<GeneratorAttributionStatus, string> = {
  "attributed-verified": "Verified provenance",
  "attributed-clue": "Unverified clue",
  "unknown-unmarked": "Unmarked · Brand unknown",
  none: "No tags found",
};

const STATUS_SYMBOLS: Record<GeneratorAttributionStatus, string> = {
  "attributed-verified": "✓",
  "attributed-clue": "~",
  "unknown-unmarked": "?",
  none: "—",
};

export function GeneratorAttributionCard({
  attribution,
  compact = false,
  hideWhenNone = true,
}: GeneratorAttributionCardProps) {
  const headingId = useId();

  if (hideWhenNone && attribution.status === "none") {
    return null;
  }

  return (
    <section
      className={`generator-attribution-card${compact ? " generator-attribution-card-compact" : ""}`}
      data-status={attribution.status}
      aria-labelledby={headingId}
    >
      <div className="generator-attribution-head">
        <div className="generator-attribution-title-group">
          <span className="generator-attribution-eyebrow">Generator &amp; Tool Attribution</span>
          <h4 id={headingId} className="generator-attribution-heading">
            {attribution.headline}
          </h4>
        </div>

        <span className="generator-attribution-status-pill" data-status={attribution.status}>
          <span className="generator-attribution-symbol" aria-hidden="true">
            {STATUS_SYMBOLS[attribution.status]}
          </span>
          <span>{STATUS_BADGE_LABELS[attribution.status]}</span>
        </span>
      </div>

      <p className="generator-attribution-summary">{attribution.summary}</p>

      {attribution.entries.length > 0 ? (
        <ul className="generator-attribution-list" role="list">
          {attribution.entries.map((entry, idx) => (
            <li
              key={`${entry.family}-${entry.toolName}-${entry.evidenceLabel}-${idx}`}
              className="generator-attribution-item"
              data-trust={entry.trustLevel}
            >
              <div className="generator-attribution-item-top">
                <div className="generator-attribution-tool">
                  <span className="generator-attribution-tool-name">{entry.toolName}</span>
                  {entry.family !== entry.toolName ? (
                    <span className="generator-attribution-family">{entry.family}</span>
                  ) : null}
                </div>
                <div className="generator-attribution-pills">
                  <span className="generator-attribution-trust-pill" data-trust={entry.trustLevel}>
                    <span aria-hidden="true">{entry.trustLevel === "verified" ? "✓" : "~"}</span>
                    <span>{entry.trustLevel === "verified" ? "Verified" : "Clue"}</span>
                  </span>
                  <span className="generator-attribution-evidence-pill">{entry.evidenceLabel}</span>
                </div>
              </div>
              <p className="generator-attribution-detail">{entry.detail}</p>
            </li>
          ))}
        </ul>
      ) : null}

      {attribution.status === "unknown-unmarked" ? (
        <details className="generator-attribution-explain">
          <summary>Why can&apos;t the visual scan identify the generator brand?</summary>
          <p>
            The on-device visual model is a binary AI-pattern detector trained across many
            generators. Once a file loses its signed Content Credentials, open watermark, or
            embedded generator metadata (for example after a screenshot or social-media re-save),
            visual clues alone cannot reliably separate one brand from another.
          </p>
        </details>
      ) : null}

      <p className="generator-attribution-caveat">{attribution.caveat}</p>
    </section>
  );
}
