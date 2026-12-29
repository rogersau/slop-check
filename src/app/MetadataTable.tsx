import { useEffect, useId, useMemo, useRef, useState } from "react";
import type {
  SafeMetadataCategory,
  SafeMetadataEntry,
  SafeMetadataRedactionKind,
} from "../analysis/forensicContext";
import {
  inspectSensitiveLocalDetails,
  type LocalSensitiveDetails,
} from "../analysis/sensitiveInspector";
import { ArrowUpRightIcon, CopyIcon, EyeIcon, LockIcon } from "./icons";
import "./MetadataTable.css";

export type MetadataTableProps = {
  /** Safe, bounded metadata entries (e.g. from forensics.metadataInventory). */
  entries: SafeMetadataEntry[];
  /** Optional immutable image Blob for on-demand local-only GPS/prompt reveal. */
  blob?: Blob | null;
  /** Optional section heading; defaults to "File & metadata table". */
  title?: string;
  /** Optional max rows rendered initially before "Show all" (defaults to 40). */
  initialLimit?: number;
};

type FilterValue = "all" | "redacted" | SafeMetadataCategory;

const CATEGORY_ORDER: readonly SafeMetadataCategory[] = [
  "file",
  "camera",
  "software",
  "iptc",
  "xmp",
  "png",
  "container",
];

const CATEGORY_LABELS: Record<SafeMetadataCategory, string> = {
  file: "File",
  camera: "Camera",
  software: "Software",
  iptc: "IPTC",
  xmp: "XMP",
  png: "PNG",
  container: "Container",
};

const REDACTION_HINTS: Record<SafeMetadataRedactionKind, string> = {
  gps: "GPS coordinates hidden",
  prompt: "Prompt / workflow hidden",
  pii: "Personal / device ID hidden",
  sensitive: "Hidden for privacy",
};

function formatByteHint(bytes: number | undefined): string | null {
  if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes <= 0) return null;
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export function MetadataTable({
  entries,
  blob = null,
  title = "File & metadata table",
  initialLimit = 40,
}: MetadataTableProps) {
  const headingId = useId();
  const searchId = useId();
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<FilterValue>("all");
  const [expanded, setExpanded] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [copyStatusText, setCopyStatusText] = useState("");
  const [manualCopy, setManualCopy] = useState<{ label: string; value: string } | null>(null);
  const [sensitiveReveal, setSensitiveReveal] = useState<{
    forBlob: Blob | null;
    open: boolean;
    loading: boolean;
    details: LocalSensitiveDetails | null;
  }>({ forBlob: blob, open: false, loading: false, details: null });
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const revealRunRef = useRef(0);

  const activeReveal =
    sensitiveReveal.forBlob === blob
      ? sensitiveReveal
      : { forBlob: blob, open: false, loading: false, details: null };

  const hasRevealableRedactions = useMemo(
    () =>
      Boolean(blob) &&
      entries.some(
        (entry) =>
          entry.redacted && (entry.redactionKind === "gps" || entry.redactionKind === "prompt"),
      ),
    [blob, entries],
  );

  async function handleToggleSensitiveReveal() {
    if (!blob) return;
    if (activeReveal.open) {
      setSensitiveReveal({ ...activeReveal, forBlob: blob, open: false });
      return;
    }
    if (activeReveal.details) {
      setSensitiveReveal({ ...activeReveal, forBlob: blob, open: true });
      return;
    }
    const targetBlob = blob;
    const runId = ++revealRunRef.current;
    setSensitiveReveal({ forBlob: targetBlob, open: true, loading: true, details: null });
    try {
      const details = await inspectSensitiveLocalDetails(targetBlob);
      if (runId !== revealRunRef.current) return;
      setSensitiveReveal({ forBlob: targetBlob, open: true, loading: false, details });
    } catch {
      if (runId !== revealRunRef.current) return;
      setSensitiveReveal({
        forBlob: targetBlob,
        open: true,
        loading: false,
        details: { gps: null, prompts: [] },
      });
    }
  }

  async function handleCopySensitiveText(id: string, label: string, value: string) {
    setManualCopy(null);
    try {
      await navigator.clipboard.writeText(value);
      setCopiedId(id);
      setCopyStatusText(`Copied ${label}.`);
      if (copyTimerRef.current !== null) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopiedId(null), 2_000);
    } catch {
      setManualCopy({ label, value });
    }
  }

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) clearTimeout(copyTimerRef.current);
    };
  }, []);

  const categoryCounts = useMemo(() => {
    const counts = new Map<SafeMetadataCategory, number>();
    let redacted = 0;
    for (const entry of entries) {
      counts.set(entry.category, (counts.get(entry.category) ?? 0) + 1);
      if (entry.redacted) redacted += 1;
    }
    return { counts, redacted };
  }, [entries]);

  const effectiveFilter: FilterValue =
    activeFilter === "all"
      ? "all"
      : activeFilter === "redacted"
        ? categoryCounts.redacted > 0
          ? "redacted"
          : "all"
        : (categoryCounts.counts.get(activeFilter) ?? 0) > 0
          ? activeFilter
          : "all";

  const filteredEntries = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return entries.filter((entry) => {
      if (effectiveFilter === "redacted" && !entry.redacted) return false;
      if (
        effectiveFilter !== "all" &&
        effectiveFilter !== "redacted" &&
        entry.category !== effectiveFilter
      ) {
        return false;
      }
      if (needle.length === 0) return true;
      const haystackParts = [
        entry.label,
        entry.key,
        entry.source,
        CATEGORY_LABELS[entry.category],
        entry.redacted
          ? `${entry.value} ${entry.redactionKind ?? "redacted"} privacy`
          : entry.value,
      ];
      return haystackParts.some((part) => part.toLowerCase().includes(needle));
    });
  }, [entries, effectiveFilter, query]);

  const visibleLimit = expanded ? filteredEntries.length : Math.max(1, initialLimit);
  const visibleEntries = filteredEntries.slice(0, visibleLimit);
  const hiddenCount = Math.max(0, filteredEntries.length - visibleEntries.length);

  async function handleCopyEntry(entry: SafeMetadataEntry) {
    if (entry.redacted) return;
    setManualCopy(null);
    try {
      await navigator.clipboard.writeText(entry.value);
      setCopiedId(entry.id);
      setCopyStatusText(`Copied ${entry.label}.`);
      if (copyTimerRef.current !== null) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => {
        setCopiedId(null);
      }, 2_000);
    } catch {
      setManualCopy({ label: entry.label, value: entry.value });
      setCopyStatusText(`Clipboard unavailable. Select and copy ${entry.label} below.`);
    }
  }

  function handleResetFilters() {
    setQuery("");
    setActiveFilter("all");
  }

  return (
    <section className="metadata-table-section" aria-labelledby={headingId}>
      <div className="metadata-table-head">
        <div className="metadata-table-title-group">
          <span className="metadata-table-eyebrow">Technical inspector</span>
          <h4 id={headingId} className="metadata-table-title">
            {title}
          </h4>
        </div>
        <div className="metadata-table-stats">
          <span className="metadata-stat-pill">
            {entries.length} {entries.length === 1 ? "entry" : "entries"}
          </span>
          {categoryCounts.redacted > 0 ? (
            <span className="metadata-stat-pill metadata-stat-pill-redacted">
              <LockIcon className="metadata-pill-icon" />
              {categoryCounts.redacted} redacted
            </span>
          ) : null}
          {hasRevealableRedactions ? (
            <button
              type="button"
              className="metadata-reveal-toggle"
              aria-expanded={activeReveal.open}
              disabled={activeReveal.loading}
              onClick={() => void handleToggleSensitiveReveal()}
            >
              <EyeIcon className="metadata-pill-icon" />
              {activeReveal.loading
                ? "Reading locally…"
                : activeReveal.open
                  ? "Hide GPS & prompts"
                  : "Reveal GPS & prompts (local)"}
            </button>
          ) : null}
        </div>
      </div>

      {activeReveal.open && activeReveal.details ? (
        <div
          className="metadata-sensitive-panel"
          role="region"
          aria-label="Locally revealed GPS and prompts"
        >
          <p className="metadata-sensitive-note">
            <LockIcon className="metadata-pill-icon" />
            <span>
              Shown on this device only — never included in copied summaries or downloaded reports.
            </span>
          </p>
          {activeReveal.details.gps ? (
            <div className="metadata-sensitive-block">
              <div className="metadata-sensitive-head">
                <strong>GPS location ({activeReveal.details.gps.source.toUpperCase()})</strong>
                <div className="metadata-sensitive-actions">
                  <button
                    type="button"
                    className="metadata-copy-btn"
                    onClick={() =>
                      void handleCopySensitiveText(
                        "local-gps",
                        "GPS coordinates",
                        activeReveal.details!.gps!.decimalText,
                      )
                    }
                  >
                    <CopyIcon className="metadata-pill-icon" />
                    {copiedId === "local-gps" ? "Copied" : "Copy"}
                  </button>
                  <a
                    className="metadata-copy-btn metadata-ext-link"
                    href={activeReveal.details.gps.osmUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    OSM
                    <ArrowUpRightIcon className="metadata-pill-icon" />
                  </a>
                  <a
                    className="metadata-copy-btn metadata-ext-link"
                    href={activeReveal.details.gps.googleMapsUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Maps
                    <ArrowUpRightIcon className="metadata-pill-icon" />
                  </a>
                </div>
              </div>
              <p className="metadata-gps-line">
                <code>{activeReveal.details.gps.dmsText}</code>{" "}
                <span className="metadata-source-tag">
                  ({activeReveal.details.gps.decimalText})
                </span>
                {activeReveal.details.gps.altitudeMeters !== null
                  ? ` · ${activeReveal.details.gps.altitudeMeters} m`
                  : ""}
                {activeReveal.details.gps.timestampUtc
                  ? ` · ${activeReveal.details.gps.timestampUtc}`
                  : ""}
              </p>
            </div>
          ) : null}
          {activeReveal.details.prompts.map((prompt) => (
            <div key={prompt.id} className="metadata-sensitive-block">
              <div className="metadata-sensitive-head">
                <strong>
                  {prompt.label} <span className="metadata-source-tag">({prompt.source})</span>
                </strong>
                <button
                  type="button"
                  className="metadata-copy-btn"
                  onClick={() => void handleCopySensitiveText(prompt.id, prompt.label, prompt.text)}
                >
                  {copiedId === prompt.id ? "Copied" : "Copy"}
                </button>
              </div>
              <pre className="metadata-sensitive-pre">{prompt.text}</pre>
            </div>
          ))}
          {!activeReveal.details.gps && activeReveal.details.prompts.length === 0 ? (
            <p className="metadata-source-tag">
              No readable GPS coordinates or prompt text could be decoded from this file.
            </p>
          ) : null}
        </div>
      ) : null}

      {entries.length === 0 ? (
        <p className="metadata-empty-state">No metadata entries were extracted from this image.</p>
      ) : (
        <>
          <div className="metadata-controls">
            <div className="metadata-search-row">
              <label htmlFor={searchId} className="visually-hidden">
                Search metadata fields and values
              </label>
              <input
                id={searchId}
                type="search"
                className="metadata-search-input"
                placeholder="Search fields, tags, or values…"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
              {query.length > 0 ? (
                <button
                  type="button"
                  className="button metadata-clear-btn"
                  onClick={() => setQuery("")}
                >
                  Clear
                </button>
              ) : null}
            </div>

            <div
              className="metadata-filter-bar"
              role="group"
              aria-label="Filter metadata by category"
            >
              <button
                type="button"
                className="metadata-filter-chip"
                aria-pressed={effectiveFilter === "all"}
                onClick={() => setActiveFilter("all")}
              >
                All ({entries.length})
              </button>
              {CATEGORY_ORDER.map((category) => {
                const count = categoryCounts.counts.get(category) ?? 0;
                if (count === 0) return null;
                return (
                  <button
                    key={category}
                    type="button"
                    className="metadata-filter-chip"
                    aria-pressed={effectiveFilter === category}
                    onClick={() => setActiveFilter(category)}
                  >
                    {CATEGORY_LABELS[category]} ({count})
                  </button>
                );
              })}
              {categoryCounts.redacted > 0 ? (
                <button
                  type="button"
                  className="metadata-filter-chip metadata-filter-chip-redacted"
                  aria-pressed={effectiveFilter === "redacted"}
                  onClick={() => setActiveFilter("redacted")}
                >
                  Redacted ({categoryCounts.redacted})
                </button>
              ) : null}
            </div>
          </div>

          <p className="visually-hidden" role="status" aria-live="polite">
            {copyStatusText}
          </p>

          {manualCopy ? (
            <div className="metadata-manual-copy" role="region" aria-label="Manual copy value">
              <p>
                Clipboard unavailable for <strong>{manualCopy.label}</strong>. Select and copy:
              </p>
              <input
                type="text"
                readOnly
                value={manualCopy.value}
                onFocus={(event) => event.target.select()}
                aria-label={`Value for ${manualCopy.label}`}
              />
              <button
                type="button"
                className="button metadata-clear-btn"
                onClick={() => setManualCopy(null)}
              >
                Close
              </button>
            </div>
          ) : null}

          {filteredEntries.length === 0 ? (
            <div className="metadata-empty-filter">
              <p>No metadata rows match your search.</p>
              <button
                type="button"
                className="button metadata-clear-btn"
                onClick={handleResetFilters}
              >
                Clear filters
              </button>
            </div>
          ) : (
            <div className="metadata-table-wrap">
              <table className="metadata-table">
                <thead>
                  <tr>
                    <th scope="col">Field</th>
                    <th scope="col">Category</th>
                    <th scope="col">Value</th>
                    <th scope="col" className="metadata-col-action">
                      Copy
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {visibleEntries.map((entry) => {
                    const byteHint = formatByteHint(entry.bytes);
                    const redactionNote = entry.redacted
                      ? [
                          entry.redactionKind
                            ? REDACTION_HINTS[entry.redactionKind]
                            : REDACTION_HINTS.sensitive,
                          byteHint,
                        ]
                          .filter(Boolean)
                          .join(" · ")
                      : null;

                    return (
                      <tr key={entry.id} data-redacted={entry.redacted}>
                        <th scope="row" className="metadata-cell-field">
                          <span className="metadata-field-label">{entry.label}</span>
                          <span className="metadata-field-key">
                            <code>{entry.key}</code>
                            <span className="metadata-source-tag">{entry.source}</span>
                          </span>
                        </th>
                        <td className="metadata-cell-category" data-label="Category">
                          <span className="metadata-category-badge">
                            {CATEGORY_LABELS[entry.category]}
                          </span>
                        </td>
                        <td className="metadata-cell-value" data-label="Value">
                          {entry.redacted ? (
                            <div className="metadata-redacted-wrap">
                              <span
                                className="metadata-redacted-badge"
                                data-kind={entry.redactionKind ?? "sensitive"}
                              >
                                <LockIcon className="metadata-pill-icon" />
                                {entry.value}
                              </span>
                              {redactionNote ? (
                                <span className="metadata-redacted-note">{redactionNote}</span>
                              ) : null}
                            </div>
                          ) : (
                            <span className="metadata-plain-value">{entry.value}</span>
                          )}
                        </td>
                        <td className="metadata-cell-action">
                          {entry.redacted ? (
                            <button
                              type="button"
                              className="metadata-copy-btn"
                              disabled
                              title="Redacted values cannot be copied"
                              aria-label={`${entry.label} is redacted for privacy and cannot be copied`}
                            >
                              Protected
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="metadata-copy-btn"
                              aria-label={`Copy ${entry.label}`}
                              onClick={() => void handleCopyEntry(entry)}
                            >
                              {copiedId === entry.id ? "Copied" : "Copy"}
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {hiddenCount > 0 ? (
            <div className="metadata-show-more">
              <button
                type="button"
                className="button metadata-show-more-btn"
                onClick={() => setExpanded(true)}
              >
                Show all {filteredEntries.length} rows ({hiddenCount} more)
              </button>
            </div>
          ) : null}
        </>
      )}
    </section>
  );
}
