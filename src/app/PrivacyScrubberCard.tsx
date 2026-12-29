import { useId, useMemo, useRef, useState } from "react";
import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import {
  defaultScrubFormat,
  downloadCleanBlob,
  SCRUB_OUTPUT_FORMATS,
  scrubImageMetadata,
  type ScrubOutputFormat,
  type ScrubResult,
} from "../analysis/privacyScrubber";
import { derivePrivacySummary, type PrivacyCheckItem } from "../domain/privacySummary";
import { AlertIcon, DownloadIcon, InfoIcon, LockIcon, PinIcon } from "./icons";
import "./PrivacyScrubberCard.css";

export type PrivacyScrubberCardProps = {
  /** Original immutable image Blob (read-only; NEVER mutated). */
  blob: Blob | null;
  /** Verified MIME type of the original image (e.g. "image/jpeg", "image/avif"). */
  sourceMime?: string | null;
  forensics: ForensicContext | null | undefined;
  metadata: MetadataReport | null | undefined;
  c2pa: C2paReport | null | undefined;
  /** Compact layout for Simple view; defaults to false. */
  compact?: boolean;
};

type ScrubUiState = {
  forBlob: Blob | null;
  status: "idle" | "scrubbing" | "ready" | "error";
  result: ScrubResult | null;
  error: string | null;
};

type FormatChoiceState = {
  forBlob: Blob | null;
  format: ScrubOutputFormat;
};

const RISK_PILL_LABELS = {
  high: "Location found",
  medium: "Hidden details found",
  low: "Minor details found",
  clear: "Looks clean",
} as const;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function PrivacyItemRow({ item }: { item: PrivacyCheckItem }) {
  return (
    <li className="privacy-check-item" data-severity={item.severity} data-found={item.found}>
      <div className="privacy-check-top">
        <span className="privacy-check-label">
          {item.id === "location" && item.found ? (
            <PinIcon className="privacy-item-icon" />
          ) : item.found ? (
            <AlertIcon className="privacy-item-icon" />
          ) : (
            <LockIcon className="privacy-item-icon" />
          )}
          <span>{item.label}</span>
        </span>
        <span className="privacy-check-pill" data-severity={item.severity}>
          {item.statusLabel}
        </span>
      </div>
      <p className="privacy-check-detail">{item.plainDetail}</p>
      {item.technicalHint ? <p className="privacy-check-hint">{item.technicalHint}</p> : null}
    </li>
  );
}

export function PrivacyScrubberCard({
  blob,
  sourceMime,
  forensics,
  metadata,
  c2pa,
  compact = false,
}: PrivacyScrubberCardProps) {
  const headingId = useId();
  const formatLabelId = useId();
  const summary = useMemo(
    () => derivePrivacySummary({ forensics, metadata, c2pa }),
    [forensics, metadata, c2pa],
  );

  const recommendedFormat = defaultScrubFormat(sourceMime ?? blob?.type ?? null);

  const [formatChoice, setFormatChoice] = useState<FormatChoiceState>({
    forBlob: blob,
    format: recommendedFormat,
  });
  const [scrubState, setScrubState] = useState<ScrubUiState>({
    forBlob: blob,
    status: "idle",
    result: null,
    error: null,
  });

  const runIdRef = useRef(0);

  const selectedFormat = formatChoice.forBlob === blob ? formatChoice.format : recommendedFormat;
  const activeScrub =
    scrubState.forBlob === blob
      ? scrubState
      : { forBlob: blob, status: "idle" as const, result: null, error: null };

  const activeFormatInfo =
    SCRUB_OUTPUT_FORMATS.find((item) => item.format === selectedFormat) ?? SCRUB_OUTPUT_FORMATS[0]!;

  function handleSelectFormat(nextFormat: ScrubOutputFormat) {
    setFormatChoice({ forBlob: blob, format: nextFormat });
    if (activeScrub.status === "ready" || activeScrub.status === "error") {
      setScrubState({ forBlob: blob, status: "idle", result: null, error: null });
    }
  }

  async function handleScrubAndDownload() {
    if (!blob || activeScrub.status === "scrubbing") return;
    const targetBlob = blob;
    const targetFormat = selectedFormat;
    const runId = ++runIdRef.current;

    setScrubState({
      forBlob: targetBlob,
      status: "scrubbing",
      result: null,
      error: null,
    });

    try {
      const result = await scrubImageMetadata(targetBlob, { format: targetFormat });
      if (runId !== runIdRef.current) return;
      setScrubState({
        forBlob: targetBlob,
        status: "ready",
        result,
        error: null,
      });
      downloadCleanBlob(result.blob, result.filename);
    } catch (err) {
      if (runId !== runIdRef.current) return;
      const message =
        err instanceof Error && err.message
          ? err.message
          : "We couldn't create a clean copy in this browser.";
      setScrubState({
        forBlob: targetBlob,
        status: "error",
        result: null,
        error: message,
      });
    }
  }

  function handleDownloadAgain() {
    if (!activeScrub.result) return;
    downloadCleanBlob(activeScrub.result.blob, activeScrub.result.filename);
  }

  const foundItems = summary.items.filter((item) => item.found);
  const clearItems = summary.items.filter((item) => !item.found);

  return (
    <section
      className="privacy-scrubber-card"
      data-risk={summary.riskLevel}
      aria-labelledby={headingId}
    >
      <div className="privacy-scrubber-head">
        <div className="privacy-scrubber-title-group">
          <span className="privacy-scrubber-eyebrow">Privacy check &amp; clean copy</span>
          <h4 id={headingId} className="privacy-scrubber-title">
            {summary.headline}
          </h4>
        </div>
        <span className="privacy-risk-pill" data-risk={summary.riskLevel}>
          {RISK_PILL_LABELS[summary.riskLevel]}
        </span>
      </div>

      <p className="privacy-scrubber-summary">{summary.summary}</p>

      {compact ? (
        <div className="privacy-checklist-wrap">
          {foundItems.length > 0 ? (
            <ul className="privacy-checklist" aria-label="Privacy details found">
              {foundItems.map((item) => (
                <PrivacyItemRow key={item.id} item={item} />
              ))}
            </ul>
          ) : null}
          {clearItems.length > 0 ? (
            <details className="privacy-checklist-more">
              <summary>
                {foundItems.length > 0
                  ? `See ${clearItems.length} other privacy ${clearItems.length === 1 ? "check" : "checks"} (none found)`
                  : `See all ${summary.items.length} privacy checks`}
              </summary>
              <ul className="privacy-checklist">
                {clearItems.map((item) => (
                  <PrivacyItemRow key={item.id} item={item} />
                ))}
              </ul>
            </details>
          ) : null}
        </div>
      ) : (
        <ul className="privacy-checklist" aria-label="Privacy checklist">
          {summary.items.map((item) => (
            <PrivacyItemRow key={item.id} item={item} />
          ))}
        </ul>
      )}

      {summary.c2paRemovalNotice ? (
        <div className="privacy-c2pa-notice" role="note">
          <InfoIcon className="privacy-notice-icon" />
          <p>{summary.c2paRemovalNotice}</p>
        </div>
      ) : null}

      <div className="privacy-scrubber-controls">
        <div className="privacy-format-row">
          <span className="privacy-format-label" id={formatLabelId}>
            Clean copy format
          </span>
          <div className="privacy-format-group" role="group" aria-labelledby={formatLabelId}>
            {SCRUB_OUTPUT_FORMATS.map((option) => {
              const selected = option.format === selectedFormat;
              return (
                <button
                  key={option.format}
                  type="button"
                  className="privacy-format-btn"
                  aria-pressed={selected}
                  disabled={!blob || activeScrub.status === "scrubbing"}
                  onClick={() => handleSelectFormat(option.format)}
                >
                  {option.label}
                </button>
              );
            })}
          </div>
          <span className="privacy-format-desc">
            {sourceMime === "image/avif"
              ? `${activeFormatInfo.description} (AVIF exports as clean JPEG, PNG, or WebP)`
              : activeFormatInfo.description}
          </span>
        </div>

        <div className="privacy-action-row">
          <button
            type="button"
            className="button-primary privacy-scrub-btn"
            disabled={!blob || activeScrub.status === "scrubbing"}
            onClick={() => void handleScrubAndDownload()}
          >
            <DownloadIcon />
            {activeScrub.status === "scrubbing"
              ? "Creating & verifying clean copy…"
              : `Save clean ${activeFormatInfo.label} copy`}
          </button>
          <p className="privacy-local-note">
            <LockIcon className="privacy-note-lock" />
            <span>
              Runs 100% on your device. Saves a brand-new copy and leaves your original file
              untouched.
            </span>
          </p>
        </div>
      </div>

      {activeScrub.status === "ready" && activeScrub.result ? (
        <div
          className="privacy-verify-box"
          data-verified={activeScrub.result.verification.verifiedClean}
          role="status"
          aria-live="polite"
        >
          <div className="privacy-verify-top">
            <strong>
              {activeScrub.result.verification.verifiedClean
                ? "Clean copy verified & downloaded"
                : "Clean copy created — review post-check"}
            </strong>
            <span className="privacy-verify-sizes">
              {formatBytes(activeScrub.result.originalBytes)} →{" "}
              {formatBytes(activeScrub.result.cleanBytes)} ({activeScrub.result.filename})
            </span>
          </div>
          <p className="privacy-verify-summary">{activeScrub.result.verification.summary}</p>
          <p className="privacy-verify-caveat">
            {summary.hasC2paCredentials
              ? "Content Credentials (C2PA) were also removed from this clean copy. Your original inspected image was not changed."
              : "Any Content Credentials (C2PA) are not included in re-encoded copies. Your original inspected image was not changed."}
          </p>
          <div className="privacy-verify-actions">
            <button
              type="button"
              className="button privacy-redownload-btn"
              onClick={handleDownloadAgain}
            >
              <DownloadIcon />
              Download {activeScrub.result.filename} again
            </button>
          </div>
        </div>
      ) : null}

      {activeScrub.status === "error" && activeScrub.error ? (
        <div className="privacy-error-box" role="alert">
          <AlertIcon className="privacy-notice-icon" />
          <p>{activeScrub.error}</p>
        </div>
      ) : null}
    </section>
  );
}
