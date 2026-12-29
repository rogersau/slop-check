import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  compareEmbeddedThumbnailToMain,
  extractEmbeddedExifThumbnail,
  type EmbeddedThumbnailSource,
  type ThumbnailComparisonResult,
} from "../analysis/exifThumbnail";
import { AlertIcon, CheckIcon, EyeIcon, InfoIcon, LockIcon } from "./icons";
import "./EmbeddedThumbnailCard.css";

export type EmbeddedThumbnailCardProps = {
  /** Original immutable image Blob (read-only; NEVER mutated). */
  blob: Blob | null;
  /** Safe presence flag detected during default scan without decoding bytes. */
  hasEmbeddedThumbnail?: boolean;
};

type ThumbnailRevealState =
  | { status: "hidden" }
  | { status: "loading"; forBlob: Blob }
  | {
      status: "revealed";
      forBlob: Blob;
      mainUrl: string;
      thumbUrl: string;
      thumbByteLength: number;
      thumbSource: EmbeddedThumbnailSource;
      comparison: ThumbnailComparisonResult;
    }
  | { status: "unavailable"; forBlob: Blob; reason: string };

function formatKb(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function formatPercent(ratio: number): string {
  return `${Math.round(ratio * 100)}%`;
}

export function EmbeddedThumbnailCard({
  blob,
  hasEmbeddedThumbnail = false,
}: EmbeddedThumbnailCardProps) {
  const headingId = useId();
  const [state, setState] = useState<ThumbnailRevealState>({ status: "hidden" });
  const requestSeqRef = useRef(0);
  const activeUrlsRef = useRef<{ mainUrl: string | null; thumbUrl: string | null }>({
    mainUrl: null,
    thumbUrl: null,
  });

  const revokeActiveUrls = useCallback(() => {
    const current = activeUrlsRef.current;
    if (current.mainUrl) {
      URL.revokeObjectURL(current.mainUrl);
      current.mainUrl = null;
    }
    if (current.thumbUrl) {
      URL.revokeObjectURL(current.thumbUrl);
      current.thumbUrl = null;
    }
  }, []);

  // Automatically revoke object URLs and invalidate in-flight reveals when blob changes or unmounts.
  useEffect(() => {
    return () => {
      requestSeqRef.current += 1;
      revokeActiveUrls();
    };
  }, [blob, revokeActiveUrls]);

  if (!hasEmbeddedThumbnail || !blob) {
    return null;
  }

  const handleHide = () => {
    requestSeqRef.current += 1;
    revokeActiveUrls();
    setState({ status: "hidden" });
  };

  const handleReveal = async () => {
    const targetBlob = blob;
    const reqId = requestSeqRef.current + 1;
    requestSeqRef.current = reqId;
    revokeActiveUrls();
    setState({ status: "loading", forBlob: targetBlob });

    let nextMainUrl: string | null = null;
    let nextThumbUrl: string | null = null;

    try {
      const buffer = await targetBlob.arrayBuffer();
      if (requestSeqRef.current !== reqId) return;

      const extracted = extractEmbeddedExifThumbnail(buffer);
      if (extracted.status !== "found") {
        setState({
          status: "unavailable",
          forBlob: targetBlob,
          reason: extracted.reason,
        });
        return;
      }

      const comparison = await compareEmbeddedThumbnailToMain(targetBlob, extracted.bytes);
      if (requestSeqRef.current !== reqId) return;

      nextMainUrl = URL.createObjectURL(targetBlob);
      const thumbBlob = new Blob([extracted.bytes.slice()], { type: "image/jpeg" });
      nextThumbUrl = URL.createObjectURL(thumbBlob);

      activeUrlsRef.current = {
        mainUrl: nextMainUrl,
        thumbUrl: nextThumbUrl,
      };

      setState({
        status: "revealed",
        forBlob: targetBlob,
        mainUrl: nextMainUrl,
        thumbUrl: nextThumbUrl,
        thumbByteLength: extracted.byteLength,
        thumbSource: extracted.source,
        comparison,
      });
    } catch {
      if (nextMainUrl) URL.revokeObjectURL(nextMainUrl);
      if (nextThumbUrl) URL.revokeObjectURL(nextThumbUrl);
      if (requestSeqRef.current !== reqId) return;
      setState({
        status: "unavailable",
        forBlob: targetBlob,
        reason:
          "This file declares an embedded EXIF thumbnail, but the browser could not decode it locally.",
      });
    }
  };

  const effectiveState: ThumbnailRevealState =
    state.status !== "hidden" && state.forBlob !== blob ? { status: "hidden" } : state;

  return (
    <section className="embedded-thumb-card" aria-labelledby={headingId}>
      <div className="embedded-thumb-head">
        <div className="embedded-thumb-title-group">
          <span className="embedded-thumb-eyebrow">Embedded EXIF preview check</span>
          <h4 id={headingId} className="embedded-thumb-title">
            Embedded EXIF thumbnail detected
          </h4>
        </div>
        {effectiveState.status === "revealed" ? (
          <span
            className="embedded-thumb-verdict-badge"
            data-verdict={effectiveState.comparison.verdict}
          >
            {effectiveState.comparison.verdict === "matches" ? (
              <CheckIcon className="embedded-thumb-badge-icon" />
            ) : (
              <AlertIcon className="embedded-thumb-badge-icon" />
            )}
            <span>{effectiveState.comparison.label}</span>
          </span>
        ) : (
          <span className="embedded-thumb-status-pill">Hidden by default</span>
        )}
      </div>

      <p className="embedded-thumb-privacy-note" role="note">
        <LockIcon className="embedded-thumb-lock-icon" />
        <span>
          <strong>Privacy note:</strong> May show content that was cropped out of the final photo.
          Decoded locally in your browser only and never included in exported reports.
        </span>
      </p>

      <div className="embedded-thumb-live" aria-live="polite">
        {effectiveState.status === "hidden" ? (
          <div className="embedded-thumb-actions">
            <button
              type="button"
              className="embedded-thumb-btn embedded-thumb-btn-primary"
              onClick={() => void handleReveal()}
            >
              <EyeIcon className="embedded-thumb-btn-icon" />
              <span>Reveal embedded EXIF thumbnail (local only)</span>
            </button>
          </div>
        ) : null}

        {effectiveState.status === "loading" ? (
          <div className="embedded-thumb-loading" role="status">
            <span>Decoding and comparing embedded EXIF thumbnail locally…</span>
            <button type="button" className="embedded-thumb-btn" onClick={handleHide}>
              Cancel
            </button>
          </div>
        ) : null}

        {effectiveState.status === "unavailable" ? (
          <div className="embedded-thumb-unavailable" role="status">
            <p className="embedded-thumb-unavailable-text">{effectiveState.reason}</p>
            <button type="button" className="embedded-thumb-btn" onClick={handleHide}>
              Dismiss
            </button>
          </div>
        ) : null}

        {effectiveState.status === "revealed" ? (
          <div className="embedded-thumb-revealed">
            <div className="embedded-thumb-compare-grid">
              <figure className="embedded-thumb-figure">
                <div className="embedded-thumb-frame">
                  <img
                    src={effectiveState.mainUrl}
                    alt="Main image preview"
                    className="embedded-thumb-img"
                  />
                </div>
                <figcaption className="embedded-thumb-caption">
                  <strong>Main image</strong>
                  <span className="embedded-thumb-dims">
                    {effectiveState.comparison.mainWidth} × {effectiveState.comparison.mainHeight}{" "}
                    px
                  </span>
                </figcaption>
              </figure>

              <figure className="embedded-thumb-figure">
                <div className="embedded-thumb-frame">
                  <img
                    src={effectiveState.thumbUrl}
                    alt="Embedded EXIF thumbnail preview"
                    className="embedded-thumb-img"
                  />
                </div>
                <figcaption className="embedded-thumb-caption">
                  <strong>Embedded EXIF preview</strong>
                  <span className="embedded-thumb-dims">
                    {effectiveState.comparison.thumbWidth} × {effectiveState.comparison.thumbHeight}{" "}
                    px · {formatKb(effectiveState.thumbByteLength)}
                  </span>
                </figcaption>
              </figure>
            </div>

            <div
              className="embedded-thumb-summary-box"
              data-verdict={effectiveState.comparison.verdict}
            >
              <p className="embedded-thumb-explanation">{effectiveState.comparison.explanation}</p>
              <ul className="embedded-thumb-metrics" aria-label="Thumbnail comparison metrics">
                <li className="embedded-thumb-metric">
                  Aspect delta: {formatPercent(effectiveState.comparison.aspectRatioDelta)}
                </li>
                <li className="embedded-thumb-metric">
                  Perceptual hash distance: {effectiveState.comparison.dHashDistance}/64
                </li>
                <li className="embedded-thumb-metric">
                  Tone difference: {formatPercent(effectiveState.comparison.lumaMad)}
                </li>
              </ul>
            </div>

            <div className="embedded-thumb-footer">
              <p className="embedded-thumb-caveat">
                <InfoIcon className="embedded-thumb-caveat-icon" />
                <span>
                  A thumbnail mismatch is a structural clue, not proof of deceptive editing — some
                  editors and phones save cropped images without regenerating older EXIF previews.
                </span>
              </p>
              <button type="button" className="embedded-thumb-btn" onClick={handleHide}>
                Hide embedded thumbnail
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </section>
  );
}
