import { useId, useMemo, useState } from "react";
import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicCamera, ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import {
  deriveCameraStory,
  type CameraSpecPill,
  type CameraSpecPillId,
} from "../domain/cameraStory";
import { AlertIcon, InfoIcon, LockIcon } from "./icons";
import "./CameraStoryCard.css";

export type CameraStoryCardProps = {
  forensics: ForensicContext | null | undefined;
  metadata?: MetadataReport | null;
  c2pa?: C2paReport | null;
  /** Compact 1-row teaser mode for Overview when camera EXIF exists; defaults to false. */
  compact?: boolean;
  /** Optional callback to open or jump to Privacy & Metadata Scrubber details. */
  onOpenPrivacy?: () => void;
};

function CameraMark({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.9}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className={className}
    >
      <path d="M4 8.5A2.5 2.5 0 0 1 6.5 6h2.1l1.3-2h4.2l1.3 2h2.1A2.5 2.5 0 0 1 20 8.5v9A2.5 2.5 0 0 1 17.5 20h-11A2.5 2.5 0 0 1 4 17.5v-9Z" />
      <circle cx="12" cy="13" r="3.4" />
    </svg>
  );
}

type PillSelection = {
  forCamera: ForensicCamera | null;
  pillId: CameraSpecPillId | null;
};

export function CameraStoryCard({
  forensics,
  metadata = null,
  c2pa = null,
  compact = false,
  onOpenPrivacy,
}: CameraStoryCardProps) {
  const headingId = useId();
  const detailPanelId = useId();
  const cameraRef = forensics?.camera ?? null;

  const [selection, setSelection] = useState<PillSelection>({
    forCamera: cameraRef,
    pillId: null,
  });

  const story = useMemo(
    () => deriveCameraStory({ forensics, metadata, c2pa }),
    [forensics, metadata, c2pa],
  );

  if (!story.hasCameraStory) {
    return null;
  }

  const activePillId = selection.forCamera === cameraRef ? selection.pillId : null;
  const activePill: CameraSpecPill | null =
    activePillId !== null ? (story.specs.find((spec) => spec.id === activePillId) ?? null) : null;

  const handleTogglePill = (pillId: CameraSpecPillId) => {
    setSelection((prev) => {
      const currentId = prev.forCamera === cameraRef ? prev.pillId : null;
      return {
        forCamera: cameraRef,
        pillId: currentId === pillId ? null : pillId,
      };
    });
  };

  if (compact) {
    return (
      <section className="camera-story-card camera-story-card-compact" aria-labelledby={headingId}>
        <div className="camera-story-compact-main">
          <span className="camera-story-icon-wrap" aria-hidden="true">
            <CameraMark className="camera-story-icon" />
          </span>
          <div className="camera-story-compact-copy">
            <span className="camera-story-eyebrow">{story.framingNotice}</span>
            <h4 id={headingId} className="camera-story-compact-title">
              {story.headline}
            </h4>
            <p className="camera-story-compact-summary">{story.compactSummary}</p>
            {story.consistencyCues.length > 0 ? (
              <ul className="camera-story-compact-cues" aria-label="Metadata consistency notes">
                {story.consistencyCues.map((cue) => (
                  <li key={cue.id} className="camera-story-compact-cue" data-tone={cue.tone}>
                    {cue.tone === "caution" ? (
                      <AlertIcon className="camera-story-cue-icon" />
                    ) : (
                      <InfoIcon className="camera-story-cue-icon" />
                    )}
                    <span>{cue.title}</span>
                  </li>
                ))}
              </ul>
            ) : null}
          </div>
        </div>
        {onOpenPrivacy ? (
          <div className="camera-story-compact-actions">
            <button type="button" className="camera-story-privacy-btn" onClick={onOpenPrivacy}>
              <LockIcon className="camera-story-btn-icon" />
              <span>{forensics?.privacy.hasGps ? "GPS & privacy" : "Privacy & scrubber"}</span>
            </button>
          </div>
        ) : null}
      </section>
    );
  }

  const showModifiedChip =
    story.modifiedAt !== null &&
    (story.modifiedAt !== story.capturedAt ||
      story.consistencyCues.some((cue) => cue.id === "modified-before-captured"));

  return (
    <section className="camera-story-card" aria-labelledby={headingId}>
      <div className="camera-story-head">
        <div className="camera-story-title-group">
          <div className="camera-story-eyebrow-row">
            <CameraMark className="camera-story-eyebrow-icon" />
            <span className="camera-story-eyebrow">{story.framingNotice}</span>
          </div>
          <h4 id={headingId} className="camera-story-title">
            {story.headline}
          </h4>
        </div>
        <span className="camera-story-claim-pill">Editable EXIF · Not proof</span>
      </div>

      <p className="camera-story-summary">{story.plainSummary}</p>

      {story.lensName || story.capturedAt || showModifiedChip ? (
        <ul className="camera-story-meta-row" aria-label="Claimed camera metadata details">
          {story.lensName ? (
            <li className="camera-story-meta-chip">
              <span className="camera-story-meta-key">Lens</span>
              <span className="camera-story-meta-val">{story.lensName}</span>
            </li>
          ) : null}
          {story.capturedAt ? (
            <li className="camera-story-meta-chip">
              <span className="camera-story-meta-key">Claimed capture</span>
              <span className="camera-story-meta-val">{story.capturedAt}</span>
            </li>
          ) : null}
          {showModifiedChip && story.modifiedAt ? (
            <li className="camera-story-meta-chip">
              <span className="camera-story-meta-key">File saved</span>
              <span className="camera-story-meta-val">{story.modifiedAt}</span>
            </li>
          ) : null}
        </ul>
      ) : null}

      {story.specs.length > 0 ? (
        <div className="camera-story-specs-block">
          <p className="camera-story-specs-hint">
            Camera settings translated — tap any pill to see what it means:
          </p>
          <div
            className="camera-story-pills"
            role="group"
            aria-label="Interactive camera setting explanations"
          >
            {story.specs.map((spec) => {
              const isSelected = activePill?.id === spec.id;
              return (
                <button
                  key={spec.id}
                  type="button"
                  className="camera-spec-pill"
                  data-selected={isSelected ? "true" : undefined}
                  aria-expanded={isSelected}
                  aria-controls={detailPanelId}
                  onClick={() => handleTogglePill(spec.id)}
                >
                  <span className="camera-spec-pill-friendly">{spec.friendlyLabel}</span>
                  <span className="camera-spec-pill-raw">{spec.rawValue}</span>
                </button>
              );
            })}
          </div>

          <div id={detailPanelId} className="camera-spec-detail-slot" aria-live="polite">
            {activePill ? (
              <div className="camera-spec-detail" role="region" aria-label={activePill.category}>
                <div className="camera-spec-detail-head">
                  <div className="camera-spec-detail-titles">
                    <span className="camera-spec-detail-cat">{activePill.category}</span>
                    <strong className="camera-spec-detail-title">{activePill.friendlyLabel}</strong>
                    <code className="camera-spec-detail-raw">{activePill.rawValue}</code>
                  </div>
                  <button
                    type="button"
                    className="camera-spec-close-btn"
                    onClick={() => handleTogglePill(activePill.id)}
                  >
                    Hide note
                  </button>
                </div>
                <p className="camera-spec-detail-text">{activePill.explanation}</p>
              </div>
            ) : null}
          </div>
        </div>
      ) : null}

      {story.consistencyCues.length > 0 ? (
        <div className="camera-story-cues-block">
          <h5 className="camera-story-cues-heading">Metadata consistency notes</h5>
          <ul className="camera-story-cues-list" aria-label="Metadata consistency notes">
            {story.consistencyCues.map((cue) => (
              <li key={cue.id} className="camera-story-cue" data-tone={cue.tone}>
                <span className="camera-story-cue-icon-wrap" aria-hidden="true">
                  {cue.tone === "caution" ? (
                    <AlertIcon className="camera-story-cue-icon" />
                  ) : (
                    <InfoIcon className="camera-story-cue-icon" />
                  )}
                </span>
                <div className="camera-story-cue-body">
                  <strong className="camera-story-cue-title">{cue.title}</strong>
                  <p className="camera-story-cue-detail">{cue.detail}</p>
                </div>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      <div className="camera-story-footer">
        <p className="camera-story-caveat">
          <InfoIcon className="camera-story-caveat-icon" />
          <span>
            Camera EXIF is editable text stored in the file — it shows what the file claims, not
            proof that a photo is authentic or human-made.
          </span>
        </p>
        {onOpenPrivacy ? (
          <button type="button" className="camera-story-privacy-btn" onClick={onOpenPrivacy}>
            <LockIcon className="camera-story-btn-icon" />
            <span>
              {forensics?.privacy.hasGps
                ? "Review GPS & camera privacy"
                : "Review & strip camera metadata"}
            </span>
          </button>
        ) : null}
      </div>
    </section>
  );
}
