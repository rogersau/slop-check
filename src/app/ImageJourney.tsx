import { useId, useMemo } from "react";
import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import {
  deriveImageJourney,
  type ImageJourneyData,
  type JourneyStep,
} from "../domain/imageJourney";
import { InfoIcon, LockIcon } from "./icons";
import "./ImageJourney.css";

export type ImageJourneyProps = {
  c2pa: C2paReport | null | undefined;
  forensics: ForensicContext | null | undefined;
  metadata?: MetadataReport | null;
  /** Optional pre-derived journey data; derived automatically when omitted. */
  journey?: ImageJourneyData;
  /** Render inside a collapsible <details> wrapper (default: false). */
  collapsible?: boolean;
  /** Initial expanded state when collapsible is true (default: false). */
  defaultOpen?: boolean;
};

function JourneyStepItem({ step }: { step: JourneyStep }) {
  return (
    <li className="journey-step" data-group={step.group} data-tone={step.tone}>
      <span className="journey-node" aria-hidden="true" />
      <div className="journey-step-card">
        <div className="journey-step-head">
          <strong className="journey-step-title">{step.title}</strong>
          <div className="journey-step-badges">
            {step.scopeLabel ? (
              <span className="journey-scope-pill" data-tone={step.tone}>
                {step.scopeLabel}
              </span>
            ) : null}
            <span className="journey-trust-badge" data-group={step.group} data-tone={step.tone}>
              {step.badge}
            </span>
          </div>
        </div>
        <p className="journey-step-desc">{step.description}</p>
        {step.meta && step.meta.length > 0 ? (
          <ul className="journey-step-meta" aria-label="Step details">
            {step.meta.map((entry, idx) => (
              <li key={idx} className="journey-meta-chip">
                {entry}
              </li>
            ))}
          </ul>
        ) : null}
      </div>
    </li>
  );
}

function ImageJourneyBody({ journey }: { journey: ImageJourneyData }) {
  return (
    <div className="image-journey-body">
      <div className="journey-disclaimer" role="note">
        <InfoIcon className="journey-disclaimer-icon" />
        <p>{journey.nonChronologyDisclaimer}</p>
      </div>

      {/* Group 1: Cryptographically Signed Digital Record (C2PA) */}
      <div className="journey-group" data-group="signed" data-status={journey.signedSection.status}>
        <div className="journey-group-head">
          <div className="journey-group-title-row">
            <LockIcon className="journey-group-icon" />
            <h5 className="journey-group-title">Signed digital record (C2PA)</h5>
          </div>
          <span className="journey-group-pill" data-status={journey.signedSection.status}>
            {journey.signedSection.statusLabel}
          </span>
        </div>

        <p className="journey-group-summary">{journey.signedSection.verificationSummary}</p>

        {journey.signedSection.steps.length > 0 ? (
          <ol className="journey-timeline" aria-label="Signed record declarations">
            {journey.signedSection.steps.map((step) => (
              <JourneyStepItem key={step.id} step={step} />
            ))}
          </ol>
        ) : null}

        {journey.signedSection.omittedActions > 0 ? (
          <p className="journey-omitted-note">
            Showing the first 20 recorded actions. {journey.signedSection.omittedActions} additional{" "}
            {journey.signedSection.omittedActions === 1 ? "action is" : "actions are"} omitted from
            this timeline.
          </p>
        ) : null}
      </div>

      {/* Group 2: Unverified File Clues (EXIF / IPTC / Software / Container) */}
      <div className="journey-group" data-group="unverified" data-status="unverified-clue">
        <div className="journey-group-head">
          <div className="journey-group-title-row">
            <InfoIcon className="journey-group-icon" />
            <h5 className="journey-group-title">Unverified file clues</h5>
          </div>
          <span className="journey-group-pill" data-status="unverified-clue">
            {journey.unverifiedSection.statusLabel}
          </span>
        </div>

        <p className="journey-group-summary">{journey.unverifiedSection.disclaimer}</p>

        {journey.unverifiedSection.steps.length > 0 ? (
          <ol
            className="journey-timeline journey-timeline-unverified"
            aria-label="Unverified file clues"
          >
            {journey.unverifiedSection.steps.map((step) => (
              <JourneyStepItem key={step.id} step={step} />
            ))}
          </ol>
        ) : (
          <p className="journey-empty-note">
            No unsigned EXIF, software, or container clues were found in this file.
          </p>
        )}
      </div>
    </div>
  );
}

export function ImageJourney({
  c2pa,
  forensics,
  metadata = null,
  journey: providedJourney,
  collapsible = false,
  defaultOpen = false,
}: ImageJourneyProps) {
  const headingId = useId();
  const journey = useMemo(
    () => providedJourney ?? deriveImageJourney({ c2pa, forensics, metadata }),
    [providedJourney, c2pa, forensics, metadata],
  );

  if (collapsible) {
    return (
      <details className="image-journey image-journey-details" open={defaultOpen || undefined}>
        <summary className="image-journey-summary-toggle">
          Image journey &amp; chain of custody
        </summary>
        <ImageJourneyBody journey={journey} />
      </details>
    );
  }

  return (
    <section className="image-journey" aria-labelledby={headingId}>
      <div className="image-journey-head">
        <span className="image-journey-eyebrow">Chain of custody</span>
        <h4 id={headingId} className="image-journey-title">
          Image journey
        </h4>
      </div>
      <ImageJourneyBody journey={journey} />
    </section>
  );
}
