import type { SVGProps } from "react";
import type { ActionCardId, SmartActionCard } from "../domain/plainExplainer";
import "./ActionCards.css";

export type ActionCardHandlers = Partial<Record<ActionCardId, () => void>>;

export type ActionCardsProps = {
  cards: readonly SmartActionCard[];
  handlers?: ActionCardHandlers;
  onAction?: (cardId: ActionCardId) => void;
  busyCardId?: ActionCardId | null;
  heading?: string;
  hideHeading?: boolean;
};

type IconProps = SVGProps<SVGSVGElement>;

function CardSvg({ children, ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.9}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="action-card-icon"
      {...props}
    >
      {children}
    </svg>
  );
}

function ActionCardIcon({ id }: { id: ActionCardId }) {
  switch (id) {
    case "crop-screenshot":
      return (
        <CardSvg>
          <path d="M6 3v12a3 3 0 0 0 3 3h12" />
          <path d="M18 21V9a3 3 0 0 0-3-3H3" />
        </CardSvg>
      );
    case "straighten-poster":
      return (
        <CardSvg>
          <path d="M5 6.5 19 4v16l-14-2.5V6.5Z" />
          <path d="M9 12h6" />
        </CardSvg>
      );
    case "run-visual-scan":
    case "run-deep-scan":
      return (
        <CardSvg>
          <path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z" />
          <circle cx="12" cy="12" r="2.8" />
        </CardSvg>
      );
    case "gps-privacy-scrubber":
      return (
        <CardSvg>
          <path d="M12 21s-6-5.6-6-10.5a6 6 0 1 1 12 0C18 15.4 12 21 12 21Z" />
          <circle cx="12" cy="10.5" r="2.2" />
        </CardSvg>
      );
    case "messaging-stripped-tip":
    case "verify-source-tip":
      return (
        <CardSvg>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 10.5v5.5" />
          <circle cx="12" cy="7.5" r="0.6" fill="currentColor" stroke="none" />
        </CardSvg>
      );
  }
}

export function ActionCards({
  cards,
  handlers,
  onAction,
  busyCardId = null,
  heading = "What to do next",
  hideHeading = false,
}: ActionCardsProps) {
  if (cards.length === 0) return null;

  return (
    <section className="action-cards" aria-label={heading}>
      {!hideHeading ? <h4 className="action-cards-heading">{heading}</h4> : null}
      <ul className="action-cards-list" role="list">
        {cards.map((card) => {
          const clickHandler =
            handlers?.[card.id] ?? (onAction ? () => onAction(card.id) : undefined);
          const isActionable =
            card.kind === "action" && Boolean(card.ctaLabel) && Boolean(clickHandler);
          const isBusy = busyCardId === card.id;

          return (
            <li
              key={card.id}
              className="action-card"
              data-card-id={card.id}
              data-emphasis={card.emphasis}
              data-kind={card.kind}
            >
              <div className="action-card-body">
                <div className="action-card-top">
                  <span className="action-card-icon-wrap" aria-hidden="true">
                    <ActionCardIcon id={card.id} />
                  </span>
                  <div className="action-card-titles">
                    <span className="action-card-title">{card.title}</span>
                    {card.badge ? (
                      <span className="action-card-badge" data-emphasis={card.emphasis}>
                        {card.badge}
                      </span>
                    ) : null}
                  </div>
                </div>
                <p className="action-card-desc">{card.description}</p>
              </div>

              {isActionable && clickHandler && card.ctaLabel ? (
                <div className="action-card-cta-wrap">
                  <button
                    type="button"
                    className={
                      card.emphasis === "primary"
                        ? "action-card-btn action-card-btn-primary"
                        : card.emphasis === "caution"
                          ? "action-card-btn action-card-btn-caution"
                          : "action-card-btn"
                    }
                    disabled={isBusy}
                    aria-busy={isBusy || undefined}
                    onClick={clickHandler}
                  >
                    {isBusy ? "Working…" : card.ctaLabel}
                  </button>
                </div>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
