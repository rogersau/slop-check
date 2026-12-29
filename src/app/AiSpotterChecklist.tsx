import { useId, useState } from "react";
import "./AiSpotterChecklist.css";

export type AiSpotterChecklistProps = {
  /** Whether the checklist starts expanded (default: false). */
  defaultOpen?: boolean;
  /** Optional scanId so ticks reset cleanly when inspecting a different picture. */
  scanId?: string | null;
};

type ChecklistItem = {
  id: string;
  title: string;
  hint: string;
};

const CHECKLIST_ITEMS: readonly ChecklistItem[] = [
  {
    id: "hands-fingers",
    title: "Hands, fingers & small details",
    hint: "Count fingers, earrings, glasses frames, and teeth. AI pictures often blend fingers together, mismatch earrings, or bend frames awkwardly.",
  },
  {
    id: "text-signs",
    title: "Words, signs & labels",
    hint: "Zoom in on shop signs, T-shirts, license plates, or food packaging. Garbled letters, odd spelling, or wavy lines are common AI clues.",
  },
  {
    id: "lighting-shadows",
    title: "Lighting & shadows",
    hint: "Check which way shadows fall and how light hits faces. AI images sometimes show shadows pointing in different directions or overly smooth, waxy skin.",
  },
  {
    id: "backgrounds-reflections",
    title: "Backgrounds & reflections",
    hint: "Look at mirrors, sunglasses, water, and distant people. Objects can fade away behind someone, reflections may not match, or background faces may look warped.",
  },
  {
    id: "repeating-textures",
    title: "Repeating patterns & textures",
    hint: "Scan crowds, hair strands, fabric weaves, leaves, or brick walls. AI can repeat identical shapes or turn fine textures into blurry swirls.",
  },
  {
    id: "source-scam-context",
    title: "Source & too-good-to-be-true context",
    hint: "Ask who posted it and why. Viral outrage stories, celebrity giveaways, miracle products, or emotional appeals with no trusted news source are common AI-scam red flags.",
  },
];

export function AiSpotterChecklist({
  defaultOpen = false,
  scanId = null,
}: AiSpotterChecklistProps) {
  const headingId = useId();
  const panelId = useId();
  const [open, setOpen] = useState(defaultOpen);
  const [selection, setSelection] = useState<{
    scanId: string | null;
    checkedIds: string[];
  }>({ scanId, checkedIds: [] });

  const checkedIds = selection.scanId === scanId ? selection.checkedIds : [];
  const checkedCount = checkedIds.length;

  function toggleItem(id: string) {
    setSelection((prev) => {
      const current = prev.scanId === scanId ? prev.checkedIds : [];
      const next = current.includes(id) ? current.filter((item) => item !== id) : [...current, id];
      return { scanId, checkedIds: next };
    });
  }

  function clearAll() {
    setSelection({ scanId, checkedIds: [] });
  }

  const takeawayText =
    checkedCount === 0
      ? "Tick anything that looks unusual as you look closely at the picture."
      : checkedCount === 1
        ? "You spotted 1 unusual detail. Real photos can have quirks too — check the source before deciding."
        : `You spotted ${checkedCount} unusual details. Several visual clues together are a strong reason to double-check the source before trusting or sharing it.`;

  return (
    <section className="spotter-checklist" aria-labelledby={headingId}>
      <button
        type="button"
        className="spotter-toggle"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((current) => !current)}
      >
        <span className="spotter-toggle-copy">
          <span id={headingId} className="spotter-toggle-title">
            How to spot AI with your own eyes
          </span>
          <span className="spotter-toggle-sub">
            6 quick things to look for — no tech knowledge needed
          </span>
        </span>
        <span className="spotter-toggle-meta">
          {checkedCount > 0 ? (
            <span className="spotter-count-pill">
              {checkedCount} of {CHECKLIST_ITEMS.length}
            </span>
          ) : null}
          <span className="spotter-chevron" aria-hidden="true" />
        </span>
      </button>

      {open ? (
        <div id={panelId} className="spotter-panel">
          <ul className="spotter-list" role="list">
            {CHECKLIST_ITEMS.map((item) => {
              const checked = checkedIds.includes(item.id);
              return (
                <li key={item.id} className="spotter-list-item">
                  <label className="spotter-item" data-checked={checked || undefined}>
                    <input
                      type="checkbox"
                      className="spotter-checkbox"
                      checked={checked}
                      onChange={() => toggleItem(item.id)}
                    />
                    <span className="spotter-item-text">
                      <span className="spotter-item-title">{item.title}</span>
                      <span className="spotter-item-hint">{item.hint}</span>
                    </span>
                  </label>
                </li>
              );
            })}
          </ul>

          <div className="spotter-summary-bar" role="status" aria-live="polite">
            <p className="spotter-takeaway">{takeawayText}</p>
            {checkedCount > 0 ? (
              <button type="button" className="spotter-clear-btn" onClick={clearAll}>
                Clear ticks
              </button>
            ) : null}
          </div>

          <p className="spotter-caveat">
            <strong>Keep in mind:</strong> Real photos can also look unusual because of motion blur,
            phone HDR processing, wide-angle lenses, compression, or heavy editing. Visual clues are
            a helpful guide, never proof by themselves.
          </p>
        </div>
      ) : null}
    </section>
  );
}
