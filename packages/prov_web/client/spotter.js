import { h, clear } from "./dom.js";

const CHECKLIST_ITEMS = [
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

const selectionByScan = new Map();

export function renderSpotterChecklist(container, scanId, { defaultOpen = true } = {}) {
  clear(container);
  const key = scanId || "default";
  if (!selectionByScan.has(key)) selectionByScan.set(key, new Set());
  let open = defaultOpen;

  const root = h("section", { class: "spotter-checklist", "aria-label": "How to spot AI with your own eyes" });
  container.appendChild(root);

  function paint() {
    clear(root);
    const checked = selectionByScan.get(key);
    const count = checked.size;
    const takeaway =
      count === 0
        ? "Tick anything that looks unusual as you look closely at the picture."
        : count === 1
          ? "You spotted 1 unusual detail. Real photos can have quirks too — check the source before deciding."
          : `You spotted ${count} unusual details. Several visual clues together are a strong reason to double-check the source before trusting or sharing it.`;

    const toggleBtn = h(
      "button",
      {
        type: "button",
        class: "spotter-toggle",
        "aria-expanded": open ? "true" : "false",
        onClick: () => {
          open = !open;
          paint();
        },
      },
      h(
        "span",
        { class: "spotter-toggle-copy" },
        h("span", { class: "spotter-toggle-title" }, "How to spot AI with your own eyes"),
        h(
          "span",
          { class: "spotter-toggle-sub" },
          "6 quick visual checks anyone can do — especially useful when a file has no digital record.",
        ),
      ),
      h(
        "span",
        { class: "spotter-toggle-meta" },
        count > 0 ? h("span", { class: "spotter-count spotter-count-pill" }, `${count} spotted`) : null,
        h("span", { class: "spotter-chevron", "aria-hidden": "true" }),
      ),
    );
    root.appendChild(toggleBtn);

    if (!open) return;

    const list = h(
      "ul",
      { class: "spotter-list" },
      CHECKLIST_ITEMS.map((item) => {
        const isChecked = checked.has(item.id);
        return h(
          "li",
          { class: "spotter-list-item" },
          h(
            "label",
            { class: "spotter-item", dataset: { checked: isChecked ? "true" : "false" } },
            h("input", {
              type: "checkbox",
              class: "spotter-checkbox",
              checked: isChecked,
              onChange: () => {
                if (checked.has(item.id)) checked.delete(item.id);
                else checked.add(item.id);
                paint();
              },
            }),
            h(
              "span",
              { class: "spotter-item-text" },
              h("span", { class: "spotter-item-title" }, item.title),
              h("span", { class: "spotter-item-hint" }, item.hint),
            ),
          ),
        );
      }),
    );

    root.appendChild(
      h(
        "div",
        { class: "spotter-panel" },
        list,
        h(
          "div",
          { class: "spotter-footer", role: "status", "aria-live": "polite" },
          h("p", { class: "spotter-takeaway" }, takeaway),
          count > 0
            ? h(
                "button",
                {
                  type: "button",
                  class: "button-quiet spotter-clear-btn",
                  onClick: () => {
                    checked.clear();
                    paint();
                  },
                },
                "Clear ticks",
              )
            : null,
        ),
        h(
          "p",
          { class: "spotter-caveat" },
          h("strong", {}, "Keep in mind: "),
          "Real photos can also look unusual because of motion blur, phone HDR processing, wide-angle lenses, compression, or heavy editing. Visual clues are a helpful guide, never proof by themselves.",
        ),
      ),
    );
  }

  paint();
  return root;
}
