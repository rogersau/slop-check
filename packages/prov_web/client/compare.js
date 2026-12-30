import {
  h,
  clear,
  formatBytes,
  formatNumber,
  humanEnum,
  badge,
  downloadBytes,
  dataUrlToBytes,
  debounce,
  blobUrlFromBytes,
  clamp,
} from "./dom.js";
import { icon } from "./icons.js";
import { LoupeView } from "./loupe.js";
import { headlineKindKebab } from "./session.js";

const compareCache = new Map();

function pairKey(a, b, gain) {
  return `${a.id}|${b.id}|${gain}`;
}

function diffLabel(diff) {
  const map = {
    Kept: "✓ Kept",
    Stripped: "↘ Stripped",
    Changed: "≠ Changed",
    Added: "+ Added",
    Absent: "— Not in either",
  };
  return map[diff] || humanEnum(diff || "");
}

function summarizeItemFacts(item, report) {
  const info = report?.image_info || {};
  const width = info.width || item.width || 0;
  const height = info.height || item.height || 0;
  const bytes = info.bytes || item.bytes.length;
  return `${formatNumber(width)} × ${formatNumber(height)} · ${formatBytes(bytes)} · ${humanEnum(info.format || "image")}`;
}

export function renderCompareView(container, ctx) {
  clear(container);
  const store = ctx.store;
  const items = store.items;
  let destroyers = [];
  let mode = "side-by-side";
  let gain = 5;

  function cleanupDestructors() {
    for (const fn of destroyers) {
      try {
        fn();
      } catch {
        // Ignore.
      }
    }
    destroyers = [];
  }

  function resolveInitialPair() {
    const saved = typeof ctx.getComparePair === "function" ? ctx.getComparePair() : null;
    const valid = (id) => Boolean(id && store.get(id));
    let a = saved && valid(saved[0]) ? saved[0] : null;
    let b = saved && valid(saved[1]) ? saved[1] : null;
    const done = items.filter((it) => it.status === "done");
    if (!a) {
      const active = store.activeId && store.get(store.activeId) ? store.activeId : null;
      a = active || (done[0] && done[0].id) || (items[0] && items[0].id) || null;
    }
    if (!b) {
      const candidates = done.length >= 2 ? done : items;
      b = (candidates.find((it) => it.id !== a) || {}).id || null;
    }
    if (a && b && a === b) {
      const other = items.find((it) => it.id !== a);
      b = other ? other.id : null;
    }
    return [a, b];
  }

  let [pairA, pairB] = resolveInitialPair();
  let lastCompareError = null;
  let currentCompare = null;

  function persist() {
    if (typeof ctx.persistComparePair === "function") ctx.persistComparePair([pairA, pairB]);
  }

  function getCompare(a, b, gainValue) {
    if (!a || !b) return null;
    const key = pairKey(a, b, gainValue);
    if (compareCache.has(key)) return compareCache.get(key);
    try {
      const res = ctx.wasm.compareJson(a.bytes, b.bytes, gainValue);
      compareCache.set(key, res);
      return res;
    } catch (err) {
      lastCompareError = err && err.message ? err.message : "Compare failed.";
      return null;
    }
  }

  const root = h("section", { class: "compare-view", id: "compare-view", "aria-labelledby": "compare-title" });
  const headerSlot = h("div", { class: "compare-controls-slot" });
  const bodySlot = h("div", { class: "compare-body" });
  root.append(
    h(
      "div",
      { class: "compare-head" },
      h(
        "div",
        {},
        h("span", { class: "eyebrow" }, icon("compare"), "Side-by-side comparison"),
        h("h2", { id: "compare-title", class: "section-title" }, "Compare images"),
        h(
          "p",
          { class: "section-sub" },
          "Pick any two images from the session queue or upload new A/B files. Compare C2PA, metadata, pHash/dHash, and locally generated pixel-diff heatmaps.",
        ),
      ),
    ),
    headerSlot,
    bodySlot,
  );
  container.appendChild(root);

  function optionList(selectedId) {
    return [
      h("option", { value: "" }, "Select image…"),
      ...items.map((it, idx) =>
        h("option", { value: it.id, selected: it.id === selectedId }, `${String(idx + 1).padStart(2, "0")} · ${it.label}`),
      ),
    ];
  }

  const selectA = h(
    "select",
    {
      id: "compare-select-a",
      "aria-label": "Compare Image A",
      onChange: (event) => {
        pairA = event.target.value || null;
        persist();
        renderAll();
      },
    },
    optionList(pairA),
  );
  const selectB = h(
    "select",
    {
      id: "compare-select-b",
      "aria-label": "Compare Image B",
      onChange: (event) => {
        pairB = event.target.value || null;
        persist();
        renderAll();
      },
    },
    optionList(pairB),
  );

  const MAX_COMPARE_BYTES = 10 * 1024 * 1024;

  async function handleUpload(slot, event) {
    const file = event.target.files && event.target.files[0];
    event.target.value = "";
    if (!file) return;
    if (typeof file.size === "number" && file.size > MAX_COMPARE_BYTES) {
      lastCompareError = `File exceeds the ${Math.round(MAX_COMPARE_BYTES / (1024 * 1024))} MB limit.`;
      if (typeof ctx.forceRender === "function") ctx.forceRender();
      else renderAll();
      return;
    }
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const id = await ctx.addBytes(bytes, file.name || "Selected image", "file", {
        compareSlot: slot,
        preserveView: true,
        noSelect: true,
      });
      if (id) {
        if (slot === "a") pairA = id;
        else pairB = id;
        persist();
      }
    } catch (err) {
      lastCompareError = err && err.message ? err.message : "File could not be read for comparison.";
    }
    if (typeof ctx.forceRender === "function") ctx.forceRender();
    else renderAll();
  }

  const fileInputA = h("input", {
    id: "compare-file-a",
    type: "file",
    accept: "image/jpeg,image/png,image/webp,image/avif",
    onChange: (event) => {
      void handleUpload("a", event);
    },
  });
  const fileInputB = h("input", {
    id: "compare-file-b",
    type: "file",
    accept: "image/jpeg,image/png,image/webp,image/avif",
    onChange: (event) => {
      void handleUpload("b", event);
    },
  });

  const swapBtn = h(
    "button",
    {
      type: "button",
      class: "button button-small",
      id: "compare-swap-btn",
      onClick: () => {
        const tmp = pairA;
        pairA = pairB;
        pairB = tmp;
        persist();
        renderAll();
      },
    },
    icon("refresh"),
    "Swap A / B",
  );

  const modeButtons = [
    ["side-by-side", "Side by side"],
    ["split", "Split curtain"],
    ["diff", "Pixel diff"],
  ].map(([id, label]) =>
    h(
      "button",
      {
        type: "button",
        class: "segmented-btn",
        dataset: { compareMode: id },
        "aria-pressed": mode === id ? "true" : "false",
        onClick: () => {
          mode = id;
          renderAll();
        },
      },
      label,
    ),
  );

  function renderControls() {
    for (const btn of modeButtons) {
      btn.setAttribute("aria-pressed", btn.dataset.compareMode === mode ? "true" : "false");
    }
    clear(headerSlot);
    headerSlot.appendChild(
      h(
        "div",
        { class: "compare-controls card" },
        h(
          "div",
          { class: "compare-pair-grid" },
          h(
            "label",
            { class: "field-label", for: "compare-select-a" },
            "Image A (reference)",
            selectA,
            h(
              "span",
              { class: "file-pick-row" },
              h("span", { class: "small muted" }, "or upload A:"),
              fileInputA,
            ),
          ),
          h(
            "label",
            { class: "field-label", for: "compare-select-b" },
            "Image B (copy)",
            selectB,
            h(
              "span",
              { class: "file-pick-row" },
              h("span", { class: "small muted" }, "or upload B:"),
              fileInputB,
            ),
          ),
        ),
        h(
          "div",
          { class: "compare-toolbar" },
          h("div", { class: "segmented-group", role: "group", "aria-label": "Compare visual mode" }, ...modeButtons),
          swapBtn,
        ),
      ),
    );
  }

  function buildSideBySide(a, b) {
    const renderSide = (item, label, report) => {
      const hl = report && report.headline;
      const kind = headlineKindKebab(hl?.kind || "Incomplete");
      return h(
        "figure",
        { class: "compare-side-card" },
        h(
          "div",
          { class: "compare-side-head" },
          h("strong", {}, `Image ${label} · ${item.label}`),
          hl ? badge(humanEnum(hl.kind || ""), kind === "credentials" ? "ok" : kind.startsWith("ai") ? "ai" : "neutral") : null,
        ),
        item.previewUrl
          ? h("img", { src: item.previewUrl, alt: `Image ${label} preview`, class: "compare-side-img" })
          : h("div", { class: "specimen-missing" }, "Preview unavailable"),
        h("figcaption", { class: "small muted" }, hl ? `${hl.title} — ${hl.detail}` : summarizeItemFacts(item, report)),
      );
    };
    return h("div", { class: "compare-side-grid" }, renderSide(a, "A", currentCompare?.left), renderSide(b, "B", currentCompare?.right));
  }

  function buildSplit(a, b) {
    const stage = h(
      "div",
      { class: "compare-split-stage", id: "compare-split-stage" },
      a.previewUrl ? h("img", { src: a.previewUrl, alt: "Image A", class: "compare-split-img", draggable: "false" }) : null,
      b.previewUrl
        ? h("img", { src: b.previewUrl, alt: "Image B", class: "compare-split-img compare-split-overlay", draggable: "false" })
        : null,
      h("span", { class: "compare-split-tag compare-split-tag-a" }, "A"),
      h("span", { class: "compare-split-tag compare-split-tag-b" }, "B"),
      h("span", { class: "compare-split-line", "aria-hidden": "true" }, h("span", { class: "compare-split-grip" }, "⇔")),
    );
    stage.style.setProperty("--split", "50%");
    const valueEl = h("span", { class: "mono" }, "50%");
    const slider = h("input", {
      type: "range",
      id: "compare-split",
      min: "0",
      max: "100",
      step: "1",
      value: "50",
      "aria-label": "Compare split curtain position",
      onInput: (event) => {
        const v = clamp(Number(event.target.value), 0, 100);
        valueEl.textContent = `${v}%`;
        stage.style.setProperty("--split", `${v}%`);
      },
    });
    let dragging = false;
    const updateFromPointer = (event) => {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0) return;
      const v = Math.round(clamp((event.clientX - rect.left) / rect.width, 0, 1) * 100);
      slider.value = String(v);
      valueEl.textContent = `${v}%`;
      stage.style.setProperty("--split", `${v}%`);
    };
    stage.addEventListener("pointerdown", (event) => {
      dragging = true;
      try {
        stage.setPointerCapture(event.pointerId);
      } catch {
        // ignore
      }
      updateFromPointer(event);
    });
    stage.addEventListener("pointermove", (event) => {
      if (dragging) updateFromPointer(event);
    });
    stage.addEventListener("pointerup", () => {
      dragging = false;
    });
    stage.addEventListener("pointercancel", () => {
      dragging = false;
    });
    return h(
      "div",
      { class: "compare-split-wrap" },
      stage,
      h("div", { class: "forensic-control-row" }, h("label", { for: "compare-split", class: "control-label" }, "Split curtain", valueEl), slider),
      h("p", { class: "small muted" }, "Drag across the stage or slider to reveal A on the left and B on the right."),
    );
  }

  function buildDiffPanel(a, b) {
    const gainGroup = h("div", { class: "segmented-group", role: "group", "aria-label": "Pixel diff heatmap gain" });
    for (const g of [1, 5, 15]) {
      gainGroup.appendChild(
        h(
          "button",
          {
            type: "button",
            class: "segmented-btn",
            dataset: { gain: String(g) },
            "aria-pressed": gain === g ? "true" : "false",
            onClick: () => {
              gain = g;
              renderAll();
            },
          },
          `${g}×`,
        ),
      );
    }
    const pd = currentCompare?.pixel_diff;
    const heatUrl = currentCompare?.diff_heatmap_data_url;
    const downloadBtn = h(
      "button",
      {
        type: "button",
        class: "button button-small",
        id: "compare-download-diff",
        disabled: !(currentCompare && currentCompare.diff_heatmap_png_base64),
        onClick: () => {
          const b64 = currentCompare && currentCompare.diff_heatmap_png_base64;
          if (!b64) return;
          const bytes = dataUrlToBytes(`data:image/png;base64,${b64}`);
          downloadBytes(bytes, `pixel-diff-${gain}x.png`, "image/png");
        },
      },
      icon("download"),
      "Download diff PNG",
    );
    return h(
      "div",
      { class: "compare-diff-panel", id: "compare-diff-panel" },
      h(
        "div",
        { class: "compare-diff-toolbar" },
        h("span", { class: "control-label" }, "Diff heatmap gain"),
        gainGroup,
        downloadBtn,
      ),
      heatUrl
        ? h("img", { src: heatUrl, alt: `Pixel diff heatmap at ${gain}× gain`, class: "compare-diff-img", id: "compare-diff-img" })
        : h(
            "div",
            { class: "compare-diff-empty" },
            "Pixel diff heatmap unavailable — images may have different dimensions or could not be decoded within bounds.",
          ),
      pd
        ? h(
            "dl",
            { class: "kv-grid compare-diff-stats" },
            h("dt", {}, "Dimensions match"),
            h("dd", {}, pd.dimensions_match ? "Yes" : `No (${pd.width_a}×${pd.height_a} vs ${pd.width_b}×${pd.height_b})`),
            h("dt", {}, "RMSE"),
            h("dd", {}, Number(pd.rmse).toFixed(4)),
            h("dt", {}, "PSNR"),
            h("dd", {}, `${Number(pd.psnr_db).toFixed(2)} dB`),
            h("dt", {}, "Changed pixels"),
            h("dd", {}, `${Number(pd.changed_pixels_pct).toFixed(2)}%`),
            h("dt", {}, "Mean / max delta"),
            h("dd", {}, `${Number(pd.mean_delta).toFixed(3)} / ${pd.max_delta}`),
            h("dt", {}, "Summary"),
            h("dd", {}, pd.summary || ""),
          )
        : h("p", { class: "small muted" }, "No pixel diff metrics were returned."),
    );
  }

  function buildCompareTable(compareReport) {
    const rows = compareReport?.rows || [];
    const groups = [];
    for (const row of rows) {
      let grp = groups.find((g) => g.name === row.group);
      if (!grp) {
        grp = { name: row.group, rows: [] };
        groups.push(grp);
      }
      grp.rows.push(row);
    }
    return h(
      "section",
      { class: "card compare-table-card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("span", { class: "eyebrow" }, "Grouped evidence diff"),
          h("h3", { class: "section-title" }, "Comparison table"),
          h("p", { class: "section-sub" }, compareReport?.summary || ""),
        ),
        badge(compareReport?.identical_bytes ? "Identical bytes" : "Differences checked", compareReport?.identical_bytes ? "ok" : "neutral"),
      ),
      groups.map((group) =>
        h(
          "section",
          { class: "compare-group" },
          h("h4", {}, group.name),
          h(
            "div",
            { class: "table-wrap" },
            h(
              "table",
              { class: "data-table compare-table" },
              h(
                "thead",
                {},
                h("tr", {}, h("th", {}, "Field"), h("th", {}, "Image A"), h("th", {}, "Image B"), h("th", {}, "Diff")),
              ),
              h(
                "tbody",
                {},
                group.rows.map((row) =>
                  h(
                    "tr",
                    { dataset: { diff: String(row.diff || "").toLowerCase() } },
                    h("th", { scope: "row" }, row.label || row.id || ""),
                    h("td", {}, row.left_value || ""),
                    h("td", {}, row.right_value || ""),
                    h("td", {}, h("span", { class: "diff-pill", dataset: { diff: String(row.diff || "").toLowerCase() } }, diffLabel(row.diff))),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  function buildSynchronizedLoupe(a, b) {
    const leftLoupe = new LoupeView({
      bytes: a.bytes,
      mime: a.mime || a.report?.image_info?.mime,
      width: a.width || a.report?.image_info?.width || 0,
      height: a.height || a.report?.image_info?.height || 0,
      showSource: false,
      zoom: 4,
      title: "Image A loupe",
      paneLabel: "Image A",
      onPointChange: (pt) => {
        rightLoupe.setNormalizedPoint(pt.nx, pt.ny, { silent: true });
      },
    });
    const rightLoupe = new LoupeView({
      bytes: b.bytes,
      mime: b.mime || b.report?.image_info?.mime,
      width: b.width || b.report?.image_info?.width || 0,
      height: b.height || b.report?.image_info?.height || 0,
      showSource: false,
      zoom: 4,
      title: "Image B loupe",
      paneLabel: "Image B",
      onPointChange: (pt) => {
        leftLoupe.setNormalizedPoint(pt.nx, pt.ny, { silent: true });
      },
    });
    destroyers.push(() => leftLoupe.destroy());
    destroyers.push(() => rightLoupe.destroy());
    return h(
      "section",
      { class: "card compare-loupe-card", id: "compare-loupe-card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("span", { class: "eyebrow" }, icon("slash"), "Synchronized loupe"),
          h("h3", { class: "section-title" }, "Synchronized loupe A / B"),
          h("p", { class: "section-sub" }, "Drag or click either loupe — both sample the same normalized image coordinates and show exact RGB, HEX, and YCbCr values."),
        ),
      ),
      h("div", { class: "compare-loupe-grid" }, leftLoupe.el, rightLoupe.el),
    );
  }

  function renderBody() {
    clear(bodySlot);
    cleanupDestructors();
    lastCompareError = null;
    currentCompare = null;

    if (!pairA || !pairB) {
      bodySlot.appendChild(
        h(
          "div",
          { class: "card compare-empty" },
          icon("compare"),
          h("h3", { class: "section-title" }, "Pick two images to compare"),
          h(
            "p",
            { class: "section-sub" },
            items.length < 2
              ? "Add another image to the session queue (or use the Upload A / Upload B controls above) to compare C2PA credentials, metadata, hashes, and pixel differences."
              : "Choose Image A and Image B from the session queue above.",
          ),
        ),
      );
      return;
    }

    const a = store.get(pairA);
    const b = store.get(pairB);
    if (!a || !b) {
      bodySlot.appendChild(h("p", { class: "card muted" }, "One of the selected images was removed from the session."));
      return;
    }

    currentCompare = getCompare(a, b, gain);
    if (!currentCompare) {
      bodySlot.appendChild(
        h(
          "p",
          { class: "card inline-status", dataset: { tone: "error" } },
          lastCompareError || "The selected images could not be compared.",
        ),
      );
      return;
    }
    const cmp = currentCompare.compare || {};
    const summaryBar = h(
      "div",
      { class: "compare-summary card", id: "compare-summary" },
      h(
        "div",
        { class: "compare-summary-main" },
        h("strong", {}, `A: ${a.label}`),
        h("span", { class: "mono small" }, `${summarizeItemFacts(a, currentCompare.left)} · pHash ${currentCompare.left?.perceptual_hashes?.phash || "—"}`),
        h("span", { class: "compare-vs" }, "vs"),
        h("strong", {}, `B: ${b.label}`),
        h("span", { class: "mono small" }, `${summarizeItemFacts(b, currentCompare.right)} · pHash ${currentCompare.right?.perceptual_hashes?.phash || "—"}`),
      ),
      h(
        "div",
        { class: "compare-hash-row" },
        badge(cmp.identical_bytes ? "Identical bytes" : "Different bytes", cmp.identical_bytes ? "ok" : "neutral"),
        badge(`pHash distance: ${cmp.phash_distance ?? "—"}`, cmp.phash_distance === 0 ? "ok" : cmp.phash_distance !== null && cmp.phash_distance !== undefined && cmp.phash_distance <= 5 ? "caution" : "neutral"),
        badge(`dHash distance: ${cmp.dhash_distance ?? "—"}`, cmp.dhash_distance === 0 ? "ok" : cmp.dhash_distance !== null && cmp.dhash_distance !== undefined && cmp.dhash_distance <= 5 ? "caution" : "neutral"),
        cmp.similarity_band ? badge(`Similarity: ${humanEnum(cmp.similarity_band)}`, "neutral") : null,
      ),
      h("p", { class: "small muted" }, cmp.summary || ""),
    );

    let visual;
    if (mode === "side-by-side") visual = buildSideBySide(a, b);
    else if (mode === "split") visual = buildSplit(a, b);
    else visual = buildDiffPanel(a, b);

    bodySlot.append(
      summaryBar,
      visual,
      h(
        "div",
        { class: "compare-pair-facts" },
        h(
          "div",
          { class: "card compare-fact-card" },
          h("h4", {}, "Image A verdict"),
          h("p", {}, `${currentCompare.left?.headline?.title || "—"} — ${currentCompare.left?.headline?.detail || ""}`),
        ),
        h(
          "div",
          { class: "card compare-fact-card" },
          h("h4", {}, "Image B verdict"),
          h("p", {}, `${currentCompare.right?.headline?.title || "—"} — ${currentCompare.right?.headline?.detail || ""}`),
        ),
      ),
      buildSynchronizedLoupe(a, b),
      buildCompareTable(cmp),
    );
  }

  function renderAll() {
    selectA.value = pairA || "";
    selectB.value = pairB || "";
    renderControls();
    renderBody();
  }

  renderAll();

  return {
    destroy: cleanupDestructors,
  };
}
