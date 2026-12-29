import { h } from "./dom.js";
import { icon } from "./icons.js";

// Theme preference is persisted in localStorage under `ip-theme` (auto | light | dark).
// There is no inline boot script — the ES module applies the theme as soon as it loads.
const KEY = "ip-theme";
const PREFS = ["auto", "light", "dark"];

export function readThemePref() {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "light" || v === "dark") return v;
  } catch {
    // Storage unavailable: use system preference.
  }
  return "auto";
}

function resolveDark(pref) {
  if (pref === "dark") return true;
  if (pref === "light") return false;
  if (typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  return false;
}

export function applyTheme(pref = readThemePref()) {
  const effective = resolveDark(pref) ? "dark" : "light";
  const root = document.documentElement;
  root.dataset.theme = effective;
  root.dataset.themePref = pref;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", effective === "dark" ? "#0a0b09" : "#0e0e0c");
  window.dispatchEvent(new CustomEvent("app-theme-change", { detail: { pref, effective } }));
  return effective;
}

export function setThemePref(pref) {
  if (!PREFS.includes(pref)) return applyTheme();
  try {
    if (pref === "auto") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, pref);
  } catch {
    // Theme still applies for this session when storage is unavailable.
  }
  return applyTheme(pref);
}

export function toggleTheme() {
  const currentDark = document.documentElement.dataset.theme === "dark";
  return setThemePref(currentDark ? "light" : "dark");
}

export function initTheme() {
  const pref = readThemePref();
  applyTheme(pref);
  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => {
      if (readThemePref() === "auto") applyTheme("auto");
    };
    if (typeof mq.addEventListener === "function") mq.addEventListener("change", onChange);
    else if (typeof mq.addListener === "function") mq.addListener(onChange);
  }
}

export function buildThemeToggle() {
  const legend = h("legend", { class: "visually-hidden" }, "Colour theme");
  const fieldset = h("fieldset", { class: "theme-toggle" }, legend);
  const inputs = [];
  for (const pref of PREFS) {
    const input = h("input", {
      type: "radio",
      name: "app-theme",
      value: pref,
      checked: readThemePref() === pref,
      onChange: () => setThemePref(pref),
    });
    inputs.push(input);
    const label = h(
      "label",
      { class: "theme-option", title: `${pref[0].toUpperCase()}${pref.slice(1)} theme` },
      input,
      icon(pref === "light" ? "sun" : pref === "dark" ? "moon" : "auto"),
      h("span", { class: "theme-option-text" }, pref[0].toUpperCase() + pref.slice(1)),
    );
    fieldset.appendChild(label);
  }
  const refresh = () => {
    const active = readThemePref();
    for (const input of inputs) input.checked = input.value === active;
  };
  window.addEventListener("app-theme-change", refresh);
  window.addEventListener("storage", refresh);
  return { el: fieldset, refresh };
}
