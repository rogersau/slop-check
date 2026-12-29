// Small, explicit DOM helpers. Untrusted strings are only ever written as
// text nodes via `textContent` — never with `innerHTML`.

const SVG_NS = "http://www.w3.org/2000/svg";

const DIRECT_PROPS = new Set([
  "value",
  "checked",
  "selected",
  "disabled",
  "hidden",
  "readOnly",
  "multiple",
  "indeterminate",
]);

function applyProp(el, key, value) {
  if (value === null || value === undefined || value === false) {
    if (key === "checked" || key === "selected" || key === "disabled" || key === "multiple" || key === "hidden") {
      el[key] = Boolean(value);
    }
    return;
  }
  if (key === "class" || key === "className") {
    el.setAttribute("class", String(value));
    return;
  }
  if (key === "style" && typeof value === "object") {
    for (const [prop, val] of Object.entries(value)) {
      if (val !== null && val !== undefined) {
        const cssProp = prop.startsWith("--") ? prop : prop.replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`);
        el.style.setProperty(cssProp, String(val));
      }
    }
    return;
  }
  if (key === "dataset" && typeof value === "object") {
    for (const [dk, dv] of Object.entries(value)) {
      if (dv !== null && dv !== undefined) el.dataset[dk] = String(dv);
    }
    return;
  }
  if (key === "attrs" && typeof value === "object") {
    for (const [ak, av] of Object.entries(value)) {
      if (av !== null && av !== undefined && av !== false) el.setAttribute(ak, String(av));
    }
    return;
  }
  if (key.startsWith("on") && typeof value === "function") {
    const eventName = key.slice(2).toLowerCase();
    el.addEventListener(eventName, value);
    return;
  }
  if (DIRECT_PROPS.has(key)) {
    el[key] = value;
    return;
  }
  if (value === true) {
    el.setAttribute(key, "");
    return;
  }
  el.setAttribute(key, String(value));
}

function appendChild(parent, child) {
  if (child === null || child === undefined || child === false) return;
  if (Array.isArray(child)) {
    for (const c of child) appendChild(parent, c);
    return;
  }
  if (child instanceof Node) {
    parent.appendChild(child);
    return;
  }
  parent.appendChild(document.createTextNode(String(child)));
}

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  if (props && typeof props === "object" && !(props instanceof Node) && !Array.isArray(props)) {
    for (const [k, v] of Object.entries(props)) applyProp(el, k, v);
  } else if (props !== undefined && props !== null) {
    appendChild(el, props);
  }
  for (const c of children) appendChild(el, c);
  return el;
}

export function svg(tag, props, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  if (props && typeof props === "object") {
    for (const [k, v] of Object.entries(props)) {
      if (k === "onClick" && typeof v === "function") {
        el.addEventListener("click", v);
      } else if (v !== null && v !== undefined && v !== false) {
        el.setAttribute(k, String(v));
      }
    }
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (c instanceof Node) el.appendChild(c);
    else el.appendChild(document.createTextNode(String(c)));
  }
  return el;
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function replaceChildren(el, ...children) {
  clear(el);
  for (const c of children) appendChild(el, c);
  return el;
}

export function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatNumber(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return "";
  return v.toLocaleString("en-US");
}

export function debounce(fn, ms) {
  let timer = null;
  const wrapped = (...args) => {
    if (timer !== null) clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      fn(...args);
    }, ms);
  };
  wrapped.cancel = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  };
  wrapped.flush = (...args) => {
    wrapped.cancel();
    fn(...args);
  };
  return wrapped;
}

export function uid(prefix = "id") {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export function blobUrlFromBytes(bytes, mime) {
  const copy = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  return URL.createObjectURL(new Blob([copy], { type: mime || "application/octet-stream" }));
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = h("a", { href: url, download: filename, class: "visually-hidden" });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export function downloadBytes(bytes, filename, mime) {
  const copy = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  downloadBlob(new Blob([copy], { type: mime || "application/octet-stream" }), filename);
}

export function downloadText(text, filename, mime) {
  downloadBlob(new Blob([String(text)], { type: mime || "text/plain;charset=utf-8" }), filename);
}

export function dataUrlToBytes(dataUrl) {
  const comma = dataUrl.indexOf(",");
  if (comma < 0) throw new Error("Invalid data URL");
  const meta = dataUrl.slice(0, comma);
  const body = dataUrl.slice(comma + 1);
  if (meta.includes(";base64")) {
    const bin = atob(body);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new TextEncoder().encode(decodeURIComponent(body));
}

export async function copyText(text) {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(String(text));
      return true;
    }
  } catch {
    // Fall through to legacy copy path.
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = String(text);
    ta.setAttribute("readonly", "");
    ta.className = "visually-hidden";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

export function setStatus(el, message, tone = "neutral") {
  if (!el) return;
  el.textContent = message || "";
  if (tone) el.dataset.tone = tone;
}

export function sectionHeading(kicker, title, extra) {
  return h(
    "div",
    { class: "section-head" },
    h(
      "div",
      { class: "section-head-copy" },
      kicker ? h("span", { class: "eyebrow" }, kicker) : null,
      h("h3", { class: "section-title" }, title),
      extra ? h("p", { class: "section-sub" }, extra) : null,
    ),
  );
}

export function badge(text, tone = "neutral") {
  return h("span", { class: "pf-badge", dataset: { tone } }, text);
}

export function humanEnum(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_-]+/g, " ")
    .trim();
}

export function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}
