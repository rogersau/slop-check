import { svg } from "./dom.js";

const SHAPES = {
  lock: [
    ["rect", { x: 5, y: 11, width: 14, height: 10, rx: 2 }],
    ["path", { d: "M8 11V7a4 4 0 0 1 8 0v4" }],
  ],
  shield: [
    ["path", { d: "M12 3 5 6v6c0 4.6 3 7.8 7 9 4-1.2 7-4.4 7-9V6l-7-3Z" }],
    ["path", { d: "m9.2 12.2 1.9 1.9 3.8-4" }],
  ],
  eye: [
    ["path", { d: "M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6-9.5-6-9.5-6Z" }],
    ["circle", { cx: 12, cy: 12, r: 2.8 }],
  ],
  info: [
    ["circle", { cx: 12, cy: 12, r: 9 }],
    ["path", { d: "M12 10.5v5.5" }],
    ["circle", { cx: 12, cy: 7.5, r: 0.8, fill: "currentColor", stroke: "none" }],
  ],
  alert: [
    ["path", { d: "M12 3.5 21 19a1.4 1.4 0 0 1-1.2 2.1H4.2A1.4 1.4 0 0 1 3 19L12 3.5Z" }],
    ["path", { d: "M12 9.5v4.5" }],
    ["circle", { cx: 12, cy: 17, r: 0.8, fill: "currentColor", stroke: "none" }],
  ],
  download: [
    ["path", { d: "M12 3v12" }],
    ["path", { d: "m7 10 5 5 5-5" }],
    ["path", { d: "M4 20h16" }],
  ],
  copy: [
    ["rect", { x: 8, y: 8, width: 11, height: 12, rx: 2 }],
    ["path", { d: "M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h2" }],
  ],
  refresh: [
    ["path", { d: "M21 12a9 9 0 1 1-2.64-6.36" }],
    ["path", { d: "M21 3v6h-6" }],
  ],
  sun: [
    ["circle", { cx: 12, cy: 12, r: 4 }],
    ["path", { d: "M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" }],
  ],
  moon: [["path", { d: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" }]],
  auto: [
    ["circle", { cx: 12, cy: 12, r: 9 }],
    ["path", { d: "M12 3v18" }],
    ["path", { d: "M12 3a9 9 0 0 1 0 18Z", fill: "currentColor", stroke: "none" }],
  ],
  file: [
    ["path", { d: "M6 3h8l4 4v14H6z" }],
    ["path", { d: "M14 3v4h4" }],
    ["path", { d: "M9 12h6M9 16h6" }],
  ],
  compare: [
    ["rect", { x: 3, y: 4, width: 7, height: 16, rx: 1 }],
    ["rect", { x: 14, y: 4, width: 7, height: 16, rx: 1 }],
    ["path", { d: "M12 3v18" }],
  ],
  plus: [["path", { d: "M12 5v14M5 12h14" }]],
  image: [
    ["rect", { x: 3, y: 4, width: 18, height: 16, rx: 2 }],
    ["circle", { cx: 8.5, cy: 9.5, r: 1.6 }],
    ["path", { d: "m4 17 5-5 4 4 2-2 5 5" }],
  ],
  microscope: [
    ["path", { d: "M6 18h12" }],
    ["path", { d: "M9 18a6 6 0 0 1 6-11" }],
    ["path", { d: "m12 4 3 3-3 3-3-3z" }],
    ["path", { d: "M14 18v-2" }],
  ],
  sliders: [["path", { d: "M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6" }]],
  pin: [
    ["path", { d: "M12 21s7-6.2 7-12a7 7 0 1 0-14 0c0 5.8 7 12 7 12Z" }],
    ["circle", { cx: 12, cy: 9, r: 2.5 }],
  ],
  arrowUpRight: [
    ["path", { d: "M7 17 17 7" }],
    ["path", { d: "M8 7h9v9" }],
  ],
  check: [
    ["circle", { cx: 12, cy: 12, r: 9 }],
    ["path", { d: "m8.5 12.2 2.3 2.3 4.7-4.8" }],
  ],
  x: [["path", { d: "m6 6 12 12M18 6 6 18" }]],
  scissors: [
    ["circle", { cx: 6, cy: 6, r: 2.5 }],
    ["circle", { cx: 6, cy: 18, r: 2.5 }],
    ["path", { d: "M8 7.5 20 18M8 16.5 20 6" }],
  ],
  crop: [
    ["path", { d: "M6 2v16a2 2 0 0 0 2 2h14" }],
    ["path", { d: "M2 6h16a2 2 0 0 1 2 2v14" }],
  ],
  scan: [
    ["path", { d: "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" }],
    ["path", { d: "M4 12h16" }],
  ],
  upload: [
    ["path", { d: "M12 21V9" }],
    ["path", { d: "m7 14 5-5 5 5" }],
    ["path", { d: "M4 5h16" }],
  ],
  keyboard: [
    ["rect", { x: 2, y: 6, width: 20, height: 12, rx: 2 }],
    ["path", { d: "M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 14h10" }],
  ],
  link: [
    ["path", { d: "M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" }],
    ["path", { d: "M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" }],
  ],
  arrowRight: [
    ["path", { d: "M5 12h14" }],
    ["path", { d: "m12 5 7 7-7 7" }],
  ],
};

export function icon(name, className = "") {
  const shapes = SHAPES[name] || SHAPES.info;
  return svg(
    "svg",
    {
      viewBox: "0 0 24 24",
      width: "16",
      height: "16",
      fill: "none",
      stroke: "currentColor",
      "stroke-width": "2",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      "aria-hidden": "true",
      class: className ? `icon ${className}` : "icon",
    },
    ...shapes.map(([tag, attrs]) => svg(tag, attrs)),
  );
}
