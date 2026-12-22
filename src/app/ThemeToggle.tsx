import { useEffect, useState } from "react";
import { AutoThemeIcon, MoonIcon, SunIcon } from "./icons";

type Pref = "auto" | "light" | "dark";
const KEY = "ip-theme";
const LABELS: Record<Pref, string> = { auto: "Auto", light: "Light", dark: "Dark" };

function readPref(): Pref {
  try {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" ? v : "auto";
  } catch {
    return "auto";
  }
}

function applyTheme(pref: Pref) {
  const dark =
    pref === "dark" ||
    (pref === "auto" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  const root = document.documentElement;
  root.dataset.theme = dark ? "dark" : "light";
  root.dataset.themePref = pref;
  document
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", dark ? "#12110f" : "#f3eee3");
}

export function ThemeToggle() {
  const [pref, setPref] = useState<Pref>(readPref);

  useEffect(() => {
    applyTheme(pref);
    try {
      if (pref === "auto") localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, pref);
    } catch {
      // Storage unavailable: theme still applies for this session.
    }
    if (pref !== "auto") return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => applyTheme("auto");
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [pref]);

  return (
    <fieldset className="theme-toggle">
      <legend className="visually-hidden">Colour theme</legend>
      {(["auto", "light", "dark"] as const).map((value) => (
        <label key={value} className="theme-option" title={`${LABELS[value]} theme`}>
          <input
            type="radio"
            name="theme"
            value={value}
            checked={pref === value}
            onChange={() => setPref(value)}
          />
          {value === "auto" ? <AutoThemeIcon /> : value === "light" ? <SunIcon /> : <MoonIcon />}
          <span className="theme-option-text">{LABELS[value]}</span>
        </label>
      ))}
    </fieldset>
  );
}
