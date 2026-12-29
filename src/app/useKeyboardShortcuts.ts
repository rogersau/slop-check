import { useEffect, useRef } from "react";

export type ShortcutActionId =
  | "help"
  | "open"
  | "simple"
  | "technical"
  | "compare"
  | "prev"
  | "next"
  | "escape";

export type KeyboardShortcutItem = {
  id: ShortcutActionId;
  keys: readonly string[];
  label: string;
  description: string;
};

export const KEYBOARD_SHORTCUT_ITEMS: readonly KeyboardShortcutItem[] = [
  {
    id: "open",
    keys: ["O"],
    label: "Open image picker",
    description: "Open your file picker to check an image",
  },
  {
    id: "simple",
    keys: ["S"],
    label: "Simple view",
    description: "Switch results to plain-English Simple view",
  },
  {
    id: "technical",
    keys: ["T"],
    label: "Technical view",
    description: "Switch results to full Technical view",
  },
  {
    id: "compare",
    keys: ["C"],
    label: "Compare view",
    description: "Toggle side-by-side Compare when 2 or more images are loaded",
  },
  {
    id: "prev",
    keys: ["["],
    label: "Previous image",
    description: "Jump to the previous image in the session tray",
  },
  {
    id: "next",
    keys: ["]"],
    label: "Next image",
    description: "Jump to the next image in the session tray",
  },
  {
    id: "help",
    keys: ["?"],
    label: "Keyboard shortcuts",
    description: "Show or hide this shortcuts guide",
  },
  {
    id: "escape",
    keys: ["Esc"],
    label: "Close or dismiss",
    description: "Close an open dialog or tool drawer",
  },
];

export type KeyboardShortcutHandlers = {
  onHelp?: () => void;
  onOpen?: () => void;
  onSimple?: () => void;
  onTechnical?: () => void;
  onCompare?: () => void;
  onPrevious?: () => void;
  onNext?: () => void;
  onEscape?: () => void;
};

export type UseKeyboardShortcutsOptions = {
  enabled?: boolean;
  /** When true, only `?` (help) and `Esc` (escape) fire so background shortcuts stay quiet. */
  modalOpen?: boolean;
  target?: Pick<EventTarget, "addEventListener" | "removeEventListener"> | null;
};

export type ShortcutKeyEventLike = {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
  repeat?: boolean;
  isComposing?: boolean;
  defaultPrevented?: boolean;
  target: EventTarget | null;
};

type ElementLike = {
  tagName?: string;
  isContentEditable?: boolean;
  getAttribute?: (name: string) => string | null;
  closest?: (selector: string) => unknown;
};

const EDITABLE_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT"]);
const EDITABLE_ANCESTOR_SELECTOR =
  '[contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"], [role="textbox"], [role="combobox"], [role="searchbox"]';

export function isEditableShortcutTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== "object") return false;
  const el = target as ElementLike;
  if (el.isContentEditable === true) return true;
  const tag = typeof el.tagName === "string" ? el.tagName.toUpperCase() : "";
  if (EDITABLE_TAGS.has(tag)) return true;
  if (typeof el.getAttribute === "function") {
    const ce = el.getAttribute("contenteditable");
    if (ce === "" || ce === "true" || ce === "plaintext-only") return true;
    const role = el.getAttribute("role");
    if (role === "textbox" || role === "combobox" || role === "searchbox") return true;
  }
  if (typeof el.closest === "function") {
    try {
      if (el.closest(EDITABLE_ANCESTOR_SELECTOR) !== null) return true;
    } catch {
      // Ignore synthetic targets whose closest() throws.
    }
  }
  return false;
}

export function matchKeyboardShortcut(
  event: ShortcutKeyEventLike,
  options: { modalOpen?: boolean } = {},
): ShortcutActionId | null {
  if (event.defaultPrevented || event.repeat || event.isComposing) return null;
  if (event.ctrlKey || event.metaKey || event.altKey) return null;
  if (isEditableShortcutTarget(event.target)) return null;

  const { key } = event;
  if (key === "Escape") return "escape";
  if (key === "?") return "help";

  if (options.modalOpen) return null;

  // Non-question-mark shortcuts ignore Shift combinations so browser/screen-reader
  // Shift commands are untouched.
  if (event.shiftKey) return null;

  switch (key.toLowerCase()) {
    case "o":
      return "open";
    case "s":
      return "simple";
    case "t":
      return "technical";
    case "c":
      return "compare";
    case "[":
      return "prev";
    case "]":
      return "next";
    default:
      return null;
  }
}

export function useKeyboardShortcuts(
  handlers: KeyboardShortcutHandlers,
  options: UseKeyboardShortcutsOptions = {},
): void {
  const { enabled = true, modalOpen = false, target } = options;
  const handlersRef = useRef(handlers);
  useEffect(() => {
    handlersRef.current = handlers;
  });

  useEffect(() => {
    if (!enabled) return;
    const eventTarget =
      target !== undefined ? target : typeof window !== "undefined" ? window : null;
    if (!eventTarget) return;

    function onKeyDown(rawEvent: Event) {
      const event = rawEvent as KeyboardEvent;
      const hasOpenNativeDialog =
        typeof document !== "undefined" &&
        typeof document.querySelector === "function" &&
        document.querySelector("dialog[open]") !== null;
      const action = matchKeyboardShortcut(event, {
        modalOpen: modalOpen || hasOpenNativeDialog,
      });
      if (!action) return;

      const current = handlersRef.current;
      const handler =
        action === "help"
          ? current.onHelp
          : action === "open"
            ? current.onOpen
            : action === "simple"
              ? current.onSimple
              : action === "technical"
                ? current.onTechnical
                : action === "compare"
                  ? current.onCompare
                  : action === "prev"
                    ? current.onPrevious
                    : action === "next"
                      ? current.onNext
                      : current.onEscape;

      if (!handler) return;
      event.preventDefault();
      handler();
    }

    eventTarget.addEventListener("keydown", onKeyDown);
    return () => {
      eventTarget.removeEventListener("keydown", onKeyDown);
    };
  }, [enabled, modalOpen, target]);
}
