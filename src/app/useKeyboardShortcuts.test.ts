import { createElement, createRef } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vite-plus/test";
import { DropZone } from "./DropZone";
import { InfoDialogButton } from "./InfoDialogs";
import { KeyboardShortcutsDialog } from "./KeyboardShortcutsDialog";
import { SamplePicker } from "./SamplePicker";
import { UrlField } from "./UrlField";
import {
  isEditableShortcutTarget,
  KEYBOARD_SHORTCUT_ITEMS,
  matchKeyboardShortcut,
  type ShortcutKeyEventLike,
} from "./useKeyboardShortcuts";

function makeKeyEvent(overrides: Partial<ShortcutKeyEventLike> = {}): ShortcutKeyEventLike {
  return {
    key: "o",
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    shiftKey: false,
    repeat: false,
    isComposing: false,
    defaultPrevented: false,
    target: { tagName: "BODY" } as unknown as EventTarget,
    ...overrides,
  };
}

describe("isEditableShortcutTarget", () => {
  it("recognises inputs, textareas, selects, contenteditable elements, and editable ARIA roles", () => {
    expect(isEditableShortcutTarget({ tagName: "INPUT" } as unknown as EventTarget)).toBe(true);
    expect(isEditableShortcutTarget({ tagName: "textarea" } as unknown as EventTarget)).toBe(true);
    expect(isEditableShortcutTarget({ tagName: "SELECT" } as unknown as EventTarget)).toBe(true);
    expect(
      isEditableShortcutTarget({
        tagName: "DIV",
        isContentEditable: true,
      } as unknown as EventTarget),
    ).toBe(true);
    expect(
      isEditableShortcutTarget({
        tagName: "DIV",
        getAttribute: (name: string) => (name === "contenteditable" ? "true" : null),
      } as unknown as EventTarget),
    ).toBe(true);
    expect(
      isEditableShortcutTarget({
        tagName: "DIV",
        getAttribute: (name: string) => (name === "role" ? "textbox" : null),
      } as unknown as EventTarget),
    ).toBe(true);
    expect(
      isEditableShortcutTarget({
        tagName: "SPAN",
        closest: () => ({ tagName: "DIV" }),
      } as unknown as EventTarget),
    ).toBe(true);
  });

  it("allows non-editable elements and null targets", () => {
    expect(isEditableShortcutTarget(null)).toBe(false);
    expect(
      isEditableShortcutTarget({
        tagName: "BUTTON",
        isContentEditable: false,
        getAttribute: () => null,
        closest: () => null,
      } as unknown as EventTarget),
    ).toBe(false);
    expect(isEditableShortcutTarget({ tagName: "MAIN" } as unknown as EventTarget)).toBe(false);
  });
});

describe("matchKeyboardShortcut", () => {
  it("maps all documented non-editable shortcuts accurately", () => {
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "?", shiftKey: true }))).toBe("help");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "?" }))).toBe("help");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "o" }))).toBe("open");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "O" }))).toBe("open");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "s" }))).toBe("simple");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "t" }))).toBe("technical");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "c" }))).toBe("compare");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "[" }))).toBe("prev");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "]" }))).toBe("next");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "Escape" }))).toBe("escape");
  });

  it("ignores editable targets for every shortcut", () => {
    const editableTarget = { tagName: "INPUT" } as unknown as EventTarget;
    for (const key of ["?", "o", "s", "t", "c", "[", "]", "Escape"]) {
      expect(matchKeyboardShortcut(makeKeyEvent({ key, target: editableTarget })), key).toBeNull();
    }
  });

  it("ignores modifier combos, key repeats, IME composition, and already-handled events", () => {
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "c", ctrlKey: true }))).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "o", metaKey: true }))).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "s", altKey: true }))).toBeNull();
    expect(
      matchKeyboardShortcut(makeKeyEvent({ key: "?", ctrlKey: true, shiftKey: true })),
    ).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "S", shiftKey: true }))).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "o", repeat: true }))).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "o", isComposing: true }))).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "o", defaultPrevented: true }))).toBeNull();
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "x" }))).toBeNull();
  });

  it("suppresses background navigation shortcuts when modalOpen is true while keeping ? and Esc", () => {
    expect(
      matchKeyboardShortcut(makeKeyEvent({ key: "?", shiftKey: true }), { modalOpen: true }),
    ).toBe("help");
    expect(matchKeyboardShortcut(makeKeyEvent({ key: "Escape" }), { modalOpen: true })).toBe(
      "escape",
    );
    for (const key of ["o", "s", "t", "c", "[", "]"]) {
      expect(matchKeyboardShortcut(makeKeyEvent({ key }), { modalOpen: true }), key).toBeNull();
    }
  });
});

describe("KeyboardShortcutsDialog SSR markup", () => {
  it("renders accessible dialog with all shortcut entries, Close button, and zero inline styles", () => {
    const html = renderToStaticMarkup(
      createElement(KeyboardShortcutsDialog, { open: true, onClose: vi.fn() }),
    );

    expect(html).toContain('aria-label="Keyboard shortcuts"');
    expect(html).toContain("Close");
    expect(html).not.toContain("style=");
    for (const item of KEYBOARD_SHORTCUT_ITEMS) {
      expect(html).toContain(item.label);
      for (const key of item.keys) {
        expect(html).toContain(`>${key}<`);
      }
    }
  });
});

describe("Wave 2B-1 landing, URL, sample & dialog SSR contracts", () => {
  it("renders DropZone with Provenance Facts blank label and E2E selectors", () => {
    const html = renderToStaticMarkup(
      createElement(DropZone, { onFiles: vi.fn(), onNotice: vi.fn() }),
    );
    expect(html).toContain('data-testid="drop-zone"');
    expect(html).toContain('id="image-input"');
    expect(html).toContain("Choose image");
    expect(html).toContain("Provenance Facts");
    expect(html).toContain("Was AI involved?");
    expect(html).toContain(
      "Drop a photo, screenshot or poster on this label and we&#x27;ll fill it in — in plain words.",
    );
    expect(html).not.toContain("style=");
  });

  it("renders UrlField inline guidance for social links and hides it for direct links", () => {
    const socialHtml = renderToStaticMarkup(
      createElement(UrlField, {
        inputRef: createRef<HTMLInputElement>(),
        checkRef: createRef<HTMLButtonElement>(),
        value: "https://www.instagram.com/p/C9abc/",
        onChange: vi.fn(),
        onSubmit: vi.fn(),
      }),
    );
    expect(socialHtml).toContain('id="url-input"');
    expect(socialHtml).toContain("Download it and drop the file here instead");
    expect(socialHtml).toContain('data-platform="instagram"');
    expect(socialHtml).not.toContain("style=");

    const directHtml = renderToStaticMarkup(
      createElement(UrlField, {
        inputRef: createRef<HTMLInputElement>(),
        checkRef: createRef<HTMLButtonElement>(),
        value: "https://images.example.org/photo.png",
        onChange: vi.fn(),
        onSubmit: vi.fn(),
      }),
    );
    expect(directHtml).not.toContain("url-social-guidance");
  });

  it("renders SamplePicker with exact E2E aria-labels, plain visible labels, and no arrow icon", () => {
    const html = renderToStaticMarkup(createElement(SamplePicker, { onSelect: vi.fn() }));
    expect(html).toContain("Bundled samples checked locally.");
    expect(html).toContain('aria-label="Signed photo example"');
    expect(html).toContain('aria-label="AI art with metadata example"');
    expect(html).toContain('aria-label="Unmarked AI image example"');
    expect(html).toContain('aria-label="Unmarked photo example"');
    expect(html).toContain("Signed photo");
    expect(html).toContain("AI tags in file");
    expect(html).toContain("Unmarked AI");
    expect(html).toContain("Unmarked photo");
    expect(html).not.toContain("sample-arrow");
  });

  it("renders What we check with beginner bullets and collapsible Technical details", () => {
    const html = renderToStaticMarkup(
      createElement(InfoDialogButton, { id: "coverage", label: "What we check" }),
    );
    expect(html).toContain('aria-label="What we check"');
    expect(html).toContain("Digital stamps &amp; hidden watermarks:");
    expect(html).toContain("<details");
    expect(html).toContain("<summary>Technical breakdown</summary>");
    expect(html).toContain("C2PA");
    expect(html).toContain("DwtDct");
    expect(html).toContain("2D FFT");
    expect(html).toContain("Bayer CFA");
    expect(html).toContain("IPTC");
    expect(html).not.toContain("style=");
  });
});
