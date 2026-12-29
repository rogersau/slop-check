// Global keyboard shortcuts. Always ignored while focus is inside an editable
// control (input / textarea / select / contenteditable) or when modifiers are held.

function isEditableTarget(target) {
  if (!(target instanceof Element)) return false;
  if (target.isContentEditable) return true;
  const ce = target.getAttribute("contenteditable");
  if (ce === "" || ce === "true" || ce === "plaintext-only") return true;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

export function installKeyboardShortcuts(ctx) {
  function onKeyDown(event) {
    if (event.defaultPrevented || event.repeat || event.isComposing) return;
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (isEditableTarget(event.target)) return;

    const key = event.key;
    const modalOpen = Boolean(document.querySelector("dialog[open]"));
    if (key === "Escape") {
      if (typeof ctx.handleEscape === "function") {
        const handled = ctx.handleEscape();
        if (handled) event.preventDefault();
      }
      return;
    }
    if (key === "?") {
      if (event.shiftKey === false && event.key !== "?") return;
      event.preventDefault();
      if (typeof ctx.toggleShortcuts === "function") ctx.toggleShortcuts();
      return;
    }
    if (modalOpen) return;
    if (event.shiftKey) return;

    const lower = key.toLowerCase();
    if (lower === "o") {
      event.preventDefault();
      if (typeof ctx.openFilePicker === "function") ctx.openFilePicker();
    } else if (lower === "s") {
      event.preventDefault();
      if (typeof ctx.openScrubTab === "function") ctx.openScrubTab();
    } else if (lower === "t") {
      event.preventDefault();
      if (typeof ctx.toggleTheme === "function") ctx.toggleTheme();
    } else if (lower === "c") {
      event.preventDefault();
      if (typeof ctx.openCompare === "function") ctx.openCompare();
    } else if (key === "[") {
      event.preventDefault();
      if (typeof ctx.prevItem === "function") ctx.prevItem();
    } else if (key === "]") {
      event.preventDefault();
      if (typeof ctx.nextItem === "function") ctx.nextItem();
    }
  }

  window.addEventListener("keydown", onKeyDown);
  return () => window.removeEventListener("keydown", onKeyDown);
}
