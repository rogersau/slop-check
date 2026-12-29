import { h } from "./dom.js";

function buildModalDialog(label, title, bodyNodes) {
  const closeBtn = h("button", { type: "submit", class: "button" }, "Close");
  const dialog = h(
    "dialog",
    { class: "pf-dialog", "aria-label": title },
    h("div", { class: "dialog-head" }, h("h2", {}, title)),
    h("div", { class: "dialog-body" }, ...bodyNodes),
    h(
      "form",
      {
        method: "dialog",
        class: "dialog-actions",
      },
      closeBtn,
    ),
  );
  dialog.addEventListener("click", (ev) => {
    if (ev.target === dialog) dialog.close();
  });
  const trigger = h(
    "button",
    {
      type: "button",
      class: "ghost-button",
      onClick: () => {
        if (!dialog.isConnected) document.body.appendChild(dialog);
        if (!dialog.open) dialog.showModal();
        closeBtn.focus();
      },
    },
    label,
  );
  return { trigger, dialog };
}

export function createCoverageDialogButton() {
  return buildModalDialog("What we check", "What we check", [
    h("p", {}, "Four private checks run right on your device for JPEG, PNG, WebP, and AVIF images (powered by pure-Blood WebAssembly):"),
    h(
      "ul",
      {},
      h(
        "li",
        {},
        h("strong", {}, "Digital stamps & hidden watermarks: "),
        "Looks for signed camera or AI Content Credentials (C2PA) and invisible maker watermarks inside the file.",
      ),
      h(
        "li",
        {},
        h("strong", {}, "File labels & photo clues: "),
        "Checks for AI tool names, camera details, and signs the photo was screenshot or re-saved by a messaging app. Location (GPS) and prompts stay hidden.",
      ),
      h(
        "li",
        {},
        h("strong", {}, "Pixel & texture clues: "),
        "Inspects fine grain, compression patterns (ELA, SRM noise, 2D FFT, Bayer CFA), and signs of a photo taken of a printed poster or screen.",
      ),
      h(
        "li",
        {},
        h("strong", {}, "Optional visual AI scan: "),
        "An on-device AI helper (ViT-384 & SigLIP2-SRM) that inspects the picture itself — only downloaded (SHA-256 verified) and run when you click it.",
      ),
    ),
    h(
      "p",
      {},
      "No detection doesn't prove human authorship, and no visual clue replaces a verified signature.",
    ),
  ]).trigger;
}

export function createPrivacyDialogButton() {
  return buildModalDialog("Privacy", "Your privacy", [
    h("p", {}, "Local checks run right in your browser inside a zero-host-import Blood WebAssembly core. Your images stay on your device."),
    h(
      "ul",
      {},
      h(
        "li",
        {},
        h("strong", {}, "In memory only: "),
        "Queue and compare tabs clear automatically when you close the page.",
      ),
      h(
        "li",
        {},
        h("strong", {}, "Hidden by default: "),
        "GPS coordinates and prompt text are never displayed or exported unless you explicitly opt in locally.",
      ),
      h(
        "li",
        {},
        h("strong", {}, "Opt-in model downloads: "),
        "Visual AI weights are only downloaded when you click Run Visual AI Scan, and every byte is SHA-256 verified before running.",
      ),
      h(
        "li",
        {},
        h("strong", {}, "Direct links: "),
        "Links are only fetched when you press Check. Exact original image bytes are always preserved.",
      ),
    ),
    h("p", {}, "No accounts, no analytics, no saved scans."),
  ]).trigger;
}
