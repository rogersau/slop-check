import { VisualCluesClient } from "./client";
import model from "./model.json";
import type { VisualResult } from "./types";

function element<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error("Experiment interface unavailable");
  return node as T;
}
const fileInput = element<HTMLInputElement>("image");
const run = element<HTMLButtonElement>("run");
const cancel = element<HTMLButtonElement>("cancel");
const status = element("status");
const result = element("result");
const verdict = element("verdict");
const client = new VisualCluesClient();
let request = 0;

function setBusy(busy: boolean) {
  run.disabled = busy;
  cancel.hidden = !busy;
}

function show(value: VisualResult) {
  result.hidden = false;
  verdict.textContent = value.verdict === "visual-clue" ? "The model found a visual AI clue"
    : value.verdict === "no-strong-clue" ? "No strong visual AI clue"
    : "The visual check is inconclusive";
  element("explanation").textContent = value.verdict === "visual-clue"
    ? "Some patterns resemble the model's AI training examples. Photos, artwork and edited images can also trigger this result."
    : value.verdict === "no-strong-clue"
      ? "This model did not give a strong AI signal. It can miss generated images, especially from unfamiliar generators."
      : "The model's output falls between our exploratory cutoffs. Use provenance and source information to investigate further.";
  element("measurements").textContent = JSON.stringify({
    model: model.id, revision: model.revision, runtime: "Transformers.js 4.3.0 · WASM · one thread",
    rawAiScore: value.score, loadMs: Math.round(value.loadMs),
    inferenceMs: Math.round(value.inferenceMs), width: value.width, height: value.height,
    originalSha256: value.hashSha256,
  }, null, 2);
  verdict.focus();
}

async function evaluate(blob: Blob): Promise<VisualResult> {
  const current = ++request;
  if (client.running) client.cancel();
  result.hidden = true;
  setBusy(true);
  status.textContent = "Reading the original image locally…";
  try {
    const value = await client.check(blob, (stage) => {
      if (current === request) status.textContent = stage === "loading"
        ? "Loading the local model and runtime…" : "Checking visual patterns on this device…";
    });
    if (current === request) { show(value); status.textContent = "Experimental check complete."; }
    return value;
  } catch (error) {
    if (current === request) status.textContent = error instanceof Error ? error.message : "The check could not complete.";
    throw error;
  } finally {
    if (current === request) setBusy(false);
  }
}

element<HTMLFormElement>("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = fileInput.files?.[0];
  if (file) void evaluate(file).catch(() => { /* The inline status already reports failure. */ });
});
function reset(message: string) {
  ++request;
  if (client.running) client.cancel();
  setBusy(false);
  result.hidden = true;
  status.textContent = message;
}
fileInput.addEventListener("change", () => reset("Ready. Run a check to inspect this image locally."));
cancel.addEventListener("click", () => reset("Visual check cancelled. No image was uploaded."));
window.addEventListener("pagehide", () => client.cancel());

// Evaluation hook exists only on this standalone, local experiment page.
window.visualClues = { evaluate, cancel: () => reset("Visual check cancelled. No image was uploaded.") };
