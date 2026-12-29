import type { ForensicContext } from "../analysis/forensicContext";
import { NEGATIVE_CAVEAT } from "./headline";
import {
  resolveUnifiedReportSummary,
  sanitiseSignalSummary,
  type SanitisedReport,
  type SanitisedSignalSummary,
} from "./report";
import type { SignalFusionSummary } from "./signalFusion";

export type ReportSignalInput = SignalFusionSummary | SanitisedSignalSummary | null | undefined;

function effectiveView(report: SanitisedReport, signalSummary?: ReportSignalInput) {
  const effectiveSignal = signalSummary
    ? sanitiseSignalSummary(signalSummary)
    : (report.signalSummary ?? null);
  const unified = resolveUnifiedReportSummary(report.headline, report.evidence, effectiveSignal);
  return {
    headline: unified.headline,
    evidence: unified.evidence,
    signalSummary: effectiveSignal,
  };
}

function layerSummaryLines(signalSummary: SanitisedSignalSummary): string[] {
  return signalSummary.layers.map((layer) => {
    const kindTag = layer.id === "provenance-watermarks" ? "Proof" : "Clue";
    return `${layer.title} (${kindTag}): ${layer.badge} — ${layer.summary}`;
  });
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/** Clipboard summaries deliberately omit the image fingerprint and any original image data. */
export function buildSummaryText(
  report: SanitisedReport,
  signalSummary?: ReportSignalInput,
): string {
  const view = effectiveView(report, signalSummary);
  const lines = [`Slop Check — ${view.headline.title}`, view.headline.detail];
  if (view.evidence)
    lines.push(
      "",
      `Evidence: ${view.evidence.label}`,
      view.evidence.explanation,
      `Next step: ${view.evidence.nextStep}`,
    );
  if (view.signalSummary) {
    lines.push("", "Multi-layer check summary:", ...layerSummaryLines(view.signalSummary));
  }
  if (report.scannedAt) lines.push("", `Scan time (UTC): ${report.scannedAt}`);
  lines.push("", ...coverageLines(report), "", ...report.caveats);
  return lines.join("\n");
}

export type MarkdownReportOptions = {
  signalSummary?: ReportSignalInput;
  forensics?: ForensicContext | null;
};

/**
 * Unified Markdown summary card — reflects Layer 3/4 verdicts when present and
 * omits filenames, source URLs, GPS coordinates, prompts, and 64-hex hashes.
 */
export function buildMarkdownReport(
  report: SanitisedReport,
  options: MarkdownReportOptions = {},
): string {
  const view = effectiveView(report, options.signalSummary);
  const forensics = options.forensics ?? null;
  const lines: string[] = [
    `### Slop Check — ${view.headline.title}`,
    "",
    `> ${view.headline.detail}`,
    "",
  ];
  if (view.evidence) {
    lines.push(`- **Evidence strength:** ${view.evidence.label}`);
  }
  if (report.image) {
    lines.push(
      `- **File:** ${report.image.format.toUpperCase()} · ${report.image.width} × ${report.image.height} px · ${formatBytes(report.image.bytes)}`,
    );
  }
  if (view.signalSummary) {
    lines.push(
      `- **Unified assessment:** ${view.signalSummary.title} (${view.signalSummary.strengthLabel})`,
    );
    for (const layer of view.signalSummary.layers) {
      const kindTag = layer.id === "provenance-watermarks" ? "Proof" : "Clue";
      lines.push(`  - **${layer.title}** (${kindTag}): ${layer.badge} — ${layer.summary}`);
    }
  }
  if (forensics?.digitalSourceType) {
    lines.push(`- **IPTC DigitalSourceType:** ${forensics.digitalSourceType.label}`);
  }
  if (forensics?.software.length) {
    lines.push(`- **Named software/tool (unverified):** ${forensics.software.join(", ")}`);
  }
  if (forensics?.camera) {
    const cam = [forensics.camera.make, forensics.camera.model, forensics.camera.lens]
      .filter(Boolean)
      .join(" · ");
    if (cam) lines.push(`- **Camera EXIF (unverified):** ${cam}`);
  }
  if (forensics?.privacy.hasGps) {
    lines.push("- **Privacy note:** GPS location tags present in file (coordinates omitted)");
  }
  if (report.coverage.completed.length > 0) {
    lines.push(`- **Checks run:** ${report.coverage.completed.join(", ")}`);
  }
  if (report.scannedAt) {
    lines.push(`- **Scan time (UTC):** ${report.scannedAt}`);
  }
  lines.push("", `_${report.caveats[0] ?? NEGATIVE_CAVEAT}_`);
  return lines.join("\n");
}

function coverageLines(report: SanitisedReport): string[] {
  return [
    ...report.coverage.completed.map((label) => `${label}: completed`),
    ...report.coverage.failed.map(({ label, reason }) => `${label}: failed — ${reason}`),
    ...report.coverage.unavailable.map(({ label, reason }) => `${label}: unavailable — ${reason}`),
    ...report.coverage.notRun.map((label) => `${label}: not run`),
    ...(report.coverage.running ?? []).map((label) => `${label}: still running`),
  ];
}

function escapeHtml(value: string | number): string {
  return String(value).replace(
    /[&<>"']/g,
    (character) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]!,
  );
}

const VALIDATION_LABELS = {
  trusted: "Signature and signer verified",
  valid_untrusted: "Valid signature; signer not trusted",
  invalid: "Verification failed",
  incomplete: "Verification incomplete",
  not_present: "No record found",
  not_applicable: "Not a signed record",
} as const;

/** Standalone, printable document. No scripts, embedded images, links or remote resources. */
export function buildReadableReport(
  report: SanitisedReport,
  signalSummary?: ReportSignalInput,
): string {
  const view = effectiveView(report, signalSummary);
  const list = (items: string[]) =>
    `<ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`;
  const evidence = view.evidence;
  const facts = report.image;
  const history = report.history;
  const layersSection = view.signalSummary
    ? `<h2>Multi-layer check summary</h2><p><strong>${escapeHtml(view.signalSummary.title)}</strong> (${escapeHtml(view.signalSummary.strengthLabel)}) — ${escapeHtml(view.signalSummary.subtitle)}</p><ul>${view.signalSummary.layers
        .map((layer) => {
          const kindTag = layer.id === "provenance-watermarks" ? "Proof" : "Clue";
          return `<li><strong>${escapeHtml(layer.title)} (${kindTag}): ${escapeHtml(layer.badge)}</strong> — ${escapeHtml(layer.summary)}</li>`;
        })
        .join("")}</ul>`
    : "";
  const credentialRows = report.credentialChecks
    .map(
      (check) =>
        `<li><strong>${escapeHtml(check.label)}: ${escapeHtml(check.status === "not-established" ? "Not established" : check.status === "passed" ? "Passed" : "Failed")}</strong> — ${escapeHtml(check.explanation)}</li>`,
    )
    .join("");
  const historySection = history
    ? `<h2>Recorded image history</h2><p>${escapeHtml(history.verification)}</p><p>${escapeHtml(history.disclosure)}</p><ul>${history.entries.map((entry) => `<li><strong>${escapeHtml(entry.label)}</strong> — ${escapeHtml(entry.description)}</li>`).join("")}</ul>${history.omittedActions > 0 ? `<p>${escapeHtml(history.omittedActions)} additional action declarations were omitted from this summary.</p>` : ""}${history.sourceCount > 0 ? `<p>Source items listed: ${escapeHtml(history.sourceCount)}. Explicit AI-related source declarations: ${escapeHtml(history.aiSourceCount)}. Source files were not downloaded.</p>` : ""}`
    : "";
  const rows = report.findings
    .map(
      (finding) =>
        `<section class="finding"><h3>${escapeHtml(finding.technique)} · ${escapeHtml(finding.detection.replaceAll("_", " "))}</h3><p>${escapeHtml(finding.summary)}</p><dl><dt>Validation</dt><dd>${escapeHtml(VALIDATION_LABELS[finding.validation])}</dd><dt>Scope</dt><dd>${escapeHtml(finding.scope)}</dd>${finding.fieldPath ? `<dt>Evidence field</dt><dd>${escapeHtml(finding.fieldPath)}</dd>` : ""}${finding.issuer ? `<dt>Named issuer</dt><dd>${escapeHtml(finding.issuer)}</dd>` : ""}</dl></section>`,
    )
    .join("");
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"><title>Slop Check report</title>
<style>
:root{color-scheme:light}*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;color:#182d2a;background:#f7f9f8;margin:0}main{max-width:850px;margin:2rem auto;padding:2.5rem;background:white;border:1px solid #dce5df;border-radius:16px}header{border-bottom:1px solid #dce5df;padding-bottom:1rem;margin-bottom:1.5rem}.brand{color:#176b53;font-weight:700;font-size:.85rem}h1{font-size:2rem;line-height:1.2}h2{font-size:1.1rem;margin:1.7rem 0 .6rem}h3{font-size:1rem;margin:.25rem 0}p{margin:.5rem 0}.note{padding:1rem;background:#f0f6f2;border-left:3px solid #176b53}.finding{padding:1rem 0;border-bottom:1px solid #dce5df}dl{display:grid;grid-template-columns:8rem minmax(0,1fr);gap:.25rem 1rem;font-size:.9rem}dt{color:#566b65}dd{margin:0;overflow-wrap:anywhere}code{overflow-wrap:anywhere}footer{margin-top:2rem;font-size:.8rem;color:#566b65}li{margin:.35rem 0}@media(max-width:600px){main{padding:1.2rem;margin:0;border:0;border-radius:0}h1{font-size:1.6rem}dl{grid-template-columns:1fr}dt{font-weight:600}}@media print{body{background:white}main{margin:0;padding:0;border:0}.finding,.note{break-inside:avoid}.print-help{display:none}h2,h3{break-after:avoid}}
</style></head><body><main><header><p class="brand">SLOP CHECK · EVIDENCE REPORT</p><h1>${escapeHtml(view.headline.title)}</h1><p>${escapeHtml(view.headline.detail)}</p></header>
${evidence ? `<section class="note"><h2>Evidence strength: ${escapeHtml(evidence.label)}</h2><p>${escapeHtml(evidence.explanation)}</p><h3>What to do next</h3><p>${escapeHtml(evidence.nextStep)}</p></section>` : ""}
${layersSection}
<h2>Image and scan</h2><dl><dt>Scan time (UTC)</dt><dd>${escapeHtml(report.scannedAt ?? "Not recorded")}</dd><dt>Report time (UTC)</dt><dd>${escapeHtml(report.generatedAt)}</dd><dt>Input</dt><dd>${escapeHtml(report.inputMethod)}</dd>${facts ? `<dt>Image</dt><dd>${escapeHtml(facts.format.toUpperCase())} · ${escapeHtml(facts.width)} × ${escapeHtml(facts.height)} pixels · ${escapeHtml(facts.bytes)} bytes</dd><dt>SHA-256</dt><dd><code>${escapeHtml(facts.sha256 ?? "Unavailable")}</code></dd>` : ""}</dl>
<h2>Findings</h2>${rows || "<p>No findings were produced by the completed checks.</p>"}
${credentialRows ? `<h2>Credential verification</h2><ul>${credentialRows}</ul>` : ""}
${historySection}
<h2>Coverage</h2>${list(coverageLines(report))}
${report.limitations.length ? `<h2>Limitations</h2>${list(report.limitations)}` : ""}
<h2>How to interpret this report</h2>${list(report.caveats)}
<footer><p>Trust snapshot: ${escapeHtml(report.trustSnapshot.retrievedAt)} · App version ${escapeHtml(report.appVersion)}</p><p>This report contains no original image, filename, source link, GPS coordinates or prompt text.</p><p class="print-help">Use your browser’s Print command to print this report or save it as a PDF.</p></footer></main></body></html>`;
}
