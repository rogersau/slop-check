import { useCallback, useMemo, useRef, useState } from "react";
import type { PixelForensicsMetrics } from "../analysis/forensicsClient";
import { TRUST_SNAPSHOT } from "../analysis/trust/snapshot";
import type { VisualModelResult } from "../analysis/visualModel";
import type { RemoteCapabilities } from "../../shared/remote";
import type { CredentialValidation, Detection, Finding, FindingScope } from "../domain/analysis";
import { buildMarkdownSummary } from "../domain/compare";
import { deriveHeadline, NEGATIVE_CAVEAT, summarizeCoverage } from "../domain/headline";
import { deriveEvidenceGuide } from "../domain/evidenceGuide";
import { localEvidence } from "../domain/localEvidence";
import { buildSanitisedReport } from "../domain/report";
import { buildReadableReport, buildSummaryText } from "../domain/readableReport";
import { hasRemoteConsent, type ScanState } from "../domain/scan";
import { fuseDetectionSignals, type FusionLayerId } from "../domain/signalFusion";
import { CredentialChecks } from "./CredentialChecks";
import { EmptyDiagnostic } from "./EmptyDiagnostic";
import { ForensicLab } from "./ForensicLab";
import { ForensicLedger, toForensicSummaryView } from "./ForensicLedger";
import { ImagePreview } from "./ImagePreview";
import { ImageFingerprint } from "./ImageFingerprint";
import { RecordedHistory } from "./RecordedHistory";
import { SignalBreakdown } from "./SignalBreakdown";
import { TurnstileWidget } from "./TurnstileWidget";
import { VisualModelPanel } from "./VisualModelPanel";
import { deriveRecordedHistory } from "../domain/recordedHistory";
import { deriveCredentialChecks } from "../domain/credentialChecks";
import { formatTechnicalDetails } from "../domain/technicalDetails";
import { DownloadIcon, InfoIcon, RefreshIcon, SunnyMascot } from "./icons";
import "./App.css";

type ResultViewProps = {
  state: ScanState;
  capabilities: RemoteCapabilities | null;
  capabilitiesLoading: boolean;
  offline?: boolean;
  onRefreshCapabilities: () => void;
  onReset: () => void;
  onRetryLocal: () => void;
  onRemoteConsent: (checkerId: string, policyVersion: string, consent: boolean) => void;
  onRunRemote: (providerId: string, turnstileToken?: string) => void;
  onCancelRemote: () => void;
};

const DETECTION_LABELS: Record<Detection, string> = {
  detected: "Found",
  not_detected: "Not found",
  inconclusive: "Unclear",
};

const VALIDATION_LABELS: Record<CredentialValidation, string> = {
  trusted: "Signature and signer verified",
  valid_untrusted: "Valid signature; signer not trusted",
  invalid: "Failed verification",
  not_present: "No record found",
  incomplete: "Couldn't complete",
  not_applicable: "Not applicable",
};

const TECHNIQUE_LABELS: Record<string, string> = {
  c2pa: "Signed record",
  "c2pa.actions": "Signed history",
  "png-text": "Text stored in file",
  exif: "Camera/app details",
  xmp: "Editing / IPTC details",
  synthid: "Invisible watermark (SynthID)",
  "sd-dwtdct": "Open watermark (Stable Diffusion DwtDct)",
  "stealth-pnginfo": "Hidden pixel metadata (Stealth PNG Info)",
  "metadata-coverage": "Metadata coverage",
};

function techniqueLabel(technique: string): string {
  return TECHNIQUE_LABELS[technique] ?? technique;
}

function fileTypeLabel(mime: string): string {
  if (mime === "image/png") return "PNG image";
  if (mime === "image/jpeg") return "JPEG image";
  if (mime === "image/webp") return "WebP image";
  if (mime === "image/avif") return "AVIF image";
  return mime;
}

const LIMIT_REASONS: Record<string, string> = {
  "field exceeds 1 MiB": "a detail was too large to read",
  "cumulative metadata exceeds 4 MiB": "the file's details were larger than we read",
  "entry limit reached": "there were more details than we read",
  "metadata chunk limit reached": "there were more file sections than we read",
  "metadata segment limit reached": "there were more file sections than we read",
  "XMP element limit reached": "the editing record contained too many entries",
  "XMP depth limit reached": "the editing record was nested too deeply to read safely",
  "XMP resource scope not established":
    "we couldn't confirm which image the editing record described",
};

const SCOPE_LABELS: Record<FindingScope, string> = {
  generation: "AI creation",
  edit: "Editing",
  ingredient: "Source image",
  capture: "Camera photo",
  unknown: "Unclear",
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDimensions(width: number, height: number): string {
  return `${width.toLocaleString()} × ${height.toLocaleString()}`;
}

function sourceKindLabel(kind: string | undefined): string {
  if (kind === "example") return "Sample image · synthetic";
  if (kind === "paste") return "Pasted image";
  if (kind === "url") return "Downloaded from a link";
  return "Your file";
}

function checkerLabel(finding: Finding): string {
  if (finding.technique === "sd-dwtdct") return "Open AI watermark";
  if (finding.technique === "stealth-pnginfo") return "Hidden pixel metadata";
  if (finding.kind === "c2pa") return "Image history";
  if (finding.kind === "metadata") return "File details";
  if (finding.kind === "unknown") return "Unrecognised result";
  if (finding.kind === "watermark") return "AI watermark";
  return finding.kind;
}

export function ResultView({
  state,
  capabilities,
  capabilitiesLoading,
  offline = false,
  onRefreshCapabilities,
  onReset,
  onRetryLocal,
  onRemoteConsent,
  onRunRemote,
  onCancelRemote,
}: ResultViewProps) {
  const [copyState, setCopyState] = useState<"idle" | "copied" | "copied-md" | "manual">("idle");
  const [manualSummary, setManualSummary] = useState("");
  const [findingPage, setFindingPage] = useState(0);
  const [turnstileToken, setTurnstileToken] = useState<string | null>(null);
  const [turnstileResetNonce, setTurnstileResetNonce] = useState(0);
  const [pixelState, setPixelState] = useState<{
    scanId: string | null;
    metrics: PixelForensicsMetrics | null;
  }>({ scanId: state.scanId, metrics: null });
  const [visualState, setVisualState] = useState<{
    scanId: string | null;
    result: VisualModelResult | null;
  }>({ scanId: state.scanId, result: null });
  const [offlineLabStarted, setOfflineLabStarted] = useState(false);
  const evidenceHeading = useRef<HTMLHeadingElement>(null);
  const forensicLabRef = useRef<HTMLDivElement>(null);
  const visualPanelRef = useRef<HTMLDivElement>(null);
  const { info, localCheck } = state;
  const pixelMetrics = pixelState.scanId === state.scanId ? pixelState.metrics : null;
  const visualResult = visualState.scanId === state.scanId ? visualState.result : null;

  const handlePixelMetrics = useCallback(
    (metrics: PixelForensicsMetrics | null) => {
      setPixelState({ scanId: state.scanId, metrics });
    },
    [state.scanId],
  );

  const handleVisualResult = useCallback(
    (result: VisualModelResult | null) => {
      setVisualState({ scanId: state.scanId, result });
    },
    [state.scanId],
  );

  const handleInspectLayer = useCallback((layerId: FusionLayerId) => {
    const behavior: ScrollBehavior =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth";
    if (layerId === "pixel-forensics") {
      forensicLabRef.current?.scrollIntoView({ behavior, block: "start" });
      return;
    }
    if (layerId === "visual-model") {
      visualPanelRef.current?.scrollIntoView({ behavior, block: "start" });
      visualPanelRef.current?.querySelector<HTMLButtonElement>(".button-primary")?.focus({
        preventScroll: true,
      });
      return;
    }
    evidenceHeading.current?.scrollIntoView({ behavior, block: "start" });
    evidenceHeading.current?.focus({ preventScroll: true });
  }, []);
  const local =
    (localCheck && "local" in localCheck ? localCheck.local : null) ?? state.localProgress;
  const checking = state.status === "analyzing";
  const technical = useMemo(
    () =>
      formatTechnicalDetails(
        local ?? {
          status: localCheck?.status,
          code: localCheck && "code" in localCheck ? localCheck.code : null,
          message: localCheck && "message" in localCheck ? localCheck.message : null,
        },
      ),
    [local, localCheck],
  );
  const history = useMemo(() => (local?.c2pa ? deriveRecordedHistory(local.c2pa) : null), [local]);
  const forensicView = useMemo(() => toForensicSummaryView(local?.forensics), [local?.forensics]);
  const evidence = useMemo(
    () =>
      local
        ? localEvidence(local, capabilities, state.remote)
        : localCheck
          ? {
              outcomes: [
                {
                  checkerId: "local",
                  label: "Local checks",
                  status:
                    localCheck.status === "cancelled" ? ("cancelled" as const) : ("error" as const),
                  reasonCode: "The local checks could not complete.",
                  findings: [],
                },
              ],
              findings: [],
            }
          : null,
    [capabilities, local, localCheck, state.remote],
  );
  const remoteChecker = capabilities?.checkers.find(
    (checker) =>
      checker.id === "openai-provenance" && checker.kind === "remote" && checker.available,
  );
  const findingCount = evidence?.findings.length ?? 0;
  const pageCount = Math.max(1, Math.ceil(findingCount / 20));
  const currentPage = Math.min(findingPage, pageCount - 1);
  function changeFindingPage(page: number) {
    setFindingPage(page);
    evidenceHeading.current?.focus();
  }
  const remoteProvider = remoteChecker
    ? capabilities?.consent.providers.find((provider) => provider.id === remoteChecker.id)
    : undefined;
  const remoteConsent =
    remoteChecker !== undefined &&
    hasRemoteConsent(state.remote, remoteChecker.id, capabilities?.consent.policyVersion ?? "");
  const turnstileRequired = capabilities?.turnstile?.required ?? false;
  const turnstileSiteKey = capabilities?.turnstile?.siteKey ?? null;
  const supportsRemoteFormat = info?.mime !== "image/avif";
  const canSendRemote =
    !offline &&
    supportsRemoteFormat &&
    remoteConsent &&
    (!turnstileRequired || (turnstileSiteKey !== null && turnstileToken !== null));

  function handleRunRemote(providerId: string) {
    if (!canSendRemote) return;
    const token = turnstileToken ?? undefined;
    setTurnstileToken(null);
    setTurnstileResetNonce((current) => current + 1);
    onRunRemote(providerId, token);
  }

  const headline = useMemo(() => (evidence ? deriveHeadline(evidence.outcomes) : null), [evidence]);
  const guide = useMemo(
    () => (evidence ? deriveEvidenceGuide(evidence.outcomes) : null),
    [evidence],
  );
  const coverage = useMemo(
    () => (evidence ? summarizeCoverage(evidence.outcomes) : null),
    [evidence],
  );
  const fusionOutcomes = useMemo(
    () =>
      evidence
        ? evidence.outcomes.filter((outcome) => outcome.checkerId !== "local-watermarks")
        : [],
    [evidence],
  );
  const fusion = useMemo(
    () =>
      evidence
        ? fuseDetectionSignals({
            outcomes: fusionOutcomes,
            watermarks: local?.watermarks ?? null,
            jpegFingerprint: local?.forensics?.jpegFingerprint ?? null,
            pixelMetrics,
            visualResult,
          })
        : null,
    [
      evidence,
      fusionOutcomes,
      local?.watermarks,
      local?.forensics?.jpegFingerprint,
      pixelMetrics,
      visualResult,
    ],
  );

  const limitations = useMemo(() => {
    if (!local) return [];
    const list = [
      ...(local.c2paError ? [`The image history check failed: ${local.c2paError}`] : []),
      ...(local.c2pa?.limitations ?? []),
      ...(local.watermarks?.limitations ?? []),
      ...(local.metadataError ? [`The file details check failed: ${local.metadataError}`] : []),
      ...(local.metadata?.limitsHit.map(
        (reason) => `Some file details were skipped (${LIMIT_REASONS[reason] ?? reason}).`,
      ) ?? []),
      ...(local.metadata?.skippedReason
        ? [`Some file details couldn't be read (${local.metadata.skippedReason}).`]
        : []),
      ...state.remote.limitations,
      ...(state.hashError ? [state.hashError] : []),
    ];
    return [...new Set(list)];
  }, [local, state.remote.limitations, state.hashError]);

  function currentReport() {
    if (!evidence || !headline || !coverage) return null;
    return buildSanitisedReport({
      generatedAt: new Date(),
      scannedAt: state.startedAt,
      evidence: guide,
      checks: evidence.outcomes,
      inputMethod: state.source?.kind ?? "file",
      image: info
        ? {
            format: info.format,
            mime: info.mime,
            width: info.width,
            height: info.height,
            bytes: info.bytes,
          }
        : null,
      sha256: state.hashSha256,
      credentialChecks: local?.c2pa?.manifestPresent ? deriveCredentialChecks(local.c2pa) : [],
      history,
      headline,
      findings: evidence.findings,
      coverage,
      limitations,
      trustSnapshot: local?.c2pa?.trustSnapshot ?? {
        retrievedAt: TRUST_SNAPSHOT.retrievedAt,
        sha256: TRUST_SNAPSHOT.sha256,
      },
    });
  }

  function download(content: string, type: string, filename: string) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1_000);
  }

  function onDownloadReport() {
    const report = currentReport();
    if (report)
      download(
        `${JSON.stringify(report, null, 2)}\n`,
        "application/json",
        "slop-check-report.json",
      );
  }

  function onReadableReport() {
    const report = currentReport();
    if (report) download(buildReadableReport(report), "text/html", "slop-check-report.html");
  }

  async function onCopySummary() {
    const report = currentReport();
    if (!report) return;
    const text = buildSummaryText(report);
    try {
      await navigator.clipboard.writeText(text);
      setCopyState("copied");
    } catch {
      setManualSummary(text);
      setCopyState("manual");
    }
  }

  async function onCopyMarkdown() {
    const report = currentReport();
    if (!report) return;
    const text = buildMarkdownSummary(report, local?.forensics ?? null);
    try {
      await navigator.clipboard.writeText(text);
      setCopyState("copied-md");
    } catch {
      setManualSummary(text);
      setCopyState("manual");
    }
  }

  const deliveryClues =
    headline?.kind === "no-signals" && local?.forensics?.deliveryClues
      ? local.forensics.deliveryClues
      : [];

  return (
    <article
      className="result"
      data-scan-id={state.scanId ?? undefined}
      data-outcome={state.status}
    >
      {/* Sunny Conversational Verdict Stage */}
      <div className="sunny-reply">
        <div className="sunny-friend">
          <div className="sunny-polaroid">
            {state.previewUrl && info ? (
              <ImagePreview src={state.previewUrl} width={info.width} height={info.height} />
            ) : (
              <p className="preview-skipped">
                Preview skipped: this image is too large to display, but the checks still ran.
              </p>
            )}
          </div>
          <SunnyMascot className="sunny-friend-mascot" />
        </div>

        {headline ? (
          <div className={`sunny-speech headline headline-${headline.kind}`} role="status">
            <div className="speech-meta">
              <span className="source-label">{sourceKindLabel(state.source?.kind)}</span>
              {guide ? (
                <span className="verdict-pill" data-kind={headline.kind}>
                  {guide.label}
                </span>
              ) : null}
            </div>
            <h3>{headline.title}</h3>
            <p className="speech-answer">{headline.detail}</p>
            {forensicView ? <ForensicLedger summary={forensicView} /> : null}
            {deliveryClues.length > 0 ? <EmptyDiagnostic clues={deliveryClues} /> : null}
          </div>
        ) : null}
      </div>

      {state.source?.kind === "example" ? (
        <p className="sample-notice">
          <InfoIcon />
          This is a synthetic sample. It demonstrates file evidence, not known-source AI authorship.
        </p>
      ) : null}

      {/* Primary Action Bar */}
      <div className="actions">
        {!checking &&
        (state.failure || local?.c2paError || local?.metadataError || state.hashError) ? (
          <button type="button" className="button" onClick={onRetryLocal}>
            <RefreshIcon />
            Retry local checks
          </button>
        ) : null}
        <button type="button" className="button-primary" onClick={onReset}>
          <RefreshIcon />
          Check another image
        </button>
        {!checking && evidence && headline && coverage ? (
          <>
            <button type="button" className="button" onClick={onCopySummary}>
              Copy summary
            </button>
            <button type="button" className="button" onClick={onReadableReport}>
              <DownloadIcon />
              Save readable report
            </button>
          </>
        ) : null}
      </div>

      {copyState === "copied" ? (
        <p className="copy-status" role="status">
          Summary copied. It includes the result and its limitations, without the image or
          fingerprint.
        </p>
      ) : null}
      {copyState === "copied-md" ? (
        <p className="copy-status" role="status">
          Markdown card copied without the image, filename or GPS coordinates.
        </p>
      ) : null}
      {copyState === "manual" ? (
        <div className="copy-fallback">
          <label htmlFor="manual-summary">Copy your result summary</label>
          <p>Clipboard access isn’t available. Select and copy the text below.</p>
          <textarea
            id="manual-summary"
            value={manualSummary}
            readOnly
            onFocus={(event) => event.target.select()}
            rows={8}
          />
          <button type="button" className="button" onClick={() => setCopyState("idle")}>
            Close summary
          </button>
        </div>
      ) : null}

      {/* Calm Plain-English Guidance & Details */}
      <div className="sunny-details-stack">
        {guide ? (
          <section
            className="evidence-guide"
            aria-label="Understanding this result"
            data-strength={guide.strength}
          >
            <div>
              <h4>How strong is this clue?</h4>
              <p className="evidence-strength">{guide.label}</p>
              <p>{guide.explanation}</p>
            </div>
            <div className="evidence-next">
              <h4>What to do next</h4>
              <p>{guide.nextStep}</p>
            </div>
          </section>
        ) : null}

        {fusion ? <SignalBreakdown summary={fusion} onInspectLayer={handleInspectLayer} /> : null}

        {state.bytes && info && state.scanId ? (
          <div ref={forensicLabRef} id="forensic-lab-section" className="detection-layer-anchor">
            {!offline || offlineLabStarted ? (
              <ForensicLab
                originalUrl={state.previewUrl}
                blob={state.bytes}
                info={info}
                scanId={state.scanId}
                onResult={handlePixelMetrics}
              />
            ) : (
              <section className="forensic-lab" aria-label="Pixel and Frequency Forensics Lab">
                <div className="forensic-lab-callout" role="status">
                  <div className="forensic-lab-callout-copy">
                    <strong>Pixel &amp; Frequency Forensics Lab — paused while offline</strong>
                    <p>
                      Click to run local ELA, Noise Residual, and 2D FFT inspection on this device.
                    </p>
                  </div>
                  <button
                    type="button"
                    className="button-primary"
                    onClick={() => setOfflineLabStarted(true)}
                  >
                    Run Pixel &amp; Frequency Forensics
                  </button>
                </div>
              </section>
            )}
          </div>
        ) : null}

        {state.bytes && state.scanId ? (
          <div ref={visualPanelRef} className="detection-layer-anchor">
            <VisualModelPanel
              blob={state.bytes}
              scanId={state.scanId}
              onResult={handleVisualResult}
            />
          </div>
        ) : null}

        {evidence ? (
          <section className="evidence-section" aria-labelledby="evidence-heading">
            <h4
              id="evidence-heading"
              ref={evidenceHeading}
              tabIndex={-1}
              aria-describedby={pageCount > 1 ? "evidence-page-status" : undefined}
            >
              The evidence behind this result
            </h4>
            <div className="findings">
              {evidence.findings
                .slice(currentPage * 20, (currentPage + 1) * 20)
                .map((finding, index) => (
                  <div className="finding-card" key={currentPage * 20 + index}>
                    <div className="finding-top">
                      <h5>
                        {checkerLabel(finding)}
                        <span className="finding-location">
                          {state.remote.findings.includes(finding)
                            ? `${remoteProvider?.label ?? "Provider"} · External`
                            : "On your device"}
                        </span>
                      </h5>
                      <span className={`badge badge-${finding.detection}`}>
                        {DETECTION_LABELS[finding.detection]}
                      </span>
                    </div>
                    <p>{finding.summary}</p>
                    <details>
                      <summary>How this was checked</summary>
                      <dl className="finding-details">
                        <dt>Method</dt>
                        <dd>{techniqueLabel(finding.technique)}</dd>
                        <dt>Verification</dt>
                        <dd>{VALIDATION_LABELS[finding.validation]}</dd>
                        <dt>Applies to</dt>
                        <dd>{SCOPE_LABELS[finding.scope]}</dd>
                        {finding.issuer ? (
                          <>
                            <dt>Named issuer</dt>
                            <dd>{finding.issuer}</dd>
                          </>
                        ) : null}
                        {finding.fieldPath ? (
                          <>
                            <dt>Evidence field</dt>
                            <dd>
                              <code>{finding.fieldPath}</code>
                            </dd>
                          </>
                        ) : null}
                      </dl>
                    </details>
                  </div>
                ))}
              {evidence.findings.length === 0 ? (
                <p className="empty-findings">
                  No findings to show. Check the list below to see which checks ran.
                </p>
              ) : null}
            </div>
            {pageCount > 1 ? (
              <nav className="evidence-pagination" aria-label="Evidence pages">
                <button
                  type="button"
                  className="button"
                  disabled={currentPage === 0}
                  onClick={() => changeFindingPage(currentPage - 1)}
                >
                  Previous findings
                </button>
                <span id="evidence-page-status" role="status">
                  Showing {currentPage * 20 + 1}–{Math.min((currentPage + 1) * 20, findingCount)} of{" "}
                  {findingCount} findings
                </span>
                <button
                  type="button"
                  className="button"
                  disabled={currentPage + 1 === pageCount}
                  onClick={() => changeFindingPage(currentPage + 1)}
                >
                  Next findings
                </button>
              </nav>
            ) : null}
          </section>
        ) : null}

        {coverage ? (
          <section className="coverage" aria-labelledby="coverage-heading">
            <h4 id="coverage-heading">What we checked</h4>
            <ul>
              {coverage.running?.map((label) => (
                <li key={`running-${label}`} className="coverage-running">
                  <span className="spinner" aria-hidden="true" />
                  <span>{label}: checking…</span>
                </li>
              ))}
              {coverage.completed.map((label) => (
                <li key={`done-${label}`} className="coverage-completed">
                  <span className="coverage-dot" aria-hidden="true" />
                  <span>{label}: checked</span>
                </li>
              ))}
              {coverage.failed.map((item) => (
                <li key={`fail-${item.label}`} className="coverage-failed">
                  <span className="coverage-dot" aria-hidden="true" />
                  <span>
                    {item.label}: failed ({item.reason})
                  </span>
                </li>
              ))}
              {coverage.unavailable.map((item) => (
                <li key={`unavailable-${item.label}`} className="coverage-unavailable">
                  <span className="coverage-dot" aria-hidden="true" />
                  <span>
                    {item.label}:{" "}
                    {item.label === "Extra services" && capabilitiesLoading
                      ? "Checking availability…"
                      : item.reason}
                  </span>
                </li>
              ))}
              {coverage.notRun.map((label) => (
                <li key={`notrun-${label}`} className="coverage-notRun">
                  <span className="coverage-dot" aria-hidden="true" />
                  <span>{label}: not run</span>
                </li>
              ))}
            </ul>
            {capabilities === null ? (
              <div className="availability-recovery">
                <button
                  type="button"
                  className="button-quiet"
                  disabled={capabilitiesLoading || offline}
                  onClick={onRefreshCapabilities}
                >
                  {capabilitiesLoading
                    ? "Checking service availability…"
                    : offline
                      ? "Unavailable offline"
                      : "Refresh service availability"}
                </button>
                <p>This only checks which services are available. It does not send your image.</p>
              </div>
            ) : null}
          </section>
        ) : null}

        {info ? (
          <section className="file-card" aria-label="About this file">
            <dl className="image-facts">
              <div>
                <dt>File type</dt>
                <dd>{fileTypeLabel(info.mime)}</dd>
              </div>
              <div>
                <dt>Size in pixels</dt>
                <dd>{formatDimensions(info.width, info.height)}</dd>
              </div>
              <div>
                <dt>File size</dt>
                <dd>{formatBytes(info.bytes)}</dd>
              </div>
              <div className="fingerprint">
                <dt>Digital fingerprint</dt>
                <dd>
                  <ImageFingerprint
                    hash={state.hashSha256}
                    unavailable={state.hashError !== null}
                  />
                </dd>
              </div>
            </dl>
          </section>
        ) : null}

        {local && !checking && remoteChecker && remoteProvider ? (
          <section className="remote-check" aria-labelledby="remote-check-heading">
            <h4 id="remote-check-heading">Run additional checks</h4>
            <p>
              {remoteProvider.label} can check the original image for its own provenance signals.
            </p>
            {offline ? (
              <p className="turnstile-note" role="status">
                Unavailable offline. Local checks continue to work on your device.
              </p>
            ) : !supportsRemoteFormat ? (
              <p className="turnstile-note" role="status">
                {remoteProvider.label} currently supports JPEG, PNG and WebP only. Local checks
                still ran on this AVIF file.
              </p>
            ) : (
              <>
                <label className="remote-consent">
                  <input
                    type="checkbox"
                    aria-describedby="remote-disclosure"
                    checked={remoteConsent}
                    disabled={state.remote.status === "running"}
                    onChange={(event) =>
                      onRemoteConsent(
                        remoteChecker.id,
                        capabilities?.consent.policyVersion ?? "",
                        event.target.checked,
                      )
                    }
                  />
                  <span>Allow {remoteProvider.label} to check this image</span>
                </label>
                <p id="remote-disclosure" className="remote-disclosure">
                  {remoteProvider.disclosure}
                </p>
                {turnstileRequired &&
                remoteConsent &&
                state.remote.status !== "running" &&
                state.remote.status !== "completed" ? (
                  turnstileSiteKey ? (
                    <TurnstileWidget
                      siteKey={turnstileSiteKey}
                      resetNonce={turnstileResetNonce}
                      onToken={setTurnstileToken}
                    />
                  ) : (
                    <p className="turnstile-note" role="alert">
                      Human verification is not configured for this deployment. Additional checks
                      are unavailable.
                    </p>
                  )
                ) : null}
                {state.remote.status === "running" ? (
                  <div className="remote-status" role="status" aria-live="polite">
                    <span className="spinner" aria-hidden="true" />
                    <span>Checking with {remoteProvider.label}…</span>
                    <button type="button" className="button-quiet" onClick={onCancelRemote}>
                      Cancel
                    </button>
                  </div>
                ) : null}
                {state.remote.status === "error" ? (
                  <div className="remote-error" role="alert">
                    <span>
                      {state.remote.message ?? "The additional check could not be completed."}
                    </span>
                    <button
                      type="button"
                      className="button"
                      disabled={!canSendRemote}
                      onClick={() => handleRunRemote(remoteChecker.id)}
                    >
                      Try again
                    </button>
                  </div>
                ) : null}
                {state.remote.status === "cancelled" ? (
                  <p className="remote-status" role="status">
                    The additional check was cancelled.
                  </p>
                ) : null}
                {state.remote.status === "completed" ? (
                  <p className="remote-status" role="status">
                    Additional check complete.
                  </p>
                ) : null}
                {state.remote.status !== "running" &&
                state.remote.status !== "completed" &&
                state.remote.status !== "error" ? (
                  <button
                    type="button"
                    className="button-primary"
                    disabled={!canSendRemote}
                    onClick={() => handleRunRemote(remoteChecker.id)}
                  >
                    Send to {remoteProvider.label} and check
                  </button>
                ) : null}
              </>
            )}
          </section>
        ) : null}

        <div className="sunny-accordions">
          {local?.c2pa?.manifestPresent ? <CredentialChecks report={local.c2pa} /> : null}
          {history ? <RecordedHistory history={history} /> : null}
          {local || localCheck?.status !== "completed" ? (
            <details className="technical-details">
              <summary>Technical details</summary>
              {technical.truncated ? (
                <p className="technical-truncated">
                  Some technical details are omitted to keep this view responsive. The evidence
                  results are unchanged.
                </p>
              ) : null}
              <pre>{technical.text}</pre>
            </details>
          ) : null}
          {limitations.length > 0 ? (
            <details className="technical-details">
              <summary>Limits of these checks ({limitations.length})</summary>
              <ul className="limitations">
                {limitations.map((limitation, index) => (
                  <li key={index}>{limitation}</li>
                ))}
              </ul>
            </details>
          ) : null}
          {!checking && evidence && headline && coverage ? (
            <details className="export-details">
              <summary>Report options</summary>
              <p>
                The readable report opens in your browser and can be printed or saved as a PDF. It
                includes no original image, filename, GPS coordinates or prompt text.
              </p>
              <div className="export-actions">
                <button type="button" className="button" onClick={onDownloadReport}>
                  <DownloadIcon />
                  Download report
                </button>
                <button type="button" className="button" onClick={onCopyMarkdown}>
                  Copy Markdown card
                </button>
              </div>
              <span className="field-help">
                JSON &amp; Markdown · for detailed inspection or sharing
              </span>
            </details>
          ) : null}
        </div>

        <p className="caveat">{NEGATIVE_CAVEAT}</p>
      </div>
    </article>
  );
}
