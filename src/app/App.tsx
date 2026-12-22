import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { LocalChecker } from "../analysis/localClient";
import {
  loadRemoteCapabilities,
  RemoteCheckProtocolError,
  RemoteCheckRequestError,
  runRemoteCheck,
} from "../api/remote";
import { MAX_BYTES, PREVIEW_PIXEL_LIMIT, validateImageBytes } from "../acquisition/imageInfo";
import { sha256Hex } from "../acquisition/hash";
import {
  acquireImageFromUrl,
  CORS_FALLBACK_MESSAGE,
  validateImageUrl,
} from "../acquisition/urlInput";
import { hasRemoteConsent, initialScanState, scanReducer, type ScanSource } from "../domain/scan";
import type { RemoteCapabilities, RemoteEvent } from "../../shared/remote";
import { InfoDialogButton } from "./InfoDialogs";
import { DropZone } from "./DropZone";
import { UrlField } from "./UrlField";
import { ResultView } from "./ResultView";
import { SamplePicker, type ExampleImage } from "./SamplePicker";
import { AlertIcon, BrandMark, FileIcon, InfoIcon, LockIcon } from "./icons";
import "./App.css";

const CLIPBOARD_WARNING =
  "Pasting can remove original metadata. Checking the original downloaded file may find more information.";

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

export default function App() {
  const [state, dispatch] = useReducer(scanReducer, initialScanState);
  const [inputError, setInputError] = useState<string | null>(null);
  const [urlValue, setUrlValue] = useState("");
  const [capabilities, setCapabilities] = useState<RemoteCapabilities | null>(null);
  const [capabilitiesLoading, setCapabilitiesLoading] = useState(true);
  const capabilitiesAbortRef = useRef<AbortController | null>(null);
  const checkerRef = useRef<LocalChecker | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const remoteAbortRef = useRef<AbortController | null>(null);
  const previewRef = useRef<string | null>(null);
  const urlInputRef = useRef<HTMLInputElement>(null);
  const urlCheckRef = useRef<HTMLButtonElement>(null);
  const resultRef = useRef<HTMLElement>(null);

  function getChecker(): LocalChecker {
    if (!checkerRef.current) checkerRef.current = new LocalChecker();
    return checkerRef.current;
  }

  const releasePreview = useCallback(() => {
    if (previewRef.current) {
      URL.revokeObjectURL(previewRef.current);
      previewRef.current = null;
    }
  }, []);

  const abortRemote = useCallback(() => {
    const controller = remoteAbortRef.current;
    remoteAbortRef.current = null;
    controller?.abort();
  }, []);

  const refreshCapabilities = useCallback(() => {
    capabilitiesAbortRef.current?.abort();
    const controller = new AbortController();
    capabilitiesAbortRef.current = controller;
    void loadRemoteCapabilities(controller.signal).then((loaded) => {
      if (controller.signal.aborted) return;
      setCapabilities(loaded);
      setCapabilitiesLoading(false);
    });
  }, []);

  useEffect(() => {
    refreshCapabilities();
    return () => {
      capabilitiesAbortRef.current?.abort();
      abortRef.current?.abort();
      abortRemote();
      checkerRef.current?.dispose();
      releasePreview();
    };
  }, [abortRemote, releasePreview, refreshCapabilities]);

  const analyzeBytes = useCallback(
    async (blob: Blob, scanId: string, controller: AbortController, fallbackMessage?: string) => {
      if (blob.size === 0 || blob.size > MAX_BYTES) {
        dispatch({
          type: "fail",
          scanId,
          failure: {
            code: blob.size === 0 ? "empty" : "too_large",
            message:
              blob.size === 0
                ? "That file is empty. Please choose an image."
                : "That image is too big (over 10 MiB). Please choose a smaller original file.",
          },
        });
        return;
      }
      let bytes: ArrayBuffer;
      try {
        bytes = await blob.arrayBuffer();
      } catch {
        if (!controller.signal.aborted) {
          dispatch({
            type: "fail",
            scanId,
            failure: {
              code: "read_failed",
              message: fallbackMessage ?? "We couldn't read that file. Please try another image.",
            },
          });
        }
        return;
      }
      if (controller.signal.aborted) return;

      const validation = validateImageBytes(bytes, blob.type);
      if (!validation.ok) {
        dispatch({
          type: "fail",
          scanId,
          failure: fallbackMessage
            ? { code: validation.error.code, message: fallbackMessage }
            : validation.error,
        });
        return;
      }

      const pixels = validation.info.width * validation.info.height;
      // The display gets the verified media type without changing its bytes.
      const previewUrl =
        pixels <= PREVIEW_PIXEL_LIMIT
          ? URL.createObjectURL(new Blob([blob], { type: validation.info.mime }))
          : null;
      releasePreview();
      previewRef.current = previewUrl;
      dispatch({ type: "acquired", scanId, info: validation.info, bytes: blob, previewUrl });

      // Fingerprinting is useful for reports, but it must not block evidence checks.
      const hashing = sha256Hex(bytes)
        .then((hashSha256) => {
          if (!controller.signal.aborted) dispatch({ type: "hashed", scanId, hashSha256 });
        })
        .catch(() => {
          if (!controller.signal.aborted) dispatch({ type: "hashFailed", scanId });
        });

      const outcome = await getChecker().check(blob, {
        scanId,
        format: validation.info.mime,
        signal: controller.signal,
        onProgress: (local) => {
          if (!controller.signal.aborted) dispatch({ type: "localProgress", scanId, local });
        },
      });
      if (controller.signal.aborted) return;
      dispatch({ type: "local", scanId, outcome });
      await hashing;
    },
    [releasePreview],
  );

  const beginScan = useCallback(
    (source: ScanSource): { scanId: string; controller: AbortController } => {
      abortRef.current?.abort();
      abortRemote();
      const controller = new AbortController();
      abortRef.current = controller;
      const scanId = crypto.randomUUID();
      releasePreview();
      setInputError(null);
      dispatch({ type: "start", scanId, source, startedAt: new Date().toISOString() });
      return { scanId, controller };
    },
    [abortRemote, releasePreview],
  );

  const runFile = useCallback(
    async (file: File, kind: "file" | "paste") => {
      const { scanId, controller } = beginScan({
        kind,
        label: kind === "paste" ? "Pasted image" : "Selected file",
      });
      await analyzeBytes(file, scanId, controller);
    },
    [analyzeBytes, beginScan],
  );

  const runUrl = useCallback(
    async (raw: string) => {
      const validation = validateImageUrl(raw);
      if (!validation.ok) {
        setInputError(validation.message);
        return;
      }
      const { scanId, controller } = beginScan({
        kind: "url",
        label: `Direct link: ${validation.url.hostname}`,
      });
      const result = await acquireImageFromUrl(validation.url, controller.signal);
      if (controller.signal.aborted) return;
      if (!result.ok) {
        dispatch({
          type: "fail",
          scanId,
          failure: { code: result.code, message: result.message },
        });
        return;
      }
      await analyzeBytes(result.blob, scanId, controller, CORS_FALLBACK_MESSAGE);
    },
    [analyzeBytes, beginScan],
  );

  async function runExample(example: ExampleImage) {
    const { scanId, controller } = beginScan({ kind: "example", label: example.label });
    try {
      const response = await fetch(example.path, {
        signal: controller.signal,
        credentials: "omit",
        redirect: "error",
      });
      if (!response.ok) throw new Error("sample unavailable");
      const blob = await response.blob();
      if (!controller.signal.aborted) await analyzeBytes(blob, scanId, controller);
    } catch {
      if (!controller.signal.aborted)
        dispatch({
          type: "fail",
          scanId,
          failure: {
            code: "sample_unavailable",
            message: "The sample couldn't be loaded. Try again or choose your own image.",
          },
        });
    }
  }

  const onFiles = useCallback(
    (files: File[], kind: "file" | "paste") => {
      if (files.length === 0) return;
      if (files.length > 1) {
        setInputError("Please choose just one image at a time.");
        return;
      }
      const file = files[0];
      if (file) void runFile(file, kind);
    },
    [runFile],
  );

  useEffect(() => {
    function onPaste(event: ClipboardEvent) {
      if (isEditableTarget(event.target)) return;
      const items = event.clipboardData?.items;
      if (!items) return;

      const files: File[] = [];
      for (const item of items) {
        if (item.kind === "file" && item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) files.push(file);
        }
      }

      if (files.length > 0) {
        event.preventDefault();
        onFiles(files, "paste");
        return;
      }

      const text = event.clipboardData?.getData("text/plain")?.trim() ?? "";
      if (text.length > 0) {
        event.preventDefault();
        setUrlValue(text);
        urlCheckRef.current?.focus();
      }
    }

    document.addEventListener("paste", onPaste);
    return () => document.removeEventListener("paste", onPaste);
  }, [onFiles]);

  const runRemote = useCallback(
    async (providerId: string, turnstileToken?: string) => {
      const scanId = state.scanId;
      const blob = state.bytes;
      const info = state.info;
      const provider = capabilities?.consent.providers.find((item) => item.id === providerId);
      if (!scanId || !blob || !info || !capabilities || !provider) return;
      const policyVersion = capabilities.consent.policyVersion;
      const turnstileRequired = capabilities.turnstile?.required ?? false;
      const turnstileReady =
        !turnstileRequired ||
        (capabilities.turnstile?.siteKey !== null &&
          typeof turnstileToken === "string" &&
          turnstileToken.trim().length > 0);
      if (
        !hasRemoteConsent(state.remote, providerId, policyVersion) ||
        !turnstileReady ||
        !capabilities.checkers.some(
          (checker) => checker.id === providerId && checker.kind === "remote" && checker.available,
        ) ||
        state.remote.status === "running" ||
        state.remote.status === "completed" ||
        remoteAbortRef.current !== null
      )
        return;

      const controller = new AbortController();
      remoteAbortRef.current = controller;
      dispatch({ type: "remoteStart", scanId, checkerId: providerId, policyVersion });
      try {
        const bufferedResults: Extract<RemoteEvent, { type: "check_result" }>["result"][] = [];
        let completeSeen = false;
        for await (const event of runRemoteCheck(blob, {
          scanId,
          providerId,
          policyVersion,
          mime: info.mime,
          turnstileToken,
          signal: controller.signal,
        })) {
          if (event.type === "check_result") {
            bufferedResults.push(event.result);
          } else if (event.type === "complete") {
            completeSeen = true;
          }
        }
        if (remoteAbortRef.current !== controller || controller.signal.aborted) return;
        if (!completeSeen) throw new RemoteCheckProtocolError();
        for (const result of bufferedResults) {
          dispatch({ type: "remoteResult", scanId, result });
        }
      } catch (error) {
        if (remoteAbortRef.current !== controller || controller.signal.aborted) return;
        const safeError =
          error instanceof RemoteCheckRequestError || error instanceof RemoteCheckProtocolError
            ? error
            : null;
        dispatch({
          type: "remoteFail",
          scanId,
          failure: {
            code: safeError?.code ?? "remote_error",
            message: safeError?.message ?? "The additional check could not be completed.",
          },
        });
      } finally {
        if (remoteAbortRef.current === controller) remoteAbortRef.current = null;
      }
    },
    [capabilities, state.bytes, state.info, state.scanId, state.remote],
  );

  const cancelRemote = useCallback(() => {
    abortRemote();
    if (state.scanId) dispatch({ type: "remoteCancel", scanId: state.scanId });
  }, [abortRemote, state.scanId]);

  function onCancel() {
    abortRef.current?.abort();
    abortRemote();
    releasePreview();
    if (state.scanId) dispatch({ type: "cancel", scanId: state.scanId });
  }

  function onReset() {
    abortRef.current?.abort();
    abortRemote();
    releasePreview();
    setInputError(null);
    setUrlValue("");
    dispatch({ type: "reset" });
    requestAnimationFrame(() =>
      document.querySelector<HTMLButtonElement>(".drop-zone button")?.focus(),
    );
  }

  function onRetryLocal() {
    if (!state.bytes || !state.source) return;
    const { scanId, controller } = beginScan(state.source);
    void analyzeBytes(state.bytes, scanId, controller);
  }

  const showResult =
    state.status === "completed" ||
    (state.status === "error" && state.localCheck !== null) ||
    (state.status === "analyzing" && state.localProgress !== null);

  useEffect(() => {
    if (showResult) resultRef.current?.focus({ preventScroll: false });
  }, [showResult, state.scanId]);

  return (
    <main className={showResult ? "has-result" : undefined}>
      <header className="page-header">
        <div className="brand-row">
          <div className="brand">
            <BrandMark className="brand-mark" />
            <p className="product-name">
              Image<span>Provenance</span>
            </p>
          </div>
          <div className="header-actions">
            <InfoDialogButton id="coverage" label="What we check" />
            <InfoDialogButton id="privacy" label="Privacy" />
          </div>
        </div>
        <div className="page-intro">
          <p className="eyebrow">A clearer picture of where an image came from</p>
          <h1>Drop an image or paste one here.</h1>
          <p className="supporting">Check for AI clues, Content Credentials and editing history.</p>
          <p className="local-promise">
            <LockIcon /> Local checks run in your browser. Additional provider checks are optional.
          </p>
        </div>
      </header>

      <div className={`workspace${showResult ? " workspace-compact" : ""}`}>
        <section className="input-card" aria-labelledby="input-heading">
          {!showResult ? (
            <div className="card-heading">
              <span>Start with an image</span>
              <span className="local-tag">
                <LockIcon /> Private by default
              </span>
            </div>
          ) : null}
          <h2 id="input-heading" className="visually-hidden">
            Choose an image
          </h2>
          <DropZone
            onFiles={(files) => onFiles(files, "file")}
            onNotice={setInputError}
            compact={showResult}
          />
          {state.source?.kind === "paste" ? (
            <p className="clipboard-warning">
              <InfoIcon />
              <span>{CLIPBOARD_WARNING}</span>
            </p>
          ) : null}
          <UrlField
            inputRef={urlInputRef}
            checkRef={urlCheckRef}
            value={urlValue}
            onChange={setUrlValue}
            onSubmit={runUrl}
          />
          {!showResult ? <SamplePicker onSelect={(example) => void runExample(example)} /> : null}
          {inputError ? (
            <p className="inline-error" role="alert" data-testid="input-error">
              <AlertIcon />
              <span>{inputError}</span>
            </p>
          ) : null}
        </section>
        {!showResult ? (
          <aside className="reading-guide" aria-labelledby="reading-guide-heading">
            <p className="eyebrow">Evidence, explained</p>
            <h2 id="reading-guide-heading">How much can a file tell us?</h2>
            <p className="guide-intro">
              Every result shows what supports it, and what we still don’t know.
            </p>
            <ol className="signal-guide">
              <li>
                <span className="signal-number">01</span>
                <div>
                  <h3>Signed Content Credentials</h3>
                  <p>
                    We check the recorded history, its signature and whether the signer is trusted.
                  </p>
                  <span className="guide-label">Verifiable when present</span>
                </div>
              </li>
              <li>
                <span className="signal-number">02</span>
                <div>
                  <h3>AI &amp; editing clues</h3>
                  <p>
                    File details can name an AI tool or editing app. These details can be changed.
                  </p>
                  <span className="guide-label">Useful clues, unverified</span>
                </div>
              </li>
              <li>
                <span className="signal-number">03</span>
                <div>
                  <h3>A clear view of the limits</h3>
                  <p>
                    No clues? The origin is still unknown. A missing signal never proves a human
                    made it.
                  </p>
                  <span className="guide-label">Evidence strength, clearly explained</span>
                </div>
              </li>
            </ol>
            <div className="original-tip">
              <FileIcon />
              <p>
                <strong>Have the original?</strong> Use it for the most complete check. Screenshots
                and shared copies can lose their history.
              </p>
            </div>
          </aside>
        ) : null}
      </div>

      <section
        ref={resultRef}
        tabIndex={-1}
        className="result-region"
        aria-labelledby="result-heading"
      >
        <h2 id="result-heading" className="visually-hidden">
          Result
        </h2>
        {state.status === "acquiring" || state.status === "analyzing" ? (
          <div className="status-bar" role="status">
            <span className="spinner" aria-hidden="true" />
            <div>
              <strong>
                {state.status === "acquiring" ? "Reading the image…" : "Checking locally…"}
              </strong>
              <p>
                {state.status === "acquiring"
                  ? "Opening the original bytes and checking the file format."
                  : "Inspecting Content Credentials and file details in your browser."}
              </p>
            </div>
            <button type="button" className="button-quiet" onClick={onCancel}>
              Cancel
            </button>
          </div>
        ) : null}
        {state.status === "cancelled" ? (
          <div className="status-bar" role="status">
            <span>Cancelled. The image was cleared.</span>
          </div>
        ) : null}
        {state.status === "error" && state.failure ? (
          <p className="inline-error" role="alert" data-testid="scan-error">
            <AlertIcon />
            <span>{state.failure.message}</span>
            <button type="button" className="button-quiet" onClick={onReset}>
              Start over
            </button>
          </p>
        ) : null}
        {showResult ? (
          <ResultView
            key={state.scanId}
            state={state}
            capabilities={capabilities}
            capabilitiesLoading={capabilitiesLoading}
            onRefreshCapabilities={() => {
              setCapabilitiesLoading(true);
              refreshCapabilities();
            }}
            onReset={onReset}
            onRetryLocal={onRetryLocal}
            onRemoteConsent={(checkerId, policyVersion, consent) => {
              if (!state.scanId || !capabilities) return;
              if (!consent) {
                dispatch({ type: "remoteConsentRevoke", scanId: state.scanId });
                return;
              }
              if (
                policyVersion !== capabilities.consent.policyVersion ||
                !capabilities.consent.providers.some((provider) => provider.id === checkerId) ||
                !capabilities.checkers.some(
                  (checker) =>
                    checker.id === checkerId && checker.kind === "remote" && checker.available,
                )
              )
                return;
              dispatch({ type: "remoteConsent", scanId: state.scanId, checkerId, policyVersion });
            }}
            onRunRemote={runRemote}
            onCancelRemote={cancelRemote}
          />
        ) : null}
      </section>
      <footer className="page-footer">
        <span>
          <LockIcon /> Your file stays on your device during local checks.
        </span>
        <span>No account. No saved scans.</span>
      </footer>
    </main>
  );
}
