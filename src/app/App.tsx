import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import { LocalChecker } from "../analysis/localClient";
import { PREVIEW_PIXEL_LIMIT, validateImageBytes } from "../acquisition/imageInfo";
import { sha256Hex } from "../acquisition/hash";
import {
  acquireImageFromUrl,
  CORS_FALLBACK_MESSAGE,
  validateImageUrl,
} from "../acquisition/urlInput";
import { initialScanState, scanReducer, type ScanSource } from "../domain/scan";
import { InfoDialogButton } from "./InfoDialogs";
import { DropZone } from "./DropZone";
import { UrlField } from "./UrlField";
import { ResultView } from "./ResultView";
import { AlertIcon, BrandMark, InfoIcon } from "./icons";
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
  const checkerRef = useRef<LocalChecker | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const previewRef = useRef<string | null>(null);
  const urlInputRef = useRef<HTMLInputElement>(null);
  const urlCheckRef = useRef<HTMLButtonElement>(null);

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

  useEffect(() => {
    return () => {
      checkerRef.current?.dispose();
      releasePreview();
    };
  }, [releasePreview]);

  const analyzeBytes = useCallback(
    async (blob: Blob, scanId: string, controller: AbortController, fallbackMessage?: string) => {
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
              message: fallbackMessage ?? "The image could not be read.",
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
      const previewUrl = pixels <= PREVIEW_PIXEL_LIMIT ? URL.createObjectURL(blob) : null;
      releasePreview();
      previewRef.current = previewUrl;
      dispatch({ type: "acquired", scanId, info: validation.info, bytes: blob, previewUrl });

      const hash = await sha256Hex(bytes);
      if (controller.signal.aborted) return;
      dispatch({ type: "hashed", scanId, hashSha256: hash });

      const outcome = await getChecker().check(blob, {
        scanId,
        format: validation.info.mime,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      dispatch({ type: "local", scanId, outcome });
    },
    [releasePreview],
  );

  const beginScan = useCallback(
    (source: ScanSource): { scanId: string; controller: AbortController } => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const scanId = crypto.randomUUID();
      releasePreview();
      setInputError(null);
      dispatch({ type: "start", scanId, source });
      return { scanId, controller };
    },
    [releasePreview],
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

  const onFiles = useCallback(
    (files: File[], kind: "file" | "paste") => {
      if (files.length === 0) return;
      if (files.length > 1) {
        setInputError("Please provide one image at a time.");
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

  function onCancel() {
    abortRef.current?.abort();
    releasePreview();
    if (state.scanId) dispatch({ type: "cancel", scanId: state.scanId });
  }

  function onReset() {
    abortRef.current?.abort();
    releasePreview();
    setInputError(null);
    dispatch({ type: "reset" });
  }

  const showResult =
    state.status === "completed" || (state.status === "error" && state.localCheck !== null);

  return (
    <main>
      <header className="page-header">
        <div className="brand-row">
          <div className="brand">
            <BrandMark className="brand-mark" />
            <p className="product-name">Image Provenance</p>
          </div>
          <div className="header-actions">
            <InfoDialogButton id="coverage" label="Coverage" />
            <InfoDialogButton id="privacy" label="Privacy" />
          </div>
        </div>
        <h1>Drop an image or paste one here.</h1>
        <p className="supporting">
          Local checks run in your browser. Additional provider checks are optional.
        </p>
      </header>

      <section className="input-card" aria-labelledby="input-heading">
        <h2 id="input-heading" className="visually-hidden">
          Choose an image
        </h2>
        <DropZone
          onFiles={(files) => onFiles(files, "file")}
          onNotice={setInputError}
          compact={showResult}
        />
        <p className="clipboard-warning">
          <InfoIcon />
          <span>{CLIPBOARD_WARNING}</span>
        </p>
        <UrlField
          inputRef={urlInputRef}
          checkRef={urlCheckRef}
          value={urlValue}
          onChange={setUrlValue}
          onSubmit={runUrl}
        />
        {inputError ? (
          <p className="inline-error" role="alert" data-testid="input-error">
            <AlertIcon />
            <span>{inputError}</span>
          </p>
        ) : null}
      </section>

      <section aria-live="polite" aria-labelledby="result-heading">
        <h2 id="result-heading" className="visually-hidden">
          Result
        </h2>
        {state.status === "acquiring" ? (
          <div className="status-bar" role="status">
            <span className="spinner" aria-hidden="true" />
            <span>Reading the image…</span>
            <button type="button" className="button-quiet" onClick={onCancel}>
              Cancel
            </button>
          </div>
        ) : null}
        {state.status === "analyzing" ? (
          <div className="status-bar" role="status">
            <span className="spinner" aria-hidden="true" />
            <span>Checking locally…</span>
            <button type="button" className="button-quiet" onClick={onCancel}>
              Cancel
            </button>
          </div>
        ) : null}
        {state.status === "cancelled" ? (
          <div className="status-bar" role="status">
            <span>Cancelled. The image was released.</span>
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
        {state.status === "completed" || (state.status === "error" && state.localCheck) ? (
          <ResultView state={state} onReset={onReset} />
        ) : null}{" "}
      </section>
    </main>
  );
}
