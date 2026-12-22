import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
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
import type { CompareItem } from "../domain/compare";
import { deriveHeadline } from "../domain/headline";
import { localEvidence } from "../domain/localEvidence";
import {
  hasRemoteConsent,
  initialScanState,
  scanReducer,
  type ScanSource,
  type ScanState,
} from "../domain/scan";
import type { RemoteCapabilities, RemoteEvent } from "../../shared/remote";
import { CompareView } from "./CompareView";
import { DropZone } from "./DropZone";
import { InfoDialogButton } from "./InfoDialogs";
import { ResultView } from "./ResultView";
import { SamplePicker, type ExampleImage } from "./SamplePicker";
import { SessionQueue, type QueueItem } from "./SessionQueue";
import { ThemeToggle } from "./ThemeToggle";
import { UrlField } from "./UrlField";
import { AlertIcon, BrandMark, FileIcon, InfoIcon, LockIcon } from "./icons";
import "./App.css";

const MAX_SESSION_ITEMS = 12;

const CLIPBOARD_WARNING =
  "Pasting can remove original metadata. Checking the original downloaded file may find more information.";

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

type StoredScan = {
  id: string;
  label: string;
  state: ScanState;
};

type SessionState = {
  current: ScanState;
  scans: StoredScan[];
  activeId: string | null;
};

type SessionAction =
  | Parameters<typeof scanReducer>[1]
  | { type: "sessionSelect"; id: string }
  | { type: "sessionClear" };

const initialSessionState: SessionState = {
  current: initialScanState,
  scans: [],
  activeId: null,
};

function upsertScan(scans: StoredScan[], scanState: ScanState): StoredScan[] {
  if (
    !scanState.scanId ||
    !scanState.info ||
    scanState.status === "idle" ||
    scanState.status === "cancelled"
  ) {
    return scans;
  }
  const id = scanState.scanId;
  const label = scanState.source?.label ?? "Selected image";
  const idx = scans.findIndex((item) => item.id === id);
  if (idx >= 0) {
    const next = [...scans];
    next[idx] = { id, label, state: scanState };
    return next;
  }
  const next = [...scans, { id, label, state: scanState }];
  if (next.length > MAX_SESSION_ITEMS) {
    next.shift();
  }
  return next;
}

function sessionReducer(session: SessionState, action: SessionAction): SessionState {
  if (action.type === "sessionClear") {
    return initialSessionState;
  }
  if (action.type === "sessionSelect") {
    const found = session.scans.find((item) => item.id === action.id);
    const canRestore =
      found &&
      action.id !== session.current.scanId &&
      session.current.status !== "acquiring" &&
      session.current.status !== "analyzing";
    return {
      ...session,
      activeId: action.id,
      current: canRestore ? found.state : session.current,
    };
  }
  const nextCurrent = scanReducer(session.current, action);
  const nextScans = upsertScan(session.scans, nextCurrent);
  let nextActiveId = session.activeId;
  if (action.type === "start") {
    nextActiveId = action.scanId;
  } else if (action.type === "reset" || action.type === "cancel") {
    nextActiveId = null;
  }
  return {
    current: nextCurrent,
    scans: nextScans,
    activeId: nextActiveId,
  };
}

function scanToQueueItem(stored: StoredScan, capabilities: RemoteCapabilities | null): QueueItem {
  const s = stored.state;
  const local =
    (s.localCheck && "local" in s.localCheck ? s.localCheck.local : null) ?? s.localProgress;
  if (s.status === "acquiring" || s.status === "analyzing") {
    return {
      id: stored.id,
      name: stored.label,
      thumbUrl: s.previewUrl,
      status: "checking",
    };
  }
  if (s.status === "completed" && local) {
    const ev = localEvidence(local, capabilities, s.remote);
    const hl = deriveHeadline(ev.outcomes);
    return {
      id: stored.id,
      name: stored.label,
      thumbUrl: s.previewUrl,
      status: "done",
      kind: hl.kind,
      title: hl.title,
    };
  }
  return {
    id: stored.id,
    name: stored.label,
    thumbUrl: s.previewUrl,
    status: "error",
    title: s.failure?.message ?? "Check failed",
  };
}

function storedToCompareItem(
  stored: StoredScan,
  capabilities: RemoteCapabilities | null,
): CompareItem | null {
  const s = stored.state;
  if (s.status !== "completed" || !s.info) return null;
  const local = s.localCheck && "local" in s.localCheck ? s.localCheck.local : null;
  if (!local) return null;
  const ev = localEvidence(local, capabilities, s.remote);
  const headline = deriveHeadline(ev.outcomes);
  return {
    id: stored.id,
    label: stored.label,
    previewUrl: s.previewUrl,
    info: s.info,
    hashSha256: s.hashSha256,
    headline,
    findings: ev.findings,
    hasC2pa: local.c2pa?.manifestPresent === true,
    c2paValidationState: local.c2pa?.validationState ?? null,
    forensics: local.forensics ?? null,
  };
}

export default function App() {
  const [session, dispatch] = useReducer(sessionReducer, initialSessionState);
  const { current: state, scans: sessionScans, activeId } = session;
  const [viewMode, setViewMode] = useState<"dossier" | "compare">("dossier");
  const [comparePair, setComparePair] = useState<[string, string] | null>(null);
  const [inputError, setInputError] = useState<string | null>(null);
  const [urlValue, setUrlValue] = useState("");
  const [capabilities, setCapabilities] = useState<RemoteCapabilities | null>(null);
  const [capabilitiesLoading, setCapabilitiesLoading] = useState(true);
  const [offline, setOffline] = useState(
    () => typeof navigator !== "undefined" && navigator.onLine === false,
  );

  const capabilitiesAbortRef = useRef<AbortController | null>(null);
  const checkerRef = useRef<LocalChecker | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const remoteAbortRef = useRef<AbortController | null>(null);
  const previewUrlsRef = useRef<Set<string>>(new Set());
  const pendingQueueRef = useRef<{ file: File; kind: "file" | "paste" }[]>([]);
  const processingBatchRef = useRef(false);
  const urlInputRef = useRef<HTMLInputElement>(null);
  const urlCheckRef = useRef<HTMLButtonElement>(null);
  const resultRef = useRef<HTMLElement>(null);

  function getChecker(): LocalChecker {
    if (!checkerRef.current) checkerRef.current = new LocalChecker();
    return checkerRef.current;
  }

  const revokeAllPreviews = useCallback(() => {
    for (const url of previewUrlsRef.current) {
      URL.revokeObjectURL(url);
    }
    previewUrlsRef.current.clear();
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
    const onOnline = () => setOffline(false);
    const onOffline = () => setOffline(true);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
      capabilitiesAbortRef.current?.abort();
      abortRef.current?.abort();
      abortRemote();
      checkerRef.current?.dispose();
      revokeAllPreviews();
    };
  }, [abortRemote, revokeAllPreviews, refreshCapabilities]);

  // Revoke any preview object URLs that were evicted or cleared from the session.
  useEffect(() => {
    const activeUrls = new Set<string>();
    if (state.previewUrl) activeUrls.add(state.previewUrl);
    for (const item of sessionScans) {
      if (item.state.previewUrl) activeUrls.add(item.state.previewUrl);
    }
    for (const url of previewUrlsRef.current) {
      if (!activeUrls.has(url)) {
        URL.revokeObjectURL(url);
        previewUrlsRef.current.delete(url);
      }
    }
  }, [sessionScans, state.previewUrl]);

  const analyzeBytes = useCallback(
    async (
      blob: Blob,
      scanId: string,
      controller: AbortController,
      fallbackMessage?: string,
    ): Promise<void> => {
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
      const previewUrl =
        pixels <= PREVIEW_PIXEL_LIMIT
          ? URL.createObjectURL(new Blob([blob], { type: validation.info.mime }))
          : null;
      if (previewUrl) previewUrlsRef.current.add(previewUrl);
      dispatch({ type: "acquired", scanId, info: validation.info, bytes: blob, previewUrl });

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
        width: validation.info.width,
        height: validation.info.height,
        signal: controller.signal,
        onProgress: (local) => {
          if (!controller.signal.aborted) dispatch({ type: "localProgress", scanId, local });
        },
      });
      if (controller.signal.aborted) return;
      dispatch({ type: "local", scanId, outcome });
      await hashing;
    },
    [],
  );

  const beginScan = useCallback(
    (source: ScanSource): { scanId: string; controller: AbortController } => {
      abortRef.current?.abort();
      abortRemote();
      const controller = new AbortController();
      abortRef.current = controller;
      const scanId = crypto.randomUUID();
      setViewMode("dossier");
      setInputError(null);
      dispatch({ type: "start", scanId, source, startedAt: new Date().toISOString() });
      return { scanId, controller };
    },
    [abortRemote],
  );

  const runFile = useCallback(
    async (file: File, kind: "file" | "paste") => {
      const label =
        kind === "paste"
          ? "Pasted image"
          : file.name && file.name.trim().length > 0
            ? file.name.trim()
            : "Selected file";
      const { scanId, controller } = beginScan({ kind, label });
      await analyzeBytes(file, scanId, controller);
    },
    [analyzeBytes, beginScan],
  );

  const drainBatchQueue = useCallback(async () => {
    if (processingBatchRef.current) return;
    processingBatchRef.current = true;
    try {
      while (pendingQueueRef.current.length > 0) {
        const next = pendingQueueRef.current.shift();
        if (!next) break;
        await runFile(next.file, next.kind);
      }
    } finally {
      processingBatchRef.current = false;
    }
  }, [runFile]);

  const runUrl = useCallback(
    async (raw: string) => {
      pendingQueueRef.current = [];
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
    pendingQueueRef.current = [];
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
      if (files.length === 1) {
        pendingQueueRef.current = [];
        const file = files[0];
        if (file) void runFile(file, kind);
        return;
      }
      const capped = files.slice(0, MAX_SESSION_ITEMS);
      if (files.length > MAX_SESSION_ITEMS) {
        setInputError(`Checking the first ${MAX_SESSION_ITEMS} images in this batch.`);
      } else {
        setInputError(null);
      }
      pendingQueueRef.current = capped.map((file) => ({ file, kind }));
      void drainBatchQueue();
    },
    [drainBatchQueue, runFile],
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

  // Active dossier state: either the live reducer state or a selected earlier session scan.
  const activeScanState = useMemo(() => {
    if (!activeId || activeId === state.scanId) return state;
    const found = sessionScans.find((item) => item.id === activeId);
    return found ? found.state : state;
  }, [activeId, sessionScans, state]);

  const runRemote = useCallback(
    async (providerId: string, turnstileToken?: string) => {
      const scanId = activeScanState.scanId;
      const blob = activeScanState.bytes;
      const info = activeScanState.info;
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
        !hasRemoteConsent(activeScanState.remote, providerId, policyVersion) ||
        !turnstileReady ||
        !capabilities.checkers.some(
          (checker) => checker.id === providerId && checker.kind === "remote" && checker.available,
        ) ||
        activeScanState.remote.status === "running" ||
        activeScanState.remote.status === "completed" ||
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
    [capabilities, activeScanState],
  );

  const cancelRemote = useCallback(() => {
    abortRemote();
    if (activeScanState.scanId) dispatch({ type: "remoteCancel", scanId: activeScanState.scanId });
  }, [abortRemote, activeScanState.scanId]);

  function onCancel() {
    pendingQueueRef.current = [];
    abortRef.current?.abort();
    abortRemote();
    if (state.scanId) dispatch({ type: "cancel", scanId: state.scanId });
  }

  function onReset() {
    pendingQueueRef.current = [];
    abortRef.current?.abort();
    abortRemote();
    setInputError(null);
    setUrlValue("");
    setViewMode("dossier");
    dispatch({ type: "reset" });
    requestAnimationFrame(() =>
      document.querySelector<HTMLButtonElement>(".drop-zone button")?.focus(),
    );
  }

  function onClearSession() {
    pendingQueueRef.current = [];
    abortRef.current?.abort();
    abortRemote();
    revokeAllPreviews();
    setComparePair(null);
    setViewMode("dossier");
    setInputError(null);
    setUrlValue("");
    dispatch({ type: "sessionClear" });
  }

  function onRetryLocal() {
    if (!activeScanState.bytes || !activeScanState.source) return;
    const { scanId, controller } = beginScan(activeScanState.source);
    void analyzeBytes(activeScanState.bytes, scanId, controller);
  }

  const queueItems = useMemo(
    () => sessionScans.map((stored) => scanToQueueItem(stored, capabilities)),
    [sessionScans, capabilities],
  );

  const compareItems = useMemo(
    () =>
      sessionScans
        .map((stored) => storedToCompareItem(stored, capabilities))
        .filter((item): item is CompareItem => item !== null),
    [sessionScans, capabilities],
  );

  const resolvedComparePair = useMemo((): [CompareItem, CompareItem] | null => {
    if (compareItems.length < 2) return null;
    if (comparePair) {
      const a = compareItems.find((item) => item.id === comparePair[0]);
      const b = compareItems.find((item) => item.id === comparePair[1]);
      if (a && b) return [a, b];
    }
    const activeIdx = compareItems.findIndex((item) => item.id === activeId);
    if (activeIdx > 0) {
      return [compareItems[activeIdx - 1]!, compareItems[activeIdx]!];
    }
    return [compareItems[0]!, compareItems[1]!];
  }, [activeId, compareItems, comparePair]);

  const showResult =
    activeScanState.status === "completed" ||
    (activeScanState.status === "error" && activeScanState.localCheck !== null) ||
    (activeScanState.status === "analyzing" && activeScanState.localProgress !== null);

  const hasActiveSurface = showResult || (viewMode === "compare" && resolvedComparePair !== null);

  const queuePosition = useMemo(() => {
    if (sessionScans.length === 0 || !activeScanState.scanId) return null;
    const idx = sessionScans.findIndex((item) => item.id === activeScanState.scanId);
    if (idx < 0) return null;
    return { index: idx + 1, total: sessionScans.length };
  }, [activeScanState.scanId, sessionScans]);

  useEffect(() => {
    if (showResult) resultRef.current?.focus({ preventScroll: false });
  }, [showResult, activeScanState.scanId]);

  return (
    <div className={`app${hasActiveSurface ? " has-result" : ""}`}>
      <header className="site-header">
        <div className="brand">
          <BrandMark className="brand-mark" />
          <p className="product-name">
            Image <em>Provenance</em>
          </p>
        </div>
        <nav className="header-actions" aria-label="About this tool">
          <InfoDialogButton id="coverage" label="What we check" />
          <InfoDialogButton id="privacy" label="Privacy" />
        </nav>
        {offline ? (
          <span className="offline-chip" role="status">
            Offline · local checks still work
          </span>
        ) : null}
        <ThemeToggle />
      </header>

      <main>
        <section className="hero" aria-labelledby="hero-title">
          <p className="eyebrow">
            <span>No. 01</span> Provenance check
          </p>
          <h1 id="hero-title">
            Where did this image <em>come from?</em>
          </h1>
          <div className="hero-aside">
            <p className="supporting">
              Read an image’s Content Credentials, IPTC source tags, AI metadata and editing history
              — and see how strong that evidence actually is.
            </p>
            <p className="local-promise">
              <LockIcon /> Local checks run in your browser. Provider checks are optional.
            </p>
          </div>
        </section>

        <div className={`workspace${hasActiveSurface ? " workspace-compact" : ""}`}>
          <section className="input-card" aria-labelledby="input-heading">
            {!hasActiveSurface ? (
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
              compact={hasActiveSurface}
            />
            {activeScanState.source?.kind === "paste" ? (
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
            {!hasActiveSurface ? (
              <SamplePicker onSelect={(example) => void runExample(example)} />
            ) : null}
            {inputError ? (
              <p className="inline-error" role="alert" data-testid="input-error">
                <AlertIcon />
                <span>{inputError}</span>
              </p>
            ) : null}
          </section>

          {!hasActiveSurface ? (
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
                      We verify the C2PA record, its signature, image binding and whether the signer
                      is on the local trust list.
                    </p>
                    <span className="guide-label">
                      <span className="mini-pips" data-n="4" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                        <i />
                      </span>
                      Verifiable when present
                    </span>
                  </div>
                </li>
                <li>
                  <span className="signal-number">02</span>
                  <div>
                    <h3>IPTC, AI &amp; camera details</h3>
                    <p>
                      File details can declare IPTC source types, AI tools, editing apps or camera
                      hardware. Editable — never proof.
                    </p>
                    <span className="guide-label">
                      <span className="mini-pips" data-n="2" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                        <i />
                      </span>
                      Useful clues, unverified
                    </span>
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
                    <span className="guide-label">
                      <span className="mini-pips" data-n="0" aria-hidden="true">
                        <i />
                        <i />
                        <i />
                        <i />
                      </span>
                      Evidence strength, clearly shown
                    </span>
                  </div>
                </li>
              </ol>
              <div className="original-tip">
                <FileIcon />
                <p>
                  <strong>Have the original?</strong> Use it for the most complete check.
                  Screenshots and shared copies can lose their history — drop both to compare what
                  survived.
                </p>
              </div>
            </aside>
          ) : null}
        </div>

        {sessionScans.length > 0 && hasActiveSurface ? (
          <SessionQueue
            items={queueItems}
            activeId={activeId}
            view={viewMode}
            onSelect={(id) => {
              setViewMode("dossier");
              if (
                id !== state.scanId &&
                state.status !== "acquiring" &&
                state.status !== "analyzing"
              ) {
                abortRemote();
              }
              dispatch({ type: "sessionSelect", id });
            }}
            onView={(nextView) => {
              setViewMode(nextView);
              if (nextView === "compare" && resolvedComparePair) {
                setComparePair([resolvedComparePair[0].id, resolvedComparePair[1].id]);
              }
            }}
            onAdd={() => document.getElementById("image-input")?.click()}
            onClear={onClearSession}
          />
        ) : null}

        <section
          ref={resultRef}
          tabIndex={-1}
          className="result-region"
          aria-labelledby="result-heading"
        >
          <h2 id="result-heading" className="visually-hidden">
            Result
          </h2>
          {activeScanState.status === "acquiring" || activeScanState.status === "analyzing" ? (
            <div className="status-bar" role="status">
              <span className="spinner" aria-hidden="true" />
              <div>
                <strong>
                  {activeScanState.status === "acquiring"
                    ? "Reading the image…"
                    : "Checking locally…"}
                </strong>
                <p>
                  {activeScanState.status === "acquiring"
                    ? "Opening the original bytes and checking the file format."
                    : "Inspecting Content Credentials, IPTC tags and file details in your browser."}
                </p>
              </div>
              <button type="button" className="button-quiet" onClick={onCancel}>
                Cancel
              </button>
            </div>
          ) : null}
          {activeScanState.status === "cancelled" ? (
            <div className="status-bar" role="status">
              <span>Cancelled. The image was cleared.</span>
            </div>
          ) : null}
          {activeScanState.status === "error" && activeScanState.failure ? (
            <p className="inline-error" role="alert" data-testid="scan-error">
              <AlertIcon />
              <span>{activeScanState.failure.message}</span>
              <button type="button" className="button-quiet" onClick={onReset}>
                Start over
              </button>
            </p>
          ) : null}
          {viewMode === "compare" && resolvedComparePair ? (
            <CompareView
              a={resolvedComparePair[0]}
              b={resolvedComparePair[1]}
              allItems={compareItems}
              onPick={(slot, id) => {
                const current = resolvedComparePair;
                setComparePair(slot === "a" ? [id, current[1].id] : [current[0].id, id]);
              }}
              onSwap={() => {
                const current = resolvedComparePair;
                setComparePair([current[1].id, current[0].id]);
              }}
            />
          ) : showResult ? (
            <ResultView
              key={activeScanState.scanId}
              state={activeScanState}
              capabilities={capabilities}
              capabilitiesLoading={capabilitiesLoading}
              offline={offline}
              queuePosition={queuePosition}
              onRefreshCapabilities={() => {
                setCapabilitiesLoading(true);
                refreshCapabilities();
              }}
              onReset={onReset}
              onRetryLocal={onRetryLocal}
              onRemoteConsent={(checkerId, policyVersion, consent) => {
                if (!activeScanState.scanId || !capabilities) return;
                if (!consent) {
                  dispatch({ type: "remoteConsentRevoke", scanId: activeScanState.scanId });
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
                dispatch({
                  type: "remoteConsent",
                  scanId: activeScanState.scanId,
                  checkerId,
                  policyVersion,
                });
              }}
              onRunRemote={runRemote}
              onCancelRemote={cancelRemote}
            />
          ) : null}
        </section>
      </main>

      <footer className="page-footer">
        <span>
          <LockIcon /> Your file stays on your device during local checks.
        </span>
        <span>No account. No saved scans.</span>
        <a className="colophon" href="https://maybalco.com">
          A Maybal <em>Co.</em> tool
        </a>
      </footer>
    </div>
  );
}
