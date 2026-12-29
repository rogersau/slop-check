import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import {
  disposePixelForensicsWorker,
  runPixelForensics,
  type PixelForensicsResult,
} from "../analysis/forensicsClient";
import { LocalChecker } from "../analysis/localClient";
import {
  getDeepScanExtraBytes,
  getVisualProfileForTier,
  type VisualModelResult,
  type VisualScanProgress,
} from "../analysis/visualModel";
import {
  disposeVisualModelWorker,
  runVisualModelScan,
  VisualModelCancelledError,
} from "../analysis/visualModelClient";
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
import type { CompareItem, CompareLayerSummariesMap } from "../domain/compare";
import { deriveHeadline } from "../domain/headline";
import { localEvidence } from "../domain/localEvidence";
import {
  hasRemoteConsent,
  initialScanState,
  scanReducer,
  type ScanAction,
  type ScanSource,
  type ScanState,
} from "../domain/scan";
import { subscribeToLaunchedFiles } from "../pwa/launchIntake";
import type { RemoteCapabilities, RemoteEvent } from "../../shared/remote";
import { CompareView } from "./CompareView";
import { DropZone } from "./DropZone";
import { InfoDialogButton } from "./InfoDialogs";
import { KeyboardShortcutsDialog } from "./KeyboardShortcutsDialog";
import { ResultView, type DetailMode } from "./ResultView";
import { SamplePicker, type ExampleImage } from "./SamplePicker";
import { SessionQueue, type QueueItem, type QueueVerdictOverride } from "./SessionQueue";
import { ThemeToggle } from "./ThemeToggle";
import { UrlField } from "./UrlField";
import {
  shouldDeferPixelForensics,
  type PixelForensicsController,
  type PixelLabPhase,
  type VisualScanController,
  type VisualScanRunOptions,
  type VisualScanStatus,
} from "./useDetectionLayers";
import { useKeyboardShortcuts } from "./useKeyboardShortcuts";
import { AlertIcon, InfoIcon, LockIcon, PlusIcon } from "./icons";
import "./App.css";

const MAX_SESSION_ITEMS = 12;

const CLIPBOARD_WARNING = "Pasting can strip metadata. Drop the original file for full checks.";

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
  userSelectedTab: boolean;
};

type RemoteAction = Extract<
  ScanAction,
  {
    type:
      | "remoteConsent"
      | "remoteConsentRevoke"
      | "remoteStart"
      | "remoteResult"
      | "remoteFail"
      | "remoteCancel";
  }
>;

function isRemoteAction(action: SessionAction): action is RemoteAction {
  return (
    action.type === "remoteConsent" ||
    action.type === "remoteConsentRevoke" ||
    action.type === "remoteStart" ||
    action.type === "remoteResult" ||
    action.type === "remoteFail" ||
    action.type === "remoteCancel"
  );
}

type SessionAction =
  | (
      | Exclude<ScanAction, { type: "start" }>
      | {
          type: "start";
          scanId: string;
          source: ScanSource;
          startedAt?: string;
          preserveActive?: boolean;
        }
    )
  | { type: "sessionSelect"; id: string }
  | { type: "sessionRemove"; id: string }
  | { type: "sessionClear" };

const initialSessionState: SessionState = {
  current: initialScanState,
  scans: [],
  activeId: null,
  userSelectedTab: false,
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
      userSelectedTab: true,
      current: canRestore ? found.state : session.current,
    };
  }
  if (action.type === "sessionRemove") {
    const removeIdx = session.scans.findIndex((item) => item.id === action.id);
    if (removeIdx < 0) return session;
    const nextScans = session.scans.filter((item) => item.id !== action.id);
    if (nextScans.length === 0) {
      return initialSessionState;
    }
    const fallback = nextScans[Math.min(removeIdx, nextScans.length - 1)]!;
    const removingCurrent = session.current.scanId === action.id;
    const removingActive = session.activeId === action.id;
    return {
      current: removingCurrent ? fallback.state : session.current,
      scans: nextScans,
      activeId: removingActive ? fallback.id : session.activeId,
      userSelectedTab: session.userSelectedTab,
    };
  }
  // Allow remote consent & check events on a stored non-current scan while a batch runs.
  if (isRemoteAction(action) && session.current.scanId !== action.scanId) {
    const idx = session.scans.findIndex((item) => item.id === action.scanId);
    if (idx < 0) return session;
    const target = session.scans[idx]!;
    const updatedState = scanReducer(target.state, action);
    if (updatedState === target.state) return session;
    const nextScans = [...session.scans];
    nextScans[idx] = { ...target, state: updatedState };
    return {
      ...session,
      scans: nextScans,
    };
  }

  const nextCurrent = scanReducer(session.current, action);
  const nextScans =
    action.type === "reset" && session.scans.length <= 1
      ? []
      : upsertScan(session.scans, nextCurrent);
  let nextActiveId = session.activeId;
  let nextUserSelectedTab = session.userSelectedTab;

  if (action.type === "start") {
    const keepUserTab =
      Boolean(action.preserveActive) &&
      session.userSelectedTab &&
      session.activeId !== null &&
      nextScans.some((item) => item.id === session.activeId);
    if (!keepUserTab) {
      nextActiveId = action.scanId;
      nextUserSelectedTab = false;
    }
  } else if (action.type === "reset" || action.type === "cancel") {
    nextActiveId = null;
    nextUserSelectedTab = false;
  }
  return {
    current: nextCurrent,
    scans: nextScans,
    activeId: nextActiveId,
    userSelectedTab: nextUserSelectedTab,
  };
}

type CachedPixelEntry = {
  phase: PixelLabPhase;
  result: PixelForensicsResult | null;
  errorMessage: string | null;
};

type CachedVisualEntry = {
  status: VisualScanStatus;
  result: VisualModelResult | null;
  progress: VisualScanProgress | null;
  errorMessage: string | null;
};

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
  const [detailMode, setDetailMode] = useState<DetailMode>("simple");
  const [comparePair, setComparePair] = useState<[string, string] | null>(null);
  const [inputError, setInputError] = useState<string | null>(null);
  const [urlValue, setUrlValue] = useState("");
  const [pendingCount, setPendingCount] = useState(0);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [mobileIntakeOpen, setMobileIntakeOpen] = useState(false);
  const [capabilities, setCapabilities] = useState<RemoteCapabilities | null>(null);
  const [capabilitiesLoading, setCapabilitiesLoading] = useState(true);
  const [offline, setOffline] = useState(
    () => typeof navigator !== "undefined" && navigator.onLine === false,
  );

  // Bounded session-level Layer 3 (Pixel Forensics) & Layer 4 (Visual AI) cache (max 12 items).
  const [pixelCache, setPixelCache] = useState<Record<string, CachedPixelEntry>>({});
  const [visualCache, setVisualCache] = useState<Record<string, CachedVisualEntry>>({});

  const capabilitiesAbortRef = useRef<AbortController | null>(null);
  const checkerRef = useRef<LocalChecker | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const remoteAbortRef = useRef<AbortController | null>(null);
  const previewUrlsRef = useRef<Set<string>>(new Set());
  const pixelResultsRef = useRef<Map<string, PixelForensicsResult>>(new Map());
  const pixelAbortsRef = useRef<Map<string, AbortController>>(new Map());
  const visualAbortRef = useRef<{ scanId: string; controller: AbortController } | null>(null);
  const pendingQueueRef = useRef<{ file: File; kind: "file" | "paste" }[]>([]);
  const processingBatchRef = useRef(false);
  const urlInputRef = useRef<HTMLInputElement>(null);
  const urlCheckRef = useRef<HTMLButtonElement>(null);
  const shortcutsBtnRef = useRef<HTMLButtonElement>(null);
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

  const disposeLayerEntry = useCallback((scanId: string) => {
    const pxAbort = pixelAbortsRef.current.get(scanId);
    if (pxAbort) {
      pxAbort.abort();
      pixelAbortsRef.current.delete(scanId);
    }
    const pxResult = pixelResultsRef.current.get(scanId);
    if (pxResult) {
      pxResult.dispose();
      pixelResultsRef.current.delete(scanId);
    }
    if (visualAbortRef.current?.scanId === scanId) {
      visualAbortRef.current.controller.abort();
      visualAbortRef.current = null;
    }
  }, []);

  const disposeAllLayerCaches = useCallback((disposeWorkers: boolean) => {
    for (const controller of pixelAbortsRef.current.values()) {
      controller.abort();
    }
    pixelAbortsRef.current.clear();
    for (const result of pixelResultsRef.current.values()) {
      result.dispose();
    }
    pixelResultsRef.current.clear();
    if (visualAbortRef.current) {
      visualAbortRef.current.controller.abort();
      visualAbortRef.current = null;
    }
    setPixelCache({});
    setVisualCache({});
    if (disposeWorkers) {
      disposePixelForensicsWorker();
      disposeVisualModelWorker();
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
    const onOnline = () => setOffline(false);
    const onOffline = () => setOffline(true);
    const pixelAborts = pixelAbortsRef.current;
    const pixelResults = pixelResultsRef.current;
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
      for (const controller of pixelAborts.values()) {
        controller.abort();
      }
      pixelAborts.clear();
      for (const result of pixelResults.values()) {
        result.dispose();
      }
      pixelResults.clear();
      visualAbortRef.current?.controller.abort();
      visualAbortRef.current = null;
      disposePixelForensicsWorker();
      disposeVisualModelWorker();
    };
  }, [abortRemote, revokeAllPreviews, refreshCapabilities]);

  // Revoke any preview URLs & L3 pixel blob URLs evicted or removed from the session.
  useEffect(() => {
    const activeUrls = new Set<string>();
    const liveIds = new Set<string>();
    if (state.previewUrl) activeUrls.add(state.previewUrl);
    if (state.scanId) liveIds.add(state.scanId);
    for (const item of sessionScans) {
      liveIds.add(item.id);
      if (item.state.previewUrl) activeUrls.add(item.state.previewUrl);
    }
    for (const url of previewUrlsRef.current) {
      if (!activeUrls.has(url)) {
        URL.revokeObjectURL(url);
        previewUrlsRef.current.delete(url);
      }
    }
    const staleIds: string[] = [];
    for (const id of pixelResultsRef.current.keys()) {
      if (!liveIds.has(id)) staleIds.push(id);
    }
    for (const id of pixelAbortsRef.current.keys()) {
      if (!liveIds.has(id) && !staleIds.includes(id)) staleIds.push(id);
    }
    for (const id of staleIds) {
      disposeLayerEntry(id);
    }
  }, [disposeLayerEntry, sessionScans, state.previewUrl, state.scanId]);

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
            message: blob.size === 0 ? "That file is empty." : "File is too big (over 10 MB).",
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
              message: fallbackMessage ?? "Couldn't read that file. Try another image.",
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
    (
      source: ScanSource,
      options?: { keepNotice?: boolean; preserveActive?: boolean },
    ): { scanId: string; controller: AbortController } => {
      abortRef.current?.abort();
      if (!options?.preserveActive) {
        abortRemote();
        setViewMode("dossier");
      }
      const controller = new AbortController();
      abortRef.current = controller;
      const scanId = crypto.randomUUID();
      setMobileIntakeOpen(false);
      if (!options?.keepNotice) {
        setInputError(null);
      }
      dispatch({
        type: "start",
        scanId,
        source,
        startedAt: new Date().toISOString(),
        preserveActive: options?.preserveActive,
      });
      return { scanId, controller };
    },
    [abortRemote],
  );

  const runFile = useCallback(
    async (
      file: File,
      kind: "file" | "paste",
      options?: { keepNotice?: boolean; preserveActive?: boolean },
    ) => {
      const label =
        kind === "paste"
          ? "Pasted image"
          : file.name && file.name.trim().length > 0
            ? file.name.trim()
            : "Selected file";
      const { scanId, controller } = beginScan({ kind, label }, options);
      await analyzeBytes(file, scanId, controller);
    },
    [analyzeBytes, beginScan],
  );

  const drainBatchQueue = useCallback(
    async (keepNotice = false) => {
      if (processingBatchRef.current) return;
      processingBatchRef.current = true;
      let isFirstInBatch = true;
      try {
        while (pendingQueueRef.current.length > 0) {
          const next = pendingQueueRef.current.shift();
          setPendingCount(pendingQueueRef.current.length);
          if (!next) break;
          await runFile(next.file, next.kind, {
            keepNotice,
            preserveActive: !isFirstInBatch,
          });
          isFirstInBatch = false;
        }
      } finally {
        processingBatchRef.current = false;
        setPendingCount(pendingQueueRef.current.length);
      }
    },
    [runFile],
  );

  const runUrl = useCallback(
    async (raw: string) => {
      pendingQueueRef.current = [];
      setPendingCount(0);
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
    setPendingCount(0);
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
            message: "Couldn't load sample. Try again or pick your own image.",
          },
        });
    }
  }

  const onFiles = useCallback(
    (files: File[], kind: "file" | "paste") => {
      if (files.length === 0) return;
      if (files.length === 1) {
        pendingQueueRef.current = [];
        setPendingCount(0);
        const file = files[0];
        if (file) void runFile(file, kind);
        return;
      }
      const capped = files.slice(0, MAX_SESSION_ITEMS);
      const wasCapped = files.length > MAX_SESSION_ITEMS;
      if (wasCapped) {
        setInputError(`Checking the first ${MAX_SESSION_ITEMS} images in this batch.`);
      } else {
        setInputError(null);
      }
      pendingQueueRef.current = capped.map((file) => ({ file, kind }));
      setPendingCount(pendingQueueRef.current.length);
      void drainBatchQueue(wasCapped);
    },
    [drainBatchQueue, runFile],
  );

  // Local PWA file_handlers intake (100% in-memory, zero network).
  useEffect(() => {
    return subscribeToLaunchedFiles((files) => {
      onFiles(files, "file");
    });
  }, [onFiles]);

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

  const activeScanState = useMemo(() => {
    if (!activeId || activeId === state.scanId) return state;
    const found = sessionScans.find((item) => item.id === activeId);
    return found ? found.state : state;
  }, [activeId, sessionScans, state]);

  // Start Layer 3 Pixel Forensics in the worker (async callbacks update cache cleanly).
  const startPixelForensicsJob = useCallback((scanId: string, blob: Blob) => {
    const existingAbort = pixelAbortsRef.current.get(scanId);
    existingAbort?.abort();
    const controller = new AbortController();
    pixelAbortsRef.current.set(scanId, controller);

    const oldResult = pixelResultsRef.current.get(scanId);
    if (oldResult) {
      oldResult.dispose();
      pixelResultsRef.current.delete(scanId);
    }

    void runPixelForensics(blob, { signal: controller.signal })
      .then((forensicResult) => {
        if (controller.signal.aborted || pixelAbortsRef.current.get(scanId) !== controller) {
          forensicResult.dispose();
          return;
        }
        pixelAbortsRef.current.delete(scanId);
        pixelResultsRef.current.set(scanId, forensicResult);
        setPixelCache((prev) => ({
          ...prev,
          [scanId]: { phase: "ready", result: forensicResult, errorMessage: null },
        }));
      })
      .catch((error: unknown) => {
        const isSupersededAbort = error instanceof Error && error.name === "AbortError";
        if (
          controller.signal.aborted ||
          pixelAbortsRef.current.get(scanId) !== controller ||
          isSupersededAbort
        ) {
          if (pixelAbortsRef.current.get(scanId) === controller) {
            pixelAbortsRef.current.delete(scanId);
          }
          return;
        }
        pixelAbortsRef.current.delete(scanId);
        const message =
          error instanceof Error && error.message
            ? error.message
            : "Local pixel checks could not complete on this image.";
        setPixelCache((prev) => ({
          ...prev,
          [scanId]: { phase: "error", result: null, errorMessage: message },
        }));
      });
  }, []);

  // Manual trigger from UI event handlers (sets running state immediately + starts job).
  const triggerPixelForScan = useCallback(
    (scanId: string, blob: Blob) => {
      setPixelCache((prev) => ({
        ...prev,
        [scanId]: { phase: "running", result: null, errorMessage: null },
      }));
      startPixelForensicsJob(scanId, blob);
    },
    [startPixelForensicsJob],
  );

  // Auto-run 100% local Layer 3 Pixel Forensics once per scan (offline-capable, cached across tab switches).
  const activeScanId = activeScanState.scanId;
  const activeScanBlob = activeScanState.bytes;
  const activeScanInfo = activeScanState.info;
  const activePixelEntry = activeScanId ? pixelCache[activeScanId] : undefined;

  useEffect(() => {
    if (!activeScanId || !activeScanBlob || !activeScanInfo) return;
    if (shouldDeferPixelForensics(activeScanInfo, true, true)) return;
    if (activePixelEntry || pixelAbortsRef.current.has(activeScanId)) return;
    startPixelForensicsJob(activeScanId, activeScanBlob);
  }, [activePixelEntry, activeScanBlob, activeScanId, activeScanInfo, startPixelForensicsJob]);

  // Run Layer 4 Visual AI Scan for a scan and cache the result across tab switches.
  const runVisualForScan = useCallback(
    (scanId: string, blob: Blob, options?: VisualScanRunOptions) => {
      const existingEntry = visualCache[scanId];
      if (existingEntry?.status === "running") return;

      visualAbortRef.current?.controller.abort();
      const controller = new AbortController();
      visualAbortRef.current = { scanId, controller };

      const scanTier = options?.scanTier ?? "standard";
      const scanMode = options?.scanMode;
      const rectifiedBuffer = options?.rectifiedBuffer;
      const posterQuad = options?.posterQuad;
      const autoTrimArtwork = options?.autoTrimArtwork;
      const descreen = options?.descreen;
      const cropRect = options?.cropRect;
      const cropSource = options?.cropSource;
      const isPosterScan = scanMode === "printed-poster" || Boolean(rectifiedBuffer || posterQuad);
      const isScreenshotCropScan = Boolean(!rectifiedBuffer && !posterQuad && cropRect);
      const activeProfile = getVisualProfileForTier(scanTier);
      const prevResult = existingEntry?.result ?? null;
      const estimatedBytes =
        scanTier === "deep" && prevResult !== null
          ? getDeepScanExtraBytes() || activeProfile.totalSizeBytes
          : activeProfile.totalSizeBytes;

      setVisualCache((prev) => ({
        ...prev,
        [scanId]: {
          status: "running",
          result: prevResult,
          progress: {
            phase: "downloading",
            percent: 0,
            bytesLoaded: 0,
            bytesTotal: estimatedBytes,
            detail:
              scanTier === "deep"
                ? "Preparing 2-model Deep Scan on your device…"
                : isPosterScan
                  ? posterQuad
                    ? "Auto-straightening printed poster on your device…"
                    : "Preparing straightened poster scan on your device…"
                  : isScreenshotCropScan
                    ? "Preparing cropped screenshot scan on your device…"
                    : "Checking device cache for AI model…",
          },
          errorMessage: null,
        },
      }));

      void runVisualModelScan(blob, {
        ...(scanTier !== "standard" ? { scanTier } : {}),
        ...(scanMode !== undefined ? { scanMode } : {}),
        ...(rectifiedBuffer !== undefined ? { rectifiedBuffer } : {}),
        ...(posterQuad !== undefined ? { posterQuad } : {}),
        ...(autoTrimArtwork !== undefined ? { autoTrimArtwork } : {}),
        ...(descreen !== undefined ? { descreen } : {}),
        ...(cropRect !== undefined ? { cropRect } : {}),
        ...(cropSource !== undefined ? { cropSource } : {}),
        signal: controller.signal,
        onProgress: (next) => {
          if (!controller.signal.aborted) {
            setVisualCache((prev) => {
              const cur = prev[scanId];
              if (!cur || cur.status !== "running") return prev;
              return { ...prev, [scanId]: { ...cur, progress: next } };
            });
          }
        },
      })
        .then((scanResult) => {
          if (controller.signal.aborted) return;
          setVisualCache((prev) => ({
            ...prev,
            [scanId]: {
              status: "completed",
              result: scanResult,
              progress: null,
              errorMessage: null,
            },
          }));
        })
        .catch((error: unknown) => {
          if (error instanceof VisualModelCancelledError || controller.signal.aborted) {
            setVisualCache((prev) => ({
              ...prev,
              [scanId]: {
                status: "cancelled",
                result: prev[scanId]?.result ?? null,
                progress: null,
                errorMessage: null,
              },
            }));
            return;
          }
          setVisualCache((prev) => ({
            ...prev,
            [scanId]: {
              status: "error",
              result: prev[scanId]?.result ?? null,
              progress: null,
              errorMessage:
                error instanceof Error
                  ? error.message
                  : "The on-device visual AI scan could not complete. Try again.",
            },
          }));
        })
        .finally(() => {
          if (visualAbortRef.current?.controller === controller) {
            visualAbortRef.current = null;
          }
        });
    },
    [visualCache],
  );

  const cancelVisualForScan = useCallback((scanId: string) => {
    if (visualAbortRef.current?.scanId === scanId) {
      visualAbortRef.current.controller.abort();
      visualAbortRef.current = null;
    }
    setVisualCache((prev) => ({
      ...prev,
      [scanId]: {
        status: "cancelled",
        result: prev[scanId]?.result ?? null,
        progress: null,
        errorMessage: null,
      },
    }));
  }, []);

  const activePixelController = useMemo<PixelForensicsController>(() => {
    const defer = shouldDeferPixelForensics(
      activeScanInfo,
      Boolean(activeScanBlob),
      Boolean(activeScanId),
    );
    const entry = activeScanId ? pixelCache[activeScanId] : undefined;
    return {
      phase: entry ? entry.phase : defer ? "deferred" : "running",
      result: entry?.result ?? null,
      errorMessage: entry?.errorMessage ?? null,
      trigger: () => {
        if (activeScanId && activeScanBlob) {
          triggerPixelForScan(activeScanId, activeScanBlob);
        }
      },
    };
  }, [activeScanBlob, activeScanId, activeScanInfo, pixelCache, triggerPixelForScan]);

  const activeVisualController = useMemo<VisualScanController>(() => {
    const entry = activeScanId ? visualCache[activeScanId] : undefined;
    return {
      status: entry?.status ?? "idle",
      result: entry?.result ?? null,
      progress: entry?.progress ?? null,
      errorMessage: entry?.errorMessage ?? null,
      run: (options?: VisualScanRunOptions) => {
        if (activeScanId && activeScanBlob) {
          runVisualForScan(activeScanId, activeScanBlob, options);
        }
      },
      cancel: () => {
        if (activeScanId) {
          cancelVisualForScan(activeScanId);
        }
      },
    };
  }, [activeScanBlob, activeScanId, cancelVisualForScan, runVisualForScan, visualCache]);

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
    setPendingCount(0);
    abortRef.current?.abort();
    abortRemote();
    if (state.scanId) dispatch({ type: "cancel", scanId: state.scanId });
  }

  function onReset() {
    pendingQueueRef.current = [];
    setPendingCount(0);
    abortRef.current?.abort();
    abortRemote();
    if (sessionScans.length <= 1) {
      revokeAllPreviews();
      disposeAllLayerCaches(true);
    }
    setInputError(null);
    setUrlValue("");
    setViewMode("dossier");
    setMobileIntakeOpen(false);
    dispatch({ type: "reset" });
    requestAnimationFrame(() =>
      document.querySelector<HTMLButtonElement>(".drop-zone button")?.focus(),
    );
  }

  function onClearSession() {
    pendingQueueRef.current = [];
    setPendingCount(0);
    abortRef.current?.abort();
    abortRemote();
    revokeAllPreviews();
    disposeAllLayerCaches(true);
    setComparePair(null);
    setViewMode("dossier");
    setInputError(null);
    setUrlValue("");
    setMobileIntakeOpen(false);
    dispatch({ type: "sessionClear" });
  }

  function onRemoveSessionItem(id: string) {
    disposeLayerEntry(id);
    setPixelCache((prev) => {
      if (!(id in prev)) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
    setVisualCache((prev) => {
      if (!(id in prev)) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
    if (sessionScans.length <= 1) {
      onClearSession();
      return;
    }
    if (activeScanState.scanId === id) {
      abortRemote();
    }
    dispatch({ type: "sessionRemove", id });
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

  const layerSummaries = useMemo<CompareLayerSummariesMap>(() => {
    const map: CompareLayerSummariesMap = {};
    for (const stored of sessionScans) {
      const local =
        stored.state.localCheck && "local" in stored.state.localCheck
          ? stored.state.localCheck.local
          : stored.state.localProgress;
      const px = pixelCache[stored.id];
      const vis = visualCache[stored.id];
      map[stored.id] = {
        watermarks: local?.watermarks ?? null,
        jpegFingerprint: local?.forensics?.jpegFingerprint ?? null,
        pixelMetrics: px?.result?.metrics ?? null,
        pixelPhase: px?.phase,
        visualResult: vis?.result ?? null,
        visualStatus: vis?.status,
      };
    }
    return map;
  }, [pixelCache, sessionScans, visualCache]);

  const verdictOverrides = useMemo<Record<string, QueueVerdictOverride>>(() => {
    const overrides: Record<string, QueueVerdictOverride> = {};
    for (const item of compareItems) {
      const vis = visualCache[item.id]?.result;
      if (!vis) continue;
      if (
        item.headline.kind === "no-signals" &&
        (vis.verdict === "strong-ai-visual" || vis.verdict === "moderate-ai-visual")
      ) {
        overrides[item.id] = {
          kind: "ai-related",
          title:
            vis.verdict === "strong-ai-visual"
              ? "Strong AI signals found"
              : "Possible AI signals found",
        };
      } else if (item.headline.kind === "credentials" && vis.verdict === "strong-ai-visual") {
        const hasTrustedCapture = item.findings.some(
          (f) => f.kind === "c2pa" && f.scope === "capture" && f.validation === "trusted",
        );
        if (hasTrustedCapture) {
          overrides[item.id] = {
            kind: "review",
            title: "Camera credential conflicts with other signals",
          };
        }
      }
    }
    return overrides;
  }, [compareItems, visualCache]);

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

  const stepQueueSelection = useCallback(
    (delta: -1 | 1) => {
      if (sessionScans.length < 2) return;
      const currentIdx = sessionScans.findIndex((item) => item.id === activeId);
      const baseIdx = currentIdx >= 0 ? currentIdx : 0;
      const nextIdx = (baseIdx + delta + sessionScans.length) % sessionScans.length;
      const nextItem = sessionScans[nextIdx];
      if (!nextItem) return;
      setViewMode("dossier");
      dispatch({ type: "sessionSelect", id: nextItem.id });
    },
    [activeId, sessionScans],
  );

  useKeyboardShortcuts(
    {
      onHelp: () => setShortcutsOpen((open) => !open),
      onOpen: () => document.getElementById("image-input")?.click(),
      onSimple: () => {
        if (showResult) {
          setViewMode("dossier");
          setDetailMode("simple");
        }
      },
      onTechnical: () => {
        if (showResult) {
          setViewMode("dossier");
          setDetailMode("technical");
        }
      },
      onCompare: () => {
        if (!resolvedComparePair) return;
        setViewMode((current) => {
          if (current === "compare") return "dossier";
          setComparePair([resolvedComparePair[0].id, resolvedComparePair[1].id]);
          return "compare";
        });
      },
      onPrevious: () => stepQueueSelection(-1),
      onNext: () => stepQueueSelection(1),
      onEscape: shortcutsOpen ? () => setShortcutsOpen(false) : undefined,
    },
    { modalOpen: shortcutsOpen },
  );

  useEffect(() => {
    if (showResult) resultRef.current?.focus({ preventScroll: false });
  }, [showResult, activeScanState.scanId]);

  const showScanErrorBanner =
    activeScanState.status === "error" && Boolean(activeScanState.failure);

  return (
    <div className={`app${hasActiveSurface ? " has-result" : ""}`}>
      <header className="site-header-bar">
        <div className="site-header">
          <button
            type="button"
            className="brand brand-btn"
            onClick={hasActiveSurface ? onReset : undefined}
            aria-label={hasActiveSurface ? "Slop Check — return to drop page" : "Slop Check"}
          >
            <span className="pf-mark">
              Slop
              <br />
              Check
              <small>Provenance facts</small>
            </span>
          </button>
          {offline ? (
            <span className="offline-chip pf-stamp" role="status">
              <i aria-hidden="true" />
              Offline · local checks work
            </span>
          ) : (
            <span className="pf-stamp">
              <i aria-hidden="true" />
              On this device · 0 bytes sent
            </span>
          )}
          <nav className="header-actions" aria-label="About this tool">
            <InfoDialogButton id="coverage" label="What we check" />
            <InfoDialogButton id="privacy" label="Privacy" />
            <button
              ref={shortcutsBtnRef}
              type="button"
              className="ghost-button shortcuts-trigger"
              aria-label="Keyboard shortcuts"
              title="Keyboard shortcuts (?)"
              onClick={() => setShortcutsOpen(true)}
            >
              Shortcuts
            </button>
          </nav>
          <ThemeToggle />
        </div>
      </header>

      <main>
        <section
          className={`intake${hasActiveSurface ? " intake-compact" : ""}`}
          aria-labelledby={hasActiveSurface ? "input-heading" : "hero-title"}
        >
          {hasActiveSurface ? (
            <>
              <h1 id="input-heading" className="visually-hidden">
                Slop Check — Check another image
              </h1>
              <button
                type="button"
                className="mobile-intake-toggle"
                aria-expanded={mobileIntakeOpen}
                aria-controls="compact-intake-fields"
                onClick={() => setMobileIntakeOpen((open) => !open)}
              >
                <PlusIcon />
                <span>
                  {mobileIntakeOpen ? "Hide photo & link bar" : "Check another photo or link"}
                </span>
              </button>
            </>
          ) : null}

          {!hasActiveSurface ? (
            <div className="pf-drop-grid">
              <div id="compact-intake-fields" className="intake-card pf-label-blank">
                <DropZone
                  onFiles={(files) => onFiles(files, "file")}
                  onNotice={setInputError}
                  compact={false}
                />
                <UrlField
                  inputRef={urlInputRef}
                  checkRef={urlCheckRef}
                  value={urlValue}
                  onChange={setUrlValue}
                  onSubmit={runUrl}
                  hideSocialGuidance={Boolean(showScanErrorBanner || inputError)}
                />
              </div>

              {activeScanState.status !== "acquiring" && activeScanState.status !== "analyzing" ? (
                <SamplePicker onSelect={(example) => void runExample(example)} />
              ) : null}
            </div>
          ) : (
            <div
              id="compact-intake-fields"
              className={`intake-fields${
                mobileIntakeOpen ? "" : " intake-fields-mobile-collapsed"
              }`}
            >
              <DropZone
                onFiles={(files) => onFiles(files, "file")}
                onNotice={setInputError}
                compact
              />
              <UrlField
                inputRef={urlInputRef}
                checkRef={urlCheckRef}
                value={urlValue}
                onChange={setUrlValue}
                onSubmit={runUrl}
                hideSocialGuidance={Boolean(showScanErrorBanner || inputError)}
              />
            </div>
          )}

          {activeScanState.source?.kind === "paste" ? (
            <p className="clipboard-warning">
              <InfoIcon />
              <span>{CLIPBOARD_WARNING}</span>
            </p>
          ) : null}

          {inputError ? (
            <p className="inline-error" role="alert" data-testid="input-error">
              <AlertIcon />
              <span>{inputError}</span>
            </p>
          ) : null}
          {showScanErrorBanner && activeScanState.failure ? (
            <p className="inline-error" role="alert" data-testid="scan-error">
              <AlertIcon />
              <span>{activeScanState.failure.message}</span>
              <button type="button" className="button-quiet" onClick={onReset}>
                Start over
              </button>
            </p>
          ) : null}

          {!hasActiveSurface ? (
            <ul className="pf-promises" aria-label="Privacy and honesty guarantees">
              <li className="pf-promise">
                <b>Private</b>
                Checks run in your browser. Nothing is uploaded unless you tick a box asking us to.
              </li>
              <li className="pf-promise">
                <b>Honest</b>
                No made-up accuracy scores. Every line says if it&apos;s proof, a clue, or nothing.
              </li>
              <li className="pf-promise">
                <b>Careful</b>
                Finding nothing doesn&apos;t mean a person made it. Many AI images carry no labels.
              </li>
            </ul>
          ) : null}
        </section>

        {hasActiveSurface ? (
          <SessionQueue
            items={queueItems}
            activeId={activeId}
            view={viewMode}
            pendingCount={pendingCount}
            verdictOverrides={verdictOverrides}
            compareItems={compareItems}
            layerSummaries={layerSummaries}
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
            onRemove={onRemoveSessionItem}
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
                  {activeScanState.status === "acquiring" ? "Reading image…" : "Checking locally…"}
                </strong>
                <p>
                  {activeScanState.status === "acquiring"
                    ? "Checking format and size."
                    : "Inspecting credentials, metadata, and watermarks."}
                </p>
              </div>
              <button type="button" className="button-quiet" onClick={onCancel}>
                Cancel
              </button>
            </div>
          ) : null}
          {activeScanState.status === "cancelled" ? (
            <div className="status-bar" role="status">
              <span>Cancelled.</span>
            </div>
          ) : null}
          {viewMode === "compare" && resolvedComparePair ? (
            <CompareView
              a={resolvedComparePair[0]}
              b={resolvedComparePair[1]}
              allItems={compareItems}
              layerSummaries={layerSummaries}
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
              detailMode={detailMode}
              onDetailModeChange={setDetailMode}
              pixelController={activePixelController}
              visualController={activeVisualController}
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

      <KeyboardShortcutsDialog
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
        returnFocusTo={shortcutsBtnRef}
      />

      <footer className="page-footer">
        <span className="privacy-line">
          <LockIcon /> Checked locally · never uploaded
        </span>
        <a className="colophon" href="https://maybalco.com">
          A Maybal Co. tool
        </a>
      </footer>
    </div>
  );
}
