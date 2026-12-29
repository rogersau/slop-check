import { useEffect, useId, useRef, useState } from "react";
import { computePerceptualHashesFromBlob } from "../analysis/perceptualHash";

type Comparison = "match" | "different" | "invalid" | null;

export type ImageFingerprintProps = {
  hash: string | null;
  unavailable: boolean;
  /** Optional immutable image Blob for lazy local 64-bit pHash display. Never mutated. */
  blob?: Blob | null;
};

type PhashState = {
  forBlob: Blob | null;
  status: "idle" | "ready" | "unavailable";
  pHash: string | null;
};

export function ImageFingerprint({ hash, unavailable, blob = null }: ImageFingerprintProps) {
  const [open, setOpen] = useState(false);
  const [expected, setExpected] = useState("");
  const [comparison, setComparison] = useState<Comparison>(null);
  const [copy, setCopy] = useState<"idle" | "copied" | "manual">("idle");
  const [phashState, setPhashState] = useState<PhashState>({
    forBlob: null,
    status: "idle",
    pHash: null,
  });
  const [phashCopy, setPhashCopy] = useState<{
    forHash: string | null;
    state: "idle" | "copied" | "manual";
  }>({ forHash: null, state: "idle" });
  const manualRef = useRef<HTMLInputElement>(null);
  const phashManualRef = useRef<HTMLInputElement>(null);
  const inputId = useId();
  const helpId = useId();
  const statusId = useId();

  useEffect(() => {
    if (copy === "manual") {
      manualRef.current?.focus();
      manualRef.current?.select();
    }
  }, [copy]);

  const activePhash =
    blob && phashState.forBlob === blob
      ? phashState
      : { forBlob: blob, status: "idle" as const, pHash: null };
  const activePhashValue = activePhash.status === "ready" ? activePhash.pHash : null;
  const activePhashCopyState =
    activePhashValue && phashCopy.forHash === activePhashValue ? phashCopy.state : "idle";

  useEffect(() => {
    if (activePhashCopyState === "manual") {
      phashManualRef.current?.focus();
      phashManualRef.current?.select();
    }
  }, [activePhashCopyState]);

  useEffect(() => {
    if (!open || !blob || phashState.forBlob === blob) return;

    const controller = new AbortController();
    let active = true;
    const targetBlob = blob;

    void computePerceptualHashesFromBlob(targetBlob, { signal: controller.signal }).then((res) => {
      if (!active || controller.signal.aborted) return;
      if (res) {
        setPhashState({ forBlob: targetBlob, status: "ready", pHash: res.pHash });
      } else {
        setPhashState({ forBlob: targetBlob, status: "unavailable", pHash: null });
      }
    });

    return () => {
      active = false;
      controller.abort();
    };
  }, [open, blob, phashState.forBlob]);

  async function copyFingerprint() {
    if (!hash) return;
    try {
      await navigator.clipboard.writeText(hash);
      setCopy("copied");
    } catch {
      setCopy("manual");
      manualRef.current?.focus();
      manualRef.current?.select();
    }
  }

  async function copyVisualFingerprint() {
    if (!activePhashValue) return;
    try {
      await navigator.clipboard.writeText(activePhashValue);
      setPhashCopy({ forHash: activePhashValue, state: "copied" });
    } catch {
      setPhashCopy({ forHash: activePhashValue, state: "manual" });
      phashManualRef.current?.focus();
      phashManualRef.current?.select();
    }
  }

  function compare() {
    if (!hash) return;
    const value = expected.trim().toLowerCase();
    setComparison(
      !/^[a-f0-9]{64}$/.test(value) ? "invalid" : value === hash ? "match" : "different",
    );
  }

  return (
    <details className="image-fingerprint" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>Digital fingerprint · SHA-256</summary>
      <code>{hash ?? (unavailable ? "Unavailable" : "calculating…")}</code>
      {hash ? (
        <div className="fingerprint-tools">
          <button type="button" onClick={() => void copyFingerprint()}>
            Copy fingerprint
          </button>
          {copy === "copied" ? <p role="status">Fingerprint copied.</p> : null}
          {copy === "manual" ? (
            <label className="fingerprint-manual">
              Copy fingerprint manually
              <input
                ref={manualRef}
                readOnly
                value={hash}
                onFocus={(event) => event.target.select()}
              />
            </label>
          ) : null}
          <form
            onSubmit={(event) => {
              event.preventDefault();
              compare();
            }}
          >
            <label htmlFor={inputId}>Compare with a report fingerprint</label>
            <p id={helpId}>Paste a SHA-256 hash from a saved report to check if the bytes match.</p>
            <input
              id={inputId}
              value={expected}
              maxLength={128}
              autoComplete="off"
              spellCheck={false}
              placeholder="64 hexadecimal characters"
              aria-invalid={comparison === "invalid"}
              aria-describedby={`${helpId} ${statusId}`}
              onChange={(event) => {
                setExpected(event.target.value);
                setComparison(null);
              }}
            />
            <button type="submit">Compare fingerprints</button>
            <p
              id={statusId}
              role="status"
              className={comparison === "invalid" ? "fingerprint-error" : undefined}
            >
              {comparison === "match"
                ? "Fingerprints match."
                : comparison === "different"
                  ? "Fingerprints differ. Even a metadata edit changes the hash."
                  : comparison === "invalid"
                    ? "Enter 64 hex characters (0–9, A–F)."
                    : ""}
            </p>
          </form>
        </div>
      ) : null}
      {blob ? (
        <div className="fingerprint-tools" data-testid="visual-fingerprint">
          <p>
            <strong>Visual fingerprint (pHash)</strong>
          </p>
          <kbd>
            {activePhashValue
              ? activePhashValue
              : activePhash.status === "unavailable"
                ? "Unavailable"
                : "calculating…"}
          </kbd>
          <p>
            Unlike SHA-256, this 64-bit visual fingerprint stays close across resizes, format
            conversions, and re-saves (crops or rotations still change it). Computed locally on a
            derived copy.
          </p>
          {activePhashValue ? (
            <>
              <button type="button" onClick={() => void copyVisualFingerprint()}>
                Copy visual fingerprint
              </button>
              {activePhashCopyState === "copied" ? (
                <p role="status">Visual fingerprint copied.</p>
              ) : null}
              {activePhashCopyState === "manual" ? (
                <label className="fingerprint-manual">
                  Copy visual fingerprint manually
                  <input
                    ref={phashManualRef}
                    readOnly
                    value={activePhashValue}
                    onFocus={(event) => event.target.select()}
                  />
                </label>
              ) : null}
            </>
          ) : null}
        </div>
      ) : null}
    </details>
  );
}
