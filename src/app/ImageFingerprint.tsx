import { useEffect, useId, useRef, useState } from "react";

type Comparison = "match" | "different" | "invalid" | null;

export function ImageFingerprint({
  hash,
  unavailable,
}: {
  hash: string | null;
  unavailable: boolean;
}) {
  const [expected, setExpected] = useState("");
  const [comparison, setComparison] = useState<Comparison>(null);
  const [copy, setCopy] = useState<"idle" | "copied" | "manual">("idle");
  const manualRef = useRef<HTMLInputElement>(null);
  const inputId = useId();
  const helpId = useId();
  const statusId = useId();

  useEffect(() => {
    if (copy === "manual") {
      manualRef.current?.focus();
      manualRef.current?.select();
    }
  }, [copy]);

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

  function compare() {
    if (!hash) return;
    const value = expected.trim().toLowerCase();
    setComparison(
      !/^[a-f0-9]{64}$/.test(value) ? "invalid" : value === hash ? "match" : "different",
    );
  }

  return (
    <details className="image-fingerprint">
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
            <p id={helpId}>
              Paste a SHA-256 fingerprint from a saved report to compare the file bytes. A match
              does not establish authorship or verify the report.
            </p>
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
                ? "Fingerprints match. This is the same file fingerprint as the report."
                : comparison === "different"
                  ? "Fingerprints differ. This file does not match that report’s fingerprint. Even a metadata change can cause a difference."
                  : comparison === "invalid"
                    ? "Enter a SHA-256 fingerprint: exactly 64 letters (A–F) or digits (0–9)."
                    : ""}
            </p>
          </form>
        </div>
      ) : null}
    </details>
  );
}
