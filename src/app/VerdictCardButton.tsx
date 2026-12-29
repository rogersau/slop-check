import { useEffect, useRef, useState } from "react";
import {
  renderVerdictCardBlob,
  triggerVerdictCardDownload,
  type VerdictCardInput,
  type VerdictCardTheme,
} from "../domain/verdictCard";
import { PictureIcon } from "./icons";

export type VerdictCardButtonProps = {
  input: VerdictCardInput;
  filename?: string;
  label?: string;
  variant?: "default" | "primary" | "small";
  theme?: VerdictCardTheme;
  disabled?: boolean;
  onSaved?: () => void;
  onError?: (message: string) => void;
};

export function VerdictCardButton({
  input,
  filename = "slop-check-verdict.png",
  label = "Save verdict card (PNG)",
  variant = "default",
  theme,
  disabled = false,
  onSaved,
  onError,
}: VerdictCardButtonProps) {
  const [status, setStatus] = useState<"idle" | "rendering" | "saved" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const revokeRef = useRef<(() => void) | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      revokeRef.current?.();
      revokeRef.current = null;
    };
  }, []);

  async function handleSave() {
    if (disabled || status === "rendering") return;
    setStatus("rendering");
    setErrorMessage(null);
    revokeRef.current?.();
    revokeRef.current = null;

    try {
      const effectiveInput: VerdictCardInput = theme ? { ...input, theme } : input;
      const blob = await renderVerdictCardBlob(effectiveInput);
      if (!mountedRef.current) return;
      const download = triggerVerdictCardDownload(blob, filename);
      revokeRef.current = download.revoke;
      setStatus("saved");
      onSaved?.();
    } catch (error) {
      if (!mountedRef.current) return;
      const message =
        error instanceof Error ? error.message : "Could not create the summary card PNG.";
      setErrorMessage(message);
      setStatus("error");
      onError?.(message);
    }
  }

  const buttonClass =
    variant === "primary"
      ? "button-primary"
      : variant === "small"
        ? "button button-small"
        : "button";

  return (
    <>
      <button
        type="button"
        className={buttonClass}
        disabled={disabled || status === "rendering"}
        aria-busy={status === "rendering" || undefined}
        onClick={() => void handleSave()}
      >
        <PictureIcon />
        {status === "rendering" ? "Creating card…" : label}
      </button>
      {status === "saved" ? (
        <span className="visually-hidden" role="status" aria-live="polite">
          Verdict card PNG saved (excludes photo, filename, GPS, and prompts).
        </span>
      ) : null}
      {status === "error" && errorMessage ? (
        <span className={onError ? "visually-hidden" : "inline-error"} role="alert">
          {errorMessage}
        </span>
      ) : null}
    </>
  );
}
