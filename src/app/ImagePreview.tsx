import { useId, useLayoutEffect, useRef, useState } from "react";

export type ImagePreviewProps = {
  src: string;
  width: number;
  height: number;
};

/** A keyboard-accessible thumbnail that opens the same image bytes in a modal. */
export function ImagePreview({ src, width, height }: ImagePreviewProps) {
  const [failedSource, setFailedSource] = useState<string | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const previousProps = useRef({ src, width, height });

  useLayoutEffect(() => {
    const changed =
      previousProps.current.src !== src ||
      previousProps.current.width !== width ||
      previousProps.current.height !== height;
    previousProps.current = { src, width, height };
    if (changed && dialogRef.current?.open) dialogRef.current.close();
  }, [height, src, width]);

  useLayoutEffect(
    () => () => {
      if (dialogRef.current?.open) dialogRef.current.close();
    },
    [],
  );

  function openDialog() {
    const dialog = dialogRef.current;
    if (!dialog || dialog.open) return;
    dialog.showModal();
    dialog.querySelector<HTMLButtonElement>(".image-preview-close")?.focus();
  }

  function restoreTriggerFocus() {
    triggerRef.current?.focus();
  }

  if (failedSource === src) {
    return (
      <p className="preview-skipped" role="status">
        Preview unavailable. The original file is still checked.
      </p>
    );
  }

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className="image-preview-trigger"
        data-small={width < 256 || undefined}
        aria-label="Enlarge image preview"
        onClick={openDialog}
      >
        <img
          src={src}
          width={width}
          height={height}
          alt="Preview of the checked image"
          onError={() => setFailedSource(src)}
        />
      </button>
      <dialog
        ref={dialogRef}
        className="image-preview-dialog"
        aria-labelledby={titleId}
        onClose={restoreTriggerFocus}
      >
        <div className="image-preview-dialog-head">
          <h2 id={titleId}>Image preview</h2>
          <button
            type="button"
            className="image-preview-close"
            onClick={() => dialogRef.current?.close()}
          >
            Close
          </button>
        </div>
        <div className="image-preview-dialog-body">
          <img
            className="image-preview-large"
            src={src}
            width={width}
            height={height}
            alt="Larger preview of the checked image"
          />
        </div>
      </dialog>
    </>
  );
}
