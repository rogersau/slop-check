import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { CoralUnderline, PictureIcon, SunnyMascot } from "./icons";

type DropZoneProps = {
  onFiles: (files: File[]) => void;
  onNotice: (message: string | null) => void;
  compact?: boolean;
};

function useIsTouchDevice(): boolean {
  const [isTouch, setIsTouch] = useState(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(hover: none)").matches
      : false,
  );

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const media = window.matchMedia("(hover: none)");
    const update = () => setIsTouch(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return isTouch;
}

export function DropZone({ onFiles, onNotice, compact = false }: DropZoneProps) {
  const [zoneDragging, setZoneDragging] = useState(false);
  const [pageDragging, setPageDragging] = useState(false);
  const isTouch = useIsTouchDevice();
  const dragDepth = useRef(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const zoneRef = useRef<HTMLDivElement>(null);
  const dragging = zoneDragging || pageDragging;

  useEffect(() => {
    function clearDrag() {
      dragDepth.current = 0;
      setZoneDragging(false);
      setPageDragging(false);
    }

    function hasFiles(event: globalThis.DragEvent): boolean {
      return event.dataTransfer?.types.includes("Files") ?? false;
    }

    function isEditableTarget(target: EventTarget | null): boolean {
      if (!(target instanceof HTMLElement)) return false;
      if (target.isContentEditable) return true;
      return (
        target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT"
      );
    }

    function isInsideZone(event: globalThis.DragEvent): boolean {
      const zone = zoneRef.current;
      return zone ? event.composedPath().includes(zone) : false;
    }

    function onDragEnter(event: globalThis.DragEvent) {
      if (hasFiles(event)) setPageDragging(true);
    }

    function onDragLeave(event: globalThis.DragEvent) {
      if (hasFiles(event) && event.relatedTarget === null) clearDrag();
    }

    function onDragOver(event: globalThis.DragEvent) {
      if (!hasFiles(event) && isEditableTarget(event.target)) return;
      event.preventDefault();
      if (hasFiles(event) && event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    }

    function onDrop(event: globalThis.DragEvent) {
      clearDrag();
      const fileDrop = hasFiles(event);
      if (!fileDrop && isEditableTarget(event.target)) return;
      event.preventDefault();
      if (!fileDrop) return;
      // The zone's React handler owns drops inside it. Keeping one owner avoids
      // starting two scans when the native event bubbles to document.
      if (isInsideZone(event)) return;

      const files = [...(event.dataTransfer?.files ?? [])];
      if (files.length === 0) {
        onNotice("No image found in that drop.");
        return;
      }
      onFiles(files);
    }

    document.addEventListener("dragover", onDragOver, true);
    document.addEventListener("drop", onDrop, true);
    document.addEventListener("dragenter", onDragEnter, true);
    document.addEventListener("dragleave", onDragLeave, true);
    document.addEventListener("dragend", clearDrag, true);
    window.addEventListener("blur", clearDrag);
    return () => {
      document.removeEventListener("dragover", onDragOver, true);
      document.removeEventListener("drop", onDrop, true);
      document.removeEventListener("dragenter", onDragEnter, true);
      document.removeEventListener("dragleave", onDragLeave, true);
      document.removeEventListener("dragend", clearDrag, true);
      window.removeEventListener("blur", clearDrag);
    };
  }, [onFiles, onNotice]);

  useEffect(() => {
    document.body.classList.toggle("image-drop-active", dragging);
    return () => document.body.classList.remove("image-drop-active");
  }, [dragging]);

  function onDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
  }

  function onDragEnter(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    dragDepth.current += 1;
    setZoneDragging(true);
  }

  function onDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (dragDepth.current === 0) setZoneDragging(false);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    dragDepth.current = 0;
    setZoneDragging(false);
    const files = [...(event.dataTransfer?.files ?? [])];
    if (files.length === 0) {
      onNotice("We couldn't find an image in that drop. Please try again.");
      return;
    }
    onFiles(files);
  }

  function onChange(event: ChangeEvent<HTMLInputElement>) {
    const files = [...(event.target.files ?? [])];
    event.target.value = "";
    onFiles(files);
  }

  return (
    <div
      ref={zoneRef}
      className={`drop-zone${dragging ? " drop-zone-active" : ""}${
        compact ? " drop-zone-compact" : " sunny-hero sunny-drop-framed"
      }`}
      onDragOver={onDragOver}
      onDragEnter={onDragEnter}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
      data-testid="drop-zone"
    >
      {compact ? (
        <>
          <button
            type="button"
            className="button-primary"
            onClick={() => inputRef.current?.click()}
          >
            <PictureIcon />
            Choose image
          </button>
          <p className={`drop-compact-note ${isTouch ? "sunny-hint-touch" : "sunny-hint-desktop"}`}>
            {isTouch ? "Pick a photo from your library" : "Drop or paste anywhere"}
          </p>
        </>
      ) : (
        <>
          <div className="sunny-copy">
            <h1 id="hero-title">
              Was AI{" "}
              <span className="sunny-underline">
                involved?
                <CoralUnderline className="sunny-swoosh" />
              </span>
            </h1>
            <p className="sunny-subtitle">
              Drop any photo, screenshot, or poster to see if AI made or edited it — free and 100%
              private on your device.
            </p>
            <div className="sunny-cta-row">
              <button
                type="button"
                className="button-primary sunny-pick-btn"
                onClick={() => inputRef.current?.click()}
              >
                <PictureIcon />
                Choose image
              </button>
              <span className="sunny-paste-hint">
                or paste with <kbd>⌘V</kbd> / <kbd>Ctrl+V</kbd>
              </span>
            </div>
            <p className="sunny-drop-hint">
              {dragging ? (
                "Drop to check"
              ) : isTouch ? (
                <span className="sunny-hint-touch">
                  Pick a photo from your library — or choose two to compare.
                </span>
              ) : (
                <span className="sunny-hint-desktop">
                  Drop a file anywhere — drop two to compare.
                </span>
              )}
            </p>
          </div>
          <div className="sunny-hero-side">
            <SunnyMascot className="sunny-mascot" />
            <ol className="hero-steps" aria-label="How checking works">
              <li>
                <span className="hero-step-num" aria-hidden="true">
                  1
                </span>
                <span>Pick or drop a picture</span>
              </li>
              <li>
                <span className="hero-step-num" aria-hidden="true">
                  2
                </span>
                <span>Instant tag &amp; privacy check</span>
              </li>
              <li>
                <span className="hero-step-num" aria-hidden="true">
                  3
                </span>
                <span>Optional on-device AI scan</span>
              </li>
            </ol>
          </div>
        </>
      )}
      <input
        id="image-input"
        ref={inputRef}
        className="visually-hidden"
        aria-label="Choose image"
        tabIndex={-1}
        type="file"
        multiple
        accept="image/jpeg,image/png,image/webp,image/avif"
        onChange={onChange}
      />
    </div>
  );
}
