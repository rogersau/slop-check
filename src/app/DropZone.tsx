import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { PictureIcon } from "./icons";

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
        compact ? " drop-zone-compact" : " pf-blank-drop"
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
        <div className="pf-blank-body">
          <h1 id="hero-title" className="pf-lbl-h">
            Provenance Facts
          </h1>
          <div className="pf-lbl-serving">
            <b>Serving size</b> 1 image (yours) · stays on this device
          </div>
          <div className="pf-rule-xl" aria-hidden="true" />
          <div className="pf-blank-q">
            <strong>Was AI involved?</strong>
            <span>
              {dragging
                ? "Drop your image on this label to fill it in."
                : "Drop a photo, screenshot or poster on this label and we'll fill it in — in plain words."}
            </span>
          </div>
          <div className="pf-rule-m" aria-hidden="true" />
          <ul className="pf-blank-rows" aria-hidden="true">
            <li className="pf-row">
              <span className="pf-row-name">Digital signature</span>
              <span className="pf-blank-line" />
            </li>
            <li className="pf-row">
              <span className="pf-row-name">File tags</span>
              <span className="pf-blank-line" />
            </li>
            <li className="pf-row">
              <span className="pf-row-name">Pixel check</span>
              <span className="pf-blank-line" />
            </li>
            <li className="pf-row">
              <span className="pf-row-name">Visual AI scan</span>
              <span className="pf-blank-line" />
            </li>
            <li className="pf-row">
              <span className="pf-row-name">Location tag</span>
              <span className="pf-blank-line" />
            </li>
          </ul>
          <div className="pf-rule-xl" aria-hidden="true" />
          <div className="pf-cta-row">
            <button
              type="button"
              className="button-primary pf-pick-btn"
              onClick={() => inputRef.current?.click()}
            >
              <PictureIcon />
              Choose image
            </button>
            {isTouch ? (
              <span className="pf-paste-hint sunny-hint-touch">
                pick from library · choose two to compare
              </span>
            ) : (
              <span className="pf-paste-hint sunny-hint-desktop">
                or drop · or paste <kbd>Ctrl V</kbd>
              </span>
            )}
          </div>
        </div>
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
