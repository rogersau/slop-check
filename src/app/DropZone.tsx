import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { ImageIcon, UploadIcon } from "./icons";

type DropZoneProps = {
  onFiles: (files: File[]) => void;
  onNotice: (message: string | null) => void;
  compact?: boolean;
};

export function DropZone({ onFiles, onNotice, compact = false }: DropZoneProps) {
  const [zoneDragging, setZoneDragging] = useState(false);
  const [pageDragging, setPageDragging] = useState(false);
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
        onNotice("We couldn't find an image in that drop. Please try again.");
        return;
      }
      onFiles(files);
    }

    // Capture prevents a file drop on an image, result, or empty page area from
    // navigating away before the target receives it.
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
        compact ? " drop-zone-compact" : ""
      }`}
      onDragOver={onDragOver}
      onDragEnter={onDragEnter}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
      data-testid="drop-zone"
    >
      {compact ? null : (
        <div className="drop-zone-icon" aria-hidden="true">
          <ImageIcon />
        </div>
      )}
      <p className="drop-instruction">
        {compact ? "Drop another image here" : "Drop an image here"}
      </p>
      {compact ? null : <p className="drop-hint">Or choose a file to start your check</p>}
      <button type="button" className="button-primary" onClick={() => inputRef.current?.click()}>
        <UploadIcon />
        Choose image
      </button>
      {compact ? null : (
        <>
          <p className="paste-shortcut">
            You can also paste an image with <kbd>Ctrl</kbd> / <kbd>⌘</kbd> + <kbd>V</kbd>
          </p>
          <p className="file-formats">
            JPEG, PNG or WebP <span aria-hidden="true">·</span> Up to 10 MiB
          </p>
        </>
      )}
      <input
        id="image-input"
        ref={inputRef}
        className="visually-hidden"
        aria-label="Choose image"
        tabIndex={-1}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={onChange}
      />
    </div>
  );
}
