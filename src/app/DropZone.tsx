import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { UploadIcon } from "./icons";

type DropZoneProps = {
  onFiles: (files: File[]) => void;
  onNotice: (message: string | null) => void;
  compact?: boolean;
};

export function DropZone({ onFiles, onNotice, compact = false }: DropZoneProps) {
  const [dragging, setDragging] = useState(false);
  const dragDepth = useRef(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    function preventNavigation(event: globalThis.DragEvent) {
      if (event.dataTransfer?.types.includes("Files")) {
        event.preventDefault();
      }
    }
    function onDragEnter(event: globalThis.DragEvent) {
      if (event.dataTransfer?.types.includes("Files")) setDragging(true);
    }
    function onDragLeave(event: globalThis.DragEvent) {
      if (event.relatedTarget === null) setDragging(false);
    }
    function onDrop(event: globalThis.DragEvent) {
      event.preventDefault();
      setDragging(false);
    }
    document.addEventListener("dragover", preventNavigation);
    document.addEventListener("drop", preventNavigation);
    document.addEventListener("dragenter", onDragEnter);
    document.addEventListener("dragleave", onDragLeave);
    document.addEventListener("drop", onDrop);
    return () => {
      document.removeEventListener("dragover", preventNavigation);
      document.removeEventListener("drop", preventNavigation);
      document.removeEventListener("dragenter", onDragEnter);
      document.removeEventListener("dragleave", onDragLeave);
      document.removeEventListener("drop", onDrop);
    };
  }, []);

  function onDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
  }

  function onDragEnter(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    dragDepth.current += 1;
    setDragging(true);
  }

  function onDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    dragDepth.current = Math.max(0, dragDepth.current - 1);
    if (dragDepth.current === 0) setDragging(false);
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    const files = [...(event.dataTransfer?.files ?? [])];
    if (files.length === 0) {
      onNotice("No image was found in that drop.");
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
          <UploadIcon />
        </div>
      )}
      <p className="drop-instruction">
        {compact ? "Drop another image here" : "Drop an image here"}
      </p>
      {compact ? null : <p className="drop-hint">JPEG, PNG or WebP · up to 10 MiB</p>}
      <label className="button button-primary" htmlFor="image-input">
        Choose image
      </label>
      <input
        id="image-input"
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={onChange}
      />
    </div>
  );
}
