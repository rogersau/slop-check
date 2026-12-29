import { useEffect, useRef, type MouseEvent, type RefObject } from "react";
import { KEYBOARD_SHORTCUT_ITEMS } from "./useKeyboardShortcuts";
import "./KeyboardShortcutsDialog.css";

export type KeyboardShortcutsDialogProps = {
  open: boolean;
  onClose: () => void;
  returnFocusTo?: RefObject<HTMLElement | null>;
};

export function KeyboardShortcutsDialog({
  open,
  onClose,
  returnFocusTo,
}: KeyboardShortcutsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        previousFocusRef.current =
          document.activeElement instanceof HTMLElement ? document.activeElement : null;
        if (typeof dialog.showModal === "function") {
          dialog.showModal();
        } else {
          dialog.setAttribute("open", "");
        }
      }
      closeButtonRef.current?.focus();
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  function handleDialogClose() {
    onClose();
    const restoreTarget = returnFocusTo?.current ?? previousFocusRef.current;
    if (restoreTarget && restoreTarget.isConnected) {
      restoreTarget.focus();
    }
    previousFocusRef.current = null;
  }

  function handleBackdropClick(event: MouseEvent<HTMLDialogElement>) {
    if (event.target === dialogRef.current) {
      dialogRef.current.close();
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="shortcuts-dialog"
      aria-label="Keyboard shortcuts"
      onClose={handleDialogClose}
      onClick={handleBackdropClick}
    >
      <div className="dialog-head">
        <h2>Keyboard shortcuts</h2>
      </div>
      <div className="dialog-body shortcuts-dialog-body">
        <p>Use these single-key shortcuts anywhere outside text fields:</p>
        <ul className="shortcuts-list" role="list">
          {KEYBOARD_SHORTCUT_ITEMS.map((item) => (
            <li key={item.id} className="shortcuts-row">
              <div className="shortcuts-text">
                <strong>{item.label}</strong>
                <span className="shortcuts-desc">{item.description}</span>
              </div>
              <span className="shortcuts-keys" aria-label={`Key ${item.keys.join(" or ")}`}>
                {item.keys.map((keyLabel) => (
                  <kbd key={keyLabel} className="shortcuts-kbd">
                    {keyLabel}
                  </kbd>
                ))}
              </span>
            </li>
          ))}
        </ul>
      </div>
      <form method="dialog" className="dialog-actions">
        <button ref={closeButtonRef} type="submit" className="button shortcuts-close-btn">
          Close
        </button>
      </form>
    </dialog>
  );
}
