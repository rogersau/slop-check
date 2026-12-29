import { useRef, type ReactNode } from "react";
import { TRUST_SNAPSHOT } from "../analysis/trust/snapshot";

type DialogProps = {
  label: string;
  title: string;
  children: ReactNode;
};

function Dialog({ label, title, children }: DialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  function openDialog() {
    dialogRef.current?.showModal();
    closeButtonRef.current?.focus();
  }

  return (
    <>
      <button type="button" className="ghost-button" onClick={openDialog}>
        {label}
      </button>
      <dialog ref={dialogRef} aria-label={title}>
        <div className="dialog-head">
          <h2>{title}</h2>
        </div>
        <div className="dialog-body">{children}</div>
        <form method="dialog" className="dialog-actions">
          <button ref={closeButtonRef} type="submit" className="button">
            Close
          </button>
        </form>
      </dialog>
    </>
  );
}

const TRUST_SNAPSHOT_DATE = new Intl.DateTimeFormat("en-AU", {
  day: "numeric",
  month: "long",
  year: "numeric",
  timeZone: "UTC",
}).format(new Date(`${TRUST_SNAPSHOT.retrievedAt}T00:00:00Z`));

export function InfoDialogButton({ id, label }: { id: "coverage" | "privacy"; label: string }) {
  if (id === "coverage") {
    return (
      <Dialog label={label} title="What we check">
        <p>Four private checks run right on your device for JPEG, PNG, WebP, and AVIF images:</p>
        <ul>
          <li>
            <strong>Digital stamps &amp; hidden watermarks:</strong> Looks for signed camera or AI
            records and invisible maker watermarks inside the file.
          </li>
          <li>
            <strong>File labels &amp; photo clues:</strong> Checks for AI tool names, camera
            details, and signs the photo was screenshot or re-saved by a messaging app. Location
            (GPS) and prompts stay hidden.
          </li>
          <li>
            <strong>Pixel &amp; texture clues:</strong> Inspects fine grain, compression patterns,
            and signs of a photo taken of a printed poster or screen.
          </li>
          <li>
            <strong>Optional visual AI scan:</strong> An on-device AI helper that inspects the
            picture itself — only downloaded and run when you click it.
          </li>
        </ul>
        <details className="dialog-technical-details">
          <summary>Technical breakdown</summary>
          <ul>
            <li>
              <strong>Provenance &amp; watermarks:</strong> C2PA Content Credentials (trust snapshot{" "}
              {TRUST_SNAPSHOT_DATE}), embedded ingredient history, Stable Diffusion{" "}
              <code>DwtDct</code>, and stealth PNG watermarks.
            </li>
            <li>
              <strong>Metadata &amp; container:</strong> IPTC <code>DigitalSourceType</code>, AI
              generator tags, camera EXIF, JPEG quantization tables, and screenshot/re-encode clues.
            </li>
            <li>
              <strong>Pixel forensics:</strong> Error Level Analysis (ELA), noise residual, 2D FFT
              frequency spectrum, and Bayer CFA checks.
            </li>
          </ul>
        </details>
        <p>
          No detection doesn’t prove human authorship, and no visual clue replaces a verified
          signature.
        </p>
      </Dialog>
    );
  }
  return (
    <Dialog label={label} title="Your privacy">
      <p>Checks run in your browser with external requests blocked. Images are never uploaded.</p>
      <ul>
        <li>
          <strong>In memory only:</strong> Queue and compare tabs clear when you close the page.
        </li>
        <li>
          <strong>Hidden by default:</strong> GPS coordinates and prompt text are never displayed or
          exported.
        </li>
        <li>
          <strong>Opt-in downloads:</strong> The visual AI model only fetches weights when clicked,
          and remote provider checks require explicit approval.
        </li>
        <li>
          <strong>Direct links:</strong> Pasting a URL fetches that host from your browser directly.
        </li>
      </ul>
      <p>No accounts, no analytics, no saved scans.</p>
    </Dialog>
  );
}
