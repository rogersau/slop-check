import { useRef, type ReactNode } from "react";
import { TRUST_SNAPSHOT } from "../analysis/trust/snapshot";

type DialogProps = {
  label: string;
  title: string;
  children: ReactNode;
};

function Dialog({ label, title, children }: DialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  return (
    <>
      <button type="button" className="ghost-button" onClick={() => dialogRef.current?.showModal()}>
        {label}
      </button>
      <dialog ref={dialogRef} aria-label={title}>
        <div className="dialog-head">
          <h2>{title}</h2>
        </div>
        <div className="dialog-body">{children}</div>
        <form method="dialog" className="dialog-actions">
          <button type="submit" className="button">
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
        <p>
          This tool inspects JPEG, PNG, WebP and AVIF images on your device for two kinds of
          evidence:
        </p>
        <ul>
          <li>
            <strong>Signed image history (Content Credentials / C2PA).</strong> We check the
            embedded cryptographic signature, image binding and declared history against the local
            trust list (snapshot from {TRUST_SNAPSHOT_DATE}).
          </li>
          <li>
            <strong>File details &amp; forensic context.</strong> We inspect IPTC{" "}
            <code>DigitalSourceType</code> tags, AI generator signatures (ComfyUI, Automatic1111,
            InvokeAI, Midjourney, FLUX, Firefly, Imagen and others), editing apps, camera hardware
            EXIF, ICC colour profiles and screenshot/re-encode clues. Private prompt text and GPS
            coordinates are never shown or exported.
          </li>
        </ul>
        <p>What we don’t do:</p>
        <ul>
          <li>Searching the web for the image, or running probabilistic AI-percentage guesses.</li>
          <li>
            Invisible remote watermark checks (Google SynthID, Microsoft, AWS) unless an optional
            provider check is explicitly enabled and approved by you.
          </li>
        </ul>
        <p>
          Finding no information doesn’t prove an image is human-made, and a valid signature doesn’t
          prove the depicted scene is real.
        </p>
      </Dialog>
    );
  }
  return (
    <Dialog label={label} title="Your privacy">
      <p>
        Local checks run inside your browser in an isolated worker with external networking blocked.
        Nothing leaves your device unless you explicitly enable and trigger an optional provider
        check.
      </p>
      <ul>
        <li>
          <strong>Session queue &amp; Compare</strong> stay strictly in memory for the current tab
          and are wiped when you close the page or click Clear session.
        </li>
        <li>
          <strong>GPS &amp; prompts stay hidden.</strong> If a photo embeds GPS coordinates, we
          alert you that location tags exist without displaying or exporting the coordinates.
        </li>
        <li>
          If you paste a direct link, your browser contacts that host directly. We never fetch URLs
          found inside metadata or copied text.
        </li>
        <li>
          Optional offline support caches only the static app shell — never your images, API
          responses or scan results.
        </li>
      </ul>
      <p>There are no accounts, no analytics and no saved scans.</p>
    </Dialog>
  );
}
