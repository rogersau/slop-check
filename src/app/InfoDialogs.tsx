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
        <p>This page looks at one image at a time and checks two things:</p>
        <ul>
          <li>
            <strong>Signed image history.</strong> Some images carry a digital record — often called
            Content Credentials — saying where they came from or how they were made. We check its
            signature and image binding, and compare the signer with the local trust list (snapshot
            from {TRUST_SNAPSHOT_DATE}).
          </li>
          <li>
            <strong>File details.</strong> We look at hidden details saved inside the file, such as
            the app that created it and common signs of AI tools. We never show private details like
            your location or any text prompts.
          </li>
        </ul>
        <p>What we don't do:</p>
        <ul>
          <li>Searching the web for the image, or guessing whether AI was used.</li>
          <li>
            AI watermark checks from Microsoft or Google — these aren't available in this version.
          </li>
        </ul>
        <p>
          Where an extra check is offered, it is optional and off by default. It sends the original
          image to that named provider and only runs after you approve it. Its result says what that
          provider found — it is not a general AI detector.
        </p>
        <p>
          Finding no information doesn't prove an image is human-made, and a valid signature doesn't
          prove the image is genuine.
        </p>
      </Dialog>
    );
  }
  return (
    <Dialog label={label} title="Your privacy">
      <p>
        Local checks run inside your browser. If you choose an optional extra check, the original
        image — including any details saved inside it — is sent through this site's Cloudflare
        Worker to the named provider you selected. Nothing is sent until you tick the provider
        disclosure and press send.
      </p>
      <ul>
        <li>
          Copying and pasting an image can remove its original details. If you have the original
          file, checking that instead may find more.
        </li>
        <li>
          If you paste a link, your browser contacts that website directly, which reveals your visit
          to it. We never fetch links found inside image details or copied text.
        </li>
        <li>
          Text you copy onto the page is only placed in the link field. Nothing is requested until
          you press Check.
        </li>
        <li>
          Extra checks are optional, off by default, and apply only to the image you approve them
          for. Cancelling cannot recall bytes that were already sent. OpenAI's content provenance
          checks are not eligible for Zero Data Retention.
        </li>
      </ul>
      <p>There are no accounts, no scan history and no images stored by this site.</p>
      <p>
        Reports and summaries are created on your device. They include the result and its limits,
        without the image, filename, source link or prompt text. Saved reports include a local
        fingerprint that can be used to match the same file; copied summaries leave it out.
      </p>
    </Dialog>
  );
}
