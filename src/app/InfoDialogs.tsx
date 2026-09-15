import { useRef, type ReactNode } from "react";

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

const TRUST_SNAPSHOT_DATE = "15 September 2026";

export function InfoDialogButton({ id, label }: { id: "coverage" | "privacy"; label: string }) {
  if (id === "coverage") {
    return (
      <Dialog label={label} title="Coverage">
        <p>In this build, one image is checked locally for:</p>
        <ul>
          <li>
            <strong>Content Credentials (C2PA):</strong> manifest presence, signature integrity,
            signer trust against the C2PA Conformance Program trust list snapshot dated{" "}
            {TRUST_SNAPSHOT_DATE}, and what the signed claim actually asserts.
          </li>
          <li>
            <strong>File metadata:</strong> bounded EXIF, XMP and PNG text fields for documented
            creation/editing tools and common generation metadata, with prompt values redacted.
          </li>
        </ul>
        <p>Not covered:</p>
        <ul>
          <li>Provider watermark checks (no remote providers are available in this build).</li>
          <li>Any server-side analysis, reverse image search or general AI classifier.</li>
        </ul>
        <p>
          Finding no provenance does not prove an image is human-made, and a valid signature does
          not prove the depicted event is true.
        </p>
      </Dialog>
    );
  }
  return (
    <Dialog label={label} title="Privacy">
      <p>
        Local checks run entirely in your browser. For files, pasted images and downloaded links,
        the received bytes are never uploaded for local analysis.
      </p>
      <ul>
        <li>
          Pasting can remove original metadata. Checking the original downloaded file may find more
          information.
        </li>
        <li>
          Submitting a link contacts the source host directly from your browser, revealing the
          request to it. Links found inside metadata or clipboard HTML are never fetched.
        </li>
        <li>
          Text pasted outside the link field is placed there only; it is not requested until you
          select Check.
        </li>
        <li>
          Additional provider checks are optional, are not available in this build, and would
          require your explicit selection before any image is sent.
        </li>
      </ul>
      <p>There are no accounts, no scan history and no image storage in this application.</p>
    </Dialog>
  );
}
