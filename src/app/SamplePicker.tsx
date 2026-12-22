import type { HeadlineKind } from "../domain/headline";

export type ExampleImage = {
  id: string;
  label: string;
  path: string;
  description: string;
  format: string;
  tags: string[];
  expect: HeadlineKind;
  expectLabel: string;
};

const EXAMPLE_IMAGES: ExampleImage[] = [
  {
    id: "signed-credentials",
    label: "Signed credentials example",
    path: "/examples/signed-credentials.png",
    format: "PNG",
    tags: ["C2PA", "Signed"],
    expect: "credentials",
    expectLabel: "Signed record",
    description:
      "Synthetic PNG with a real ES256-signed Content Credentials record demonstrating signature checks and recorded history.",
  },
  {
    id: "ai-metadata",
    label: "AI metadata example",
    path: "/examples/metadata-clue.png",
    format: "PNG",
    tags: ["PNG text", "Software field"],
    expect: "ai-related",
    expectLabel: "Unverified AI clue",
    description:
      "Synthetic PNG with an unsigned Software field naming an AI image tool. It is an editable clue, not proof of origin.",
  },
  {
    id: "no-provenance",
    label: "No provenance example",
    path: "/examples/no-provenance.png",
    format: "PNG",
    tags: ["Bare pixels"],
    expect: "no-signals",
    expectLabel: "No signal found",
    description:
      "Synthetic PNG with no embedded Content Credentials or supported AI metadata. Missing signals cannot prove human authorship.",
  },
];

function SpecimenGraphic({ id }: { id: string }) {
  if (id === "signed-credentials") {
    return (
      <svg className="specimen-graphic" viewBox="0 0 120 90" aria-hidden="true">
        <rect width="120" height="90" fill="#18221e" />
        <g stroke="#2c443a" strokeWidth="1" fill="none">
          <path d="M0 30H120M0 60H120M40 0V90M80 0V90" />
        </g>
        <path
          d="M14 22V14H22M106 22V14H98M14 68V76H22M106 68V76H98"
          stroke="#93d3ab"
          strokeWidth="1.5"
          fill="none"
          opacity="0.7"
        />
        <circle cx="60" cy="45" r="21" fill="#1d4434" stroke="#93d3ab" strokeWidth="1.5" />
        <circle
          cx="60"
          cy="45"
          r="15"
          fill="none"
          stroke="#93d3ab"
          strokeWidth="1"
          strokeDasharray="3 2.5"
        />
        <path
          d="M53 45.5L57.5 50L67.5 39.5"
          fill="none"
          stroke="#e2ecdd"
          strokeWidth="2.2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    );
  }
  if (id === "ai-metadata") {
    return (
      <svg className="specimen-graphic" viewBox="0 0 120 90" aria-hidden="true">
        <rect width="120" height="90" fill="#271913" />
        <g fill="#45271a">
          <rect x="14" y="16" width="92" height="10" rx="2" />
          <rect x="14" y="32" width="68" height="10" rx="2" />
          <rect x="14" y="48" width="84" height="10" rx="2" />
          <rect x="14" y="64" width="52" height="10" rx="2" />
        </g>
        <rect x="14" y="32" width="46" height="10" rx="2" fill="#c7542e" />
        <rect x="64" y="32" width="18" height="10" rx="2" fill="#f2a582" opacity="0.85" />
        <rect x="14" y="48" width="24" height="10" rx="2" fill="#9a361a" />
        <circle cx="94" cy="69" r="9" fill="none" stroke="#f2a582" strokeWidth="1.8" />
        <circle cx="94" cy="69" r="3" fill="#f2a582" />
      </svg>
    );
  }
  return (
    <svg className="specimen-graphic" viewBox="0 0 120 90" aria-hidden="true">
      <rect width="120" height="90" fill="#23201b" />
      <g fill="#312c25">
        <rect x="15" y="15" width="20" height="20" />
        <rect x="55" y="15" width="20" height="20" />
        <rect x="95" y="15" width="10" height="20" />
        <rect x="35" y="35" width="20" height="20" />
        <rect x="75" y="35" width="20" height="20" />
        <rect x="15" y="55" width="20" height="20" />
        <rect x="55" y="55" width="20" height="20" />
        <rect x="95" y="55" width="10" height="20" />
      </g>
      <path d="M48 45H72" stroke="#c6bdab" strokeWidth="2.5" strokeLinecap="round" />
      <rect
        x="15"
        y="15"
        width="90"
        height="60"
        fill="none"
        stroke="#6f6656"
        strokeWidth="1"
        strokeDasharray="4 3"
      />
    </svg>
  );
}

type SamplePickerProps = {
  onSelect: (example: ExampleImage) => void;
};

export function SamplePicker({ onSelect }: SamplePickerProps) {
  return (
    <section className="sample-picker" aria-labelledby="sample-picker-heading">
      <div className="sample-picker-head">
        <h3 id="sample-picker-heading" className="sample-picker-label">
          Try a sample
        </h3>
        <p className="sample-picker-disclosure">
          Synthetic examples, checked by the same local detectors.
        </p>
      </div>
      <ul className="specimens" role="list">
        {EXAMPLE_IMAGES.map((example, index) => {
          const letter = String.fromCharCode(65 + index);
          return (
            <li key={example.id}>
              <button
                type="button"
                className="specimen"
                data-expect={example.expect}
                aria-labelledby={`${example.id}-title`}
                aria-describedby={`${example.id}-description`}
                onClick={() => onSelect(example)}
              >
                <span className="specimen-plate" aria-hidden="true">
                  <SpecimenGraphic id={example.id} />
                  <span className="specimen-letter">{letter}</span>
                </span>
                <span className="specimen-body">
                  <span className="specimen-kicker" aria-hidden="true">
                    Specimen {letter} · {example.format}
                  </span>
                  <span id={`${example.id}-title`} className="specimen-title">
                    {example.label}
                  </span>
                  <span className="specimen-tags" aria-hidden="true">
                    {example.tags.map((tag) => (
                      <span key={tag} className="tag">
                        {tag}
                      </span>
                    ))}
                  </span>
                  <span className="specimen-expect" aria-hidden="true">
                    <span className="verdict-dot" data-kind={example.expect} />{" "}
                    {example.expectLabel}
                  </span>
                </span>
              </button>
              <p id={`${example.id}-description`} className="visually-hidden">
                {example.description}
              </p>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
