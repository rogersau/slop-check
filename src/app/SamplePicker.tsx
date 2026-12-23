import { ArrowUpRightIcon } from "./icons";

export type ExampleImage = {
  id: string;
  label: string;
  shortLabel: string;
  path: string;
  description: string;
};

const EXAMPLE_IMAGES: ExampleImage[] = [
  {
    id: "ai-metadata",
    label: "AI metadata example",
    shortLabel: "AI art",
    path: "/examples/metadata-clue.png",
    description:
      "Synthetic PNG with an unsigned Software field naming an AI image tool. It is an editable clue, not proof of origin.",
  },
  {
    id: "signed-credentials",
    label: "Signed credentials example",
    shortLabel: "Signed photo",
    path: "/examples/signed-credentials.png",
    description:
      "Synthetic PNG with a real ES256-signed Content Credentials record demonstrating signature checks and recorded history.",
  },
  {
    id: "no-provenance",
    label: "No provenance example",
    shortLabel: "Unmarked copy",
    path: "/examples/no-provenance.png",
    description:
      "Synthetic PNG with no embedded Content Credentials or supported AI metadata. Missing signals cannot prove human authorship.",
  },
];

type SamplePickerProps = {
  onSelect: (example: ExampleImage) => void;
};

export function SamplePicker({ onSelect }: SamplePickerProps) {
  return (
    <section className="sample-picker" aria-labelledby="sample-picker-heading">
      <div className="sample-strip">
        <h2 id="sample-picker-heading" className="sample-strip-label">
          Try one:
        </h2>
        <ul className="sample-list" role="list">
          {EXAMPLE_IMAGES.map((example) => (
            <li key={example.id}>
              <button
                type="button"
                className="sample-link"
                aria-labelledby={`${example.id}-title`}
                aria-describedby={`${example.id}-description`}
                onClick={() => onSelect(example)}
              >
                <span id={`${example.id}-title`} className="visually-hidden">
                  {example.label}
                </span>
                <span aria-hidden="true">{example.shortLabel}</span>
                <ArrowUpRightIcon className="sample-arrow" />
              </button>
              <p id={`${example.id}-description`} className="visually-hidden">
                {example.description}
              </p>
            </li>
          ))}
        </ul>
      </div>
      <p className="sample-picker-disclosure">
        Synthetic examples, checked by the same local detectors.
      </p>
    </section>
  );
}
