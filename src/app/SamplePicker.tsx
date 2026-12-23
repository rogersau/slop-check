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
    description: "Synthetic PNG with an unsigned AI tool tag (editable clue, not proof).",
  },
  {
    id: "signed-credentials",
    label: "Signed credentials example",
    shortLabel: "Signed photo",
    path: "/examples/signed-credentials.png",
    description: "Synthetic PNG with a signed Content Credentials record and edit history.",
  },
  {
    id: "no-provenance",
    label: "No provenance example",
    shortLabel: "Unmarked copy",
    path: "/examples/no-provenance.png",
    description: "Synthetic PNG with no credentials or AI metadata.",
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
      <p className="sample-picker-disclosure">Synthetic samples checked locally.</p>
    </section>
  );
}
