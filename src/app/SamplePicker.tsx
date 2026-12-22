export type ExampleImage = {
  id: string;
  label: string;
  path: string;
  description: string;
};

// eslint-disable-next-line react-refresh/only-export-components -- static sample data is part of this component's API
export const EXAMPLE_IMAGES: ExampleImage[] = [
  {
    id: "ai-metadata",
    label: "AI metadata example",
    path: "/examples/metadata-clue.png",
    description:
      "Synthetic PNG with an unsigned Software field naming an AI image tool. It is an editable clue, not proof of origin.",
  },
  {
    id: "no-provenance",
    label: "No provenance example",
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
      <p id="sample-picker-heading" className="sample-picker-label">
        Try a sample
      </p>
      <div className="sample-picker-options">
        {EXAMPLE_IMAGES.map((example) => (
          <div className="sample-picker-option" key={example.id}>
            <button
              type="button"
              aria-describedby={`${example.id}-description`}
              onClick={() => onSelect(example)}
            >
              {example.label}
            </button>
            <p id={`${example.id}-description`} className="sample-picker-description visually-hidden">
              {example.description}
            </p>
          </div>
        ))}
      </div>
      <p className="sample-picker-disclosure">
        Synthetic examples, checked by the same local detectors.
      </p>
    </section>
  );
}
