export type ExampleImage = {
  id: string;
  label: string;
  shortLabel: string;
  hint: string;
  path: string;
  description: string;
};

const EXAMPLE_IMAGES: ExampleImage[] = [
  {
    id: "signed-photo",
    label: "Signed photo example",
    shortLabel: "Real photo with camera stamp",
    hint: "Has signed camera info",
    path: "/examples/signed-photo.jpg",
    description:
      "Real photograph with signed Content Credentials and edit history (C2PA test file).",
  },
  {
    id: "ai-metadata",
    label: "AI art with metadata example",
    shortLabel: "AI picture with tool tag",
    hint: "Says made with AI inside",
    path: "/examples/ai-metadata.webp",
    description:
      "Stable Diffusion artwork with unsigned AI tool and IPTC metadata (editable clue, not proof).",
  },
  {
    id: "unmarked-ai",
    label: "Unmarked AI image example",
    shortLabel: "AI picture (no tags)",
    hint: "No tags · try visual AI scan",
    path: "/examples/unmarked-ai.webp",
    description:
      "Photorealistic Stable Diffusion 3.5 image with no embedded credentials or AI metadata.",
  },
  {
    id: "unmarked-photo",
    label: "Unmarked photo example",
    shortLabel: "Everyday photo (no tags)",
    hint: "Ordinary photo · no tags",
    path: "/examples/unmarked-photo.png",
    description: "Real photograph with no Content Credentials or AI metadata.",
  },
];

type SamplePickerProps = {
  onSelect: (example: ExampleImage) => void;
};

export function SamplePicker({ onSelect }: SamplePickerProps) {
  return (
    <section className="sample-picker" aria-labelledby="sample-picker-heading">
      <div className="sample-header">
        <h2 id="sample-picker-heading" className="sample-strip-label">
          Try a sample photo
        </h2>
        <p className="sample-picker-disclosure">Bundled samples checked locally.</p>
      </div>
      <ul className="sample-grid" role="list">
        {EXAMPLE_IMAGES.map((example) => (
          <li key={example.id}>
            <button
              type="button"
              className="sample-card"
              aria-label={example.label}
              aria-describedby={`${example.id}-description`}
              onClick={() => onSelect(example)}
            >
              <span className="sample-thumb-wrap" aria-hidden="true">
                <img
                  src={example.path}
                  alt=""
                  className="sample-thumb"
                  loading="lazy"
                  decoding="async"
                />
              </span>
              <span className="sample-card-body">
                <span className="sample-card-title" aria-hidden="true">
                  <span>{example.shortLabel}</span>
                </span>
                <span className="sample-card-hint" aria-hidden="true">
                  {example.hint}
                </span>
              </span>
            </button>
            <p id={`${example.id}-description`} className="visually-hidden">
              {example.description}
            </p>
          </li>
        ))}
      </ul>
    </section>
  );
}
