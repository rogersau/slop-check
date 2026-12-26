import { ArrowUpRightIcon } from "./icons";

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
    shortLabel: "Signed photo",
    hint: "Content Credentials",
    path: "/examples/signed-photo.jpg",
    description:
      "Real photograph with signed Content Credentials and edit history (C2PA test file).",
  },
  {
    id: "ai-metadata",
    label: "AI art with metadata example",
    shortLabel: "AI art (tagged)",
    hint: "AI metadata clue",
    path: "/examples/ai-metadata.webp",
    description:
      "Stable Diffusion artwork with unsigned AI tool and IPTC metadata (editable clue, not proof).",
  },
  {
    id: "unmarked-ai",
    label: "Unmarked AI image example",
    shortLabel: "Unmarked AI",
    hint: "No tags · try visual scan",
    path: "/examples/unmarked-ai.webp",
    description:
      "Photorealistic Stable Diffusion 3.5 image with no embedded credentials or AI metadata.",
  },
  {
    id: "unmarked-photo",
    label: "Unmarked photo example",
    shortLabel: "Unmarked photo",
    hint: "Real photo · no tags",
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
          Or try an example:
        </h2>
        <p className="sample-picker-disclosure">Bundled samples checked locally.</p>
      </div>
      <ul className="sample-grid" role="list">
        {EXAMPLE_IMAGES.map((example) => (
          <li key={example.id}>
            <button
              type="button"
              className="sample-card"
              aria-labelledby={`${example.id}-title`}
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
                <span className="sample-card-title">
                  <span id={`${example.id}-title`} className="visually-hidden">
                    {example.label}
                  </span>
                  <span aria-hidden="true">{example.shortLabel}</span>
                  <ArrowUpRightIcon className="sample-arrow" />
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
