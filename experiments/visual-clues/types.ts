export type VisualVerdict = "visual-clue" | "no-strong-clue" | "inconclusive";
export type VisualResult = {
  score: number;
  verdict: VisualVerdict;
  loadMs: number;
  inferenceMs: number;
  hashSha256: string;
  width: number;
  height: number;
};
export type WorkerResponse =
  | { type: "progress"; stage: "loading" | "analyzing" }
  | { type: "result"; result: VisualResult }
  | { type: "error"; message: string };

declare global {
  interface Window {
    visualClues: { evaluate: (blob: Blob) => Promise<VisualResult>; cancel: () => void };
  }
}
