import type { VisualVerdict } from "./types";

// Fixed exploratory cutoffs, chosen before evaluation. They are not calibrated
// probabilities or evidence of a safe production operating point.
export function interpretScore(score: number): VisualVerdict {
  if (!Number.isFinite(score) || score < 0 || score > 1) throw new Error("Invalid model output");
  return score >= 0.9 ? "visual-clue" : score <= 0.1 ? "no-strong-clue" : "inconclusive";
}

export function readAiScore(output: unknown): number {
  if (!Array.isArray(output) || output.length !== 2) throw new Error("Unexpected model labels");
  const rows = output as { label?: unknown; score?: unknown }[];
  const fake = rows.find((row) => row?.label === "fake");
  const real = rows.find((row) => row?.label === "real");
  if (!fake || !real || typeof fake.score !== "number" || typeof real.score !== "number") {
    throw new Error("Unexpected model labels");
  }
  interpretScore(fake.score);
  interpretScore(real.score);
  if (Math.abs(fake.score + real.score - 1) > 0.0001) throw new Error("Invalid model output");
  return fake.score;
}
