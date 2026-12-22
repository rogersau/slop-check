import { describe, expect, it } from "vite-plus/test";
import { interpretScore, readAiScore } from "../../experiments/visual-clues/interpret";

describe("experimental visual model outputs", () => {
  it("keeps an inconclusive band and rejects unusable values", () => {
    expect(interpretScore(0.9)).toBe("visual-clue");
    expect(interpretScore(0.1)).toBe("no-strong-clue");
    for (const score of [0.11, 0.5, 0.89]) expect(interpretScore(score)).toBe("inconclusive");
    for (const score of [-1, 2, Infinity, NaN]) expect(() => interpretScore(score)).toThrow();
  });
  it("uses the documented fake label even when output order changes", () => {
    expect(readAiScore([{ label: "real", score: 0.8 }, { label: "fake", score: 0.2 }])).toBe(0.2);
  });
  it("fails closed on missing, duplicated, unexpected or malformed scores", () => {
    for (const output of [
      null, [], [{ label: "AI", score: 1 }],
      [{ label: "fake", score: 0.9 }, { label: "fake", score: 0.1 }],
      [{ label: "fake", score: 0.9 }, { label: "real", score: 0.9 }],
      [{ label: "fake", score: "0.9" }, { label: "real", score: 0.1 }],
    ]) expect(() => readAiScore(output)).toThrow();
  });
});
