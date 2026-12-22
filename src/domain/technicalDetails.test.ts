import { describe, expect, it } from "vite-plus/test";
import { formatTechnicalDetails, MAX_TECHNICAL_BYTES } from "./technicalDetails";

describe("technical detail display limits", () => {
  it("preserves normal structured output without mutating the evidence", () => {
    const input = {
      signature: { issuer: "Example", time: null },
      codes: ["match", "trusted"],
      duration: 12,
      optional: undefined,
    };
    const value = formatTechnicalDetails(input);
    expect(value.truncated).toBe(false);
    expect(JSON.parse(value.text)).toEqual(JSON.parse(JSON.stringify(input)));
    expect(input.codes).toEqual(["match", "trusted"]);
  });

  it("bounds huge arrays, strings, escaped control characters and non-ASCII values before rendering", () => {
    const input = {
      long: "\u0000😀日".repeat(100_000),
      rows: Array.from({ length: 30_000 }, (_, index) => ({ index, label: "x".repeat(100) })),
    };
    for (const budget of [64, 256, 1024, MAX_TECHNICAL_BYTES, Number.NaN, Infinity]) {
      const value = formatTechnicalDetails(input, budget);
      expect(value.truncated).toBe(true);
      expect(new TextEncoder().encode(value.text).byteLength).toBeLessThanOrEqual(
        Number.isFinite(budget) ? budget : MAX_TECHNICAL_BYTES,
      );
      expect(() => JSON.parse(value.text)).not.toThrow();
    }
    expect(input.rows).toHaveLength(30_000);
  });

  it("stops excessive nesting and cycles without overflowing the stack", () => {
    let input: unknown = "end";
    for (let index = 0; index < 1000; index += 1) input = { next: input };
    const deep = formatTechnicalDetails(input);
    expect(deep.truncated).toBe(true);
    expect(deep.text).toContain("Depth limit reached");
    const cycle: { self?: unknown } = {};
    cycle.self = cycle;
    expect(formatTechnicalDetails(cycle)).toMatchObject({ truncated: true });
  });

  it("does not execute accessors or toJSON methods from the source object", () => {
    let called = false;
    const value = formatTechnicalDetails({
      get privateData() {
        called = true;
        return "private";
      },
      toJSON() {
        called = true;
        return "private";
      },
      ordinary: "visible",
    });
    expect(called).toBe(false);
    expect(value.truncated).toBe(true);
    expect(value.text).not.toContain("private");
    expect(value.text).toContain("visible");
  });
});
