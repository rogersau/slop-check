import { describe, expect, it } from "vite-plus/test";
import { buildC2paReport, type C2paReport } from "../analysis/c2paReport";
import { deriveRecordedHistory } from "./recordedHistory";

function record(): C2paReport {
  return {
    ...buildC2paReport(null),
    manifestPresent: true,
    activeLabel: "active",
    actions: [
      { action: "c2pa.created", digitalSourceType: null, aiRelated: false, scope: "unknown" },
      { action: "c2pa.cropped", digitalSourceType: null, aiRelated: false, scope: "edit" },
    ],
  };
}

describe("recorded image history", () => {
  it("distinguishes declared editing from evidence of AI and does not invent chronology", () => {
    const history = deriveRecordedHistory(record());
    expect(history?.entries.map((entry) => entry.label)).toEqual([
      "Image created",
      "Image cropped",
    ]);
    expect(history?.entries[1]?.description).toContain("does not establish whether AI");
    expect(history?.disclosure).toContain("order does not establish");
    expect(history?.verification).toContain("unverified declarations");
  });

  it("keeps generation, editing, and AI ingredients scoped separately", () => {
    const report = record();
    report.actions = [
      { action: "c2pa.created", digitalSourceType: null, aiRelated: true, scope: "generation" },
      { action: "c2pa.edited", digitalSourceType: null, aiRelated: true, scope: "edit" },
    ];
    report.ingredients = [
      {
        title: "private-name.jpg",
        relationship: "componentOf",
        digitalSourceType: null,
        aiRelated: true,
      },
    ];
    const history = deriveRecordedHistory(report);
    expect(history?.entries[0]?.description).toContain("AI-generated media");
    expect(history?.entries[1]?.description).toContain("AI-assisted editing");
    expect(history?.aiSourceCount).toBe(1);
    expect(JSON.stringify(history)).not.toContain("private-name");
  });

  it("limits large histories and never renders arbitrary action names or ingredient titles", () => {
    const report = record();
    report.actions = Array.from({ length: 25 }, () => ({
      action: "https://private.invalid/data",
      digitalSourceType: null,
      aiRelated: false,
      scope: "unknown",
    }));
    const history = deriveRecordedHistory(report);
    expect(history?.entries).toHaveLength(20);
    expect(history?.omittedActions).toBe(5);
    expect(JSON.stringify(history)).not.toContain("private.invalid");
    expect(deriveRecordedHistory({ ...report, activeLabel: null })).toBeNull();
  });
});
