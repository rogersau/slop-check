import { describe, expect, it } from "vite-plus/test";
import { buildC2paReport, type C2paReport } from "../analysis/c2paReport";
import { REDACTED_VALUE, type ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import { derivePrivacySummary } from "./privacySummary";

function emptyForensics(): ForensicContext {
  return {
    camera: null,
    software: [],
    digitalSourceType: null,
    privacy: {
      hasGps: false,
      redactedFieldCount: 0,
      piiFieldCount: 0,
      hasTimestamps: false,
    },
    colorProfile: null,
    dpi: null,
    deliveryClues: [],
    containerBlocks: {
      hasExif: false,
      hasXmp: false,
      hasIcc: false,
      hasIptc: false,
      hasPngText: false,
      metadataBlockCount: 0,
    },
    metadataInventory: [],
  };
}

describe("derivePrivacySummary", () => {
  it("reports high risk when GPS coordinates are present and never reveals coordinates", () => {
    const forensics: ForensicContext = {
      ...emptyForensics(),
      camera: {
        make: "Apple",
        model: "iPhone 16 Pro",
        lens: "24mm f/1.78",
        capturedAt: "2026-12-20 14:22",
        exposure: "1/120 s · f/1.8 · ISO 64",
      },
      privacy: {
        hasGps: true,
        redactedFieldCount: 0,
        piiFieldCount: 0,
        hasTimestamps: true,
      },
    };

    const summary = derivePrivacySummary({ forensics, metadata: null, c2pa: null });
    expect(summary.riskLevel).toBe("high");
    expect(summary.hasLocation).toBe(true);
    expect(summary.hasRemovableMetadata).toBe(true);
    expect(summary.headline).toMatch(/GPS location found/i);

    const locItem = summary.items.find((i) => i.id === "location");
    expect(locItem?.found).toBe(true);
    expect(locItem?.severity).toBe("high");
    expect(locItem?.statusLabel).toMatch(/hidden/i);

    const camItem = summary.items.find((i) => i.id === "camera");
    expect(camItem?.found).toBe(true);
    expect(camItem?.technicalHint).toBe("Apple iPhone 16 Pro");

    const tsItem = summary.items.find((i) => i.id === "timestamps");
    expect(tsItem?.found).toBe(true);
    expect(tsItem?.technicalHint).toBe("2026-12-20 14:22");
  });

  it("reports medium risk for hidden AI prompts and personal/device ID tags without leaking secrets", () => {
    const forensics: ForensicContext = {
      ...emptyForensics(),
      software: ["ComfyUI 0.3"],
      privacy: {
        hasGps: false,
        redactedFieldCount: 2,
        piiFieldCount: 1,
        hasTimestamps: false,
      },
      metadataInventory: [
        {
          id: "meta-1",
          category: "camera",
          source: "jpeg-exif",
          key: "EXIF:Artist",
          label: "Artist / author",
          value: REDACTED_VALUE,
          redacted: true,
          redactionKind: "pii",
        },
        {
          id: "meta-2",
          category: "png",
          source: "png-text",
          key: "workflow",
          label: "AI workflow graph",
          value: REDACTED_VALUE,
          redacted: true,
          redactionKind: "prompt",
          bytes: 800,
        },
      ],
    };
    const metadata: MetadataReport = {
      entries: [
        { source: "png-text", field: "workflow", value: null, bytes: 800 },
        { source: "png-text", field: "parameters", value: null, bytes: 320 },
      ],
      limitsHit: [],
      skippedReason: null,
    };

    const summary = derivePrivacySummary({ forensics, metadata, c2pa: null });
    expect(summary.riskLevel).toBe("medium");
    expect(summary.hasLocation).toBe(false);
    expect(summary.items.find((i) => i.id === "prompts")?.found).toBe(true);
    expect(summary.items.find((i) => i.id === "software")?.found).toBe(true);
    expect(summary.items.find((i) => i.id === "personal")?.found).toBe(true);
  });

  it("reports clear status when no personal metadata is found", () => {
    const summary = derivePrivacySummary({
      forensics: emptyForensics(),
      metadata: { entries: [], limitsHit: [], skippedReason: null },
      c2pa: buildC2paReport(null),
    });

    expect(summary.riskLevel).toBe("clear");
    expect(summary.foundCount).toBe(0);
    expect(summary.hasLocation).toBe(false);
    expect(summary.hasC2paCredentials).toBe(false);
    expect(summary.c2paRemovalNotice).toBeNull();
    expect(summary.items).toHaveLength(5);
    expect(summary.items.every((item) => !item.found)).toBe(true);
  });

  it("includes an explicit C2PA removal warning whenever signed Content Credentials are present", () => {
    const c2pa: C2paReport = {
      ...buildC2paReport(null),
      manifestPresent: true,
      activeLabel: "urn:uuid:signed",
      validationState: "Trusted",
    };

    const summary = derivePrivacySummary({
      forensics: emptyForensics(),
      metadata: null,
      c2pa,
    });

    expect(summary.hasC2paCredentials).toBe(true);
    expect(summary.hasRemovableMetadata).toBe(true);
    expect(summary.c2paRemovalNotice).toMatch(/Content Credentials \(C2PA\)/i);
    expect(summary.c2paRemovalNotice).toMatch(/original file stays untouched/i);
  });
});
