import { describe, expect, it } from "vite-plus/test";
import { buildC2paReport, type C2paReport } from "../analysis/c2paReport";
import type { ForensicCamera, ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";
import { CAMERA_FRAMING_NOTICE, deriveCameraStory } from "./cameraStory";

function makeForensics(
  camera: Partial<ForensicCamera> | null,
  overrides: Partial<ForensicContext> = {},
): ForensicContext {
  const fullCamera: ForensicCamera | null = camera
    ? {
        make: camera.make ?? null,
        model: camera.model ?? null,
        lens: camera.lens ?? null,
        capturedAt: camera.capturedAt ?? null,
        exposure: camera.exposure ?? null,
        focalLengthMm: camera.focalLengthMm ?? null,
        focalLength35mm: camera.focalLength35mm ?? null,
        apertureFNumber: camera.apertureFNumber ?? null,
        shutterSeconds: camera.shutterSeconds ?? null,
        iso: camera.iso ?? null,
        flash: camera.flash ?? null,
        whiteBalance: camera.whiteBalance ?? null,
        exposureBias: camera.exposureBias ?? null,
        meteringMode: camera.meteringMode ?? null,
        modifiedAt: camera.modifiedAt ?? null,
      }
    : null;

  return {
    camera: fullCamera,
    software: overrides.software ?? [],
    digitalSourceType: overrides.digitalSourceType ?? null,
    privacy: overrides.privacy ?? {
      hasGps: false,
      redactedFieldCount: 0,
      piiFieldCount: 0,
      hasTimestamps: Boolean(fullCamera?.capturedAt),
    },
    colorProfile: overrides.colorProfile ?? null,
    dpi: overrides.dpi ?? null,
    deliveryClues: overrides.deliveryClues ?? [],
    ...overrides,
  };
}

describe("deriveCameraStory", () => {
  it("returns hasCameraStory=false cleanly when no camera EXIF exists", () => {
    const story = deriveCameraStory({ forensics: makeForensics(null) });
    expect(story.hasCameraStory).toBe(false);
    expect(story.framingNotice).toBe(CAMERA_FRAMING_NOTICE);
    expect(story.specs).toEqual([]);
    expect(story.consistencyCues).toEqual([]);
  });

  it("translates focal length, aperture, shutter, ISO, and secondary camera specs into warm everyday language", () => {
    const story = deriveCameraStory({
      forensics: makeForensics({
        make: "Apple",
        model: "iPhone 16 Pro",
        lens: "iPhone 16 Pro back camera 6.77mm f/1.78",
        capturedAt: "2026-12-20 14:22",
        focalLengthMm: 6.77,
        focalLength35mm: 24,
        apertureFNumber: 1.78,
        shutterSeconds: 0.001,
        iso: 80,
        flash: "Did not fire (auto)",
        whiteBalance: "Auto",
        exposureBias: "+0.7 EV",
        meteringMode: "Multi-segment (pattern)",
      }),
    });

    expect(story.hasCameraStory).toBe(true);
    expect(story.framingNotice).toBe("What the file claims (editable metadata, not proof)");
    expect(story.cameraName).toBe("Apple iPhone 16 Pro");
    expect(story.headline).toBe("Shot on Apple iPhone 16 Pro");

    const byId = new Map(story.specs.map((spec) => [spec.id, spec]));
    expect(byId.get("focal-length")).toMatchObject({
      rawValue: "24 mm eq.",
      friendlyLabel: "Wide-angle",
    });
    expect(byId.get("aperture")).toMatchObject({
      rawValue: "f/1.8",
      friendlyLabel: "Bright lens / blurred background",
    });
    expect(byId.get("shutter")).toMatchObject({
      rawValue: "1/1000 s",
      friendlyLabel: "Fast action shutter",
    });
    expect(byId.get("iso")).toMatchObject({
      rawValue: "ISO 80",
      friendlyLabel: "Bright daylight",
    });
    expect(byId.get("flash")?.friendlyLabel).toBe("Natural / ambient light");
    expect(byId.get("white-balance")?.friendlyLabel).toBe("Auto colour balance");
    expect(byId.get("exposure-bias")?.friendlyLabel).toBe("Brightened exposure");
    expect(byId.get("metering")?.friendlyLabel).toBe("Whole-scene light balance");

    // Never claims EXIF proves authenticity or human authorship
    expect(story.plainSummary.toLowerCase()).not.toContain("proves");
    expect(story.plainSummary.toLowerCase()).toContain("claims");
  });

  it("translates standard 50 mm, zoom/portrait 85 mm+, telephoto 200 mm, and deduplicates repeated brand names", () => {
    const standard = deriveCameraStory({
      forensics: makeForensics({
        make: "Leica Camera AG",
        model: "LEICA M11-P",
        focalLengthMm: 50,
        apertureFNumber: 8,
        shutterSeconds: 1 / 250,
        iso: 400,
      }),
    });
    expect(standard.cameraName).toBe("LEICA M11-P");
    expect(standard.specs.find((s) => s.id === "focal-length")?.friendlyLabel).toBe(
      "Standard view",
    );
    expect(standard.specs.find((s) => s.id === "aperture")?.friendlyLabel).toBe(
      "Crisp everyday focus",
    );
    expect(standard.specs.find((s) => s.id === "shutter")?.friendlyLabel).toBe(
      "Everyday handheld shutter",
    );
    expect(standard.specs.find((s) => s.id === "iso")?.friendlyLabel).toBe(
      "Outdoor / bright indoor",
    );

    const portrait = deriveCameraStory({
      forensics: makeForensics({
        make: "Sony",
        model: "ILCE-7RM5",
        focalLengthMm: 85,
        apertureFNumber: 1.4,
        shutterSeconds: 2,
        iso: 6400,
        flash: "Fired (auto)",
      }),
    });
    expect(portrait.specs.find((s) => s.id === "focal-length")?.friendlyLabel).toBe(
      "Zoom / portrait",
    );
    expect(portrait.specs.find((s) => s.id === "shutter")?.friendlyLabel).toBe(
      "Long exposure / low light",
    );
    expect(portrait.specs.find((s) => s.id === "iso")?.friendlyLabel).toBe(
      "Low-light / night boost",
    );
    expect(portrait.specs.find((s) => s.id === "flash")?.friendlyLabel).toBe("Flash used");

    const tele = deriveCameraStory({
      forensics: makeForensics({
        make: "Canon",
        model: "Canon EOS R5",
        focalLengthMm: 200,
      }),
    });
    expect(tele.cameraName).toBe("Canon EOS R5");
    expect(tele.specs.find((s) => s.id === "focal-length")?.friendlyLabel).toBe(
      "Telephoto / strong zoom",
    );
  });

  it("falls back to parsing legacy camera.exposure strings when numeric fields are omitted", () => {
    const legacyForensics: ForensicContext = {
      camera: {
        make: "Fujifilm",
        model: "X100VI",
        lens: null,
        capturedAt: "2026-10-05 11:30",
        exposure: "1/1000 s · f/2 · ISO 125 · 23 mm",
      },
      software: [],
      digitalSourceType: null,
      privacy: { hasGps: false, redactedFieldCount: 0 },
      colorProfile: null,
      dpi: null,
      deliveryClues: [],
    };
    const story = deriveCameraStory({ forensics: legacyForensics });
    expect(story.specs.find((s) => s.id === "focal-length")?.friendlyLabel).toBe("Wide-angle");
    expect(story.specs.find((s) => s.id === "aperture")?.friendlyLabel).toBe(
      "Bright lens / blurred background",
    );
    expect(story.specs.find((s) => s.id === "shutter")?.friendlyLabel).toBe("Fast action shutter");
    expect(story.specs.find((s) => s.id === "iso")?.friendlyLabel).toBe("Bright daylight");
  });

  describe("deterministic consistency cues", () => {
    it("flags modifiedAt earlier than capturedAt factually without accusing tampering", () => {
      const story = deriveCameraStory({
        forensics: makeForensics({
          make: "Nikon",
          model: "NIKON Z 8",
          capturedAt: "2026-12-20 14:22",
          modifiedAt: "2026-12-19 09:00",
        }),
      });
      const cue = story.consistencyCues.find((c) => c.id === "modified-before-captured");
      expect(cue).toBeDefined();
      expect(cue?.tone).toBe("caution");
      expect(cue?.detail).toContain("2026-12-19 09:00");
      expect(cue?.detail).toContain("2026-12-20 14:22");
      expect(cue?.detail.toLowerCase()).not.toContain("fake");
      expect(cue?.detail.toLowerCase()).not.toContain("tamper");

      // Normal order (modifiedAt >= capturedAt) must NOT trigger
      const normal = deriveCameraStory({
        forensics: makeForensics({
          make: "Nikon",
          model: "NIKON Z 8",
          capturedAt: "2026-12-20 14:22",
          modifiedAt: "2026-12-20 14:22",
        }),
      });
      expect(normal.consistencyCues.some((c) => c.id === "modified-before-captured")).toBe(false);
    });

    it("notes editing software alongside camera capture EXIF and ignores camera firmware strings", () => {
      const edited = deriveCameraStory({
        forensics: makeForensics(
          { make: "Canon", model: "Canon EOS R6" },
          { software: ["Adobe Photoshop 26.0 (Macintosh)"] },
        ),
      });
      const cue = edited.consistencyCues.find((c) => c.id === "edited-after-capture");
      expect(cue).toBeDefined();
      expect(cue?.tone).toBe("info");
      expect(cue?.title).toBe(
        "Camera tags present, later saved in Adobe Photoshop 26.0 (Macintosh)",
      );

      // Firmware string alone should NOT fire edited-after-capture
      const firmwareOnly = deriveCameraStory({
        forensics: makeForensics(
          { make: "Apple", model: "iPhone 16 Pro" },
          { software: ["19.1", "iOS 19.1"] },
        ),
      });
      expect(firmwareOnly.consistencyCues.some((c) => c.id === "edited-after-capture")).toBe(false);
    });

    it("flags unusual mix of camera hardware tags and AI generation metadata, while allowing AI-assisted edits", () => {
      const mixedMetadata: MetadataReport = {
        entries: [
          { source: "png-text", field: "parameters", value: null, bytes: 320 },
          { source: "jpeg-exif", field: "Software", value: "ComfyUI 0.3", bytes: 11 },
        ],
        limitsHit: [],
        skippedReason: null,
      };
      const mixed = deriveCameraStory({
        forensics: makeForensics(
          { make: "Leica Camera AG", model: "LEICA M11-P" },
          {
            software: ["ComfyUI 0.3"],
            digitalSourceType: {
              code: "trainedAlgorithmicMedia",
              label: "AI-generated media (IPTC)",
              category: "ai",
            },
          },
        ),
        metadata: mixedMetadata,
      });

      const mixCue = mixed.consistencyCues.find((c) => c.id === "camera-and-ai-mix");
      expect(mixCue).toBeDefined();
      expect(mixCue?.tone).toBe("caution");
      expect(mixCue?.title).toBe(
        "Unusual mix: file claims both camera hardware and AI generation tags",
      );

      // C2PA AI generation action coexisting with camera hardware also triggers
      const aiC2pa: C2paReport = {
        ...buildC2paReport(null),
        manifestPresent: true,
        activeLabel: "urn:test",
        validationState: "Trusted",
        actions: [
          {
            action: "c2pa.created",
            digitalSourceType:
              "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            aiRelated: true,
            scope: "generation",
          },
        ],
      };
      const mixedC2pa = deriveCameraStory({
        forensics: makeForensics({ make: "Sony", model: "A7IV" }),
        c2pa: aiC2pa,
      });
      expect(mixedC2pa.consistencyCues.some((c) => c.id === "camera-and-ai-mix")).toBe(true);

      // AI-assisted retouching (ai-edit) on a real camera photo should NOT trigger camera-and-ai-mix
      const aiEditOnly = deriveCameraStory({
        forensics: makeForensics(
          { make: "Sony", model: "A7IV" },
          {
            software: ["Adobe Lightroom Classic 14.0"],
            digitalSourceType: {
              code: "compositeWithTrainedAlgorithmicMedia",
              label: "AI-assisted edit (IPTC)",
              category: "ai-edit",
            },
          },
        ),
      });
      expect(aiEditOnly.consistencyCues.some((c) => c.id === "camera-and-ai-mix")).toBe(false);
      expect(aiEditOnly.consistencyCues.some((c) => c.id === "edited-after-capture")).toBe(true);
    });
  });
});
