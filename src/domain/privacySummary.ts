import type { C2paReport } from "../analysis/c2paReport";
import type { ForensicContext } from "../analysis/forensicContext";
import type { MetadataReport } from "../analysis/metadata";

export type PrivacyRiskLevel = "high" | "medium" | "low" | "clear";

export type PrivacyItemId =
  | "location"
  | "camera"
  | "timestamps"
  | "software"
  | "prompts"
  | "personal";

export type PrivacyCheckItem = {
  id: PrivacyItemId;
  label: string;
  question: string;
  found: boolean;
  severity: "high" | "medium" | "info" | "clear";
  statusLabel: string;
  plainDetail: string;
  technicalHint?: string;
};

export type PrivacySummary = {
  riskLevel: PrivacyRiskLevel;
  headline: string;
  summary: string;
  foundCount: number;
  hasLocation: boolean;
  hasRemovableMetadata: boolean;
  hasC2paCredentials: boolean;
  c2paRemovalNotice: string | null;
  items: PrivacyCheckItem[];
};

export type PrivacySummaryInput = {
  forensics?: ForensicContext | null;
  metadata?: MetadataReport | null;
  c2pa?: C2paReport | null;
};

export function derivePrivacySummary(input: PrivacySummaryInput): PrivacySummary {
  const forensics = input.forensics ?? null;
  const metadata = input.metadata ?? null;
  const c2pa = input.c2pa ?? null;

  const hasLocation = Boolean(forensics?.privacy.hasGps);

  const cameraParts = [forensics?.camera?.make, forensics?.camera?.model].filter(
    (part): part is string => Boolean(part),
  );
  const hasCamera = Boolean(
    forensics?.camera &&
    (cameraParts.length > 0 || forensics.camera.lens || forensics.camera.exposure),
  );
  const cameraHint =
    cameraParts.length > 0
      ? cameraParts.join(" ")
      : (forensics?.camera?.lens ?? forensics?.camera?.exposure ?? undefined);

  const hasMetadataDateTime = Boolean(
    metadata?.entries.some((entry) => entry.field.toLowerCase() === "datetime"),
  );
  const hasTimestamps = Boolean(
    forensics?.camera?.capturedAt || forensics?.privacy.hasTimestamps || hasMetadataDateTime,
  );
  const timestampHint = forensics?.camera?.capturedAt ?? undefined;

  const softwareNames = new Set<string>(forensics?.software ?? []);
  for (const entry of metadata?.entries ?? []) {
    const local = entry.field.slice(entry.field.lastIndexOf(":") + 1).toLowerCase();
    if ((local === "software" || local === "creatortool" || local === "generator") && entry.value) {
      softwareNames.add(entry.value);
    }
  }
  const softwareList = [...softwareNames];
  const hasSoftware = softwareList.length > 0;
  const softwareHint =
    softwareList.length === 1
      ? softwareList[0]
      : softwareList.length > 1
        ? `${softwareList[0]} (+${softwareList.length - 1} more)`
        : undefined;

  const redactedPromptOrNoteKeys = new Set<string>();
  for (const entry of metadata?.entries ?? []) {
    if (entry.value === null && entry.field.toLowerCase() !== "datetime") {
      redactedPromptOrNoteKeys.add(`${entry.source}:${entry.field.toLowerCase()}`);
    }
  }
  for (const inv of forensics?.metadataInventory ?? []) {
    if (
      inv.redacted &&
      (inv.redactionKind === "prompt" || inv.redactionKind === "sensitive") &&
      inv.key.toLowerCase() !== "datetime"
    ) {
      redactedPromptOrNoteKeys.add(`${inv.source}:${inv.key.toLowerCase()}`);
    }
  }
  const promptFieldCount = redactedPromptOrNoteKeys.size;
  const hasPrompts = promptFieldCount > 0;

  const piiFromInventory = (forensics?.metadataInventory ?? []).filter(
    (inv) => inv.redacted && inv.redactionKind === "pii",
  ).length;
  const piiCount = Math.max(forensics?.privacy.piiFieldCount ?? 0, piiFromInventory);
  const hasPersonal = piiCount > 0;

  const items: PrivacyCheckItem[] = [
    {
      id: "location",
      label: "Location (GPS)",
      question: "Does this photo reveal where it was taken?",
      found: hasLocation,
      severity: hasLocation ? "high" : "clear",
      statusLabel: hasLocation ? "Found (hidden)" : "Not found",
      plainDetail: hasLocation
        ? "GPS coordinates are saved inside this file. We hide them here, and we recommend saving a clean copy before sharing."
        : "No GPS location tags were found in this file.",
    },
    {
      id: "camera",
      label: "Camera & phone",
      question: "Does it name the phone, camera, or lens?",
      found: hasCamera,
      severity: hasCamera ? "medium" : "clear",
      statusLabel: hasCamera ? "Found" : "Not found",
      plainDetail: hasCamera
        ? "Details about the camera, phone, or lens are stored in the file."
        : "No camera or phone hardware details were found.",
      technicalHint: hasCamera ? cameraHint : undefined,
    },
    {
      id: "timestamps",
      label: "Date & time",
      question: "Does it record when it was taken or saved?",
      found: hasTimestamps,
      severity: hasTimestamps ? "medium" : "clear",
      statusLabel: hasTimestamps ? "Found" : "Not found",
      plainDetail: hasTimestamps
        ? "A date or time stamp showing when the photo was taken or saved is embedded inside."
        : "No capture or save timestamps were found.",
      technicalHint: hasTimestamps ? timestampHint : undefined,
    },
    {
      id: "software",
      label: "Apps & editors",
      question: "Does it list apps that edited or created it?",
      found: hasSoftware,
      severity: hasSoftware ? "info" : "clear",
      statusLabel: hasSoftware ? "Found" : "Not found",
      plainDetail: hasSoftware
        ? "The file records names of apps or tools used to create or edit it."
        : "No editing app or software names were found.",
      technicalHint: hasSoftware ? softwareHint : undefined,
    },
    {
      id: "prompts",
      label: "Hidden prompts & notes",
      question: "Does it carry hidden AI prompts, workflows, or comments?",
      found: hasPrompts,
      severity: hasPrompts ? "medium" : "clear",
      statusLabel: hasPrompts ? "Found (hidden)" : "Not found",
      plainDetail: hasPrompts
        ? "Hidden text such as AI prompts, workflow settings, or comments is stored inside and kept hidden here."
        : "No hidden prompts, workflows, or embedded comments were found.",
      technicalHint: hasPrompts
        ? `${promptFieldCount} hidden ${promptFieldCount === 1 ? "field" : "fields"}`
        : undefined,
    },
  ];

  if (hasPersonal) {
    items.push({
      id: "personal",
      label: "Owner & device IDs",
      question: "Does it contain author, copyright, or device serial tags?",
      found: true,
      severity: "medium",
      statusLabel: "Found (hidden)",
      plainDetail:
        "Personal or device identifier tags (such as author name, copyright, or serial number) are embedded and kept hidden here.",
      technicalHint: `${piiCount} hidden ${piiCount === 1 ? "tag" : "tags"}`,
    });
  }

  const foundItems = items.filter((item) => item.found);
  const foundCount = foundItems.length;
  const hasC2paCredentials = c2pa?.manifestPresent === true;
  const hasContainerMetadata =
    (forensics?.containerBlocks?.metadataBlockCount ?? 0) > 0 ||
    (forensics?.containerBlocks?.hasIcc ?? false) ||
    (metadata?.entries.length ?? 0) > 0;
  const hasRemovableMetadata = foundCount > 0 || hasContainerMetadata || hasC2paCredentials;

  let riskLevel: PrivacyRiskLevel;
  let headline: string;
  let summary: string;

  if (hasLocation) {
    riskLevel = "high";
    headline = "GPS location found — strip before sharing";
    summary =
      foundCount > 1
        ? `This file contains GPS location data plus ${foundCount - 1} other embedded ${foundCount - 1 === 1 ? "detail" : "details"}. Save a clean copy below to remove them before posting or texting.`
        : "This file contains embedded GPS coordinates (hidden here). Save a clean copy below before sharing it publicly.";
  } else if (hasPersonal || hasPrompts || foundCount >= 2) {
    riskLevel = "medium";
    headline = "Hidden file details found";
    summary = `We found ${foundCount} ${foundCount === 1 ? "type" : "types"} of embedded file details (${foundItems
      .map((item) => item.label.toLowerCase())
      .join(", ")}). You can save a clean copy right in your browser before sharing.`;
  } else if (foundCount === 1) {
    riskLevel = "low";
    headline = "Minor file details present";
    summary = `Only ${foundItems[0]!.label.toLowerCase()} metadata was found, with no GPS location tag. You can still save a fresh stripped copy if you prefer.`;
  } else {
    riskLevel = "clear";
    headline = "No hidden personal details found";
    summary =
      "We didn't find GPS coordinates, camera hardware info, timestamps, app names, or hidden prompts in this image. You can still export a fresh copy if you want extra peace of mind.";
  }

  const c2paRemovalNotice = hasC2paCredentials
    ? "Heads up: this image contains signed Content Credentials (C2PA). Saving a clean copy removes those digital credentials too, while your original file stays untouched."
    : null;

  return {
    riskLevel,
    headline,
    summary,
    foundCount,
    hasLocation,
    hasRemovableMetadata,
    hasC2paCredentials,
    c2paRemovalNotice,
    items,
  };
}
