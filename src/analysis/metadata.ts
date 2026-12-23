export type MetadataSource =
  | "jpeg-exif"
  | "jpeg-iptc"
  | "png-exif"
  | "webp-exif"
  | "avif-exif"
  | "jpeg-xmp"
  | "png-text"
  | "png-xmp"
  | "webp-xmp"
  | "avif-xmp";

export type MetadataEntry = {
  source: MetadataSource;
  /** The exact container field name, e.g. "Software", "xmp:CreatorTool", "parameters". */
  field: string;
  /** Bounded value for tool-name/IPTC fields; always null for prompt-bearing fields. */
  value: string | null;
  /** Decompressed byte size of the field. */
  bytes: number;
};

export type MetadataReport = {
  entries: MetadataEntry[];
  limitsHit: string[];
  skippedReason: string | null;
};

const FIELD_LIMIT = 1024 * 1024;
const TOTAL_LIMIT = 4 * 1024 * 1024;
const ENTRY_LIMIT = 64;
const FIELD_NAME_LIMIT = 1024;
const CONTAINER_ITEM_LIMIT = 4096;
const XMP_DEPTH_LIMIT = 128;
const XMP_ELEMENT_LIMIT = 4096;
const PNG_XMP_KEYWORD = "XML:com.adobe.xmp";
const XMP_NAMESPACE = "http://ns.adobe.com/xap/1.0/";
const RDF_NAMESPACE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const XMP_META_NAMESPACE = "adobe:ns:meta/";
const IPTC_EXT_NAMESPACE = "http://iptc.org/std/Iptc4xmpExt/2008-02-29/";
const PHOTOSHOP_3_HEADER = [
  0x50, 0x68, 0x6f, 0x74, 0x6f, 0x73, 0x68, 0x6f, 0x70, 0x20, 0x33, 0x2e, 0x30, 0x00,
];
const EIGHT_BIM_SIGNATURE = [0x38, 0x42, 0x49, 0x4d];
const MIDJOURNEY_JOB_ID_RE =
  /\bJob ID:\s*[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i;
const STRUCTURAL_SNIPPET_LIMIT = 64 * 1024;
const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

type ParseState = {
  entries: MetadataEntry[];
  limitsHit: string[];
  skippedReason: string | null;
  cumulativeBytes: number;
};

type FieldKind = "tool" | "redacted" | null;

const REDACTED_FIELDS = new Set([
  "parameters",
  "workflow",
  "prompt",
  "comment",
  "description",
  "datetime",
  "invokeai_metadata",
  "invokeai_graph",
  "sd-metadata",
  "dream",
  "sui_image_params",
  "generation_data",
  "novelai_metadata",
  "comfyui",
]);

function createState(): ParseState {
  return { entries: [], limitsHit: [], skippedReason: null, cumulativeBytes: 0 };
}

function report(state: ParseState): MetadataReport {
  return {
    entries: state.entries,
    limitsHit: state.limitsHit,
    skippedReason: state.skippedReason,
  };
}

function addLimit(state: ParseState, reason: string): void {
  if (!state.limitsHit.includes(reason)) {
    state.limitsHit.push(reason);
  }
}

function skip(state: ParseState, reason: string): void {
  if (state.skippedReason === null) {
    state.skippedReason = reason;
  }
}

function fieldKind(field: string): FieldKind {
  const localName = field.slice(field.lastIndexOf(":") + 1).toLowerCase();
  if (
    localName === "software" ||
    localName === "creatortool" ||
    localName === "generator" ||
    localName === "digitalsourcetype"
  ) {
    return "tool";
  }
  if (REDACTED_FIELDS.has(localName)) {
    return "redacted";
  }
  return null;
}

function looksLikeComfyUiGraph(raw: Uint8Array): boolean {
  const sample = textDecoder.decode(
    raw.subarray(0, Math.min(raw.byteLength, STRUCTURAL_SNIPPET_LIMIT)),
  );
  return /^\s*\{/.test(sample) && /"class_type"\s*:/.test(sample) && /"inputs"\s*:/.test(sample);
}

function looksLikeNovelAiComment(raw: Uint8Array): boolean {
  const sample = textDecoder.decode(
    raw.subarray(0, Math.min(raw.byteLength, STRUCTURAL_SNIPPET_LIMIT)),
  );
  return (
    /^\s*\{/.test(sample) &&
    /"uc"\s*:/.test(sample) &&
    /"steps"\s*:/.test(sample) &&
    /"sampler"\s*:/.test(sample) &&
    /"scale"\s*:/.test(sample)
  );
}

function looksLikeMidjourneyDescription(raw: Uint8Array): boolean {
  const slice =
    raw.byteLength <= STRUCTURAL_SNIPPET_LIMIT
      ? raw
      : raw.subarray(raw.byteLength - STRUCTURAL_SNIPPET_LIMIT);
  return MIDJOURNEY_JOB_ID_RE.test(textDecoder.decode(slice));
}

function classifyRedactedPngField(field: string, valueBytes: Uint8Array): string {
  const localName = field.slice(field.lastIndexOf(":") + 1).toLowerCase();
  if (localName === "prompt" && looksLikeComfyUiGraph(valueBytes)) {
    return "prompt:comfyui-graph";
  }
  if (localName === "comment" && looksLikeNovelAiComment(valueBytes)) {
    return "Comment:novelai-params";
  }
  if (localName === "description" && looksLikeMidjourneyDescription(valueBytes)) {
    return "Description:midjourney-job";
  }
  return field;
}

function addField(
  state: ParseState,
  source: MetadataSource,
  field: string,
  valueBytes: Uint8Array,
): void {
  const kind = fieldKind(field);
  if (kind === null) {
    return;
  }
  if (state.entries.length >= ENTRY_LIMIT) {
    addLimit(state, "entry limit reached");
    return;
  }
  if (valueBytes.byteLength > FIELD_LIMIT) {
    addLimit(state, "field exceeds 1 MiB");
    return;
  }
  if (state.cumulativeBytes + valueBytes.byteLength > TOTAL_LIMIT) {
    addLimit(state, "cumulative metadata exceeds 4 MiB");
    return;
  }

  const recordedField =
    kind === "redacted" && source === "png-text"
      ? classifyRedactedPngField(field, valueBytes)
      : field;
  const value = kind === "tool" ? truncate(textDecoder.decode(valueBytes)) : null;
  state.entries.push({ source, field: recordedField, value, bytes: valueBytes.byteLength });
  state.cumulativeBytes += valueBytes.byteLength;
}

function addRedactedPresence(
  state: ParseState,
  source: MetadataSource,
  field: string,
  byteLength: number,
): void {
  if (state.entries.length >= ENTRY_LIMIT) {
    addLimit(state, "entry limit reached");
    return;
  }
  if (byteLength > FIELD_LIMIT) {
    addLimit(state, "field exceeds 1 MiB");
    return;
  }
  if (state.cumulativeBytes + byteLength > TOTAL_LIMIT) {
    addLimit(state, "cumulative metadata exceeds 4 MiB");
    return;
  }
  state.entries.push({ source, field, value: null, bytes: byteLength });
  state.cumulativeBytes += byteLength;
}

function accountMetadataPacket(state: ParseState, byteLength: number): boolean {
  if (byteLength > FIELD_LIMIT) {
    addLimit(state, "field exceeds 1 MiB");
    return false;
  }
  if (state.cumulativeBytes + byteLength > TOTAL_LIMIT) {
    addLimit(state, "cumulative metadata exceeds 4 MiB");
    return false;
  }
  state.cumulativeBytes += byteLength;
  return true;
}

function addOversizedField(state: ParseState): void {
  if (state.entries.length >= ENTRY_LIMIT) {
    addLimit(state, "entry limit reached");
  } else {
    addLimit(state, "field exceeds 1 MiB");
  }
}

function truncate(value: string): string {
  return Array.from(value).slice(0, 200).join("");
}

function canRead(data: Uint8Array, offset: number, size: number): boolean {
  return (
    Number.isSafeInteger(offset) && offset >= 0 && size >= 0 && offset <= data.byteLength - size
  );
}

function readU16(data: Uint8Array, offset: number, littleEndian: boolean): number | null {
  if (!canRead(data, offset, 2)) {
    return null;
  }
  return littleEndian
    ? data[offset]! | (data[offset + 1]! << 8)
    : (data[offset]! << 8) | data[offset + 1]!;
}

function readU32(data: Uint8Array, offset: number, littleEndian: boolean): number | null {
  if (!canRead(data, offset, 4)) {
    return null;
  }
  if (littleEndian) {
    return (
      data[offset]! +
      data[offset + 1]! * 0x100 +
      data[offset + 2]! * 0x10000 +
      data[offset + 3]! * 0x1000000
    );
  }
  return (
    data[offset]! * 0x1000000 +
    data[offset + 1]! * 0x10000 +
    data[offset + 2]! * 0x100 +
    data[offset + 3]!
  );
}

function readUintBE(data: Uint8Array, offset: number, size: number): number | null {
  if (size === 0) return 0;
  if (!canRead(data, offset, size)) return null;
  let value = 0;
  for (let i = 0; i < size; i += 1) {
    value = value * 256 + data[offset + i]!;
    if (!Number.isSafeInteger(value)) return null;
  }
  return value;
}

function findByte(data: Uint8Array, value: number, start: number): number {
  for (let index = start; index < data.byteLength; index += 1) {
    if (data[index] === value) {
      return index;
    }
  }
  return -1;
}

function fieldName(data: Uint8Array): string | null {
  if (data.byteLength > FIELD_NAME_LIMIT) {
    return null;
  }
  return textDecoder.decode(data);
}

async function inflate(
  compressed: Uint8Array,
  maxBytes: number,
): Promise<{ data: Uint8Array | null; exceeded: boolean; failed: boolean }> {
  try {
    const body = new Response(compressed.slice().buffer as ArrayBuffer).body;
    if (body === null) {
      return { data: null, exceeded: false, failed: true };
    }
    const reader = body.pipeThrough(new DecompressionStream("deflate")).getReader();
    const chunks: Uint8Array[] = [];
    let total = 0;
    try {
      while (true) {
        const result = await reader.read();
        if (result.done) {
          break;
        }
        const chunk = result.value;
        if (total + chunk.byteLength > maxBytes) {
          try {
            await reader.cancel();
          } catch {
            // The limit result is more useful than a cancellation error.
          }
          return { data: null, exceeded: true, failed: false };
        }
        chunks.push(chunk);
        total += chunk.byteLength;
      }
    } finally {
      reader.releaseLock();
    }

    const data = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      data.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return { data, exceeded: false, failed: false };
  } catch {
    return { data: null, exceeded: false, failed: true };
  }
}

async function addCompressedField(
  state: ParseState,
  source: MetadataSource,
  field: string,
  compressed: Uint8Array,
): Promise<void> {
  if (fieldKind(field) === null) {
    return;
  }
  if (state.entries.length >= ENTRY_LIMIT) {
    addLimit(state, "entry limit reached");
    return;
  }
  const remaining = TOTAL_LIMIT - state.cumulativeBytes;
  if (remaining <= 0) {
    addLimit(state, "cumulative metadata exceeds 4 MiB");
    return;
  }
  const maxBytes = Math.min(FIELD_LIMIT, remaining);
  const result = await inflate(compressed, maxBytes);
  if (result.exceeded) {
    addLimit(
      state,
      maxBytes === FIELD_LIMIT ? "field exceeds 1 MiB" : "cumulative metadata exceeds 4 MiB",
    );
    return;
  }
  if (result.failed || result.data === null) {
    skip(state, "invalid compressed metadata");
    return;
  }
  addField(state, source, field, result.data);
}

async function addCompressedXmp(state: ParseState, compressed: Uint8Array): Promise<void> {
  const remaining = TOTAL_LIMIT - state.cumulativeBytes;
  if (remaining <= 0) {
    addLimit(state, "cumulative metadata exceeds 4 MiB");
    return;
  }
  const maxBytes = Math.min(FIELD_LIMIT, remaining);
  const result = await inflate(compressed, maxBytes);
  if (result.exceeded) {
    addLimit(
      state,
      maxBytes === FIELD_LIMIT ? "field exceeds 1 MiB" : "cumulative metadata exceeds 4 MiB",
    );
    return;
  }
  if (result.failed || result.data === null) {
    skip(state, "invalid compressed metadata");
    return;
  }
  extractXmpMetadata(state, "png-xmp", result.data);
}

function isPng(data: Uint8Array): boolean {
  const signature = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  return signature.every((value, index) => data[index] === value);
}

function isJpeg(data: Uint8Array): boolean {
  return data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff;
}

function isWebp(data: Uint8Array): boolean {
  return (
    data.byteLength >= 12 &&
    textDecoder.decode(data.subarray(0, 4)) === "RIFF" &&
    textDecoder.decode(data.subarray(8, 12)) === "WEBP"
  );
}

function isAvif(data: Uint8Array): boolean {
  if (data.byteLength < 16 || textDecoder.decode(data.subarray(4, 8)) !== "ftyp") {
    return false;
  }
  const size = readU32(data, 0, false);
  if (size === null || size < 16 || size > data.byteLength) return false;
  const major = textDecoder.decode(data.subarray(8, 12));
  if (major === "avif" || major === "avis") return true;
  for (let offset = 16; offset + 4 <= size; offset += 4) {
    const brand = textDecoder.decode(data.subarray(offset, offset + 4));
    if (brand === "avif" || brand === "avis") return true;
  }
  return false;
}

function startsWith(data: Uint8Array, prefix: number[]): boolean {
  return prefix.every((value, index) => data[index] === value);
}

function parseTextChunk(state: ParseState, data: Uint8Array): void {
  const separator = findByte(data, 0, 0);
  if (separator < 0) {
    skip(state, "malformed PNG text chunk");
    return;
  }
  const keyword = fieldName(data.subarray(0, separator));
  if (keyword !== null) {
    addField(state, "png-text", keyword, data.subarray(separator + 1));
  }
}

async function parseZtxt(state: ParseState, data: Uint8Array): Promise<void> {
  const separator = findByte(data, 0, 0);
  if (separator < 0 || separator + 2 > data.byteLength) {
    skip(state, "malformed PNG zTXt chunk");
    return;
  }
  const keyword = fieldName(data.subarray(0, separator));
  if (keyword === null || fieldKind(keyword) === null) {
    return;
  }
  if (data[separator + 1] !== 0) {
    skip(state, "unsupported PNG zTXt compression");
    return;
  }
  await addCompressedField(state, "png-text", keyword, data.subarray(separator + 2));
}

async function parseItxt(state: ParseState, data: Uint8Array): Promise<void> {
  let cursor = 0;
  const keywordEnd = findByte(data, 0, cursor);
  if (keywordEnd < 0) {
    skip(state, "malformed PNG iTXt chunk");
    return;
  }
  const keyword = fieldName(data.subarray(0, keywordEnd));
  cursor = keywordEnd + 1;
  if (cursor + 2 > data.byteLength) {
    skip(state, "malformed PNG iTXt chunk");
    return;
  }
  const compressionFlag = data[cursor]!;
  const compressionMethod = data[cursor + 1]!;
  cursor += 2;
  const languageStart = cursor;
  const languageEnd = findByte(data, 0, cursor);
  if (languageEnd < 0) {
    skip(state, "malformed PNG iTXt chunk");
    return;
  }
  cursor = languageEnd + 1;
  const translatedStart = cursor;
  const translatedEnd = findByte(data, 0, cursor);
  if (translatedEnd < 0) {
    skip(state, "malformed PNG iTXt chunk");
    return;
  }
  cursor = translatedEnd + 1;
  const isXmp = keyword === PNG_XMP_KEYWORD;
  if (keyword === null || (!isXmp && fieldKind(keyword) === null)) {
    return;
  }
  if (isXmp && (languageEnd !== languageStart || translatedEnd !== translatedStart)) {
    skip(state, "unsupported PNG XMP iTXt layout");
    return;
  }
  if (compressionFlag !== 0 && compressionFlag !== 1) {
    skip(state, "unsupported PNG iTXt compression");
    return;
  }
  if (compressionMethod !== 0) {
    skip(state, "unsupported PNG iTXt compression");
    return;
  }
  if (isXmp) {
    if (compressionFlag === 0) {
      extractXmpMetadata(state, "png-xmp", data.subarray(cursor));
    } else {
      await addCompressedXmp(state, data.subarray(cursor));
    }
    return;
  }
  if (compressionFlag === 0) {
    addField(state, "png-text", keyword, data.subarray(cursor));
  } else {
    await addCompressedField(state, "png-text", keyword, data.subarray(cursor));
  }
}

async function parsePng(data: Uint8Array, state: ParseState): Promise<MetadataReport> {
  let offset = 8;
  let chunks = 0;
  while (offset < data.byteLength) {
    if (chunks >= CONTAINER_ITEM_LIMIT) {
      addLimit(state, "metadata chunk limit reached");
      return report(state);
    }
    chunks += 1;
    if (!canRead(data, offset, 12)) {
      skip(state, "truncated PNG chunk");
      return report(state);
    }
    const length = readU32(data, offset, false);
    if (length === null || length > data.byteLength - offset - 12) {
      skip(state, "truncated PNG chunk");
      return report(state);
    }
    const type = textDecoder.decode(data.subarray(offset + 4, offset + 8));
    const chunkData = data.subarray(offset + 8, offset + 8 + length);
    if (type === "tEXt") {
      parseTextChunk(state, chunkData);
    } else if (type === "zTXt") {
      await parseZtxt(state, chunkData);
    } else if (type === "iTXt") {
      await parseItxt(state, chunkData);
    } else if (type === "eXIf") {
      parseTiff(state, "png-exif", chunkData);
    }
    offset += 12 + length;
    if (type === "IEND") {
      return report(state);
    }
  }
  skip(state, "missing PNG IEND");
  return report(state);
}

function trimAscii(data: Uint8Array): Uint8Array | null {
  for (const value of data) {
    if (value > 0x7f) {
      return null;
    }
  }
  let end = data.byteLength;
  while (end > 0 && (data[end - 1] === 0 || data[end - 1] === 0x20)) {
    end -= 1;
  }
  return data.subarray(0, end);
}

function decodeUserCommentSnippet(raw: Uint8Array, littleEndian: boolean): string {
  const sample = raw.subarray(0, Math.min(raw.byteLength, 16 * 1024));
  if (sample.byteLength >= 8) {
    const header = textDecoder.decode(sample.subarray(0, 8));
    if (header.startsWith("ASCII")) {
      return textDecoder.decode(sample.subarray(8));
    }
    if (header.startsWith("UNICODE")) {
      const payload = sample.subarray(8);
      // Detect UTF-16 byte order via zero-byte distribution if BOM absent.
      let evenZeros = 0;
      let oddZeros = 0;
      const pairs = Math.min(Math.floor(payload.byteLength / 2), 64);
      for (let i = 0; i < pairs; i += 1) {
        if (payload[i * 2] === 0) evenZeros += 1;
        if (payload[i * 2 + 1] === 0) oddZeros += 1;
      }
      const utf16Be = evenZeros > oddZeros || (!littleEndian && evenZeros === oddZeros);
      try {
        return new TextDecoder(utf16Be ? "utf-16be" : "utf-16le").decode(payload);
      } catch {
        return textDecoder.decode(payload);
      }
    }
  }
  return textDecoder.decode(sample);
}

function looksLikeAiUserComment(raw: Uint8Array, littleEndian: boolean): boolean {
  const text = decodeUserCommentSnippet(raw, littleEndian);
  const a1111 =
    /\bSteps:\s*\d+/i.test(text) &&
    /\b(?:Sampler|CFG scale|Schedule type|Seed|Model hash):/i.test(text);
  const comfy = /"class_type"\s*:/.test(text) && /"inputs"\s*:/.test(text);
  return a1111 || comfy;
}

function inspectExifSubIfd(
  state: ParseState,
  source: MetadataSource,
  tiff: Uint8Array,
  exifIfdOffset: number,
  littleEndian: boolean,
): void {
  if (!canRead(tiff, exifIfdOffset, 2)) return;
  const count = readU16(tiff, exifIfdOffset, littleEndian);
  if (count === null) return;
  const entriesStart = exifIfdOffset + 2;
  const available = Math.floor((tiff.byteLength - entriesStart) / 12);
  const toRead = Math.min(count, Math.max(0, available), 256);

  for (let index = 0; index < toRead; index += 1) {
    const entryOffset = entriesStart + index * 12;
    const tag = readU16(tiff, entryOffset, littleEndian);
    if (tag !== 0x9286) continue; // UserComment
    const type = readU16(tiff, entryOffset + 2, littleEndian);
    const byteCount = readU32(tiff, entryOffset + 4, littleEndian);
    if ((type !== 7 && type !== 2) || byteCount === null || byteCount < 16) continue;
    if (byteCount > FIELD_LIMIT) {
      addOversizedField(state);
      continue;
    }
    const valueOffset = readU32(tiff, entryOffset + 8, littleEndian);
    if (valueOffset === null || !canRead(tiff, valueOffset, byteCount)) continue;
    const raw = tiff.subarray(valueOffset, valueOffset + byteCount);
    if (looksLikeAiUserComment(raw, littleEndian)) {
      addRedactedPresence(state, source, "UserComment:ai-parameters", byteCount);
    }
  }
}

function parseTiff(state: ParseState, source: MetadataSource, tiff: Uint8Array): void {
  if (tiff.byteLength < 8) {
    skip(state, "malformed Exif header");
    return;
  }
  const littleEndian = tiff[0] === 0x49 && tiff[1] === 0x49;
  const bigEndian = tiff[0] === 0x4d && tiff[1] === 0x4d;
  if (!littleEndian && !bigEndian) {
    skip(state, "malformed Exif byte order");
    return;
  }
  const magic = readU16(tiff, 2, littleEndian);
  const ifdOffset = readU32(tiff, 4, littleEndian);
  if (magic !== 42 || ifdOffset === null || !canRead(tiff, ifdOffset, 2)) {
    skip(state, "malformed Exif header");
    return;
  }
  const entryCount = readU16(tiff, ifdOffset, littleEndian);
  if (entryCount === null) {
    skip(state, "truncated Exif IFD");
    return;
  }
  const entriesStart = ifdOffset + 2;
  const availableEntries = Math.floor((tiff.byteLength - entriesStart) / 12);
  const entriesToRead = Math.min(entryCount, Math.max(0, availableEntries));
  let exifSubIfdOffset: number | null = null;

  for (let index = 0; index < entriesToRead; index += 1) {
    const entryOffset = entriesStart + index * 12;
    const tag = readU16(tiff, entryOffset, littleEndian);
    if (tag === 0x8769) {
      const ptrType = readU16(tiff, entryOffset + 2, littleEndian);
      const ptrCount = readU32(tiff, entryOffset + 4, littleEndian);
      if (ptrType === 4 && ptrCount === 1) {
        const ptr = readU32(tiff, entryOffset + 8, littleEndian);
        if (ptr !== null && ptr !== ifdOffset && ptr > 0 && ptr < tiff.byteLength) {
          exifSubIfdOffset = ptr;
        }
      }
      continue;
    }
    if (tag !== 0x010e && tag !== 0x0131 && tag !== 0x0132) {
      continue;
    }
    const type = readU16(tiff, entryOffset + 2, littleEndian);
    const count = readU32(tiff, entryOffset + 4, littleEndian);
    if (type !== 2 || count === null) {
      continue;
    }

    let valueBytes: Uint8Array | null = null;
    if (count <= 4) {
      valueBytes = tiff.subarray(entryOffset + 8, entryOffset + 8 + count);
    } else {
      const valueOffset = readU32(tiff, entryOffset + 8, littleEndian);
      if (valueOffset === null || valueOffset > tiff.byteLength) {
        skip(state, "malformed Exif value offset");
        continue;
      }
      if (count > FIELD_LIMIT) {
        addOversizedField(state);
        continue;
      }
      if (!canRead(tiff, valueOffset, count)) {
        skip(state, "truncated Exif value");
        continue;
      }
      valueBytes = tiff.subarray(valueOffset, valueOffset + count);
    }
    if (tag === 0x010e) {
      if (valueBytes !== null) {
        let end = valueBytes.byteLength;
        while (end > 0 && valueBytes[end - 1] === 0) {
          end -= 1;
        }
        const trimmedDesc = valueBytes.subarray(0, end);
        if (trimmedDesc.byteLength > 0 && looksLikeMidjourneyDescription(trimmedDesc)) {
          addRedactedPresence(state, source, "Description:midjourney-job", trimmedDesc.byteLength);
        }
      }
      continue;
    }
    const field: "Software" | "DateTime" = tag === 0x0131 ? "Software" : "DateTime";
    const trimmed = valueBytes === null ? null : trimAscii(valueBytes);
    if (trimmed !== null) {
      addField(state, source, field, trimmed);
    }
  }
  if (exifSubIfdOffset !== null) {
    inspectExifSubIfd(state, source, tiff, exifSubIfdOffset, littleEndian);
  }
  if (entryCount > availableEntries) {
    skip(state, "truncated Exif IFD");
  }
}

function parseJpegExif(state: ParseState, data: Uint8Array): void {
  if (data.byteLength < 14 || !startsWith(data, [0x45, 0x78, 0x69, 0x66, 0, 0])) {
    skip(state, "malformed Exif segment");
    return;
  }
  parseTiff(state, "jpeg-exif", data.subarray(6));
}

type XmpStartTag = {
  name: string;
  attributes: Map<string, string>;
  selfClosing: boolean;
  end: number;
};

type XmpScope = {
  name: string;
  xmpNamespace: boolean;
  rdfNamespace: boolean;
  iptcExtPrefixes: Set<string>;
  isRdfRoot: boolean;
  isXmpMetaRoot: boolean;
  isMainDescription: boolean;
};

type XmpExtractedField = {
  field: "xmp:CreatorTool" | "iptcExt:DigitalSourceType";
  value: string;
};

type XmpScanResult = { fields?: XmpExtractedField[]; error?: string; limit?: string };

function isXmpNameStartCharacter(value: string): boolean {
  const code = value.charCodeAt(0);
  return value === "_" || (code >= 0x41 && code <= 0x5a) || (code >= 0x61 && code <= 0x7a);
}

function isXmpNameCharacter(value: string): boolean {
  const code = value.charCodeAt(0);
  return (
    isXmpNameStartCharacter(value) ||
    (code >= 0x30 && code <= 0x39) ||
    value === "." ||
    value === "-"
  );
}

function isXmpWhitespace(value: string): boolean {
  return value === " " || value === "\t" || value === "\r" || value === "\n";
}

function parseXmpName(
  value: string,
  start: number,
  end: number,
): { name: string; end: number } | null {
  if (start >= end || !isXmpNameStartCharacter(value[start]!)) return null;
  let cursor = start + 1;
  while (cursor < end && isXmpNameCharacter(value[cursor]!)) cursor += 1;
  if (value[cursor] !== ":") {
    return { name: value.slice(start, cursor), end: cursor };
  }

  cursor += 1;
  const localStart = cursor;
  if (localStart >= end || !isXmpNameStartCharacter(value[localStart]!)) return null;
  cursor += 1;
  while (cursor < end && isXmpNameCharacter(value[cursor]!)) cursor += 1;
  if (value[cursor] === ":") return null;
  return { name: value.slice(start, cursor), end: cursor };
}

function skipXmpWhitespace(value: string, start: number, end: number): number {
  let cursor = start;
  while (cursor < end && isXmpWhitespace(value[cursor]!)) cursor += 1;
  return cursor;
}

function findXmpTagEnd(value: string, start: number): number {
  let quote: string | null = null;
  for (let cursor = start + 1; cursor < value.length; cursor += 1) {
    const character = value[cursor]!;
    if (quote !== null) {
      if (character === quote) quote = null;
    } else if (character === '"' || character === "'") {
      quote = character;
    } else if (character === ">") {
      return cursor;
    }
  }
  return -1;
}

function parseXmpStartTag(value: string, start: number): XmpStartTag | null {
  const end = findXmpTagEnd(value, start);
  if (end < 0) return null;
  const parsedName = parseXmpName(value, start + 1, end);
  if (!parsedName) return null;
  let cursor = parsedName.end;
  const name = parsedName.name;
  if (cursor < end && value[cursor] !== "/" && !isXmpWhitespace(value[cursor]!)) {
    return null;
  }
  const attributes = new Map<string, string>();
  let selfClosing = false;

  while (cursor < end) {
    const attributeSeparator = cursor;
    cursor = skipXmpWhitespace(value, cursor, end);
    if (cursor === end) break;
    if (value[cursor] === "/") {
      if (cursor !== end - 1) return null;
      selfClosing = true;
      cursor += 1;
      break;
    }
    if (cursor === attributeSeparator) return null;

    const parsedAttribute = parseXmpName(value, cursor, end);
    if (!parsedAttribute) return null;
    cursor = parsedAttribute.end;
    const attributeName = parsedAttribute.name;
    if (attributes.has(attributeName)) return null;
    cursor = skipXmpWhitespace(value, cursor, end);
    if (value[cursor] !== "=") return null;
    cursor = skipXmpWhitespace(value, cursor + 1, end);
    const quote = value[cursor];
    if (quote !== '"' && quote !== "'") return null;
    const attributeValueStart = cursor + 1;
    const attributeValueEnd = value.indexOf(quote, attributeValueStart);
    if (attributeValueEnd < 0 || attributeValueEnd > end) return null;
    const attributeValue = value.slice(attributeValueStart, attributeValueEnd);
    if (attributeValue.includes("<")) return null;
    attributes.set(attributeName, attributeValue);
    cursor = attributeValueEnd + 1;
    if (cursor < end && value[cursor] !== "/" && !isXmpWhitespace(value[cursor]!)) {
      return null;
    }
  }

  return { name, attributes, selfClosing, end: end + 1 };
}

function parseXmpEndTag(value: string, start: number): { name: string; end: number } | null {
  const end = findXmpTagEnd(value, start);
  if (end < 0) return null;
  const parsedName = parseXmpName(value, start + 2, end);
  if (!parsedName) return null;
  const name = parsedName.name;
  const cursor = skipXmpWhitespace(value, parsedName.end, end);
  return cursor === end ? { name, end: end + 1 } : null;
}

function scopedNamespace(
  parent: XmpScope | undefined,
  attributes: Map<string, string>,
  attributeName: string,
  expected: string,
): boolean {
  const declaration = attributes.get(attributeName);
  if (declaration !== undefined) return declaration === expected;
  return attributeName === "xmlns:xmp"
    ? (parent?.xmpNamespace ?? false)
    : (parent?.rdfNamespace ?? false);
}

function scopedIptcExtPrefixes(
  parent: XmpScope | undefined,
  attributes: Map<string, string>,
): Set<string> {
  const prefixes = new Set(parent?.iptcExtPrefixes ?? []);
  for (const [attr, uri] of attributes.entries()) {
    if (!attr.startsWith("xmlns:")) continue;
    const prefix = attr.slice(6);
    if (uri === IPTC_EXT_NAMESPACE) {
      prefixes.add(prefix);
    } else {
      prefixes.delete(prefix);
    }
  }
  return prefixes;
}

function isIptcDigitalSourceTypeName(name: string, prefixes: Set<string>): boolean {
  const colon = name.indexOf(":");
  if (colon <= 0) return false;
  const prefix = name.slice(0, colon);
  const local = name.slice(colon + 1);
  return local === "DigitalSourceType" && prefixes.has(prefix);
}

function scanXmpMetadata(packet: string): XmpScanResult {
  const scopes: XmpScope[] = [];
  let cursor = 0;
  let elementCount = 0;
  let rootSeen = false;
  let rootClosed = false;
  let foundCreatorTool = false;
  let foundDigitalSourceType = false;
  const fields: XmpExtractedField[] = [];
  let partialReason: string | undefined;

  while (cursor < packet.length) {
    const tagStart = packet.indexOf("<", cursor);
    const textEnd = tagStart < 0 ? packet.length : tagStart;
    if (scopes.length === 0) {
      for (let index = cursor; index < textEnd; index += 1) {
        if (!isXmpWhitespace(packet[index]!)) {
          return { error: "malformed XMP text outside root" };
        }
      }
    }
    if (tagStart < 0) break;
    if (packet.startsWith("<!--", tagStart)) {
      const commentEnd = packet.indexOf("-->", tagStart + 4);
      if (commentEnd < 0) return { error: "malformed XMP comment" };
      cursor = commentEnd + 3;
      continue;
    }
    if (packet.startsWith("<![CDATA[", tagStart)) {
      if (scopes.length === 0) return { error: "malformed XMP CDATA" };
      const cdataEnd = packet.indexOf("]]>", tagStart + 9);
      if (cdataEnd < 0) return { error: "malformed XMP CDATA" };
      cursor = cdataEnd + 3;
      continue;
    }
    if (packet.startsWith("<?", tagStart)) {
      const instructionEnd = packet.indexOf("?>", tagStart + 2);
      if (instructionEnd < 0) return { error: "malformed XMP processing instruction" };
      cursor = instructionEnd + 2;
      continue;
    }
    if (packet.startsWith("<!", tagStart)) {
      return { error: "unsupported XMP declaration" };
    }
    if (packet.startsWith("</", tagStart)) {
      const endTag = parseXmpEndTag(packet, tagStart);
      const scope = scopes.pop();
      if (!endTag || !scope || scope.name !== endTag.name) {
        return { error: "malformed XMP element" };
      }
      if (scopes.length === 0) rootClosed = true;
      cursor = endTag.end;
      continue;
    }

    const startTag = parseXmpStartTag(packet, tagStart);
    if (!startTag) return { error: "malformed XMP element" };
    if (scopes.length === 0 && rootClosed) {
      return { error: "malformed XMP multiple roots" };
    }
    if (elementCount >= XMP_ELEMENT_LIMIT) {
      return { limit: "XMP element limit reached" };
    }
    if (scopes.length >= XMP_DEPTH_LIMIT) {
      return { limit: "XMP depth limit reached" };
    }
    elementCount += 1;
    const parent = scopes[scopes.length - 1];
    const isXmpMetaRoot =
      startTag.name === "x:xmpmeta" &&
      scopes.length === 0 &&
      startTag.attributes.get("xmlns:x") === XMP_META_NAMESPACE;
    const isRdfRoot =
      startTag.name === "rdf:RDF" &&
      scopedNamespace(parent, startTag.attributes, "xmlns:rdf", RDF_NAMESPACE) &&
      (scopes.length === 0 || (scopes.length === 1 && parent?.isXmpMetaRoot === true));
    const isDescription =
      startTag.name === "rdf:Description" &&
      scopedNamespace(parent, startTag.attributes, "xmlns:rdf", RDF_NAMESPACE);
    const about = startTag.attributes.get("rdf:about");
    const hasResourceIdentity =
      (about !== undefined && about !== "") ||
      startTag.attributes.has("rdf:nodeID") ||
      startTag.attributes.has("rdf:ID");
    const iptcExtPrefixes = scopedIptcExtPrefixes(parent, startTag.attributes);
    const scope: XmpScope = {
      name: startTag.name,
      xmpNamespace: scopedNamespace(parent, startTag.attributes, "xmlns:xmp", XMP_NAMESPACE),
      rdfNamespace: scopedNamespace(parent, startTag.attributes, "xmlns:rdf", RDF_NAMESPACE),
      iptcExtPrefixes,
      isRdfRoot,
      isXmpMetaRoot,
      isMainDescription: isDescription && parent?.isRdfRoot === true && !hasResourceIdentity,
    };

    if (isDescription && hasResourceIdentity) {
      partialReason ??= "XMP resource scope not established";
    }

    if (
      scope.isMainDescription &&
      scope.xmpNamespace &&
      startTag.attributes.has("xmp:CreatorTool")
    ) {
      const attributeValue = startTag.attributes.get("xmp:CreatorTool")!;
      if (attributeValue.includes("&")) {
        return { error: "unsupported XMP entity reference" };
      }
      if (!foundCreatorTool) {
        foundCreatorTool = true;
        fields.push({ field: "xmp:CreatorTool", value: attributeValue });
      }
    }

    if (scope.isMainDescription && scope.iptcExtPrefixes.size > 0) {
      for (const [attrName, attrValue] of startTag.attributes.entries()) {
        if (!isIptcDigitalSourceTypeName(attrName, scope.iptcExtPrefixes)) continue;
        if (attrValue.includes("&")) {
          return { error: "unsupported XMP entity reference" };
        }
        if (!foundDigitalSourceType && attrValue.trim().length > 0) {
          foundDigitalSourceType = true;
          fields.push({ field: "iptcExt:DigitalSourceType", value: attrValue.trim() });
        }
      }
    }

    if (
      scope.name === "xmp:CreatorTool" &&
      scope.xmpNamespace &&
      parent?.isMainDescription === true
    ) {
      const unsupportedAttribute = [...startTag.attributes.keys()].some(
        (name) => name !== "xmlns:xmp" && name !== "xml:lang",
      );
      if (startTag.selfClosing || unsupportedAttribute) {
        return { error: "unsupported XMP CreatorTool element" };
      }
      const contentStart = startTag.end;
      const contentEnd = packet.indexOf("<", contentStart);
      if (contentEnd < 0) return { error: "malformed XMP CreatorTool field" };
      const endTag = parseXmpEndTag(packet, contentEnd);
      if (!endTag || endTag.name !== "xmp:CreatorTool") {
        return { error: "malformed XMP CreatorTool field" };
      }
      const content = packet.slice(contentStart, contentEnd);
      if (content.includes("&")) return { error: "unsupported XMP entity reference" };
      if (!foundCreatorTool) {
        foundCreatorTool = true;
        fields.push({ field: "xmp:CreatorTool", value: content });
      }
      cursor = endTag.end;
      continue;
    }

    if (
      parent?.isMainDescription === true &&
      isIptcDigitalSourceTypeName(scope.name, scope.iptcExtPrefixes)
    ) {
      if (startTag.selfClosing) {
        const resource = startTag.attributes.get("rdf:resource");
        if (resource && !resource.includes("&") && !foundDigitalSourceType) {
          foundDigitalSourceType = true;
          fields.push({ field: "iptcExt:DigitalSourceType", value: resource.trim() });
        }
        cursor = startTag.end;
        continue;
      }
      const contentStart = startTag.end;
      const contentEnd = packet.indexOf("<", contentStart);
      if (contentEnd < 0) return { error: "malformed XMP DigitalSourceType field" };
      const endTag = parseXmpEndTag(packet, contentEnd);
      if (!endTag || endTag.name !== scope.name) {
        return { error: "malformed XMP DigitalSourceType field" };
      }
      const content = packet.slice(contentStart, contentEnd).trim();
      if (content.includes("&")) return { error: "unsupported XMP entity reference" };
      if (!foundDigitalSourceType && content.length > 0) {
        foundDigitalSourceType = true;
        fields.push({ field: "iptcExt:DigitalSourceType", value: content });
      }
      cursor = endTag.end;
      continue;
    }

    if (!startTag.selfClosing) scopes.push(scope);
    if (scopes.length === 0) {
      rootSeen = true;
      rootClosed = true;
    } else if (!rootSeen) {
      rootSeen = true;
    }
    cursor = startTag.end;
  }

  if (scopes.length > 0) return { error: "malformed XMP element" };
  if (!rootSeen) return { error: "malformed XMP root" };
  return fields.length > 0
    ? { fields, limit: partialReason }
    : partialReason
      ? { limit: partialReason }
      : {};
}

function extractXmpMetadata(
  state: ParseState,
  source: "jpeg-xmp" | "png-xmp" | "webp-xmp" | "avif-xmp",
  packet: Uint8Array,
): void {
  if (!accountMetadataPacket(state, packet.byteLength)) {
    return;
  }
  const result = scanXmpMetadata(textDecoder.decode(packet));
  if (result.fields && result.fields.length > 0) {
    for (const extracted of result.fields) {
      if (state.entries.length >= ENTRY_LIMIT) {
        addLimit(state, "entry limit reached");
        break;
      }
      const valueBytes = textEncoder.encode(extracted.value);
      state.entries.push({
        source,
        field: extracted.field,
        value: truncate(textDecoder.decode(valueBytes)),
        bytes: valueBytes.byteLength,
      });
    }
  } else if (result.error) {
    skip(state, result.error);
  }
  if (result.limit) {
    addLimit(state, result.limit);
  }
}

function parseIptcIimDatasets(state: ParseState, block: Uint8Array): void {
  if (!accountMetadataPacket(state, block.byteLength)) {
    return;
  }
  let cursor = 0;
  let datasets = 0;
  while (cursor < block.byteLength && datasets < 512) {
    if (block[cursor] !== 0x1c) break;
    if (!canRead(block, cursor, 5)) {
      skip(state, "truncated IPTC IIM dataset");
      return;
    }
    datasets += 1;
    const recordNumber = block[cursor + 1]!;
    const datasetNumber = block[cursor + 2]!;
    const sizeField = readU16(block, cursor + 3, false);
    if (sizeField === null) {
      skip(state, "truncated IPTC IIM dataset");
      return;
    }
    cursor += 5;

    let dataLen: number;
    if ((sizeField & 0x8000) === 0) {
      dataLen = sizeField;
    } else {
      const extLenBytes = sizeField & 0x7fff;
      if (extLenBytes === 0 || extLenBytes > 4 || !canRead(block, cursor, extLenBytes)) {
        skip(state, "malformed IPTC IIM extended dataset");
        return;
      }
      const parsedLen = readUintBE(block, cursor, extLenBytes);
      if (parsedLen === null) {
        skip(state, "malformed IPTC IIM extended dataset");
        return;
      }
      dataLen = parsedLen;
      cursor += extLenBytes;
    }

    if (dataLen > FIELD_LIMIT) {
      addOversizedField(state);
      return;
    }
    if (!canRead(block, cursor, dataLen)) {
      skip(state, "truncated IPTC IIM dataset");
      return;
    }

    const payload = block.subarray(cursor, cursor + dataLen);
    cursor += dataLen;

    if (recordNumber === 2 && (datasetNumber === 110 || datasetNumber === 115)) {
      const field = datasetNumber === 110 ? "iptc:Credit" : "iptc:Source";
      let end = payload.byteLength;
      while (end > 0 && payload[end - 1] === 0) {
        end -= 1;
      }
      const decoded = textDecoder.decode(payload.subarray(0, end)).trim();
      if (decoded.length === 0) continue;
      if (state.entries.length >= ENTRY_LIMIT) {
        addLimit(state, "entry limit reached");
        return;
      }
      const encoded = textEncoder.encode(decoded);
      state.entries.push({
        source: "jpeg-iptc",
        field,
        value: truncate(decoded),
        bytes: encoded.byteLength,
      });
    }
  }
}

function parseJpegApp13Photoshop(state: ParseState, data: Uint8Array): void {
  let cursor = 0;
  let blocks = 0;
  while (cursor + 4 <= data.byteLength && blocks < 256) {
    if (!startsWith(data.subarray(cursor), EIGHT_BIM_SIGNATURE)) {
      break;
    }
    blocks += 1;
    if (!canRead(data, cursor, 8)) {
      skip(state, "truncated JPEG APP13 resource block");
      return;
    }
    const resourceId = readU16(data, cursor + 4, false);
    if (resourceId === null) {
      skip(state, "truncated JPEG APP13 resource block");
      return;
    }
    const nameLen = data[cursor + 6]!;
    const nameFieldLen = (nameLen + 2) & ~1;
    const sizeOffset = cursor + 6 + nameFieldLen;
    const resourceSize = readU32(data, sizeOffset, false);
    if (resourceSize === null) {
      skip(state, "truncated JPEG APP13 resource block");
      return;
    }
    const dataOffset = sizeOffset + 4;
    if (resourceSize > FIELD_LIMIT) {
      addOversizedField(state);
      return;
    }
    if (!canRead(data, dataOffset, resourceSize)) {
      skip(state, "truncated JPEG APP13 resource block");
      return;
    }
    if (resourceId === 0x0404) {
      parseIptcIimDatasets(state, data.subarray(dataOffset, dataOffset + resourceSize));
    }
    cursor = dataOffset + resourceSize + (resourceSize & 1);
  }
}

function parseJpeg(data: Uint8Array, state: ParseState): MetadataReport {
  let offset = 2;
  let segments = 0;
  while (offset < data.byteLength) {
    if (segments >= CONTAINER_ITEM_LIMIT) {
      addLimit(state, "metadata segment limit reached");
      return report(state);
    }
    segments += 1;
    if (data[offset] !== 0xff) {
      skip(state, "malformed JPEG marker");
      return report(state);
    }
    while (offset < data.byteLength && data[offset] === 0xff) {
      offset += 1;
    }
    if (offset >= data.byteLength) {
      skip(state, "truncated JPEG marker");
      return report(state);
    }
    const marker = data[offset]!;
    offset += 1;
    if (marker === 0x00) {
      skip(state, "malformed JPEG marker");
      return report(state);
    }
    if (marker === 0xd9) {
      return report(state);
    }
    if (marker === 0xda) {
      if (!canRead(data, offset, 2)) {
        skip(state, "truncated JPEG segment");
      }
      return report(state);
    }
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      continue;
    }
    const segmentLength = readU16(data, offset, false);
    if (segmentLength === null || segmentLength < 2 || !canRead(data, offset, segmentLength)) {
      skip(state, "truncated JPEG segment");
      return report(state);
    }
    const segment = data.subarray(offset + 2, offset + segmentLength);
    if (marker === 0xe1) {
      if (startsWith(segment, [0x45, 0x78, 0x69, 0x66, 0, 0])) {
        parseJpegExif(state, segment);
      } else if (
        startsWith(
          segment,
          [
            0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x73, 0x2e, 0x61, 0x64, 0x6f, 0x62,
            0x65, 0x2e, 0x63, 0x6f, 0x6d, 0x2f, 0x78, 0x61, 0x70, 0x2f, 0x31, 0x2e, 0x30, 0x2f, 0,
          ],
        )
      ) {
        extractXmpMetadata(state, "jpeg-xmp", segment.subarray(29));
      }
    } else if (marker === 0xed && startsWith(segment, PHOTOSHOP_3_HEADER)) {
      parseJpegApp13Photoshop(state, segment.subarray(PHOTOSHOP_3_HEADER.length));
    }
    offset += segmentLength;
  }
  skip(state, "truncated JPEG marker");
  return report(state);
}

async function parseWebp(data: Uint8Array, state: ParseState): Promise<MetadataReport> {
  const riffSize = readU32(data, 4, true);
  if (riffSize === null || riffSize < 4 || riffSize > data.byteLength - 8) {
    skip(state, "truncated WebP RIFF");
    return report(state);
  }
  const riffEnd = 8 + riffSize;
  let offset = 12;
  let chunks = 0;
  while (offset < riffEnd) {
    if (chunks >= CONTAINER_ITEM_LIMIT) {
      addLimit(state, "metadata chunk limit reached");
      return report(state);
    }
    chunks += 1;
    if (offset > riffEnd - 8) {
      skip(state, "truncated WebP chunk");
      return report(state);
    }
    const chunkLength = readU32(data, offset + 4, true);
    if (chunkLength === null || chunkLength > riffEnd - offset - 8) {
      skip(state, "truncated WebP chunk");
      return report(state);
    }
    const chunkEnd = offset + 8 + chunkLength;
    const chunkType = textDecoder.decode(data.subarray(offset, offset + 4));
    if (chunkType === "EXIF") {
      parseTiff(state, "webp-exif", data.subarray(offset + 8, chunkEnd));
    } else if (chunkType === "XMP ") {
      extractXmpMetadata(state, "webp-xmp", data.subarray(offset + 8, chunkEnd));
    }
    const nextOffset = chunkEnd + (chunkLength % 2);
    if (nextOffset > riffEnd) {
      skip(state, "truncated WebP chunk padding");
      return report(state);
    }
    offset = nextOffset;
  }
  return report(state);
}

function readBmffBoxBounds(
  data: Uint8Array,
  offset: number,
  limit: number,
): { type: string; dataStart: number; end: number } | null {
  if (!canRead(data, offset, 8)) return null;
  const size32 = readU32(data, offset, false);
  if (size32 === null) return null;
  const type = textDecoder.decode(data.subarray(offset + 4, offset + 8));
  if (size32 === 0) return { type, dataStart: offset + 8, end: limit };
  if (size32 === 1) {
    if (!canRead(data, offset, 16)) return null;
    const size64 = readUintBE(data, offset + 8, 8);
    if (size64 === null || size64 < 16 || offset + size64 > limit) return null;
    return { type, dataStart: offset + 16, end: offset + size64 };
  }
  if (size32 < 8 || offset + size32 > limit) return null;
  return { type, dataStart: offset + 8, end: offset + size32 };
}

function parseAvif(data: Uint8Array, state: ParseState): MetadataReport {
  const itemKinds = new Map<number, "exif" | "xmp">();
  const itemLocations = new Map<number, { offset: number; length: number }>();

  let cursor = 0;
  let boxes = 0;
  while (cursor < data.byteLength && boxes < 512) {
    const box = readBmffBoxBounds(data, cursor, data.byteLength);
    if (!box) break;
    boxes += 1;
    if (box.type === "meta" && box.dataStart + 4 <= box.end) {
      let inner = box.dataStart + 4;
      let innerBoxes = 0;
      while (inner < box.end && innerBoxes < 256) {
        const child = readBmffBoxBounds(data, inner, box.end);
        if (!child) break;
        innerBoxes += 1;

        if (child.type === "iinf" && child.dataStart + 6 <= child.end) {
          const version = data[child.dataStart]!;
          const countOffset = child.dataStart + 4;
          const entryCount =
            version === 0 ? readU16(data, countOffset, false) : readU32(data, countOffset, false);
          let infeCursor = countOffset + (version === 0 ? 2 : 4);
          const maxEntries = Math.min(entryCount ?? 0, 256);
          for (let i = 0; i < maxEntries && infeCursor < child.end; i += 1) {
            const infe = readBmffBoxBounds(data, infeCursor, child.end);
            if (!infe) break;
            infeCursor = infe.end;
            if (infe.type !== "infe" || infe.dataStart + 8 > infe.end) continue;
            const infeVersion = data[infe.dataStart]!;
            if (infeVersion !== 2 && infeVersion !== 3) continue;
            const idSize = infeVersion === 2 ? 2 : 4;
            const itemId = readUintBE(data, infe.dataStart + 4, idSize);
            const typeOffset = infe.dataStart + 4 + idSize + 2;
            if (itemId === null || typeOffset + 4 > infe.end) continue;
            const itemType = textDecoder.decode(data.subarray(typeOffset, typeOffset + 4));
            if (itemType === "Exif") {
              itemKinds.set(itemId, "exif");
            } else if (itemType === "mime") {
              const nameEnd = findByte(data, 0, typeOffset + 4);
              if (nameEnd >= 0 && nameEnd + 1 < infe.end) {
                const mimeEnd = findByte(data, 0, nameEnd + 1);
                const mimeSlice = data.subarray(
                  nameEnd + 1,
                  mimeEnd >= 0 && mimeEnd < infe.end ? mimeEnd : infe.end,
                );
                const mime = textDecoder.decode(mimeSlice).toLowerCase();
                if (mime === "application/rdf+xml") {
                  itemKinds.set(itemId, "xmp");
                }
              }
            }
          }
        } else if (child.type === "iloc" && child.dataStart + 8 <= child.end) {
          const version = data[child.dataStart]!;
          if (version <= 2) {
            const sizes0 = data[child.dataStart + 4]!;
            const sizes1 = data[child.dataStart + 5]!;
            const offsetSize = (sizes0 >> 4) & 0x0f;
            const lengthSize = sizes0 & 0x0f;
            const baseOffsetSize = (sizes1 >> 4) & 0x0f;
            const indexSize = version === 1 || version === 2 ? sizes1 & 0x0f : 0;
            const countOffset = child.dataStart + 6;
            const itemCount =
              version < 2 ? readU16(data, countOffset, false) : readU32(data, countOffset, false);
            let pos = countOffset + (version < 2 ? 2 : 4);
            const maxItems = Math.min(itemCount ?? 0, 256);
            for (let i = 0; i < maxItems && pos < child.end; i += 1) {
              const idSize = version < 2 ? 2 : 4;
              const itemId = readUintBE(data, pos, idSize);
              if (itemId === null) break;
              pos += idSize;
              let constructionMethod = 0;
              if (version === 1 || version === 2) {
                if (pos + 2 > child.end) break;
                constructionMethod = data[pos + 1]! & 0x0f;
                pos += 2;
              }
              if (pos + 2 > child.end) break;
              pos += 2; // data_reference_index
              const baseOffset = readUintBE(data, pos, baseOffsetSize);
              if (baseOffset === null) break;
              pos += baseOffsetSize;
              const extentCount = readU16(data, pos, false);
              if (extentCount === null) break;
              pos += 2;
              let singleStart: number | null = null;
              let singleLength: number | null = null;
              for (let e = 0; e < extentCount; e += 1) {
                if (indexSize > 0) pos += indexSize;
                const extOffset = readUintBE(data, pos, offsetSize);
                if (extOffset === null) {
                  pos = child.end;
                  break;
                }
                pos += offsetSize;
                const extLength = readUintBE(data, pos, lengthSize);
                if (extLength === null) {
                  pos = child.end;
                  break;
                }
                pos += lengthSize;
                if (e === 0 && extentCount === 1 && constructionMethod === 0) {
                  singleStart = baseOffset + extOffset;
                  singleLength = extLength;
                }
              }
              if (singleStart !== null && singleLength !== null && singleLength > 0) {
                itemLocations.set(itemId, { offset: singleStart, length: singleLength });
              }
            }
          }
        }
        inner = child.end;
      }
    }
    cursor = box.end;
  }

  for (const [itemId, kind] of itemKinds.entries()) {
    const loc = itemLocations.get(itemId);
    if (!loc || loc.length > FIELD_LIMIT || !canRead(data, loc.offset, loc.length)) continue;
    const slice = data.subarray(loc.offset, loc.offset + loc.length);
    if (kind === "exif" && slice.byteLength >= 12) {
      const tiffOffset = readU32(slice, 0, false);
      if (tiffOffset !== null && 4 + tiffOffset < slice.byteLength) {
        parseTiff(state, "avif-exif", slice.subarray(4 + tiffOffset));
      }
    } else if (kind === "xmp") {
      extractXmpMetadata(state, "avif-xmp", slice);
    }
  }

  return report(state);
}

export async function parseMetadata(bytes: ArrayBuffer): Promise<MetadataReport> {
  const state = createState();
  try {
    const data = new Uint8Array(bytes);
    if (isPng(data)) {
      return await parsePng(data, state);
    }
    if (isJpeg(data)) {
      return parseJpeg(data, state);
    }
    if (isWebp(data)) {
      return await parseWebp(data, state);
    }
    if (isAvif(data)) {
      return parseAvif(data, state);
    }
    return { entries: [], limitsHit: [], skippedReason: "unsupported container" };
  } catch {
    skip(state, "malformed input");
    return report(state);
  }
}
