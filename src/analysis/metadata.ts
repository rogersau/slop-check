export type MetadataSource = "jpeg-exif" | "jpeg-xmp" | "png-text" | "webp-xmp";

export type MetadataEntry = {
  source: MetadataSource;
  /** The exact container field name, e.g. "Software", "xmp:CreatorTool", "parameters". */
  field: string;
  /** Bounded value for tool-name fields; always null for prompt-bearing fields. */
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
const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

type ParseState = {
  entries: MetadataEntry[];
  limitsHit: string[];
  skippedReason: string | null;
  cumulativeBytes: number;
};

type FieldKind = "tool" | "redacted" | null;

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
  if (localName === "software" || localName === "creatortool" || localName === "generator") {
    return "tool";
  }
  if (
    localName === "parameters" ||
    localName === "workflow" ||
    localName === "prompt" ||
    localName === "comment" ||
    localName === "description"
  ) {
    return "redacted";
  }
  return null;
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

  const value = kind === "tool" ? truncate(textDecoder.decode(valueBytes)) : null;
  state.entries.push({ source, field, value, bytes: valueBytes.byteLength });
  state.cumulativeBytes += valueBytes.byteLength;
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
  if (keyword === null || data[separator + 1] !== 0) {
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
  const languageEnd = findByte(data, 0, cursor);
  if (languageEnd < 0) {
    skip(state, "malformed PNG iTXt chunk");
    return;
  }
  cursor = languageEnd + 1;
  const translatedEnd = findByte(data, 0, cursor);
  if (translatedEnd < 0) {
    skip(state, "malformed PNG iTXt chunk");
    return;
  }
  cursor = translatedEnd + 1;
  if (
    keyword === null ||
    (compressionFlag !== 0 && compressionFlag !== 1) ||
    compressionMethod !== 0
  ) {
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
  while (offset < data.byteLength) {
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

function parseExif(state: ParseState, data: Uint8Array): void {
  if (data.byteLength < 14 || !startsWith(data, [0x45, 0x78, 0x69, 0x66, 0, 0])) {
    skip(state, "malformed Exif segment");
    return;
  }
  const tiff = data.subarray(6);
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
  for (let index = 0; index < entriesToRead; index += 1) {
    const entryOffset = entriesStart + index * 12;
    const tag = readU16(tiff, entryOffset, littleEndian);
    if (tag !== 0x0131) {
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
      if (valueOffset === null || !canRead(tiff, valueOffset, Math.min(count, tiff.byteLength))) {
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
    const trimmed = valueBytes === null ? null : trimAscii(valueBytes);
    if (trimmed !== null) {
      addField(state, "jpeg-exif", "Software", trimmed);
    }
  }
  if (entryCount > availableEntries) {
    skip(state, "truncated Exif IFD");
  }
}

function extractXmpCreatorTool(
  state: ParseState,
  source: "jpeg-xmp" | "webp-xmp",
  packet: Uint8Array,
): void {
  const xmp = textDecoder.decode(packet);
  const match = /<xmp:CreatorTool(?:\s[^>]*)?>([\s\S]*?)<\/xmp:CreatorTool\s*>/i.exec(xmp);
  if (match?.[1] !== undefined) {
    addField(state, source, "xmp:CreatorTool", textEncoder.encode(match[1]));
  }
}

function parseJpeg(data: Uint8Array, state: ParseState): MetadataReport {
  let offset = 2;
  while (offset < data.byteLength) {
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
        parseExif(state, segment);
      } else if (
        startsWith(
          segment,
          [
            0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x6e, 0x73, 0x2e, 0x61, 0x64, 0x6f, 0x62,
            0x65, 0x2e, 0x63, 0x6f, 0x6d, 0x2f, 0x78, 0x61, 0x70, 0x2f, 0x31, 0x2e, 0x30, 0x2f, 0,
          ],
        )
      ) {
        extractXmpCreatorTool(state, "jpeg-xmp", segment.subarray(29));
      }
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
  while (offset < riffEnd) {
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
    if (chunkType === "XMP ") {
      extractXmpCreatorTool(state, "webp-xmp", data.subarray(offset + 8, chunkEnd));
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
    return { entries: [], limitsHit: [], skippedReason: "unsupported container" };
  } catch {
    skip(state, "malformed input");
    return report(state);
  }
}
