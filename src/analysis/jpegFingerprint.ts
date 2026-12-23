export type JpegSubsampling = "4:4:4" | "4:2:2" | "4:2:0" | "grayscale" | "unknown";

export type JpegEncoderHint =
  | "software-libjpeg-pillow"
  | "hardware-camera-custom"
  | "recompressed-low-quality"
  | "unknown";

export type JpegFingerprint = {
  estimatedQuality: number | null;
  subsampling: JpegSubsampling;
  progressive: boolean;
  dqtTableCount: number;
  matchesStandardAnnexK: boolean;
  encoderHint: JpegEncoderHint;
  doubleCompressionSuspected: boolean;
  notes: string[];
};

/** Standard ITU-T T.81 (ISO/IEC 10918-1) Annex K.1 luminance quantization table (natural 8x8 order). */
export const ANNEX_K_LUMINANCE: readonly number[] = [
  16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
  14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
  92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/** Standard ITU-T T.81 (ISO/IEC 10918-1) Annex K.2 chrominance quantization table (natural 8x8 order). */
export const ANNEX_K_CHROMINANCE: readonly number[] = [
  17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
  47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
  99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/** Maps JPEG zigzag scan index k (0..63) to natural row-major 8x8 index r*8 + c. */
export const JPEG_ZIGZAG_TO_NATURAL: readonly number[] = [
  0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
  13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
  45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

type ParsedDqtTable = {
  id: number;
  precision: 8 | 16;
  /** Natural 8x8 row-major quantization step values. */
  values: Uint16Array;
};

type SofInfo = {
  progressive: boolean;
  subsampling: JpegSubsampling;
  lumaTableId: number | null;
  chromaTableId: number | null;
};

const SOF_MARKERS = new Set([
  0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf,
]);
const PROGRESSIVE_SOF_MARKERS = new Set([0xc2, 0xc6, 0xca, 0xce]);
const textDecoder = new TextDecoder();

/** Standard IJG libjpeg quality scaling factor (1..100). */
export function ijgScaleFactor(quality: number): number {
  const q = Math.max(1, Math.min(100, Math.round(quality)));
  return q < 50 ? Math.floor(5000 / q) : 200 - q * 2;
}

/** Builds a standard IJG/Annex-K quantization table in natural 8x8 order for a given quality (1..100). */
export function buildStandardQuantTable(
  kind: "luminance" | "chrominance",
  quality: number,
  forceBaseline = true,
): Uint16Array {
  const base = kind === "luminance" ? ANNEX_K_LUMINANCE : ANNEX_K_CHROMINANCE;
  const scale = ijgScaleFactor(quality);
  const maxVal = forceBaseline ? 255 : 32767;
  const out = new Uint16Array(64);
  for (let i = 0; i < 64; i += 1) {
    let val = Math.floor((base[i]! * scale + 50) / 100);
    if (val < 1) val = 1;
    if (val > maxVal) val = maxVal;
    out[i] = val;
  }
  return out;
}

function canRead(data: Uint8Array, offset: number, size: number): boolean {
  return (
    Number.isSafeInteger(offset) && offset >= 0 && size >= 0 && offset <= data.byteLength - size
  );
}

function readU16BE(data: Uint8Array, offset: number): number | null {
  if (!canRead(data, offset, 2)) return null;
  return (data[offset]! << 8) | data[offset + 1]!;
}

function compareTables(
  actual: Uint16Array,
  reference: Uint16Array,
): { meanAbsDiff: number; maxAbsDiff: number } {
  let sumDiff = 0;
  let maxDiff = 0;
  for (let i = 0; i < 64; i += 1) {
    const diff = Math.abs(actual[i]! - reference[i]!);
    sumDiff += diff;
    if (diff > maxDiff) maxDiff = diff;
  }
  return { meanAbsDiff: sumDiff / 64, maxAbsDiff: maxDiff };
}

function bestAnnexKMatch(
  table: ParsedDqtTable,
  kind: "luminance" | "chrominance",
): { quality: number; meanAbsDiff: number; maxAbsDiff: number } {
  const forceBaseline = table.precision === 8;
  let bestQuality = 50;
  let bestMean = Number.POSITIVE_INFINITY;
  let bestMax = Number.POSITIVE_INFINITY;

  for (let q = 1; q <= 100; q += 1) {
    const ref = buildStandardQuantTable(kind, q, forceBaseline);
    const { meanAbsDiff, maxAbsDiff } = compareTables(table.values, ref);
    if (meanAbsDiff < bestMean || (meanAbsDiff === bestMean && maxAbsDiff < bestMax)) {
      bestQuality = q;
      bestMean = meanAbsDiff;
      bestMax = maxAbsDiff;
    }
  }

  return { quality: bestQuality, meanAbsDiff: bestMean, maxAbsDiff: bestMax };
}

function estimateQualityFromRatio(table: Uint16Array): number {
  let allOnes = true;
  const ratios: number[] = [];
  for (let i = 0; i < 64; i += 1) {
    const val = table[i]!;
    if (val > 1) allOnes = false;
    ratios.push(val / ANNEX_K_LUMINANCE[i]!);
  }
  if (allOnes) return 100;
  ratios.sort((a, b) => a - b);
  const medianRatio = (ratios[31]! + ratios[32]!) / 2;
  const scale = medianRatio * 100;
  if (scale <= 0) return 100;
  if (scale <= 100) {
    return Math.max(50, Math.min(100, Math.round(100 - scale / 2)));
  }
  return Math.max(1, Math.min(49, Math.round(5000 / scale)));
}

function hasNonMonotonicQuantizationAnomaly(table: Uint16Array): boolean {
  // In normal JPEG tables (both standard Annex-K and hardware cameras), higher spatial
  // frequencies use >= quantization steps than DC/lowest frequencies. Strong inversions
  // (excluding near-lossless Q=99..100 all-1/2 tables) indicate custom/perturbed tables.
  const dc = table[0]!;
  if (dc <= 2) return false;
  let lowSum = 0;
  let highSum = 0;
  // First 6 low-frequency AC entries in zigzag order (indices 1..6)
  for (let k = 1; k <= 6; k += 1) {
    lowSum += table[JPEG_ZIGZAG_TO_NATURAL[k]!]!;
  }
  // Last 10 high-frequency AC entries in zigzag order (indices 54..63)
  for (let k = 54; k <= 63; k += 1) {
    highSum += table[JPEG_ZIGZAG_TO_NATURAL[k]!]!;
  }
  const lowMean = lowSum / 6;
  const highMean = highSum / 10;
  return highMean < lowMean * 0.75 || dc > highMean * 1.5;
}

function parseDqtSegment(
  seg: Uint8Array,
  tables: Map<number, ParsedDqtTable>,
): { redefinedTableId: boolean } {
  let pos = 0;
  let redefinedTableId = false;
  while (pos < seg.byteLength) {
    const pqTq = seg[pos]!;
    pos += 1;
    const pq = (pqTq >> 4) & 0x0f;
    const tq = pqTq & 0x0f;
    if ((pq !== 0 && pq !== 1) || tq > 3) break;
    const entrySize = pq === 0 ? 1 : 2;
    const needed = 64 * entrySize;
    if (!canRead(seg, pos, needed)) break;

    const values = new Uint16Array(64);
    if (pq === 0) {
      for (let k = 0; k < 64; k += 1) {
        values[JPEG_ZIGZAG_TO_NATURAL[k]!] = seg[pos + k]!;
      }
    } else {
      for (let k = 0; k < 64; k += 1) {
        values[JPEG_ZIGZAG_TO_NATURAL[k]!] = (seg[pos + k * 2]! << 8) | seg[pos + k * 2 + 1]!;
      }
    }
    pos += needed;

    if (tables.has(tq)) {
      redefinedTableId = true;
    }
    tables.set(tq, { id: tq, precision: pq === 0 ? 8 : 16, values });
  }
  return { redefinedTableId };
}

function parseSofSegment(marker: number, seg: Uint8Array): SofInfo | null {
  if (seg.byteLength < 6) return null;
  const numComponents = seg[5]!;
  if (numComponents === 0 || !canRead(seg, 6, numComponents * 3)) return null;
  const progressive = PROGRESSIVE_SOF_MARKERS.has(marker);

  const components: { h: number; v: number; tq: number }[] = [];
  for (let i = 0; i < numComponents; i += 1) {
    const base = 6 + i * 3;
    const hv = seg[base + 1]!;
    const tq = seg[base + 2]!;
    components.push({ h: (hv >> 4) & 0x0f, v: hv & 0x0f, tq });
  }

  let subsampling: JpegSubsampling = "unknown";
  if (numComponents === 1) {
    subsampling = "grayscale";
  } else if (numComponents >= 3) {
    const c0 = components[0]!;
    const c1 = components[1]!;
    const c2 = components[2]!;
    if (c1.h > 0 && c1.v > 0 && c1.h === c2.h && c1.v === c2.v) {
      const rx = c0.h / c1.h;
      const ry = c0.v / c1.v;
      if (rx === 1 && ry === 1) subsampling = "4:4:4";
      else if (rx === 2 && ry === 1) subsampling = "4:2:2";
      else if (rx === 2 && ry === 2) subsampling = "4:2:0";
    }
  }

  return {
    progressive,
    subsampling,
    lumaTableId: components[0]?.tq ?? null,
    chromaTableId: components[1]?.tq ?? null,
  };
}

function isJpegBytes(bytes: Uint8Array): boolean {
  return bytes.byteLength >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
}

export function inspectJpegFingerprint(bytes: Uint8Array): JpegFingerprint | null {
  if (!isJpegBytes(bytes)) return null;

  const tables = new Map<number, ParsedDqtTable>();
  let sof: SofInfo | null = null;
  let hasExifHeader = false;
  let redefinedDqtId = false;

  let offset = 2;
  let segments = 0;
  while (offset + 1 < bytes.byteLength && segments < 4096) {
    segments += 1;
    if (bytes[offset] !== 0xff) break;
    while (offset < bytes.byteLength && bytes[offset] === 0xff) offset += 1;
    if (offset >= bytes.byteLength) break;
    const marker = bytes[offset]!;
    offset += 1;

    if (marker === 0x00 || marker === 0xd9 || marker === 0xda) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;

    const segLen = readU16BE(bytes, offset);
    if (segLen === null || segLen < 2 || !canRead(bytes, offset, segLen)) break;
    const seg = bytes.subarray(offset + 2, offset + segLen);

    if (marker === 0xdb) {
      const res = parseDqtSegment(seg, tables);
      if (res.redefinedTableId) redefinedDqtId = true;
    } else if (SOF_MARKERS.has(marker) && sof === null) {
      sof = parseSofSegment(marker, seg);
    } else if (
      marker === 0xe1 &&
      seg.byteLength >= 14 &&
      textDecoder.decode(seg.subarray(0, 6)) === "Exif\0\0"
    ) {
      hasExifHeader = true;
    }

    offset += segLen;
  }

  const dqtTableCount = tables.size;
  const subsampling: JpegSubsampling = sof?.subsampling ?? "unknown";
  const progressive = sof?.progressive ?? false;

  const lumaId = sof?.lumaTableId ?? 0;
  const chromaId = sof?.chromaTableId ?? 1;
  const luma = tables.get(lumaId) ?? tables.get(0);
  const chroma = chromaId !== lumaId ? tables.get(chromaId) : undefined;

  if (!luma) {
    return {
      estimatedQuality: null,
      subsampling,
      progressive,
      dqtTableCount,
      matchesStandardAnnexK: false,
      encoderHint: "unknown",
      doubleCompressionSuspected: false,
      notes: [],
    };
  }

  const lumaMatch = bestAnnexKMatch(luma, "luminance");
  const chromaMatch = chroma ? bestAnnexKMatch(chroma, "chrominance") : null;

  const lumaMatchesAnnexK = lumaMatch.maxAbsDiff <= 1 && lumaMatch.meanAbsDiff <= 0.25;
  let matchesStandardAnnexK = lumaMatchesAnnexK;
  let qualityMismatchBetweenChannels = false;

  if (chroma && chromaMatch) {
    const chromaAtLumaQ = compareTables(
      chroma.values,
      buildStandardQuantTable("chrominance", lumaMatch.quality, chroma.precision === 8),
    );
    const chromaMatchesSameQ = chromaAtLumaQ.maxAbsDiff <= 1 && chromaAtLumaQ.meanAbsDiff <= 0.25;
    const chromaMatchesOwnQ = chromaMatch.maxAbsDiff <= 1 && chromaMatch.meanAbsDiff <= 0.25;
    matchesStandardAnnexK = lumaMatchesAnnexK && chromaMatchesSameQ;
    if (
      lumaMatchesAnnexK &&
      chromaMatchesOwnQ &&
      Math.abs(lumaMatch.quality - chromaMatch.quality) >= 10
    ) {
      qualityMismatchBetweenChannels = true;
    }
  }

  const estimatedQuality = matchesStandardAnnexK
    ? lumaMatch.quality
    : estimateQualityFromRatio(luma.values);

  let encoderHint: JpegEncoderHint;
  if (estimatedQuality <= 70) {
    encoderHint = "recompressed-low-quality";
  } else if (matchesStandardAnnexK) {
    encoderHint = "software-libjpeg-pillow";
  } else {
    encoderHint = "hardware-camera-custom";
  }

  const nonMonotonicAnomaly =
    hasNonMonotonicQuantizationAnomaly(luma.values) ||
    (chroma !== undefined && hasNonMonotonicQuantizationAnomaly(chroma.values));
  const exifWithLowQualitySoftwareTable =
    hasExifHeader && matchesStandardAnnexK && estimatedQuality <= 75;

  const doubleCompressionSuspected =
    redefinedDqtId ||
    qualityMismatchBetweenChannels ||
    nonMonotonicAnomaly ||
    exifWithLowQualitySoftwareTable;

  const notes: string[] = [];
  if (matchesStandardAnnexK) {
    notes.push(
      `Quantization tables match standard IJG/Annex-K tables (estimated quality ~${estimatedQuality}), typical of software encoders such as libjpeg, Pillow, Skia, or AI export pipelines.`,
    );
  } else {
    notes.push(
      `Quantization tables differ from standard IJG/Annex-K tables (estimated quality ~${estimatedQuality}), typical of camera hardware encoders or custom export presets.`,
    );
  }

  if (subsampling === "4:4:4" && matchesStandardAnnexK) {
    notes.push(
      "Uses 4:4:4 chroma subsampling with standard software quantization tables, common in desktop exports and AI pipeline saves rather than typical 4:2:0 camera or social-media outputs.",
    );
  }

  if (estimatedQuality <= 70) {
    notes.push(
      `Low estimated JPEG quality (~${estimatedQuality}) suggests re-encoding or aggressive compression, which often strips metadata and weakens invisible watermarks.`,
    );
  }

  if (progressive) {
    notes.push("Encoded as progressive JPEG (SOF2).");
  }

  if (qualityMismatchBetweenChannels && chromaMatch) {
    notes.push(
      `Luminance (~Q${lumaMatch.quality}) and chrominance (~Q${chromaMatch.quality}) tables match different Annex-K qualities, suggesting multi-stage re-encoding.`,
    );
  } else if (exifWithLowQualitySoftwareTable) {
    notes.push(
      "EXIF metadata is paired with low-quality standard software quantization tables, consistent with a re-encoded copy.",
    );
  } else if (redefinedDqtId) {
    notes.push("Multiple DQT segments redefined the same quantization table slot.");
  } else if (nonMonotonicAnomaly) {
    notes.push(
      "Quantization table entries show non-monotonic frequency inversions, suggesting custom or multi-pass re-encoding.",
    );
  }

  return {
    estimatedQuality,
    subsampling,
    progressive,
    dqtTableCount,
    matchesStandardAnnexK,
    encoderHint,
    doubleCompressionSuspected,
    notes,
  };
}
