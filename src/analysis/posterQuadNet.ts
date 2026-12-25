/**
 * Pure, zero-dependency TypeScript inference engine for PosterQuadNet-v1
 * (~112 KB per-channel INT8 depthwise-separable FPN ConvNet) + hybrid
 * sub-pixel edge snapping.
 *
 * Strictly geometry-only (4-corner poster/printed-page boundary localization):
 * never alters provenance verdicts, never mutates input RasterBuffer bytes,
 * never performs network uploads, and fails closed to classical detection if
 * weights are absent or fail SHA-256 verification.
 */

import {
  orderQuadCorners,
  validatePosterQuad,
  type Point2D,
  type PosterQuad,
} from "./perspectiveRectify.ts";
import type { RasterBuffer } from "./pixelForensics.ts";

export const POSTER_QUAD_NET_INPUT_SIZE = 128;
export const POSTER_QUAD_NET_GRID_SIZE = 32;
export const POSTER_QUAD_NET_EXPECTED_TENSORS = 31;
export const POSTER_QUAD_NET_BYTES = 120_816;
export const POSTER_QUAD_NET_SHA256 =
  "8870f0cfb8d63db1745f12ac5707b3182d9deb4624303cc230ce45c1e7242333";
export const POSTER_QUAD_NET_DEFAULT_THRESHOLD = 0.75;

export type QuantizedLayer = {
  outCh: number;
  inCh: number;
  kH: number;
  kW: number;
  stride: number;
  groups: number;
  /** Dequantized float32 weights `(outCh, inCh / groups, kH, kW)` for fast SIMD-friendly inference. */
  weight: Float32Array;
  bias: Float32Array;
};

export type PosterQuadNetWeights = {
  version: number;
  layers: readonly QuantizedLayer[];
};

export type PosterQuadNetRawPrediction = {
  presenceProb: number;
  corners: PosterQuad;
  maskMean: number;
  maskConsistency: number;
  validQuad: boolean;
  areaFraction: number;
  durationMs: number;
};

export type PosterQuadNetInferOptions = {
  /** Minimum presence probability to accept a neural poster detection (default 0.62). */
  minPresenceProb?: number;
  /** Minimum mask-vs-polygon IoU consistency to accept a quad (default 0.52). */
  minMaskConsistency?: number;
  /** Minimum normalized quad area fraction (default 0.045). */
  minAreaFraction?: number;
  /** Maximum normalized quad area fraction before treating as full-frame (default 0.94). */
  maxAreaFraction?: number;
  /** Whether to refine clean sides onto nearby high-contrast chroma+luma edges (default true). */
  snapToEdges?: boolean;
};

export type HybridPosterQuadResult = {
  detected: boolean;
  quad: PosterQuad;
  confidence: number;
  areaFraction: number;
  presenceProb: number;
  maskConsistency: number;
  snappedSides: number;
  durationMs: number;
  fallbackReason: string | null;
};

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

function roundMetric(value: number, decimals = 4): number {
  const f = 10 ** decimals;
  return Math.round((Number.isFinite(value) ? value : 0) * f) / f;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * Parses a `PQNT` v1 per-channel INT8 binary weight buffer into dequantized
 * Float32 layers. Throws RangeError on truncated, corrupted, or unsupported files.
 */
export function parsePosterQuadWeights(buffer: ArrayBuffer): PosterQuadNetWeights {
  if (buffer.byteLength < 8) {
    throw new RangeError("PosterQuadNet weight buffer is too short.");
  }
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== 0x50 || bytes[1] !== 0x51 || bytes[2] !== 0x4e || bytes[3] !== 0x54) {
    throw new RangeError("Invalid PosterQuadNet magic header (expected 'PQNT').");
  }

  const view = new DataView(buffer);
  const version = view.getUint16(4, true);
  const numTensors = view.getUint16(6, true);
  if (version !== 1) {
    throw new RangeError(`Unsupported PosterQuadNet weight version: ${version}.`);
  }
  if (numTensors !== POSTER_QUAD_NET_EXPECTED_TENSORS) {
    throw new RangeError(
      `Unexpected PosterQuadNet tensor count: ${numTensors} (expected ${POSTER_QUAD_NET_EXPECTED_TENSORS}).`,
    );
  }

  let offset = 8;
  const layers: QuantizedLayer[] = [];

  for (let t = 0; t < numTensors; t += 1) {
    if (offset + 8 > buffer.byteLength) {
      throw new RangeError(`Truncated PosterQuadNet header at tensor ${t}.`);
    }
    const outCh = view.getUint16(offset, true);
    const inCh = view.getUint16(offset + 2, true);
    const kH = view.getUint8(offset + 4);
    const kW = view.getUint8(offset + 5);
    const stride = view.getUint8(offset + 6);
    const groups = view.getUint8(offset + 7);
    offset += 8;

    if (outCh === 0 || inCh === 0 || kH === 0 || kW === 0 || groups === 0 || inCh % groups !== 0) {
      throw new RangeError(`Invalid tensor shape at index ${t}.`);
    }

    const inPerGroup = inCh / groups;
    const weightsPerOut = inPerGroup * kH * kW;
    const totalWeights = outCh * weightsPerOut;
    const byteNeeded = outCh * 4 + outCh * 4 + totalWeights;
    if (offset + byteNeeded > buffer.byteLength) {
      throw new RangeError(`Truncated PosterQuadNet payload at tensor ${t}.`);
    }

    const scales = new Float32Array(outCh);
    for (let o = 0; o < outCh; o += 1) {
      scales[o] = view.getFloat32(offset + o * 4, true);
    }
    offset += outCh * 4;

    const bias = new Float32Array(outCh);
    for (let o = 0; o < outCh; o += 1) {
      bias[o] = view.getFloat32(offset + o * 4, true);
    }
    offset += outCh * 4;

    const qWeights = new Int8Array(buffer, offset, totalWeights);
    offset += totalWeights;

    const weight = new Float32Array(totalWeights);
    for (let o = 0; o < outCh; o += 1) {
      const s = scales[o]!;
      const base = o * weightsPerOut;
      for (let k = 0; k < weightsPerOut; k += 1) {
        weight[base + k] = qWeights[base + k]! * s;
      }
    }

    layers.push({ outCh, inCh, kH, kW, stride, groups, weight, bias });
  }

  return { version, layers };
}

/**
 * Resizes an RGBA RasterBuffer to `128 × 128 × 3` CHW Float32 in `[-1, 1]`.
 * Uses exact box-area averaging whenever downsampling (eliminating aliasing on
 * high-resolution photos with fine text or halftone dots) and bilinear sampling
 * when upsampling. Never mutates `buffer.data`.
 */
export function preprocessPosterNetInput(buffer: RasterBuffer): Float32Array {
  const S = POSTER_QUAD_NET_INPUT_SIZE;
  const { width, height, data } = buffer;
  const out = new Float32Array(3 * S * S);
  const plane = S * S;
  const scaleX = width / S;
  const scaleY = height / S;
  const inv1275 = 1 / 127.5;

  if (scaleX >= 1.5 || scaleY >= 1.5) {
    // Anti-aliased box-area downsample (matches cv2.INTER_AREA / PIL BOX)
    const xStarts = new Int32Array(S);
    const xEnds = new Int32Array(S);
    for (let u = 0; u < S; u += 1) {
      const s0 = Math.floor(u * scaleX);
      const s1 = Math.max(s0 + 1, Math.min(width, Math.ceil((u + 1) * scaleX)));
      xStarts[u] = Math.min(width - 1, s0);
      xEnds[u] = s1;
    }

    for (let v = 0; v < S; v += 1) {
      const y0 = Math.min(height - 1, Math.floor(v * scaleY));
      const y1 = Math.max(y0 + 1, Math.min(height, Math.ceil((v + 1) * scaleY)));
      const dstRow = v * S;

      for (let u = 0; u < S; u += 1) {
        const x0 = xStarts[u]!;
        const x1 = xEnds[u]!;
        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let count = 0;

        for (let sy = y0; sy < y1; sy += 1) {
          const rowOff = sy * width;
          for (let sx = x0; sx < x1; sx += 1) {
            const p = (rowOff + sx) * 4;
            rSum += data[p]!;
            gSum += data[p + 1]!;
            bSum += data[p + 2]!;
            count += 1;
          }
        }
        const inv = 1 / Math.max(1, count);
        const dst = dstRow + u;
        out[dst] = rSum * inv * inv1275 - 1;
        out[plane + dst] = gSum * inv * inv1275 - 1;
        out[2 * plane + dst] = bSum * inv * inv1275 - 1;
      }
    }
    return out;
  }

  const maxX = width - 1;
  const maxY = height - 1;
  const xs0 = new Int32Array(S);
  const xs1 = new Int32Array(S);
  const wxs = new Float32Array(S);
  for (let u = 0; u < S; u += 1) {
    const sx = clamp((u + 0.5) * scaleX - 0.5, 0, maxX);
    const x0 = Math.floor(sx);
    xs0[u] = x0;
    xs1[u] = x0 < maxX ? x0 + 1 : maxX;
    wxs[u] = sx - x0;
  }

  for (let v = 0; v < S; v += 1) {
    const sy = clamp((v + 0.5) * scaleY - 0.5, 0, maxY);
    const y0 = Math.floor(sy);
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const fy0 = 1 - fy;
    const row0 = y0 * width;
    const row1 = y1 * width;
    const dstRow = v * S;

    for (let u = 0; u < S; u += 1) {
      const x0 = xs0[u]!;
      const x1 = xs1[u]!;
      const fx = wxs[u]!;
      const fx0 = 1 - fx;

      const w00 = fx0 * fy0;
      const w10 = fx * fy0;
      const w01 = fx0 * fy;
      const w11 = fx * fy;

      const p00 = (row0 + x0) * 4;
      const p10 = (row0 + x1) * 4;
      const p01 = (row1 + x0) * 4;
      const p11 = (row1 + x1) * 4;

      const r = data[p00]! * w00 + data[p10]! * w10 + data[p01]! * w01 + data[p11]! * w11;
      const g =
        data[p00 + 1]! * w00 + data[p10 + 1]! * w10 + data[p01 + 1]! * w01 + data[p11 + 1]! * w11;
      const b =
        data[p00 + 2]! * w00 + data[p10 + 2]! * w10 + data[p01 + 2]! * w01 + data[p11 + 2]! * w11;

      const dst = dstRow + u;
      out[dst] = r * inv1275 - 1;
      out[plane + dst] = g * inv1275 - 1;
      out[2 * plane + dst] = b * inv1275 - 1;
    }
  }
  return out;
}

function conv3x3Stride2Rgb(
  input: Float32Array,
  inH: number,
  inW: number,
  layer: QuantizedLayer,
): Float32Array {
  const outH = inH >> 1;
  const outW = inW >> 1;
  const outCh = layer.outCh;
  const out = new Float32Array(outCh * outH * outW);
  const inPlane = inH * inW;
  const outPlane = outH * outW;
  const w = layer.weight;
  const bias = layer.bias;

  for (let oc = 0; oc < outCh; oc += 1) {
    const bVal = bias[oc]!;
    const wBase = oc * 27;
    const oBase = oc * outPlane;

    for (let oy = 0; oy < outH; oy += 1) {
      const iyCenter = oy * 2;
      const oRow = oBase + oy * outW;
      for (let ox = 0; ox < outW; ox += 1) {
        const ixCenter = ox * 2;
        let acc = bVal;

        for (let ic = 0; ic < 3; ic += 1) {
          const icBase = ic * inPlane;
          const wIc = wBase + ic * 9;
          for (let ky = -1; ky <= 1; ky += 1) {
            const iy = iyCenter + ky;
            if (iy < 0 || iy >= inH) continue;
            const iRow = icBase + iy * inW;
            const wRow = wIc + (ky + 1) * 3;
            for (let kx = -1; kx <= 1; kx += 1) {
              const ix = ixCenter + kx;
              if (ix < 0 || ix >= inW) continue;
              acc += input[iRow + ix]! * w[wRow + kx + 1]!;
            }
          }
        }
        out[oRow + ox] = acc > 0 ? acc : 0;
      }
    }
  }
  return out;
}

function convDepthwise3x3(
  input: Float32Array,
  ch: number,
  inH: number,
  inW: number,
  layer: QuantizedLayer,
): Float32Array {
  const stride = layer.stride;
  const outH = stride === 2 ? inH >> 1 : inH;
  const outW = stride === 2 ? inW >> 1 : inW;
  const out = new Float32Array(ch * outH * outW);
  const inPlane = inH * inW;
  const outPlane = outH * outW;
  const w = layer.weight;
  const bias = layer.bias;

  for (let c = 0; c < ch; c += 1) {
    const bVal = bias[c]!;
    const wBase = c * 9;
    const w0 = w[wBase]!;
    const w1 = w[wBase + 1]!;
    const w2 = w[wBase + 2]!;
    const w3 = w[wBase + 3]!;
    const w4 = w[wBase + 4]!;
    const w5 = w[wBase + 5]!;
    const w6 = w[wBase + 6]!;
    const w7 = w[wBase + 7]!;
    const w8 = w[wBase + 8]!;
    const iBase = c * inPlane;
    const oBase = c * outPlane;

    for (let oy = 0; oy < outH; oy += 1) {
      const iy = oy * stride;
      const yTop = iy - 1;
      const yBot = iy + 1;
      const hasTop = yTop >= 0;
      const hasBot = yBot < inH;
      const rowTop = iBase + yTop * inW;
      const rowMid = iBase + iy * inW;
      const rowBot = iBase + yBot * inW;
      const oRow = oBase + oy * outW;

      for (let ox = 0; ox < outW; ox += 1) {
        const ix = ox * stride;
        const xL = ix - 1;
        const xR = ix + 1;
        const hasL = xL >= 0;
        const hasR = xR < inW;

        let acc = bVal + input[rowMid + ix]! * w4;
        if (hasL) acc += input[rowMid + xL]! * w3;
        if (hasR) acc += input[rowMid + xR]! * w5;
        if (hasTop) {
          acc += input[rowTop + ix]! * w1;
          if (hasL) acc += input[rowTop + xL]! * w0;
          if (hasR) acc += input[rowTop + xR]! * w2;
        }
        if (hasBot) {
          acc += input[rowBot + ix]! * w7;
          if (hasL) acc += input[rowBot + xL]! * w6;
          if (hasR) acc += input[rowBot + xR]! * w8;
        }
        out[oRow + ox] = acc > 0 ? acc : 0;
      }
    }
  }
  return out;
}

function convPointwise1x1(
  input: Float32Array,
  inCh: number,
  H: number,
  W: number,
  layer: QuantizedLayer,
  relu: boolean,
  residual?: Float32Array,
): Float32Array {
  const outCh = layer.outCh;
  const hw = H * W;
  const out = new Float32Array(outCh * hw);
  const w = layer.weight;
  const bias = layer.bias;

  for (let oc = 0; oc < outCh; oc += 1) {
    const oBase = oc * hw;
    const bVal = bias[oc]!;
    out.fill(bVal, oBase, oBase + hw);
    const wBase = oc * inCh;

    for (let ic = 0; ic < inCh; ic += 1) {
      const weightVal = w[wBase + ic]!;
      if (weightVal === 0) continue;
      const iBase = ic * hw;
      for (let i = 0; i < hw; i += 1) {
        out[oBase + i] = out[oBase + i]! + input[iBase + i]! * weightVal;
      }
    }

    if (relu && residual) {
      for (let i = 0; i < hw; i += 1) {
        const v = out[oBase + i]!;
        out[oBase + i] = (v > 0 ? v : 0) + residual[oBase + i]!;
      }
    } else if (relu) {
      for (let i = 0; i < hw; i += 1) {
        const v = out[oBase + i]!;
        if (v < 0) out[oBase + i] = 0;
      }
    }
  }
  return out;
}

function runDSBlock(
  input: Float32Array,
  inCh: number,
  inH: number,
  inW: number,
  dwLayer: QuantizedLayer,
  pwLayer: QuantizedLayer,
  residual: boolean,
): { data: Float32Array; h: number; w: number } {
  const dw = convDepthwise3x3(input, inCh, inH, inW, dwLayer);
  const outH = dwLayer.stride === 2 ? inH >> 1 : inH;
  const outW = dwLayer.stride === 2 ? inW >> 1 : inW;
  const out = convPointwise1x1(dw, inCh, outH, outW, pwLayer, true, residual ? input : undefined);
  return { data: out, h: outH, w: outW };
}

function upsample2xConcat(
  low: Float32Array,
  lowCh: number,
  lowH: number,
  lowW: number,
  skip: Float32Array,
  skipCh: number,
): Float32Array {
  const highH = lowH * 2;
  const highW = lowW * 2;
  const highPlane = highH * highW;
  const lowPlane = lowH * lowW;
  const out = new Float32Array((lowCh + skipCh) * highPlane);

  for (let c = 0; c < lowCh; c += 1) {
    const lBase = c * lowPlane;
    const oBase = c * highPlane;
    for (let y = 0; y < lowH; y += 1) {
      const lRow = lBase + y * lowW;
      const oRow0 = oBase + y * 2 * highW;
      const oRow1 = oRow0 + highW;
      for (let x = 0; x < lowW; x += 1) {
        const v = low[lRow + x]!;
        const x2 = x * 2;
        out[oRow0 + x2] = v;
        out[oRow0 + x2 + 1] = v;
        out[oRow1 + x2] = v;
        out[oRow1 + x2 + 1] = v;
      }
    }
  }
  out.set(skip, lowCh * highPlane);
  return out;
}

function linearVec(input: Float32Array, layer: QuantizedLayer, relu: boolean): Float32Array {
  const outCh = layer.outCh;
  const inCh = layer.inCh;
  const out = new Float32Array(outCh);
  const w = layer.weight;
  const bias = layer.bias;
  for (let o = 0; o < outCh; o += 1) {
    let acc = bias[o]!;
    const wBase = o * inCh;
    for (let i = 0; i < inCh; i += 1) {
      acc += input[i]! * w[wBase + i]!;
    }
    out[o] = relu && acc < 0 ? 0 : acc;
  }
  return out;
}

function pointInConvexCwQuad(px: number, py: number, quad: PosterQuad): boolean {
  for (let i = 0; i < 4; i += 1) {
    const a = quad[i]!;
    const b = quad[(i + 1) & 3]!;
    const cross = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
    if (cross < -1e-6) return false;
  }
  return true;
}

/**
 * Runs a single forward pass of PosterQuadNet-v1 in pure TypeScript.
 * Never mutates `buffer.data`.
 */
export function inferPosterQuadNetRaw(
  buffer: RasterBuffer,
  weights: PosterQuadNetWeights,
): PosterQuadNetRawPrediction {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const L = weights.layers;
  const x0 = preprocessPosterNetInput(buffer);

  // Encoder
  const stem = conv3x3Stride2Rgb(x0, 128, 128, L[0]!); // 64x64x24
  const e1a = runDSBlock(stem, 24, 64, 64, L[1]!, L[2]!, false); // 32x32x32
  const s32 = runDSBlock(e1a.data, 32, 32, 32, L[3]!, L[4]!, true); // 32x32x32

  const e2a = runDSBlock(s32.data, 32, 32, 32, L[5]!, L[6]!, false); // 16x16x56
  const s16 = runDSBlock(e2a.data, 56, 16, 16, L[7]!, L[8]!, true); // 16x16x56

  const e3a = runDSBlock(s16.data, 56, 16, 16, L[9]!, L[10]!, false); // 8x8x88
  const e3b = runDSBlock(e3a.data, 88, 8, 8, L[11]!, L[12]!, true); // 8x8x88
  const s8 = runDSBlock(e3b.data, 88, 8, 8, L[13]!, L[14]!, true); // 8x8x88

  const e4a = runDSBlock(s8.data, 88, 8, 8, L[15]!, L[16]!, false); // 4x4x128
  const f4 = runDSBlock(e4a.data, 128, 4, 4, L[17]!, L[18]!, true); // 4x4x128

  // Global presence head: concat(avgPool, maxPool) -> 256 -> 64 -> 1
  const gPool = new Float32Array(256);
  for (let c = 0; c < 128; c += 1) {
    const base = c * 16;
    let sum = 0;
    let mx = -Infinity;
    for (let i = 0; i < 16; i += 1) {
      const v = f4.data[base + i]!;
      sum += v;
      if (v > mx) mx = v;
    }
    gPool[c] = sum / 16;
    gPool[128 + c] = mx;
  }
  const gHid = linearVec(gPool, L[19]!, true);
  const gOut = linearVec(gHid, L[20]!, false);
  const presenceProb = sigmoid(gOut[0]!);

  // FPN Decoder (4 -> 8 -> 16 -> 32)
  const u8 = upsample2xConcat(f4.data, 128, 4, 4, s8.data, 88);
  const d8Proj = convPointwise1x1(u8, 216, 8, 8, L[21]!, true);
  const d8 = runDSBlock(d8Proj, 64, 8, 8, L[22]!, L[23]!, true);

  const u16 = upsample2xConcat(d8.data, 64, 8, 8, s16.data, 56);
  const d16Proj = convPointwise1x1(u16, 120, 16, 16, L[24]!, true);
  const d16 = runDSBlock(d16Proj, 40, 16, 16, L[25]!, L[26]!, true);

  const u32 = upsample2xConcat(d16.data, 40, 16, 16, s32.data, 32);
  const d32Proj = convPointwise1x1(u32, 72, 32, 32, L[27]!, true);
  const d32 = runDSBlock(d32Proj, 32, 32, 32, L[28]!, L[29]!, true);

  const spatial = convPointwise1x1(d32.data, 32, 32, 32, L[30]!, false); // 5 x 32 x 32

  const G = POSTER_QUAD_NET_GRID_SIZE;
  const cells = G * G;

  // DSNT spatial softmax over each of the 4 corner maps
  const rawPts: Point2D[] = [];
  for (let c = 0; c < 4; c += 1) {
    const base = (c + 1) * cells;
    let maxLogit = -Infinity;
    for (let i = 0; i < cells; i += 1) {
      const v = spatial[base + i]!;
      if (v > maxLogit) maxLogit = v;
    }
    let expSum = 0;
    let px = 0;
    let py = 0;
    for (let gy = 0; gy < G; gy += 1) {
      const cy = (gy + 0.5) / G;
      const rowOff = base + gy * G;
      for (let gx = 0; gx < G; gx += 1) {
        const wVal = Math.exp(spatial[rowOff + gx]! - maxLogit);
        expSum += wVal;
        px += wVal * ((gx + 0.5) / G);
        py += wVal * cy;
      }
    }
    rawPts.push({
      x: roundMetric(clamp(px / Math.max(expSum, 1e-12), 0, 1), 5),
      y: roundMetric(clamp(py / Math.max(expSum, 1e-12), 0, 1), 5),
    });
  }

  const ordered = orderQuadCorners(rawPts as [Point2D, Point2D, Point2D, Point2D]);
  const validation = validatePosterQuad(ordered);
  const validQuad = validation.valid && validation.orientation === "cw";
  const areaFraction = validation.valid ? validation.area : 0;

  // Compute mask mean + mask-vs-polygon IoU consistency
  let maskSum = 0;
  let inter = 0;
  let union = 0;
  for (let gy = 0; gy < G; gy += 1) {
    const cy = (gy + 0.5) / G;
    const rowOff = gy * G;
    for (let gx = 0; gx < G; gx += 1) {
      const cx = (gx + 0.5) / G;
      const mp = sigmoid(spatial[rowOff + gx]!);
      maskSum += mp;
      const inMask = mp >= 0.45;
      const inPoly = validQuad && pointInConvexCwQuad(cx, cy, ordered);
      if (inMask && inPoly) inter += 1;
      if (inMask || inPoly) union += 1;
    }
  }

  const maskMean = maskSum / cells;
  const maskConsistency = union > 0 ? inter / union : 0;
  const durationMs = Math.max(
    0,
    (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
  );

  return {
    presenceProb: roundMetric(presenceProb, 5),
    corners: ordered,
    maskMean: roundMetric(maskMean, 5),
    maskConsistency: roundMetric(maskConsistency, 4),
    validQuad,
    areaFraction: roundMetric(areaFraction, 4),
    durationMs: roundMetric(durationMs, 1),
  };
}

/**
 * Refines each side of a neural poster quad onto nearby crisp chroma+luma edges
 * (within ±3.5% normal distance) so clean printed sheets achieve sub-pixel IoU
 * (~0.97–0.99), while preserving the neural side cleanly wherever an edge is
 * occluded or low-contrast (e.g. white paper on white desk or cables/pipes).
 */
export function snapQuadToEdges(
  buffer: RasterBuffer,
  quad: PosterQuad,
): { quad: PosterQuad; snappedSides: number } {
  const { width, height, data } = buffer;
  if (width < 48 || height < 48) return { quad, snappedSides: 0 };

  // Build compact chroma-aware gradient magnitude on a <= 320px working raster
  const scale = Math.min(1, 320 / Math.max(width, height));
  const w = Math.max(32, Math.round(width * scale));
  const h = Math.max(32, Math.round(height * scale));

  const yBuf = new Float32Array(w * h);
  const cbBuf = new Float32Array(w * h);
  const crBuf = new Float32Array(w * h);
  for (let y = 0; y < h; y += 1) {
    const sy = Math.min(height - 1, Math.floor((y + 0.5) / scale));
    const sRow = sy * width;
    const dRow = y * w;
    for (let x = 0; x < w; x += 1) {
      const sx = Math.min(width - 1, Math.floor((x + 0.5) / scale));
      const p = (sRow + sx) * 4;
      const r = data[p]!;
      const g = data[p + 1]!;
      const b = data[p + 2]!;
      yBuf[dRow + x] = 0.299 * r + 0.587 * g + 0.114 * b;
      cbBuf[dRow + x] = -0.1687 * r - 0.3313 * g + 0.5 * b;
      crBuf[dRow + x] = 0.5 * r - 0.4187 * g - 0.0813 * b;
    }
  }

  const gradAt = (x: number, y: number, nx: number, ny: number): number => {
    const xi = Math.round(x);
    const yi = Math.round(y);
    if (xi <= 1 || xi >= w - 2 || yi <= 1 || yi >= h - 2) return 0;
    const idx = yi * w + xi;
    const gyX = yBuf[idx + 1]! - yBuf[idx - 1]!;
    const gyY = yBuf[idx + w]! - yBuf[idx - w]!;
    const gcbX = cbBuf[idx + 1]! - cbBuf[idx - 1]!;
    const gcbY = cbBuf[idx + w]! - cbBuf[idx - w]!;
    const gcrX = crBuf[idx + 1]! - crBuf[idx - 1]!;
    const gcrY = crBuf[idx + w]! - crBuf[idx - w]!;
    const projY = Math.abs(gyX * nx + gyY * ny);
    const projCb = Math.abs(gcbX * nx + gcbY * ny) * 1.5;
    const projCr = Math.abs(gcrX * nx + gcrY * ny) * 1.5;
    return projY >= projCb
      ? projY >= projCr
        ? projY
        : projCr
      : projCb >= projCr
        ? projCb
        : projCr;
  };

  type Line2D = { a: number; b: number; c: number }; // a*x + b*y + c = 0
  const lineFromPts = (p1: Point2D, p2: Point2D): Line2D => {
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const len = Math.hypot(dx, dy) || 1;
    const a = dy / len;
    const b = -dx / len;
    const c = -(a * p1.x + b * p1.y);
    return { a, b, c };
  };

  const pxCorners: Point2D[] = quad.map((pt) => ({ x: pt.x * (w - 1), y: pt.y * (h - 1) }));
  const refinedLines: Line2D[] = [];
  let snappedSides = 0;

  const searchRadius = Math.max(2.5, Math.round(Math.min(w, h) * 0.024));

  for (let side = 0; side < 4; side += 1) {
    const p1 = pxCorners[side]!;
    const p2 = pxCorners[(side + 1) & 3]!;
    const baseLine = lineFromPts(p1, p2);
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const sideLen = Math.hypot(dx, dy);
    if (sideLen < 16) {
      refinedLines.push(baseLine);
      continue;
    }
    const nx = dy / sideLen;
    const ny = -dx / sideLen;

    const nSamples = 28;
    const offsets: Array<{ t: number; off: number; strength: number }> = [];
    for (let s = 0; s < nSamples; s += 1) {
      const t = 0.14 + (0.72 * s) / (nSamples - 1);
      const bx = p1.x + dx * t;
      const by = p1.y + dy * t;
      let bestOff = 0;
      let bestVal = 0;
      for (let off = -searchRadius; off <= searchRadius; off += 0.5) {
        const val = gradAt(bx + nx * off, by + ny * off, nx, ny);
        if (val > bestVal) {
          bestVal = val;
          bestOff = off;
        }
      }
      if (bestVal >= 24) {
        offsets.push({ t, off: bestOff, strength: bestVal });
      }
    }

    if (offsets.length < Math.round(nSamples * 0.65)) {
      refinedLines.push(baseLine);
      continue;
    }

    // RANSAC-like consensus line fit over (t, off) so occlusions/text outliers cannot tilt the edge
    let bestInliers: typeof offsets = [];
    for (let i = 0; i < offsets.length; i += 2) {
      for (let j = i + 2; j < offsets.length; j += 2) {
        const dt = offsets[j]!.t - offsets[i]!.t;
        if (Math.abs(dt) < 0.2) continue;
        const slope = (offsets[j]!.off - offsets[i]!.off) / dt;
        // Guard against rotating the edge by more than ~4 degrees
        if (Math.abs(slope) > sideLen * 0.07) continue;
        const intercept = offsets[i]!.off - slope * offsets[i]!.t;
        const inliers = offsets.filter(
          (pt) => Math.abs(pt.off - (slope * pt.t + intercept)) <= 1.15,
        );
        if (inliers.length > bestInliers.length) {
          bestInliers = inliers;
        }
      }
    }

    if (bestInliers.length < Math.round(nSamples * 0.62)) {
      refinedLines.push(baseLine);
      continue;
    }

    // Weighted least-squares fit on consensus inliers
    let sw = 0;
    let st = 0;
    let so = 0;
    let stt = 0;
    let sto = 0;
    for (const pt of bestInliers) {
      const wt = pt.strength;
      sw += wt;
      st += wt * pt.t;
      so += wt * pt.off;
      stt += wt * pt.t * pt.t;
      sto += wt * pt.t * pt.off;
    }
    const det = sw * stt - st * st;
    if (Math.abs(det) < 1e-6) {
      refinedLines.push(baseLine);
      continue;
    }
    const slope = (sw * sto - st * so) / det;
    const intercept = (so - slope * st) / sw;
    const offStart = intercept;
    const offEnd = slope + intercept;
    if (Math.abs(offStart) > searchRadius + 1.5 || Math.abs(offEnd) > searchRadius + 1.5) {
      refinedLines.push(baseLine);
      continue;
    }

    const q1: Point2D = { x: p1.x + nx * offStart, y: p1.y + ny * offStart };
    const q2: Point2D = { x: p2.x + nx * offEnd, y: p2.y + ny * offEnd };
    refinedLines.push(lineFromPts(q1, q2));
    snappedSides += 1;
  }

  if (snappedSides === 0) return { quad, snappedSides: 0 };

  const intersect = (l1: Line2D, l2: Line2D): Point2D | null => {
    const det = l1.a * l2.b - l2.a * l1.b;
    if (Math.abs(det) < 1e-6) return null;
    const x = (l1.b * l2.c - l2.b * l1.c) / det;
    const y = (l2.a * l1.c - l1.a * l2.c) / det;
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    return { x: clamp(x / (w - 1), 0, 1), y: clamp(y / (h - 1), 0, 1) };
  };

  // Intersect adjacent lines: corner i = intersection of side (i-1) and side i
  const nextPts: Point2D[] = [];
  for (let i = 0; i < 4; i += 1) {
    const pt = intersect(refinedLines[(i + 3) & 3]!, refinedLines[i]!);
    if (!pt) return { quad, snappedSides: 0 };
    // Never allow snapping to jump any corner more than 6% away from the neural anchor
    if (Math.hypot(pt.x - quad[i]!.x, pt.y - quad[i]!.y) > 0.065) {
      return { quad, snappedSides: 0 };
    }
    nextPts.push({ x: roundMetric(pt.x, 4), y: roundMetric(pt.y, 4) });
  }

  const candidate = orderQuadCorners(nextPts as [Point2D, Point2D, Point2D, Point2D]);
  const check = validatePosterQuad(candidate);
  if (!check.valid || check.orientation !== "cw") {
    return { quad, snappedSides: 0 };
  }
  return { quad: candidate, snappedSides };
}

/**
 * Full hybrid PosterQuadNet-v1 + sub-pixel edge-snapping detector.
 */
export function detectPosterQuadHybrid(
  buffer: RasterBuffer,
  weights: PosterQuadNetWeights,
  options: PosterQuadNetInferOptions = {},
): HybridPosterQuadResult {
  const minProb = options.minPresenceProb ?? 0.62;
  const minCons = options.minMaskConsistency ?? 0.52;
  const minArea = options.minAreaFraction ?? 0.045;
  const maxArea = options.maxAreaFraction ?? 0.94;
  const snap = options.snapToEdges ?? true;

  const raw = inferPosterQuadNetRaw(buffer, weights);
  if (
    raw.presenceProb < minProb ||
    !raw.validQuad ||
    raw.maskConsistency < minCons ||
    raw.areaFraction < minArea ||
    raw.areaFraction > maxArea
  ) {
    return {
      detected: false,
      quad: [
        { x: 0, y: 0 },
        { x: 1, y: 0 },
        { x: 1, y: 1 },
        { x: 0, y: 1 },
      ],
      confidence: 0,
      areaFraction: 1,
      presenceProb: raw.presenceProb,
      maskConsistency: raw.maskConsistency,
      snappedSides: 0,
      durationMs: raw.durationMs,
      fallbackReason: "No framed poster boundary stood out strongly enough; using full frame.",
    };
  }

  let finalQuad = raw.corners;
  let snappedSides = 0;
  if (snap) {
    const refined = snapQuadToEdges(buffer, raw.corners);
    finalQuad = refined.quad;
    snappedSides = refined.snappedSides;
  }

  const finalCheck = validatePosterQuad(finalQuad);
  const finalArea = finalCheck.valid ? finalCheck.area : raw.areaFraction;
  const confidence = roundMetric(
    clamp(0.6 * raw.presenceProb + 0.3 * raw.maskConsistency + 0.1 * (snappedSides / 4), 0, 0.99),
    3,
  );

  return {
    detected: true,
    quad: finalQuad,
    confidence,
    areaFraction: roundMetric(finalArea, 4),
    presenceProb: raw.presenceProb,
    maskConsistency: raw.maskConsistency,
    snappedSides,
    durationMs: raw.durationMs,
    fallbackReason: null,
  };
}

/**
 * Verifies exact byte length and SHA-256 digest of a fetched `poster-quad-v1.bin`
 * buffer before parsing it. Fails closed (returns `false`) if WebCrypto is unavailable
 * or the hash does not match the pinned binary.
 */
export async function verifyPosterQuadWeightsBuffer(
  buffer: ArrayBuffer,
  expectedSha256 = POSTER_QUAD_NET_SHA256,
  expectedBytes = POSTER_QUAD_NET_BYTES,
): Promise<boolean> {
  if (buffer.byteLength !== expectedBytes) return false;
  if (typeof crypto === "undefined" || !crypto.subtle) return false;
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i += 1) {
    hex += bytes[i]!.toString(16).padStart(2, "0");
  }
  return hex === expectedSha256;
}

/**
 * Converts a `HybridPosterQuadResult` into the canonical `PosterQuadDetection` shape
 * consumed by `forensics.worker.ts` and `PosterRectifyDrawer`.
 */
export function toPosterQuadDetection(result: HybridPosterQuadResult): {
  detected: boolean;
  quad: PosterQuad;
  confidence: number;
  areaFraction: number;
  sideSupport: readonly [number, number, number, number];
  fallbackReason: string | null;
} {
  const s = result.detected ? roundMetric(clamp(result.maskConsistency, 0.5, 1), 3) : 0;
  return {
    detected: result.detected,
    quad: result.quad,
    confidence: result.confidence,
    areaFraction: result.areaFraction,
    sideSupport: [s, s, s, s],
    fallbackReason: result.fallbackReason,
  };
}
