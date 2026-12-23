import { createC2pa, type C2paSdk, type Settings } from "@contentauth/c2pa-web";
import c2paWasmUrl from "@contentauth/c2pa-web/resources/c2pa.wasm?url";
import c2paWorkerUrl from "@contentauth/c2pa-web/c2pa_worker?url";
import { buildC2paReport } from "./c2paReport";
import { inspectForensicContext } from "./forensicContext";
import { parseMetadata } from "./metadata";
import type {
  LocalCheckReport,
  LocalCheckRequest,
  LocalWorkerRequest,
  LocalWorkerResponse,
} from "./protocol";
import { PRODUCTION_TRUST_ANCHORS_PEM } from "./trust/snapshot";
import { detectLocalWatermarksFromRgba } from "./watermarks";

const MAX_WATERMARK_PIXELS = 16_000_000;

const workerScope = self as unknown as {
  postMessage(message: unknown): void;
  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
};

let sdk: C2paSdk | null = null;
let sdkUsesTestAnchors: boolean | null = null;

async function disposeSdk(): Promise<void> {
  if (sdk) {
    try {
      sdk.dispose();
    } catch {
      // Disposal is best-effort; the client terminates the worker on failure.
    }
    sdk = null;
    sdkUsesTestAnchors = null;
  }
}

function buildSettings(testTrustAnchorsPem: string | null): Settings {
  const trust = testTrustAnchorsPem
    ? { trustAnchors: PRODUCTION_TRUST_ANCHORS_PEM, userAnchors: testTrustAnchorsPem }
    : { trustAnchors: PRODUCTION_TRUST_ANCHORS_PEM };

  return {
    verify: {
      verifyTrust: true,
      verifyAfterReading: true,
      remoteManifestFetch: false,
      ocspFetch: false,
      verifyTimestampTrust: true,
    },
    trust,
  };
}

async function ensureSdk(testTrustAnchorsPem: string | null): Promise<C2paSdk> {
  const wantsTestAnchors = testTrustAnchorsPem !== null;
  if (sdk && sdkUsesTestAnchors === wantsTestAnchors) return sdk;
  await disposeSdk();

  const resolvedWorkerUrl = new URL(c2paWorkerUrl, self.location.href);
  const useHostedWorker = resolvedWorkerUrl.protocol === "https:";

  sdk = await createC2pa({
    wasmSrc: c2paWasmUrl,
    ...(useHostedWorker ? { workerSrc: resolvedWorkerUrl } : {}),
    settings: buildSettings(testTrustAnchorsPem),
  });
  sdkUsesTestAnchors = wantsTestAnchors;
  return sdk;
}

function respond(payload: LocalWorkerResponse): void {
  workerScope.postMessage(payload);
}

async function checkC2pa(request: LocalCheckRequest): Promise<LocalCheckReport["c2pa"]> {
  const sdkInstance = await ensureSdk(request.testTrustAnchorsPem ?? null);
  const reader = await sdkInstance.reader.fromBlob(request.format, request.blob);
  if (reader === null) {
    return buildC2paReport(null);
  }
  try {
    const store = await reader.manifestStore();
    return buildC2paReport(store);
  } finally {
    await reader.free();
  }
}

async function checkWatermarks(
  request: LocalCheckRequest,
): Promise<LocalCheckReport["watermarks"]> {
  if (typeof createImageBitmap !== "function" || typeof OffscreenCanvas !== "function") {
    return null;
  }
  if (
    typeof request.width === "number" &&
    typeof request.height === "number" &&
    request.width * request.height > MAX_WATERMARK_PIXELS
  ) {
    return null;
  }

  let bitmap: ImageBitmap | null = null;
  try {
    // Decode a separate RGBA copy without ever mutating the original request.blob.
    bitmap = await createImageBitmap(request.blob);
    const { width, height } = bitmap;
    if (width <= 0 || height <= 0 || width * height > MAX_WATERMARK_PIXELS) {
      return null;
    }
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(bitmap, 0, 0);
    const imageData = ctx.getImageData(0, 0, width, height);
    const checkStealthPng = request.format === "image/png" || request.format === "image/webp";
    return await detectLocalWatermarksFromRgba(imageData.data, width, height, {
      checkStealthPng,
      checkSdDwtDct: true,
    });
  } catch {
    // Gracefully ignore decode failures on head-only/malformed fixtures so C2PA & metadata never fail.
    return null;
  } finally {
    bitmap?.close();
  }
}

async function handleCheck(request: LocalCheckRequest): Promise<void> {
  const started = Date.now();
  const local: LocalCheckReport = {
    c2pa: null,
    c2paError: null,
    metadata: null,
    metadataError: null,
    forensics: null,
    watermarks: null,
  };

  let buffer: ArrayBuffer | null = null;
  try {
    buffer = await request.blob.arrayBuffer();
    local.metadata = await parseMetadata(buffer);
  } catch {
    // Parser and I/O exceptions can contain image metadata or embedded references.
    local.metadataError = "The file details could not be read.";
  }

  if (buffer) {
    try {
      local.forensics = inspectForensicContext(buffer, {
        format: request.format,
        width: request.width,
        height: request.height,
        metadata: local.metadata,
        c2pa: null,
      });
    } catch {
      local.forensics = null;
    }
  }

  respond({ type: "progress", scanId: request.scanId, requestId: request.requestId, local });

  try {
    local.c2pa = await checkC2pa(request);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/RemoteManifestUrl/i.test(message)) {
      local.c2pa = buildC2paReport(null, { remoteManifestReferenced: true });
    } else {
      local.c2paError = "The signed record could not be checked.";
    }
  }

  if (buffer) {
    try {
      local.forensics = inspectForensicContext(buffer, {
        format: request.format,
        width: request.width,
        height: request.height,
        metadata: local.metadata,
        c2pa: local.c2pa,
      });
    } catch {
      // Keep any earlier forensic context rather than failing the scan.
    }
  }

  local.watermarks = await checkWatermarks(request);

  respond({
    type: "result",
    scanId: request.scanId,
    requestId: request.requestId,
    local,
    durationMs: Date.now() - started,
  });
}

workerScope.addEventListener("message", (event: MessageEvent<LocalWorkerRequest>) => {
  const request = event.data;
  if (request.type === "reset") {
    void disposeSdk();
    return;
  }
  if (request.type === "check") {
    void handleCheck(request);
  }
});
