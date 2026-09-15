import { createC2pa, type C2paSdk, type Settings } from "@contentauth/c2pa-web";
import c2paWasmUrl from "@contentauth/c2pa-web/resources/c2pa.wasm?url";
import c2paWorkerUrl from "@contentauth/c2pa-web/c2pa_worker?url";
import { buildC2paReport } from "./c2paReport";
import { parseMetadata } from "./metadata";
import type {
  LocalCheckReport,
  LocalCheckRequest,
  LocalWorkerRequest,
  LocalWorkerResponse,
} from "./protocol";
import { PRODUCTION_TRUST_ANCHORS_PEM } from "./trust/snapshot";

const workerScope = self as unknown as {
  postMessage(message: unknown): void;
  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
};

const MAX_ERROR_LENGTH = 300;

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

function clampError(message: string): string {
  return message.length > MAX_ERROR_LENGTH ? `${message.slice(0, MAX_ERROR_LENGTH)}…` : message;
}

function errorMessage(error: unknown): string {
  return clampError(error instanceof Error ? error.message : String(error));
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

async function handleCheck(request: LocalCheckRequest): Promise<void> {
  const started = Date.now();
  const local: LocalCheckReport = {
    c2pa: null,
    c2paError: null,
    metadata: null,
    metadataError: null,
  };

  try {
    local.metadata = await parseMetadata(await request.blob.arrayBuffer());
  } catch (error) {
    local.metadataError = errorMessage(error);
  }

  try {
    local.c2pa = await checkC2pa(request);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/RemoteManifestUrl/i.test(message)) {
      local.c2pa = buildC2paReport(null, { remoteManifestReferenced: true });
    } else {
      local.c2paError = errorMessage(error);
    }
  }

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
