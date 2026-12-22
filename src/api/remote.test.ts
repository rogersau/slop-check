import { describe, expect, it, afterEach, vi } from "vite-plus/test";
import {
  parseRemoteEventLine,
  RemoteCheckProtocolError,
  RemoteCheckRequestError,
  runRemoteCheck,
  loadRemoteCapabilities,
  REMOTE_DEADLINE_MS,
} from "./remote";

const finding = {
  kind: "watermark",
  technique: "synthid",
  detection: "detected",
  validation: "not_applicable",
  scope: "generation",
  aiRelated: true,
  issuer: null,
  model: null,
  generatedAt: null,
  fieldPath: null,
  summary: "A provider watermark was detected.",
};

const result = {
  scanId: "scan",
  checkerId: "openai-provenance",
  location: "provider",
  status: "completed",
  findings: [finding],
  reasonCode: null,
  durationMs: 4,
  limitations: [],
};

const started = JSON.stringify({ type: "started", version: 1, sequence: 0, scanId: "scan" });
const checked = JSON.stringify({
  type: "check_result",
  version: 1,
  sequence: 1,
  scanId: "scan",
  result,
});
const complete = JSON.stringify({ type: "complete", version: 1, sequence: 2, scanId: "scan" });

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.useRealTimers();
});

function responseFor(chunks: string[], contentType = "application/x-ndjson"): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk));
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers: { "content-type": contentType } });
}

async function readEvents(): Promise<unknown[]> {
  globalThis.fetch = async () =>
    responseFor([`${started}\n${checked.slice(0, 80)}`, `${checked.slice(80)}\n${complete}`]);
  const events: unknown[] = [];
  for await (const event of runRemoteCheck(new Blob(["image"]), {
    scanId: "scan",
    providerId: "openai-provenance",
    policyVersion: "policy",
    mime: "image/png",
  })) {
    events.push(event);
  }
  return events;
}

describe("remote event parsing", () => {
  it("handles split chunks, multiple events per chunk and a trailing partial line", async () => {
    const events = await readEvents();
    expect(events).toHaveLength(3);
    expect(events[0]).toMatchObject({ type: "started" });
    expect(events[1]).toMatchObject({ type: "check_result", result });
    expect(events[2]).toMatchObject({ type: "complete" });
  });

  it("rejects malformed lines and unknown event types", () => {
    expect(() => parseRemoteEventLine("not json")).toThrow(RemoteCheckProtocolError);
    expect(() =>
      parseRemoteEventLine(
        JSON.stringify({ type: "unknown", version: 1, sequence: 0, scanId: "scan" }),
      ),
    ).toThrow(RemoteCheckProtocolError);
  });

  it("rejects non-increasing sequences", async () => {
    globalThis.fetch = async () => responseFor([`${started}\n${started}\n${complete}`]);
    const promise = (async () => {
      for await (const _event of runRemoteCheck(new Blob(["image"]), {
        scanId: "scan",
        providerId: "openai-provenance",
        policyVersion: "policy",
        mime: "image/png",
      })) {
        // Consume the stream to exercise incremental validation.
      }
    })();
    await expect(promise).rejects.toThrow(RemoteCheckProtocolError);
  });

  it("turns a non-2xx envelope into a bounded request error", async () => {
    globalThis.fetch = async () =>
      new Response(
        JSON.stringify({ error: "quota_exhausted", message: "secret upstream detail" }),
        {
          status: 429,
          headers: { "content-type": "application/json" },
        },
      );
    const promise = (async () => {
      for await (const _event of runRemoteCheck(new Blob(["image"]), {
        scanId: "scan",
        providerId: "openai-provenance",
        policyVersion: "policy",
        mime: "image/png",
      })) {
        // The request is expected to fail before a stream exists.
      }
    })();
    await expect(promise).rejects.toMatchObject({
      code: "quota_exhausted",
      message: expect.not.stringContaining("secret upstream detail"),
    } satisfies Partial<RemoteCheckRequestError>);
  });
});

const options = {
  scanId: "scan",
  providerId: "openai-provenance",
  policyVersion: "policy",
  mime: "image/png",
};
async function consume(): Promise<unknown[]> {
  const events: unknown[] = [];
  for await (const event of runRemoteCheck(new Blob(["image"]), options)) events.push(event);
  return events;
}

describe("remote transport boundaries", () => {
  it("stops a stalled provider and returns a clear timeout", async () => {
    vi.useFakeTimers();
    globalThis.fetch = async (_url, init) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener(
          "abort",
          () => reject(new DOMException("aborted", "AbortError")),
          { once: true },
        );
      });
    const check = expect(consume()).rejects.toMatchObject({ code: "timeout" });
    await vi.advanceTimersByTimeAsync(REMOTE_DEADLINE_MS);
    await check;
    expect(vi.getTimerCount()).toBe(0);
  });

  it("treats unsupported or oversized capability replies as unknown availability", async () => {
    globalThis.fetch = async () => new Response(JSON.stringify({ schemaVersion: 999 }));
    expect(await loadRemoteCapabilities()).toBeNull();
    globalThis.fetch = async () => new Response("x".repeat(70_000));
    expect(await loadRemoteCapabilities()).toBeNull();
  });
  it("rejects missing or duplicate starts even with increasing sequence numbers", async () => {
    const repeatedStart = started.replace('"sequence":0', '"sequence":2');
    for (const body of [
      `${checked}\n${started}\n${complete}`,
      `${started}\n${checked}\n${repeatedStart}`,
      `${started}\n${complete}`,
    ]) {
      globalThis.fetch = async () => responseFor([body]);
      await expect(consume()).rejects.toThrow(RemoteCheckProtocolError);
    }
  });

  it("rejects results for a different provider and error results containing detections", async () => {
    globalThis.fetch = async () =>
      responseFor([
        `${started}\n${checked.replace("openai-provenance", "other-provider")}\n${complete}`,
      ]);
    await expect(consume()).rejects.toThrow(RemoteCheckProtocolError);
    expect(() =>
      parseRemoteEventLine(checked.replace('"status":"completed"', '"status":"error"')),
    ).toThrow(RemoteCheckProtocolError);
  });

  it("bounds incomplete frames by UTF-8 bytes and cancels an oversized stream", async () => {
    let cancelled = false;
    globalThis.fetch = async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(new TextEncoder().encode("é".repeat(140_000)));
          },
          cancel() {
            cancelled = true;
          },
        }),
        { headers: { "content-type": "application/x-ndjson" } },
      );
    await expect(consume()).rejects.toThrow(RemoteCheckProtocolError);
    expect(cancelled).toBe(true);
  });

  it("rejects an unexpected content type", async () => {
    globalThis.fetch = async () =>
      responseFor([`${started}\n${checked}\n${complete}`], "text/html");
    await expect(consume()).rejects.toThrow(RemoteCheckProtocolError);
  });

  it("bounds the whole response even when individual lines are small", async () => {
    globalThis.fetch = async () => responseFor([`${started}\n`, " \n".repeat(530_000)]);
    await expect(consume()).rejects.toThrow(RemoteCheckProtocolError);
  });
});
