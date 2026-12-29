import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { runInNewContext } from "node:vm";
import { describe, expect, it, vi } from "vite-plus/test";

const SW_PATH = resolve(import.meta.dirname, "../../public/sw.js");
const MANIFEST_PATH = resolve(import.meta.dirname, "../../public/manifest.webmanifest");

type MockRequest = {
  url: string;
  method: string;
  mode?: string;
};

type FetchEventMock = {
  request: MockRequest;
  respondWith: (promise: Promise<Response>) => void;
  waitUntil: (promise: Promise<unknown>) => void;
};

function createSwHarness(fetchImpl: (req: MockRequest) => Promise<Response>) {
  const store = new Map<string, Map<string, Response>>();
  const listeners = new Map<string, (event: unknown) => void>();

  function getBucket(name: string): Map<string, Response> {
    let bucket = store.get(name);
    if (!bucket) {
      bucket = new Map();
      store.set(name, bucket);
    }
    return bucket;
  }

  function keyOf(req: string | MockRequest): string {
    if (typeof req === "string") {
      return req.startsWith("http") ? req : `https://slop.example${req}`;
    }
    return req.url;
  }

  const caches = {
    async open(name: string) {
      const bucket = getBucket(name);
      return {
        async addAll(urls: string[]) {
          for (const url of urls) {
            bucket.set(keyOf(url), new Response(`precached:${url}`, { status: 200 }));
          }
        },
        async match(req: string | MockRequest) {
          return bucket.get(keyOf(req))?.clone();
        },
        async put(req: string | MockRequest, response: Response) {
          bucket.set(keyOf(req), response.clone());
        },
      };
    },
    async match(req: string | MockRequest) {
      const key = keyOf(req);
      for (const bucket of store.values()) {
        const hit = bucket.get(key);
        if (hit) return hit.clone();
      }
      return undefined;
    },
    async keys() {
      return Array.from(store.keys());
    },
    async delete(name: string) {
      return store.delete(name);
    },
  };

  const selfObj = {
    location: { origin: "https://slop.example" },
    addEventListener(type: string, handler: (event: unknown) => void) {
      listeners.set(type, handler);
    },
    skipWaiting: vi.fn(async () => undefined),
    clients: { claim: vi.fn(async () => undefined) },
  };

  const source = readFileSync(SW_PATH, "utf8");
  runInNewContext(source, {
    self: selfObj,
    caches,
    fetch: fetchImpl,
    URL,
    Response,
    Promise,
  });

  async function dispatchFetch(request: MockRequest): Promise<{
    handled: boolean;
    response?: Response;
    waitUntilPromises: Promise<unknown>[];
  }> {
    const handler = listeners.get("fetch");
    if (!handler) throw new Error("fetch listener not registered");

    const pending: { response: Promise<Response> | null } = { response: null };
    const waitUntilPromises: Promise<unknown>[] = [];
    const event: FetchEventMock = {
      request,
      respondWith(promise) {
        pending.response = promise;
      },
      waitUntil(promise) {
        waitUntilPromises.push(promise);
      },
    };
    handler(event);
    if (!pending.response) return { handled: false, waitUntilPromises };
    const response = await pending.response;
    return { handled: true, response, waitUntilPromises };
  }

  return { store, caches, listeners, dispatchFetch };
}

function basicResponse(body: string, status = 200): Response {
  const response = new Response(body, { status });
  Object.defineProperty(response, "type", { value: "basic" });
  return response;
}

describe("public/sw.js", () => {
  it("returns 503 Offline on navigation failure when '/' is not cached, and cached '/' when present", async () => {
    const harness = createSwHarness(async () => {
      throw new TypeError("Network offline");
    });

    const uncached = await harness.dispatchFetch({
      url: "https://slop.example/",
      method: "GET",
      mode: "navigate",
    });
    expect(uncached.handled).toBe(true);
    expect(uncached.response?.status).toBe(503);
    expect(await uncached.response?.text()).toBe("Offline");

    const cache = await harness.caches.open("slop-check-shell-v5");
    await cache.put("/", basicResponse("<html>cached-shell</html>"));

    const cached = await harness.dispatchFetch({
      url: "https://slop.example/",
      method: "GET",
      mode: "navigate",
    });
    expect(cached.handled).toBe(true);
    expect(cached.response?.status).toBe(200);
    expect(await cached.response?.text()).toBe("<html>cached-shell</html>");
  });

  it("never intercepts /api/*, POST requests, or cross-origin requests", async () => {
    const fetchSpy = vi.fn(async () => basicResponse("ok"));
    const harness = createSwHarness(fetchSpy);

    const api = await harness.dispatchFetch({
      url: "https://slop.example/api/capabilities",
      method: "GET",
    });
    const post = await harness.dispatchFetch({
      url: "https://slop.example/share-target",
      method: "POST",
    });
    const external = await harness.dispatchFetch({
      url: "https://other.example.org/photo.png",
      method: "GET",
    });

    expect(api.handled).toBe(false);
    expect(post.handled).toBe(false);
    expect(external.handled).toBe(false);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("uses stale-while-revalidate for unhashed static files", async () => {
    const fetchSpy = vi.fn(async () => basicResponse("fresh-manifest"));
    const harness = createSwHarness(fetchSpy);

    const cache = await harness.caches.open("slop-check-shell-v5");
    await cache.put("https://slop.example/manifest.webmanifest", basicResponse("stale-manifest"));

    const first = await harness.dispatchFetch({
      url: "https://slop.example/manifest.webmanifest",
      method: "GET",
    });
    expect(first.handled).toBe(true);
    expect(await first.response?.text()).toBe("stale-manifest");

    await Promise.all(first.waitUntilPromises);
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    const second = await harness.dispatchFetch({
      url: "https://slop.example/manifest.webmanifest",
      method: "GET",
    });
    expect(await second.response?.text()).toBe("fresh-manifest");
  });
});

describe("public/manifest.webmanifest", () => {
  it("declares local file_handlers for JPEG/PNG/WebP/AVIF and omits POST share_target", () => {
    const manifest = JSON.parse(readFileSync(MANIFEST_PATH, "utf8")) as Record<string, unknown>;
    expect(manifest.share_target).toBeUndefined();
    expect(manifest.file_handlers).toEqual([
      {
        action: "/",
        accept: {
          "image/jpeg": [".jpg", ".jpeg", ".jpe"],
          "image/png": [".png"],
          "image/webp": [".webp"],
          "image/avif": [".avif"],
        },
      },
    ]);
  });
});
