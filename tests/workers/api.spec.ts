import { SELF } from "cloudflare:test";
import { describe, expect, it } from "vite-plus/test";

const ORIGIN = "https://image-provenance.example";

async function get(path: string, init: RequestInit = {}): Promise<Response> {
  return SELF.fetch(`${ORIGIN}${path}`, init);
}

describe("GET /api/capabilities", () => {
  it("reports local checkers available and every remote provider disabled with a reason", async () => {
    const response = await get("/api/capabilities");
    expect(response.status).toBe(200);
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(response.headers.get("x-content-type-options")).toBe("nosniff");

    const body = (await response.json()) as {
      schemaVersion: number;
      checkers: { id: string; kind: string; available: boolean; reasonCode: string | null }[];
    };
    expect(body.schemaVersion).toBe(1);

    const local = body.checkers.filter((checker) => checker.kind === "local");
    expect(local.every((checker) => checker.available)).toBe(true);

    const remote = body.checkers.filter((checker) => checker.kind === "remote");
    expect(remote.length).toBeGreaterThan(0);
    for (const checker of remote) {
      expect(checker.available).toBe(false);
      expect(checker.reasonCode).not.toBeNull();
    }

    const openai = body.checkers.find((checker) => checker.id === "openai-provenance");
    expect(openai?.available).toBe(false);
    expect(openai?.reasonCode).toBe("public_activation_not_approved");
  });

  it("reports OpenAI available in local development when every gate is set", async () => {
    const { handleRequest } = await import("../../worker/index");
    const response = await handleRequest(new Request("https://image-provenance.example/api/capabilities"), {
      ENVIRONMENT: "development",
      OPENAI_API_KEY: "test-key-not-real",
      OPENAI_FEATURE_FLAG: "true",
      OPENAI_DAILY_QUOTA: "20",
    });
    expect(response.status).toBe(200);
    const body = (await response.json()) as {
      checkers: { id: string; available: boolean; techniques: string[] }[];
    };
    const openai = body.checkers.find((checker) => checker.id === "openai-provenance");
    expect(openai?.available).toBe(true);
    expect(openai?.techniques).toEqual(["c2pa", "synthid"]);
    const text = JSON.stringify(body);
    expect(text).not.toContain("test-key-not-real");
  });

  it("does not expose credentials, private ids or provider URLs", async () => {
    const response = await get("/api/capabilities");
    const text = await response.text();
    expect(text).not.toMatch(/sk-|bearer|api[_-]?key|account[_-]?id|https:\/\//i);
  });

  it("rejects non-GET methods", async () => {
    const response = await get("/api/capabilities", { method: "POST" });
    expect(response.status).toBe(405);
  });
});

describe("POST /api/check", () => {
  it("fails closed without reading image bytes", async () => {
    const response = await get("/api/check", {
      method: "POST",
      headers: { Origin: ORIGIN, "content-type": "image/png" },
      body: new Uint8Array([0x89, 0x50, 0x4e, 0x47]),
    });
    expect(response.status).toBe(503);
    const body = (await response.json()) as { error: string };
    expect(body.error).toBe("remote_checks_disabled");
    expect(response.headers.get("cache-control")).toBe("no-store");
  });

  it("rejects a forged origin before doing any work", async () => {
    const response = await get("/api/check", {
      method: "POST",
      headers: { Origin: "https://evil.example" },
      body: new Uint8Array([1, 2, 3]),
    });
    expect(response.status).toBe(403);
  });

  it("rejects requests without an origin", async () => {
    const response = await get("/api/check", { method: "POST", body: new Uint8Array([1]) });
    expect(response.status).toBe(403);
  });

  it("rejects GET", async () => {
    const response = await get("/api/check");
    expect(response.status).toBe(405);
  });
});

describe("unknown API routes", () => {
  it("returns a JSON envelope without leaking internals", async () => {
    const response = await get("/api/anything");
    expect(response.status).toBe(404);
    const body = (await response.json()) as { error: string; message: string };
    expect(body.error).toBe("not_found");
    expect(JSON.stringify(body)).not.toMatch(/stack|worker|\.ts/i);
  });
});
