import { describe, expect, it } from "vite-plus/test";
import { validateImageUrl } from "./urlInput";

const valid = "https://images.example.org/photo.png";

describe("validateImageUrl", () => {
  it("accepts a direct HTTPS link", () => {
    const result = validateImageUrl(valid);
    expect(result.ok).toBe(true);
    if (result.ok) expect(result.url.href).toBe(valid);
  });

  it("rejects non-HTTPS schemes", () => {
    expect(validateImageUrl("http://images.example.org/photo.png")).toMatchObject({
      ok: false,
      message: expect.stringMatching(/HTTPS/),
    });
    expect(validateImageUrl("file:///tmp/photo.png")).toMatchObject({ ok: false });
  });

  it("rejects embedded credentials and non-default ports", () => {
    expect(validateImageUrl("https://user:pass@images.example.org/photo.png")).toMatchObject({
      ok: false,
    });
    expect(validateImageUrl("https://images.example.org:8443/photo.png")).toMatchObject({
      ok: false,
    });
  });

  it("rejects IP literals and local or single-label hosts", () => {
    for (const host of [
      "https://93.184.216.34/photo.png",
      "https://[2001:db8::1]/photo.png",
      "https://localhost/photo.png",
      "https://camera.local/photo.png",
      "https://intranet/photo.png",
      "https://images.internal/photo.png",
      "https://localhost./photo.png",
      "https://camera.local./photo.png",
      "https://images.internal./photo.png",
    ]) {
      expect(validateImageUrl(host), host).toMatchObject({ ok: false });
    }
  });

  it("rejects empty, malformed and over-long input", () => {
    expect(validateImageUrl("")).toMatchObject({ ok: false });
    expect(validateImageUrl("not a url")).toMatchObject({ ok: false });
    expect(validateImageUrl(`https://images.example.org/${"a".repeat(2100)}`)).toMatchObject({
      ok: false,
      message: expect.stringMatching(/too long/),
    });
  });
});
