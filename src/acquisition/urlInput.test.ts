import { afterEach, describe, expect, it, vi } from "vite-plus/test";
import { acquireImageFromUrl, URL_DOWNLOAD_FALLBACK_PHRASE, validateImageUrl } from "./urlInput";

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

  it("keeps security validations ahead of social URL guidance", () => {
    expect(validateImageUrl("http://www.instagram.com/p/123/")).toMatchObject({
      ok: false,
      message: expect.stringMatching(/HTTPS/),
    });
    expect(validateImageUrl("https://user:pass@x.com/user/status/1")).toMatchObject({
      ok: false,
      message: expect.stringMatching(/username or password/),
    });
    expect(validateImageUrl("https://www.reddit.com:8443/r/pics/")).toMatchObject({
      ok: false,
      message: expect.stringMatching(/port/),
    });
  });

  it("attaches optional pre-fetch guidance for valid HTTPS social links", () => {
    const social = validateImageUrl("https://www.instagram.com/p/C9abc/");
    expect(social.ok).toBe(true);
    if (social.ok) {
      expect(social.guidance?.platform).toBe("instagram");
      expect(social.guidance?.message).toContain(URL_DOWNLOAD_FALLBACK_PHRASE);
    }

    const directCdn = validateImageUrl("https://pbs.twimg.com/media/abc.jpg");
    expect(directCdn.ok).toBe(true);
    if (directCdn.ok) {
      expect(directCdn.guidance).toBeUndefined();
    }
  });
});

describe("acquireImageFromUrl", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("returns platform guidance without calling fetch() for social page URLs", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const controller = new AbortController();

    const urls = [
      "https://www.instagram.com/p/C9abc/",
      "https://x.com/user/status/12345",
      "https://www.reddit.com/r/pics/comments/abc/test/",
      "https://bsky.app/profile/alice.bsky.social/post/123",
    ];

    for (const raw of urls) {
      const result = await acquireImageFromUrl(new URL(raw), controller.signal);
      expect(result.ok, raw).toBe(false);
      if (!result.ok) {
        expect(result.code, raw).toBe("blocked");
        expect(result.message, raw).toContain(URL_DOWNLOAD_FALLBACK_PHRASE);
        expect(result.guidance, raw).toBeDefined();
      }
    }

    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("still fetches direct image CDN URLs with strict no-referrer/no-redirect options", async () => {
    const payload = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response(payload, { status: 200 }));

    const result = await acquireImageFromUrl(
      new URL("https://pbs.twimg.com/media/ABC123.png"),
      new AbortController().signal,
    );

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy).toHaveBeenCalledWith(
      "https://pbs.twimg.com/media/ABC123.png",
      expect.objectContaining({
        mode: "cors",
        credentials: "omit",
        referrerPolicy: "no-referrer",
        cache: "no-store",
        redirect: "error",
      }),
    );
    expect(result.ok).toBe(true);
    if (result.ok) {
      expect(new Uint8Array(await result.blob.arrayBuffer())).toEqual(payload);
    }
  });

  it("returns cancelled immediately without fetching when signal is already aborted", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const controller = new AbortController();
    controller.abort();

    const result = await acquireImageFromUrl(
      new URL("https://images.example.org/photo.png"),
      controller.signal,
    );
    expect(result).toMatchObject({ ok: false, code: "cancelled" });
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
