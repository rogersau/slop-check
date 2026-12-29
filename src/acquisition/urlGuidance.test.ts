import { describe, expect, it } from "vite-plus/test";
import {
  getSocialUrlGuidance,
  URL_DOWNLOAD_FALLBACK_PHRASE,
  type SocialPlatformId,
} from "./urlGuidance";

describe("getSocialUrlGuidance", () => {
  it("detects post/page links for all supported social platforms with platform-specific tips", () => {
    const cases: { url: string; platform: SocialPlatformId; platformName: string }[] = [
      {
        url: "https://www.instagram.com/p/C9abc123/",
        platform: "instagram",
        platformName: "Instagram",
      },
      { url: "https://instagr.am/p/C9abc123/", platform: "instagram", platformName: "Instagram" },
      {
        url: "https://x.com/example/status/1234567890",
        platform: "x",
        platformName: "X (Twitter)",
      },
      {
        url: "https://twitter.com/example/status/1234567890",
        platform: "x",
        platformName: "X (Twitter)",
      },
      { url: "https://mobile.x.com/example/status/1", platform: "x", platformName: "X (Twitter)" },
      { url: "https://t.co/abcdef", platform: "x", platformName: "X (Twitter)" },
      {
        url: "https://www.facebook.com/photo/?fbid=12345",
        platform: "facebook",
        platformName: "Facebook",
      },
      {
        url: "https://m.facebook.com/story.php?id=1",
        platform: "facebook",
        platformName: "Facebook",
      },
      { url: "https://fb.watch/abc123/", platform: "facebook", platformName: "Facebook" },
      {
        url: "https://www.tiktok.com/@creator/photo/123456789",
        platform: "tiktok",
        platformName: "TikTok",
      },
      { url: "https://vm.tiktok.com/ZM12345/", platform: "tiktok", platformName: "TikTok" },
      {
        url: "https://www.reddit.com/r/pics/comments/abc123/example/",
        platform: "reddit",
        platformName: "Reddit",
      },
      {
        url: "https://old.reddit.com/r/pics/comments/abc/",
        platform: "reddit",
        platformName: "Reddit",
      },
      { url: "https://redd.it/abc123", platform: "reddit", platformName: "Reddit" },
      { url: "https://v.redd.it/xyz987", platform: "reddit", platformName: "Reddit" },
      {
        url: "https://www.threads.net/@user/post/C12345",
        platform: "threads",
        platformName: "Threads",
      },
      {
        url: "https://www.threads.com/@user/post/C12345",
        platform: "threads",
        platformName: "Threads",
      },
      {
        url: "https://www.pinterest.com/pin/123456789/",
        platform: "pinterest",
        platformName: "Pinterest",
      },
      {
        url: "https://www.pinterest.co.uk/pin/123456789/",
        platform: "pinterest",
        platformName: "Pinterest",
      },
      { url: "https://pin.it/abc123", platform: "pinterest", platformName: "Pinterest" },
      {
        url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        platform: "youtube",
        platformName: "YouTube",
      },
      { url: "https://youtu.be/dQw4w9WgXcQ", platform: "youtube", platformName: "YouTube" },
      {
        url: "https://www.linkedin.com/posts/example_activity-123/",
        platform: "linkedin",
        platformName: "LinkedIn",
      },
      { url: "https://au.linkedin.com/in/example", platform: "linkedin", platformName: "LinkedIn" },
      { url: "https://lnkd.in/abc123", platform: "linkedin", platformName: "LinkedIn" },
      {
        url: "https://bsky.app/profile/example.bsky.social/post/123abc",
        platform: "bluesky",
        platformName: "Bluesky",
      },
    ];

    for (const item of cases) {
      const guidance = getSocialUrlGuidance(item.url);
      expect(guidance, item.url).not.toBeNull();
      expect(guidance?.platform, item.url).toBe(item.platform);
      expect(guidance?.platformName, item.url).toBe(item.platformName);
      expect(guidance?.tip.length, item.url).toBeGreaterThan(15);
      expect(guidance?.message, item.url).toContain(URL_DOWNLOAD_FALLBACK_PHRASE);
    }
  });

  it("handles uppercase hosts, trailing dots, and URL instances", () => {
    const guidance = getSocialUrlGuidance(new URL("https://WWW.INSTAGRAM.COM./p/ABC/"));
    expect(guidance?.platform).toBe("instagram");
    expect(guidance?.message).toContain(URL_DOWNLOAD_FALLBACK_PHRASE);
  });

  it("allows direct image CDN assets and ordinary websites through", () => {
    const directAssets = [
      "https://scontent-syd2-1.cdninstagram.com/v/t51.2885-15/photo.jpg",
      "https://pbs.twimg.com/media/ABC123.jpg?format=jpg&name=large",
      "https://scontent.xx.fbcdn.net/v/t39.30808-6/photo.jpg",
      "https://p16-sign-sg.tiktokcdn.com/obj/tos-maliva-p-0068/image.webp",
      "https://i.redd.it/abc123.jpg",
      "https://preview.redd.it/abc123.png?auto=webp&s=123",
      "https://external-preview.redd.it/abc123.jpg",
      "https://i.pinimg.com/originals/aa/bb/cc/photo.jpg",
      "https://i.ytimg.com/vi/dQw4w9WgXcQ/maxresdefault.jpg",
      "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
      "https://yt3.ggpht.com/ytc/avatar.jpg",
      "https://media.licdn.com/dms/image/v2/photo.jpg",
      "https://cdn.bsky.app/img/feed_fullsize/plain/did:plc:abc/bafkrei@jpeg",
      "https://images.example.org/photo.png",
      "https://fixture.example.org/page.html",
    ];

    for (const url of directAssets) {
      expect(getSocialUrlGuidance(url), url).toBeNull();
    }
  });

  it("returns null safely for empty, malformed, or non-HTTP(S) inputs", () => {
    expect(getSocialUrlGuidance("")).toBeNull();
    expect(getSocialUrlGuidance("not a url")).toBeNull();
    expect(getSocialUrlGuidance("file:///tmp/instagram.com/photo.png")).toBeNull();
    expect(getSocialUrlGuidance("javascript:alert(1)")).toBeNull();
  });
});
