export type SocialPlatformId =
  | "instagram"
  | "x"
  | "facebook"
  | "tiktok"
  | "reddit"
  | "threads"
  | "pinterest"
  | "youtube"
  | "linkedin"
  | "bluesky";

export type SocialUrlGuidance = {
  platform: SocialPlatformId;
  platformName: string;
  tip: string;
  message: string;
};

export const URL_DOWNLOAD_FALLBACK_PHRASE = "Download it and drop the file here instead";

type PlatformRule = {
  platform: SocialPlatformId;
  platformName: string;
  matchesHost: (host: string) => boolean;
  lead: string;
  tip: string;
};

const EXACT_INSTAGRAM_HOSTS = new Set([
  "instagram.com",
  "www.instagram.com",
  "m.instagram.com",
  "l.instagram.com",
  "instagr.am",
  "www.instagr.am",
]);

const EXACT_X_HOSTS = new Set([
  "x.com",
  "www.x.com",
  "mobile.x.com",
  "twitter.com",
  "www.twitter.com",
  "mobile.twitter.com",
  "m.twitter.com",
  "t.co",
]);

const EXACT_FACEBOOK_HOSTS = new Set([
  "facebook.com",
  "www.facebook.com",
  "m.facebook.com",
  "mbasic.facebook.com",
  "web.facebook.com",
  "l.facebook.com",
  "lm.facebook.com",
  "fb.com",
  "www.fb.com",
  "fb.watch",
  "www.fb.watch",
]);

const EXACT_TIKTOK_HOSTS = new Set([
  "tiktok.com",
  "www.tiktok.com",
  "m.tiktok.com",
  "vm.tiktok.com",
  "vt.tiktok.com",
]);

const EXACT_REDDIT_HOSTS = new Set([
  "reddit.com",
  "www.reddit.com",
  "old.reddit.com",
  "new.reddit.com",
  "m.reddit.com",
  "np.reddit.com",
  "sh.reddit.com",
  "redd.it",
  "www.redd.it",
  "v.redd.it",
]);

const EXACT_THREADS_HOSTS = new Set([
  "threads.net",
  "www.threads.net",
  "threads.com",
  "www.threads.com",
]);

const EXACT_YOUTUBE_HOSTS = new Set([
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtu.be",
  "www.youtu.be",
]);

const EXACT_BLUESKY_HOSTS = new Set(["bsky.app", "www.bsky.app", "staging.bsky.app"]);

const PINTEREST_PAGE_PATTERN =
  /^(?:(?:www|m|[a-z]{2})\.)?pinterest\.(?:com|co\.uk|com\.au|ca|de|fr|jp|es|it|nz|ie|pt|nl|se|ch|at|dk|mx|cl|ph|kr|info)$/;

const LINKEDIN_PAGE_PATTERN = /^(?:(?:www|m|[a-z]{2})\.)?linkedin\.com$/;

const PLATFORM_RULES: readonly PlatformRule[] = [
  {
    platform: "instagram",
    platformName: "Instagram",
    matchesHost: (host) => EXACT_INSTAGRAM_HOSTS.has(host),
    lead: "Instagram links point to a post page, not the image file itself.",
    tip: "Open the post in Instagram and save the photo (or take a screenshot if Instagram won't let you save it).",
  },
  {
    platform: "x",
    platformName: "X (Twitter)",
    matchesHost: (host) => EXACT_X_HOSTS.has(host),
    lead: "X (Twitter) links point to a post page rather than the image file.",
    tip: "Open the post, tap or right-click the image, and choose Save image.",
  },
  {
    platform: "facebook",
    platformName: "Facebook",
    matchesHost: (host) => EXACT_FACEBOOK_HOSTS.has(host),
    lead: "Facebook links point to a post page rather than the image file.",
    tip: "Open the photo full size on Facebook, then choose Download or Save image.",
  },
  {
    platform: "tiktok",
    platformName: "TikTok",
    matchesHost: (host) => EXACT_TIKTOK_HOSTS.has(host),
    lead: "TikTok links point to a post or video page rather than a still image file.",
    tip: "Save the photo from the post (or pause on a video frame and save a screenshot).",
  },
  {
    platform: "reddit",
    platformName: "Reddit",
    matchesHost: (host) => EXACT_REDDIT_HOSTS.has(host),
    lead: "Reddit links point to a post page rather than the image file itself.",
    tip: "Click or tap the image in the Reddit post to open it, then save it to your device.",
  },
  {
    platform: "threads",
    platformName: "Threads",
    matchesHost: (host) => EXACT_THREADS_HOSTS.has(host),
    lead: "Threads links point to a post page rather than the image file.",
    tip: "Open the post in Threads, tap or right-click the photo, and save it to your device.",
  },
  {
    platform: "pinterest",
    platformName: "Pinterest",
    matchesHost: (host) =>
      host === "pin.it" || host === "www.pin.it" || PINTEREST_PAGE_PATTERN.test(host),
    lead: "Pinterest links point to a pin page rather than the image file.",
    tip: "Open the pin on Pinterest, select the three dots (...) menu, and choose Download image.",
  },
  {
    platform: "youtube",
    platformName: "YouTube",
    matchesHost: (host) => EXACT_YOUTUBE_HOSTS.has(host),
    lead: "YouTube links point to a video or channel page rather than a still image file.",
    tip: "Pause on the frame you want and save a screenshot, or save the thumbnail image first.",
  },
  {
    platform: "linkedin",
    platformName: "LinkedIn",
    matchesHost: (host) =>
      host === "lnkd.in" || host === "www.lnkd.in" || LINKEDIN_PAGE_PATTERN.test(host),
    lead: "LinkedIn links point to a post or profile page rather than the image file.",
    tip: "Open the post on LinkedIn, click or tap the image, and save it to your device.",
  },
  {
    platform: "bluesky",
    platformName: "Bluesky",
    matchesHost: (host) => EXACT_BLUESKY_HOSTS.has(host),
    lead: "Bluesky links point to a post page rather than the image file.",
    tip: "Open the post on Bluesky, click or tap the image to view it full size, and save it to your device.",
  },
];

function parseInputUrl(input: URL | string): URL | null {
  if (input instanceof URL) return input;
  const trimmed = input.trim();
  if (trimmed.length === 0) return null;
  try {
    return new URL(trimmed);
  } catch {
    return null;
  }
}

/**
 * Detects social-media and webpage post links before firing a doomed
 * cross-origin `fetch()`, while allowing direct image CDN asset hosts
 * (such as `pbs.twimg.com`, `i.redd.it`, `cdn.bsky.app`, `i.pinimg.com`,
 * `img.youtube.com`, `media.licdn.com`, `*.fbcdn.net`, `*.cdninstagram.com`)
 * to pass through.
 */
export function getSocialUrlGuidance(input: URL | string): SocialUrlGuidance | null {
  const url = parseInputUrl(input);
  if (!url) return null;
  if (url.protocol !== "https:" && url.protocol !== "http:") return null;

  const host = url.hostname.toLowerCase().replace(/\.+$/, "");
  for (const rule of PLATFORM_RULES) {
    if (rule.matchesHost(host)) {
      return {
        platform: rule.platform,
        platformName: rule.platformName,
        tip: rule.tip,
        message: `${rule.lead} ${rule.tip} ${URL_DOWNLOAD_FALLBACK_PHRASE}.`,
      };
    }
  }
  return null;
}
