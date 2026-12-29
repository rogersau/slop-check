// Static-shell-only Service Worker for offline local provenance checks.
// Privacy guarantee: NEVER caches /api/*, POSTs, Turnstile, user images, or scan results.
// Only the same-origin static app shell and public icons are cached.
const CACHE_NAME = "slop-check-app-shell-v2";
const PRECACHE_URLS = [
  "/",
  "/app",
  "/app/app.css",
  "/app/app.js",
  "/app/wasm.js",
  "/app/theme.js",
  "/app/dom.js",
  "/app/icons.js",
  "/app/intake.js",
  "/app/session.js",
  "/app/result.js",
  "/app/forensics.js",
  "/app/loupe.js",
  "/app/compare.js",
  "/app/drawers.js",
  "/app/privacy.js",
  "/app/keyboard.js",
  "/app/pwa.js",
  "/app/visual-model.js",
  "/app/spotter.js",
  "/app/dialogs.js",
  "/manifest.webmanifest",
  "/favicon.svg",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/icons/maskable-512.png",
  "/icons/apple-touch-icon.png",
];

function offlineResponse() {
  return new Response("Offline", { status: 503, headers: { "Content-Type": "text/plain; charset=utf-8" } });
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(PRECACHE_URLS))
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter(
              (key) =>
                (key.startsWith("image-provenance-shell-") ||
                  key.startsWith("slop-check-shell-") ||
                  key.startsWith("slop-check-app-shell-")) &&
                key !== CACHE_NAME,
            )
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

function isCacheableStatic(url) {
  const p = url.pathname;
  // Never cache model weights, same-origin ONNX Runtime Web files, or API
  // responses in the shell cache. `visual-model.js` owns its dedicated Cache
  // API store (`slop-check-visual-models-v2`) for verified model bytes.
  if (p.startsWith("/models/") || p.startsWith("/app/ort/") || p.startsWith("/api/")) return false;
  if (p === "/" || p === "/app" || p === "/manifest.webmanifest" || p === "/favicon.svg") return true;
  if (p.startsWith("/app/")) {
    // Never cache Wasm/trust PEM bytes through the generic shell cache:
    // only the static JS/CSS shell files are precached on demand here.
    return p.endsWith(".js") || p.endsWith(".css");
  }
  if (p.startsWith("/icons/")) return true;
  return false;
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return;
  if (url.pathname.startsWith("/models/") || url.pathname.startsWith("/app/ort/")) return;
  if (url.pathname === "/health" || url.pathname.startsWith("/sample")) return;

  if (request.mode === "navigate") {
    // Only the interactive app shell at / and /app is cached; /zero-js and all
    // server-rendered pages are left strictly network-only.
    if (url.pathname !== "/" && url.pathname !== "/app") return;
    const cacheKey = url.pathname === "/app" ? "/app" : "/";
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response.ok && response.type === "basic") {
            const copy = response.clone();
            event.waitUntil(
              caches
                .open(CACHE_NAME)
                .then((cache) => cache.put(cacheKey, copy))
                .catch(() => undefined),
            );
          }
          return response;
        })
        .catch(() =>
          caches
            .match(cacheKey)
            .then((cached) => cached || offlineResponse())
            .catch(() => offlineResponse()),
        ),
    );
    return;
  }

  if (!isCacheableStatic(url)) return;

  event.respondWith(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        cache.match(request).then((cached) => {
          const networkUpdate = fetch(request)
            .then((response) => {
              if (response.ok && response.type === "basic") {
                event.waitUntil(cache.put(request, response.clone()).catch(() => undefined));
              }
              return response;
            })
            .catch(() => null);

          if (cached) {
            event.waitUntil(networkUpdate);
            return cached;
          }
          return networkUpdate.then((response) => response || offlineResponse());
        }),
      )
      .catch(() => offlineResponse()),
  );
});
