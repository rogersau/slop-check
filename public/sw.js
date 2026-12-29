// Static-shell-only Service Worker for offline local provenance checks.
// Privacy guarantee: NEVER caches /api/* requests, Turnstile, POST requests, user images, or scan results.
const CACHE_NAME = "slop-check-shell-v5";
const PRECACHE_URLS = [
  "/",
  "/theme-boot.js",
  "/manifest.webmanifest",
  "/favicon.svg",
  "/icons/icon-192.png",
  "/icons/icon-512.png",
  "/icons/maskable-512.png",
];

function offlineResponse() {
  return new Response("Offline", { status: 503 });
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
                  key.startsWith("slop-check-shell-")) &&
                key !== CACHE_NAME,
            )
            .map((key) => caches.delete(key)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return;

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response.ok && response.type === "basic") {
            const copy = response.clone();
            event.waitUntil(
              caches
                .open(CACHE_NAME)
                .then((cache) => cache.put("/", copy))
                .catch(() => undefined),
            );
          }
          return response;
        })
        .catch(() =>
          caches
            .match("/")
            .then((cached) => cached || offlineResponse())
            .catch(() => offlineResponse()),
        ),
    );
    return;
  }

  const isHashedAsset = url.pathname.startsWith("/assets/");
  const isUnhashedStatic =
    url.pathname.startsWith("/icons/") ||
    url.pathname.startsWith("/examples/") ||
    url.pathname === "/favicon.svg" ||
    url.pathname === "/theme-boot.js" ||
    url.pathname === "/manifest.webmanifest";

  if (isHashedAsset) {
    event.respondWith(
      caches
        .open(CACHE_NAME)
        .then((cache) =>
          cache.match(request).then((cached) => {
            if (cached) return cached;
            return fetch(request)
              .then((response) => {
                if (response.ok && response.type === "basic") {
                  event.waitUntil(cache.put(request, response.clone()).catch(() => undefined));
                }
                return response;
              })
              .catch(() => offlineResponse());
          }),
        )
        .catch(() => offlineResponse()),
    );
    return;
  }

  if (isUnhashedStatic) {
    event.respondWith(
      caches
        .open(CACHE_NAME)
        .then((cache) =>
          cache.match(request).then((cached) => {
            const networkUpdate = fetch(request)
              .then((response) => {
                if (response.ok && response.type === "basic") {
                  void cache.put(request, response.clone()).catch(() => undefined);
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
  }
});
