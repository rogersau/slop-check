// Progressive Web App glue: same-origin static-shell Service Worker, offline
// indicator, and launchQueue file handlers. Never caches /api/*, POSTs, user
// images, or scan results.

export function initPwa(ctx = {}) {
  const statusEl = document.getElementById("app-status-stamp");
  const updateOnline = () => {
    const offline = typeof navigator !== "undefined" && navigator.onLine === false;
    document.body.dataset.offline = offline ? "true" : "false";
    if (statusEl) {
      const base = offline ? "Offline · local checks ready" : "On this device · 0 bytes sent";
      statusEl.lastChild.textContent = base;
      statusEl.classList.toggle("offline-chip", offline);
    }
  };
  updateOnline();
  window.addEventListener("online", updateOnline);
  window.addEventListener("offline", updateOnline);

  if ("serviceWorker" in navigator) {
    const register = () => {
      navigator.serviceWorker
        .register("/sw.js", { scope: "/" })
        .then((registration) => {
          if (registration && registration.waiting) {
            // Let the new shell activate on the next navigation; no forced reload.
          }
        })
        .catch(() => {
          // Service worker registration is optional and fails closed offline.
        });
    };
    if (document.readyState === "complete") register();
    else window.addEventListener("load", register, { once: true });
  }

  if ("launchQueue" in window && typeof window.launchQueue.setConsumer === "function") {
    try {
      window.launchQueue.setConsumer(async (launchParams) => {
        if (!launchParams || !Array.isArray(launchParams.files) || launchParams.files.length === 0) return;
        const files = [];
        for (const handle of launchParams.files) {
          try {
            const file = await handle.getFile();
            if (file) files.push(file);
          } catch {
            // Skip unreadable launched files.
          }
        }
        if (files.length > 0 && typeof ctx.ingestFiles === "function") ctx.ingestFiles(files, "file");
      });
    } catch {
      // launchQueue is best-effort.
    }
  }
}
