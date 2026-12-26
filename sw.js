// Cool Weather service worker. Shell is cache-first; data and live
// API responses are network-only (no caching) so observations stay
// honest. Bump the cache versions to invalidate stale v1 caches.

const SHELL_CACHE = "cw-shell-v11";
const DATA_CACHE  = "cw-data-v11";

const SHELL_ASSETS = [
  ".",
  "index.html",
  "tracker.html",
  "manifest.webmanifest",
];

self.addEventListener("install", (e) => {
  e.waitUntil(
    caches.open(SHELL_CACHE).then((c) => c.addAll(SHELL_ASSETS)).catch(() => {})
  );
  // Activate immediately — overrides any cached v1/v2 shell.
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    // Clean up every old cache that isn't the current version
    const names = await caches.keys();
    await Promise.all(
      names.filter((n) => ![SHELL_CACHE, DATA_CACHE].includes(n))
           .map((n) => caches.delete(n))
    );
    await self.clients.claim();
    // Force every open client to reload so they drop stale HTML.
    const clients = await self.clients.matchAll({ type: "window" });
    for (const c of clients) {
      try { c.navigate(c.url); } catch { /* best-effort */ }
    }
  })());
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  // Never cache cross-origin (CDN, Open-Meteo, RainViewer, tile servers)
  if (url.origin !== location.origin) return;

  // Data endpoints: NETWORK ONLY — observations and forecasts must not
  // return cached copies from a previous day.
  const isData = /\/data\/.*\.(json|jsonl)/.test(url.pathname) ||
                 /\/backtest\/.*\.json/.test(url.pathname);
  if (isData) {
    e.respondWith(fetch(e.request).catch(() => Response.error()));
    return;
  }

  // Shell: cache-first with network update
  e.respondWith(
    caches.match(e.request).then((cached) => {
      const fetcher = fetch(e.request).then((r) => {
        if (r.ok) {
          const copy = r.clone();
          caches.open(SHELL_CACHE).then((c) => c.put(e.request, copy)).catch(() => {});
        }
        return r;
      }).catch(() => cached);
      return cached || fetcher;
    })
  );
});
