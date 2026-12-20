// Minimal service worker: network-first for data, cache-first for shell.
// Data files MUST be fresh, so we hit the network first and only fall
// back to cached copies on failure.

const SHELL_CACHE = "cw-shell-v1";
const DATA_CACHE  = "cw-data-v1";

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
  self.skipWaiting();
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((names) =>
      Promise.all(names.filter((n) => ![SHELL_CACHE, DATA_CACHE].includes(n))
                        .map((n) => caches.delete(n)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (url.origin !== location.origin) return; // don't touch cross-origin (CDN, radar iframe)

  const isData = /\/data\/.*\.(json|jsonl)/.test(url.pathname) ||
                 /\/backtest\/.*\.json/.test(url.pathname);
  if (isData) {
    e.respondWith(
      fetch(e.request).then((r) => {
        const copy = r.clone();
        caches.open(DATA_CACHE).then((c) => c.put(e.request, copy)).catch(() => {});
        return r;
      }).catch(() => caches.match(e.request))
    );
    return;
  }

  // Shell: cache-first, fall back to network
  e.respondWith(
    caches.match(e.request).then((cached) => cached || fetch(e.request))
  );
});
