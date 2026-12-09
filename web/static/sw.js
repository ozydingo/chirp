// Offline support: serve the page from the network when it answers quickly, otherwise from the cache.
// Network first, so a new version shows up on the next online visit without bumping a cache name.
const CACHE = "chirp";
const SHELL = ["./", "manifest.webmanifest", "icon.svg", "icon-192.png", "icon-512.png", "apple-touch-icon.png"];
const NETWORK_WAIT_MS = 3000;

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const key = req.mode === "navigate" ? "./" : req;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const net = fetch(req).then((res) => {
      if (res.ok || res.type === "opaque") cache.put(key, res.clone());
      return res;
    });
    const timeout = new Promise((ok) => setTimeout(ok, NETWORK_WAIT_MS));
    const fast = await Promise.race([net.catch(() => null), timeout]);
    if (fast) return fast;
    const cached = await cache.match(key);
    return cached || net;
  })());
});
