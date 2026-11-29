// Only the public app shell is cached; private requests always go to the server.
const cacheName = 'qwen-studio-shell-v10';
const shell = ['/', '/studio.js', '/history.js','/selection.js', '/garment.js', '/studio.css', '/manifest.webmanifest','/icon.png','/icon512.png'];
self.addEventListener('install', event => event.waitUntil(caches.open(cacheName).then(cache => cache.addAll(shell))));
self.addEventListener('activate', event => event.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k.startsWith('qwen-studio-shell-') && k !== cacheName).map(k => caches.delete(k))))));
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method === 'GET' && url.origin === self.location.origin && shell.includes(url.pathname)) {
    event.respondWith(fetch(event.request).catch(() => caches.match(event.request)));
  }
});
