// アプリとして入れたときの裏方。一度読んだファイルを端末に残し、電波がないときはそれで動かす。
// つながっているときは必ず新しいファイルを使う。古い物を先に出すと、更新の途中で新旧が混ざって壊れるため。
const NAME = 'reversi3d', STORE = NAME + '-1';
// 中身が変わらない外の部品(3Dと文字)。残してあれば、そのまま使う
const FIXED = /^https:\/\/(cdn\.jsdelivr\.net\/npm\/three@|fonts\.gstatic\.com\/)/, OUTSIDE = /^https:\/\/fonts\.googleapis\.com\//;
const THREE = 'https://cdn.jsdelivr.net/npm/three@0.170.0/'; // index.html の importmap と同じ版にする
const CORE = ['./', 'app.js', 'view3d.js', 'ai.js', 'brain.js', 'engine.js', 'eval-worker.js', 'levels.js', 'rules.js', 'engine.wasm', 'model.bin', 'manifest.webmanifest', 'images/app/192.png',
  ...['build/three.module', 'examples/jsm/environments/RoomEnvironment', 'examples/jsm/geometries/RoundedBoxGeometry'].map((f) => `${THREE}${f}.js`)];

const keyOf = (href) => { const u = new URL(href, self.registration.scope); return u.origin === location.origin ? u.origin + u.pathname : u.href; }; // ?v= などが付いていても、同じファイル
const mark = (r) => r.headers.get('etag') || r.headers.get('last-modified');
async function keep(key, res) {
  const store = await caches.open(STORE), old = await store.match(key), now = mark(res);
  if (old && now && mark(old) === now) { await res.body?.cancel(); return; } // 変わっていなければ、書き直さない
  await store.put(key, res);
}
async function save(list) {
  for (const f of list) try { const r = await fetch(new URL(f, self.registration.scope)); if (r.status === 200) await keep(keyOf(r.url || f), r); } catch { /* 次に開いたときに、また試す */ }
}

self.addEventListener('install', (e) => { self.skipWaiting(); e.waitUntil(save(CORE)); });
self.addEventListener('activate', (e) => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith(NAME + '-') && k !== STORE) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('fetch', (e) => {
  const q = e.request, mine = q.url.startsWith(self.registration.scope), fixed = FIXED.test(q.url);
  if (q.method !== 'GET' || q.headers.has('range') || !(mine || fixed || OUTSIDE.test(q.url))) return;
  const key = keyOf(q.url);
  e.respondWith((async () => {
    const saved = async () => (await caches.open(STORE)).match(key);
    if (fixed) { const old = await saved(); if (old) return old; }
    let res;
    try { res = await fetch(q); } catch (err) {
      const old = await saved();
      if (old) return old;
      throw err;
    }
    if (res.status === 200 && (res.type === 'basic' || res.type === 'cors')) e.waitUntil(keep(key, res.clone()).catch(() => {})); // 端末の空きがなくても、遊ぶのには困らない
    return res;
  })());
});
