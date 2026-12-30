// 3D の盤。表示と、どこを押したかを伝えることだけを受け持つ（ルールと AI は知らない）。
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

const PI = Math.PI, V3 = (x, y, z) => new THREE.Vector3(x, y, z), clamp = (v, a, b) => Math.min(b, Math.max(a, v)), damp = (dt, k) => 1 - Math.exp(-dt * k);
const LITE = matchMedia("(pointer:coarse)").matches, CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** 舞台（光・カメラ・ドラッグで向きを変える・動いている間だけ描く）。 */
function stage(frame, { near, front, limit, points, center, lost, tap, move, step }) {
  const R = new THREE.WebGLRenderer({ antialias: true, alpha: true }), cv = R.domElement;
  cv.id = "view3d"; cv.ariaHidden = "true"; frame.append(cv);
  R.setPixelRatio(Math.min(devicePixelRatio, 2));
  R.toneMapping = THREE.NeutralToneMapping;
  R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, .1, 100);
  const pm = new THREE.PMREMGenerator(R); scene.environment = pm.fromScene(new RoomEnvironment(), .04).texture; scene.environmentIntensity = .55; pm.dispose();
  const sun = new THREE.DirectionalLight(0xfff3e2, 2); sun.castShadow = true; sun.shadow.mapSize.setScalar(LITE ? 1024 : 2048); sun.shadow.radius = 4; sun.shadow.bias = -.0004; sun.shadow.normalBias = .02;
  Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7, near: 1, far: 34 });
  scene.add(sun, new THREE.HemisphereLight(0xffffff, 0x8a9088, .5));
  const cur = { ...front }, goal = { ...front }; let flat = true, dirty = 2, last = performance.now();
  const wake = () => { dirty = Math.max(dirty, 2); };
  function aim() { // 盤の角が全部入る、一番近い所にカメラを置く
    const dir = V3(Math.sin(cur.yaw) * Math.cos(cur.el), Math.sin(cur.el), Math.cos(cur.yaw) * Math.cos(cur.el)), t = Math.tan(14 * PI / 180);
    camera.position.copy(center).addScaledVector(dir, 20); camera.up.set(0, 1, 0);
    if (cur.el > 1.5) camera.up.set(0, 0, -1);
    camera.lookAt(center); camera.updateMatrixWorld();
    const q = camera.quaternion.clone().invert(); let d = 0;
    for (const p of points) { const v = p.clone().sub(center).applyQuaternion(q); d = Math.max(d, v.z + Math.abs(v.y) / t, v.z + Math.abs(v.x) / (t * camera.aspect)); }
    camera.position.copy(center).addScaledVector(dir, d * 1.015); camera.updateMatrixWorld();
  }
  const size = () => { const w = frame.clientWidth, h = frame.clientHeight; if (!w || !h) return; camera.aspect = w / h; camera.updateProjectionMatrix(); R.setSize(w, h, false); aim(); wake(); };
  new ResizeObserver(size).observe(frame); size();
  const ray = new THREE.Raycaster(), cast = e => { const b = cv.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2), camera); return ray.ray; };
  let drag = null;
  cv.addEventListener("pointerdown", e => { if (e.button) return; drag = { id: e.pointerId, x: e.clientX, y: e.clientY, yaw: goal.yaw, el: goal.el, on: false }; if (e.pointerType !== "touch") cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", e => {
    if (drag && drag.id === e.pointerId) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.on && Math.hypot(dx, dy) > 10) { drag.on = true; move(null); }
      if (drag.on) { goal.yaw = clamp(drag.yaw - dx * .006, -limit.yaw, limit.yaw); if (e.pointerType !== "touch") goal.el = clamp(drag.el + dy * .006, limit.lo, limit.hi); wake(); return; }
    }
    if (e.pointerType === "mouse") { move(cast(e)); wake(); }
  });
  cv.addEventListener("pointerup", e => { if (drag && drag.id === e.pointerId && !drag.on) { tap(cast(e)); wake(); } drag = null; });
  cv.addEventListener("pointercancel", () => { drag = null; }); cv.addEventListener("pointerleave", () => { move(null); wake(); });
  cv.addEventListener("webglcontextlost", () => { R.setAnimationLoop(null); cv.remove(); lost(); });
  R.setAnimationLoop(now => {
    const dt = Math.min(.05, (now - last) / 1000); last = now; if (dt <= 0) return;
    const m = Math.abs(goal.yaw - cur.yaw) + Math.abs(goal.el - cur.el);
    if (m > 1e-4) { const k = CALM ? 1 : damp(dt, 9); cur.yaw += (goal.yaw - cur.yaw) * k; cur.el += (goal.el - cur.el) * k; aim(); wake(); }
    if (dirty > 0) { if (step(dt)) wake(); R.render(scene, camera); dirty--; }
  });
  return { scene, camera, sun, wake, R, toggle() { flat = !flat; Object.assign(goal, flat ? front : near); wake(); return flat; } };
}
const label = (text, { fg = "#fff", bg = null, size = 60 } = {}) => {
  const c = document.createElement("canvas"); c.width = c.height = 128; const x = c.getContext("2d");
  if (bg) { x.fillStyle = bg; x.beginPath(); x.arc(64, 64, 60, 0, 7); x.fill(); }
  x.fillStyle = fg; x.font = `700 ${size}px "Yu Gothic UI","Hiragino Sans",system-ui,sans-serif`; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(text, 64, 68);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
};
const free = o => { o.removeFromParent(); o.material.map?.dispose(); o.material.dispose(); };

const X = s => (s & 7) - 3.5, Z = s => (s >> 3) - 3.5, H = .13, RAD = .41;

export function create(frame, { pick, lost }) {
  let info = null, hover = -1; const discs = new Map(), going = [], notes = [];
  const pts = []; for (const x of [-4.62, 4.62]) for (const z of [-4.62, 4.62]) for (const y of [-.5, .15]) pts.push(V3(x, y, z));
  const at = ray => { const h = ray && ray.intersectPlane(new THREE.Plane(V3(0, 1, 0), -H / 2), V3(0, 0, 0)); if (!h) return -1; const c = Math.floor(h.x + 4), r = Math.floor(h.z + 4); return c >= 0 && c < 8 && r >= 0 && r < 8 ? r * 8 + c : -1; };
  const S = stage(frame, { near: { yaw: 0, el: 1.02 }, front: { yaw: 0, el: PI / 2 - .002 }, limit: { yaw: .6, lo: .6, hi: PI / 2 - .002 }, points: pts, center: V3(0, 0, 0), lost, tap: r => { const s = at(r); if (s >= 0) pick(s); }, move: r => { hover = at(r); }, step });
  const { scene, sun } = S; sun.position.set(-6, 12, -5);
  const mesh = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; scene.add(o); return o; };

  // 盤: 木の枠と、マス目を描いた布
  const wood = (() => { const c = document.createElement("canvas"); c.width = 1024; c.height = 256; const x = c.getContext("2d"); x.fillStyle = "#5a3420"; x.fillRect(0, 0, 1024, 256); for (let i = 0; i < 130; i++) { const y = Math.random() * 256, a = Math.random() * 6, p = Math.random() * 6; x.strokeStyle = Math.random() < .5 ? "#2c150a" : "#7c4d2f"; x.globalAlpha = .1 + Math.random() * .25; x.lineWidth = .5 + Math.random() * 2; x.beginPath(); for (let k = 0; k <= 40; k++) x.lineTo(k * 25.6, y + Math.sin(k / 40 * PI * 2 + p) * a); x.stroke(); } const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; })();
  const woodM = new THREE.MeshStandardMaterial({ map: wood, roughness: .4 });
  for (let i = 0; i < 4; i++) { const o = mesh(new RoundedBoxGeometry(i % 2 ? 8.1 : 9.24, .55, .57, 4, .09), woodM); o.rotation.y = i * PI / 2; o.position.set([0, 4.335, 0, -4.335][i], -.2, [4.335, 0, -4.335, 0][i]); }
  const N = LITE ? 1024 : 2048, felt = (() => { const c = document.createElement("canvas"); c.width = c.height = N; const x = c.getContext("2d"), u = N / 8.1, o = u * .05; x.fillStyle = "#1b7a54"; x.fillRect(0, 0, N, N); for (let i = 0; i < N * 18; i++) { x.fillStyle = Math.random() < .5 ? "rgba(255,255,255,.035)" : "rgba(0,0,0,.05)"; x.fillRect(Math.random() * N, Math.random() * N, 1.5, 3); } x.strokeStyle = "#0a3b28"; x.lineWidth = u * .035; for (let i = 0; i <= 8; i++) { x.beginPath(); x.moveTo(o + i * u, o); x.lineTo(o + i * u, N - o); x.moveTo(o, o + i * u); x.lineTo(N - o, o + i * u); x.stroke(); } x.fillStyle = "#0a3b28"; for (const a of [2, 6]) for (const b of [2, 6]) { x.beginPath(); x.arc(o + a * u, o + b * u, u * .075, 0, 7); x.fill(); } const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; })();
  mesh(new THREE.BoxGeometry(8.1, .4, 8.1), new THREE.MeshStandardMaterial({ map: felt, roughness: .95 }), 0, -.2);
  const ground = mesh(new THREE.PlaneGeometry(40, 40).rotateX(-PI / 2), new THREE.ShadowMaterial({ opacity: .25 }), 0, -.5); ground.castShadow = false;
  const flat = (tex, size, x, y, z, op = 1) => { const o = mesh(new THREE.PlaneGeometry(size, size).rotateX(-PI / 2), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: op, toneMapped: false }), x, y, z); o.castShadow = o.receiveShadow = false; return o; };
  for (let i = 0; i < 8; i++) { flat(label("abcdefgh"[i], { fg: "#ecd9c0", size: 78 }), .4, i - 3.5, .08, -4.335); flat(label(i + 1, { fg: "#ecd9c0", size: 78 }), .4, -4.335, .08, i - 3.5); }

  // 石: 黒と白の半分ずつ
  const half = (() => { const p = [V3(0, H / 2, 0)], e = .045; for (let i = 0; i <= 7; i++) { const a = i / 7 * PI / 2; p.push(V3(RAD - e + Math.sin(a) * e, H / 2 - e + Math.cos(a) * e, 0)); } p.push(V3(RAD, 0, 0)); return new THREE.LatheGeometry(p.reverse().map(v => new THREE.Vector2(v.x, v.y)), 48); })();
  const mat = { black: new THREE.MeshPhysicalMaterial({ color: 0x0c0e10, roughness: .5, envMapIntensity: .35, specularIntensity: .5 }), white: new THREE.MeshPhysicalMaterial({ color: 0xf6f4ec, roughness: .3, clearcoat: .5, clearcoatRoughness: .3 }) };
  function disc(s, color) { const g = new THREE.Group(); for (const [c, up] of [["white", 1], ["black", 0]]) { const m = new THREE.Mesh(half, mat[c]); m.castShadow = m.receiveShadow = true; if (!up) m.rotation.x = PI; g.add(m); } g.position.set(X(s), H / 2, Z(s)); g.rotation.x = color === "white" ? 0 : PI; scene.add(g); return { g, s, color, y: 0, v: 0, flips: [] }; }
  const last = mesh(new THREE.CircleGeometry(.075, 24).rotateX(-PI / 2), new THREE.MeshBasicMaterial({ color: 0xe2532f, toneMapped: false })); last.castShadow = last.receiveShadow = false; last.visible = false;
  const dotG = new THREE.CircleGeometry(.12, 28).rotateX(-PI / 2), dotM = new THREE.MeshBasicMaterial({ color: 0x06251a, transparent: true, opacity: .5 }), dots = Array.from({ length: 64 }, (_, s) => { const o = new THREE.Mesh(dotG, dotM); o.position.set(X(s), .006, Z(s)); o.visible = false; scene.add(o); return o; });
  const ghost = { black: null, white: null }; for (const c of ["black", "white"]) { const o = new THREE.Mesh(new THREE.CylinderGeometry(RAD, RAD, H, 40), new THREE.MeshStandardMaterial({ color: c === "black" ? 0x101214 : 0xf6f4ec, transparent: true, opacity: .5, depthWrite: false })); o.visible = false; scene.add(o); ghost[c] = o; }

  function step(dt) {
    let busy = false;
    for (const d of discs.values()) {
      if (d.wait > 0) { d.wait -= dt; busy = true; }
      else if (d.y > 0 || d.v) { d.v -= 34 * dt; d.y += d.v * dt; if (d.y <= 0) { d.y = 0; d.v = d.v < -1.6 ? -d.v * .2 : 0; } busy = true; }
      let lift = 0; const f = d.flips[0];
      if (f) { busy = true; f.t += dt; const t = clamp(f.t / .46, 0, 1); if (t > 0) { const e = t * t * (3 - 2 * t); d.g.quaternion.setFromAxisAngle(f.axis, PI * e).multiply(f.from); lift = Math.sin(t * PI) * .62; } if (t >= 1) { d.flips.shift(); d.g.rotation.set(d.flips.length % 2 === (d.color === "white" ? 0 : 1) ? 0 : PI, 0, 0); if (d.flips[0]) d.flips[0].from = d.g.quaternion.clone(); } }
      d.g.position.y = H / 2 + d.y + lift;
    }
    for (let i = going.length - 1; i >= 0; i--) { const d = going[i]; d.k -= dt * 6; busy = true; if (d.k <= 0) { d.g.removeFromParent(); going.splice(i, 1); } else { d.g.scale.setScalar(d.k); d.g.position.y += dt * 2; } }
    const L = info && discs.get(info.last); last.visible = !!L && !L.y && !L.flips.length; if (L) last.position.set(X(info.last), H + .004, Z(info.last));
    const ok = info && info.canPlay && hover >= 0 && info.state.legal.includes(hover); for (const c of ["black", "white"]) { ghost[c].visible = !!ok && info.human === c; if (ok) ghost[c].position.set(X(hover), H / 2 + .02, Z(hover)); }
    S.R.domElement.style.cursor = ok ? "pointer" : "grab";
    dots.forEach((o, s) => { o.visible = !!info && info.canPlay && info.state.legal.includes(s) && !notes.some(n => n.userData.s === s) && !(ok && s === hover); });
    return busy;
  }
  return {
    S, discs, toggle: S.toggle,
    sync(n) {
      info = n; const b = n.state.board, l = n.last;
      if (!n.state.moves.length && discs.size > 6) { for (const d of discs.values()) { d.k = 1; going.push(d); } discs.clear(); } // 新しい対局では、いったん全部片づける
      const fresh = !discs.size;
      for (let s = 0; s < 64; s++) {
        const c = b[s], d = discs.get(s);
        if (!c) { if (d) { discs.delete(s); d.k = 1; going.push(d); } continue; }
        if (!d) { const q = disc(s, c); discs.set(s, q); if (!CALM) { q.y = fresh ? 1.2 : .9; q.wait = fresh ? (s % 5) * .05 : 0; q.v = -.01; } }
        else if (d.color !== c) {
          d.color = c; if (CALM) { d.g.rotation.x = c === "white" ? 0 : PI; continue; }
          const dx = l < 0 ? 1 : X(s) - X(l), dz = l < 0 ? 0 : Z(s) - Z(l), far = Math.max(Math.abs(dx), Math.abs(dz)); // 打った石から外へ向かって、順にめくれる
          if (d.flips.length && d.flips.at(-1).t <= 0) { d.flips.pop(); continue; } // まだ始まっていない裏返しは、打ち消すだけでよい
          d.flips.push({ t: d.flips.length ? 0 : -.12 - far * .075, axis: V3(dz, 0, -dx).normalize(), from: d.g.quaternion.clone() });
        }
      }
      S.wake();
    },
    hints(h) { notes.splice(0).forEach(free); for (const { move, text, best } of h) { const o = flat(label(text, best ? { fg: "#241a02", bg: "#f0b429", size: 54 } : { size: 54 }), .86, X(move), .012, Z(move)); o.userData.s = move; notes.push(o); } S.wake(); },
  };
}
