// AI 本体の Worker。探索（MCTS）と完全読みを行い、葉の推論は eval-worker に分担させる。
import { createEngine } from "./engine.js";
import { LEVELS } from "./levels.js";

const EVAL_SIMS = 200;  // 形勢判断の探索回数
const HINT_SIMS = 800;  // ヒントの探索回数
const EXACT_EMPTIES = 14;  // 形勢・ヒントを完全読みに切り替える残りマス数
const OPENING_PLIES = 6;  // この手数までは手をばらつかせる（最強を除く）
const DEPTH = 2;  // 1 つの推論 Worker に同時に渡す葉の数（待ち時間を無くすため 1 つ余分に渡す）
const SIMS_PER_LEAF = 250;  // 同時に推論する葉を「探索回数 ÷ これ」までに抑える（多すぎると探索の質が落ちて弱くなる）

const u64 = v => BigInt.asUintN(64, v);
const popcount = b => { let n = 0; for (b = u64(b); b; b &= b - 1n) n++; return n; };
const emptiesOf = (P, O) => 64 - popcount(P | O);
const nextTask = () => new Promise(r => setTimeout(r));

let x, workers = [], logitsPtr, epoch = 0;

async function init({ workers: n }) {
  const [wasm, model] = await Promise.all(["engine.wasm", "model.bin"].map(async f => {
    const r = await fetch(new URL(f, import.meta.url));
    if (!r.ok) throw new Error(`${f} を読み込めません（${r.status}）`);
    return r.arrayBuffer();
  }));
  x = await createEngine(wasm, model);
  x.seed(crypto.getRandomValues(new Uint32Array(1))[0]);
  logitsPtr = x.alloc(65 * 4);
  const started = await Promise.allSettled(Array.from({ length: n }, () => new Promise((ok, ng) => {
    const w = { worker: new Worker(new URL("./eval-worker.js", import.meta.url), { type: "module" }), load: 0 };
    w.worker.onmessage = () => ok(w);
    w.worker.onerror = () => ng();
    w.worker.postMessage({ wasm, model });
  })));
  // 1 つも起動できない環境では、この Worker だけで推論する
  workers = started.filter(s => s.status === "fulfilled").map(s => s.value);
  return { workers: workers.length };
}

/** 局面 (P, O) を sims 回探索し、根の手ごとの統計 [{ move, n, w }] を返す。 */
async function search(P, O, sims, { alive = () => true, onProgress } = {}) {
  x.reset(P, O);
  let shown = 0;
  const report = () => {
    const p = x.rootVisits() / sims;
    if (p >= shown + 0.04) { shown = p; onProgress?.(Math.min(1, p)); }
  };
  const flight = Math.min(workers.length * DEPTH, Math.floor(sims / SIMS_PER_LEAF));
  if (flight < 1) {
    for (let last = -1; alive() && x.rootVisits() < sims && x.rootVisits() !== last;) {
      last = x.rootVisits();
      x.run(Math.min(sims, last + 100));
      report();
      await nextTask(); // 取り消しの連絡を受け取れるように、ときどき手を空ける
    }
  } else await new Promise((ok, ng) => {
    let flying = 0, full = false;
    const dispatch = () => {
      while (alive() && !full && flying < flight && x.rootVisits() < sims) {
        const id = x.select();
        if (id === -1) continue;
        if (id === -3) full = true;
        if (id < 0) break;
        const w = workers.reduce((a, b) => b.load < a.load ? b : a);
        w.load++; flying++;
        w.worker.postMessage({ id, P: x.nodeP(id), O: x.nodeO(id), sym: x.randomSym() });
      }
      if (!flying) ok();
    };
    for (const w of workers) {
      w.worker.onerror = () => ng(new Error("AI の計算中に問題が起きました。ページを再読み込みしてください。"));
      w.worker.onmessage = ({ data }) => {
        w.load--; flying--;
        new Float32Array(x.memory.buffer, logitsPtr, 65).set(data.logits);
        x.expand(data.id, logitsPtr, data.v);
        report();
        dispatch();
      };
    }
    dispatch();
  });
  return Array.from({ length: x.rootCount() }, (_, k) => ({ move: x.rootMove(k), n: x.rootN(k), w: x.rootW(k) }));
}

const most = stats => stats.reduce((a, b) => b.n > a.n ? b : a).move;
const pick = list => list[Math.floor(Math.random() * list.length)];
const legalList = (P, O) => {
  const out = [];
  for (let m = u64(x.legalMoves(P, O)), s = 0; m; m >>= 1n, s++) if (m & 1n) out.push(s);
  return out;
};

/** レベルに応じた AI の手。 */
async function move({ P, O, ply, level }, ctx) {
  const lv = LEVELS.find(l => l.id === level), legal = legalList(P, O);
  if (legal.length === 1) return legal[0];
  if (lv.vary && ply < OPENING_PLIES) { // 訪問回数に比例した確率で選ぶ
    const stats = await search(P, O, 50);
    let r = Math.random() * stats.reduce((a, s) => a + s.n, 0);
    return (stats.find(s => (r -= s.n) < 0) ?? stats[0]).move;
  }
  if (Math.random() < (lv.random ?? 0)) return pick(legal);
  if (lv.depth) return x.classicMove(P, O, lv.depth);
  if (emptiesOf(P, O) <= (lv.endgame ?? 0)) { x.solve(P, O); return x.solvedMove(); }
  return most(await search(P, O, lv.sims, ctx));
}

/** 形勢（手番側から見た値）。終盤は exact = 両者最善のときの石差、それ以外は win = 勝率。 */
async function evaluate({ P, O }, ctx) {
  if (emptiesOf(P, O) <= EXACT_EMPTIES) return { exact: x.solve(P, O) };
  const stats = await search(P, O, EVAL_SIMS, ctx);
  const n = stats.reduce((a, s) => a + s.n, 0), w = stats.reduce((a, s) => a + s.w, 0);
  return { win: n ? (w / n + 1) / 2 : 0.5 };
}

/** 合法手ごとの評価（良い順）。 */
async function hint({ P, O }, ctx) {
  if (emptiesOf(P, O) <= EXACT_EMPTIES) {
    const out = legalList(P, O).map(m => {
      const f = u64(x.flips(P, O, m));
      return { move: m, score: -x.solve(O ^ f, P | f | 1n << BigInt(m)) };
    }).sort((a, b) => b.score - a.score);
    return out.map(h => ({ ...h, best: h.score === out[0].score }));
  }
  const stats = (await search(P, O, HINT_SIMS, ctx)).sort((a, b) => b.n - a.n);
  // ほとんど読まなかった手の勝率は当てにならないので出さない
  return stats.map((s, i) => ({ move: s.move, win: s.n >= 8 ? (s.w / s.n + 1) / 2 : null, best: i === 0 }));
}

const handlers = {
  init, move, evaluate, hint,
  search: ({ P, O, sims }, ctx) => search(P, O, sims, ctx), // 速度測定用
  solve: ({ P, O }) => x.solve(P, O),
};
// 依頼は来た順に 1 つずつ処理する
let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  if (data.type === "cancel") { epoch++; return; }
  const mine = epoch, alive = () => data.type === "init" || mine === epoch;
  queue = queue.then(async () => {
    try {
      if (!alive()) throw new Error("取り消されました");
      const ok = await handlers[data.type](data, { alive, onProgress: p => self.postMessage({ id: data.id, progress: p }) });
      if (!alive()) throw new Error("取り消されました");
      self.postMessage({ id: data.id, ok });
    } catch (e) {
      self.postMessage({ id: data.id, error: e.message || String(e) });
    }
  });
};
