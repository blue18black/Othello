// Web 版エンジン同士を、探索の設定を変えて対戦させる。
//   node tools/selfmatch.mjs 局数 '{"sims":400,"flight":16}' '{"sims":400}'
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";


if (isMainThread) {
  const [games, a, b] = [+process.argv[2], JSON.parse(process.argv[3]), JSON.parse(process.argv[4])];
  let next = 0; const s = [];
  const n = Math.min(games / 2, +(process.env.THREADS || 8));
  await Promise.all(Array.from({ length: n }, () => new Promise((ok, ng) => {
    const w = new Worker(new URL(import.meta.url), { workerData: { a, b } });
    const give = () => next < games / 2 ? w.postMessage(next++) : (w.terminate(), ok());
    w.on("message", r => { s.push(...r); give(); });
    w.on("error", ng);
    give();
  })));
  const win = s.filter(v => v > 0).length, lose = s.filter(v => v < 0).length, r = (win + (s.length - win - lose) / 2) / s.length;
  console.log(`${JSON.stringify(a)} vs ${JSON.stringify(b)}: ${win}勝 ${s.length - win - lose}分 ${lose}敗  得点率 ${(r * 100).toFixed(1)}% ±${(196 * Math.sqrt(r * (1 - r) / s.length)).toFixed(1)}`);
} else {
  const { load, popcount, search, u64 } = await import("./engine-node.mjs");
  const x = await load();
  // ランダムな 6 手の序盤（番号ごとに固定）。先後を入れ替えて 2 局打つ
  const rnd = seed => () => { seed = seed + 0x6d2b79f5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 2 ** 32; };
  const bits = m => { const a = []; for (let s = 0; s < 64; s++) if (m >> BigInt(s) & 1n) a.push(s); return a; };
  const game = (seed, aBlack) => {
    let P = 1n << 28n | 1n << 35n, O = 1n << 27n | 1n << 36n, black = true, ply = 0;
    const r = rnd(seed);
    for (;;) {
      const L = bits(u64(x.legalMoves(P, O)));
      if (!L.length) {
        if (!u64(x.legalMoves(O, P))) break;
        [P, O] = [O, P]; black = !black; continue;
      }
      let m;
      if (ply < 6) m = L[Math.floor(r() * L.length)];
      else if (L.length === 1) m = L[0];
      else if (64 - popcount(P | O) <= 14) { x.solve(P, O); m = x.solvedMove(); }
      else m = search(x, P, O, black === aBlack ? workerData.a : workerData.b);
      const f = u64(x.flips(P, O, m));
      [P, O] = [O ^ f, P | f | 1n << BigInt(m)]; black = !black; ply++;
    }
    const s = x.finalScore(P, O);
    return black === aBlack ? s : -s;
  };
  parentPort.on("message", i => parentPort.postMessage([game(i + 1, true), game(i + 1, false)]));
}
