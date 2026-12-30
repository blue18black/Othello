// Node から Web 版エンジンを使うための共通処理（検証用）。
import { readFileSync } from "node:fs";
import { createEngine } from "../engine.js";

const buf = f => { const t = readFileSync(new URL(f, import.meta.url)); return t.buffer.slice(t.byteOffset, t.byteOffset + t.byteLength); };
export const u64 = v => BigInt.asUintN(64, v);
export const popcount = v => { let n = 0; for (v = u64(v); v; v &= v - 1n) n++; return n; };

export async function load() {
  const x = await createEngine(buf("../engine.wasm"), buf("../model.bin"));
  x.seed((Math.random() * 2 ** 32) >>> 0);
  return x;
}
/** ブラウザの並列推論と同じく、flight 個の葉を「推論中」にしたまま進める（結果は選んだ順に戻る）。手を返す。 */
export function search(x, P, O, { sims, flight = 1, vl = 0 }) {
  x.setVirtualLoss(vl);
  x.reset(P, O);
  const q = [];
  for (;;) {
    while (q.length < flight && x.rootVisits() < sims) {
      const id = x.select();
      if (id === -1) continue;
      if (id < 0) break;
      q.push([id, x.randomSym()]);
    }
    if (!q.length) break;
    const [id, sym] = q.shift();
    x.expand(id, x.policyPtr.value, x.evaluate(x.nodeP(id), x.nodeO(id), sym));
  }
  let best = 0;
  for (let k = 1; k < x.rootCount(); k++) if (x.rootN(k) > x.rootN(best)) best = k;
  return x.rootMove(best);
}
