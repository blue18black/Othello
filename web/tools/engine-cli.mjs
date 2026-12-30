// Web 版エンジンを標準入出力で動かす（tools/match.py 用）。
// 1 行に「P O 探索回数 同時に推論する葉の数 完全読みに切り替える残りマス数」を受け取り、手を返す。
import { createInterface } from "node:readline";
import { load, popcount, search } from "./engine-node.mjs";

const x = await load();
for await (const line of createInterface({ input: process.stdin })) {
  const [p, o, sims, flight, endgame] = line.split(" ");
  const P = BigInt(p), O = BigInt(o);
  if (64 - popcount(P | O) <= +endgame) { x.solve(P, O); console.log(x.solvedMove()); }
  else console.log(search(x, P, O, { sims: +sims, flight: +flight }));
}
