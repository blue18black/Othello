// Python 版（Othello リポジトリ）と同じ結果になるかの検証。 node --test test/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createEngine } from "../engine.js";

const read = f => readFileSync(new URL(f, import.meta.url));
const buf = f => { const b = read(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const x = await createEngine(buf("../engine.wasm"), buf("../model.bin"));
const ref = JSON.parse(read("./reference.json"));
const INIT = [(1n << 28n) | (1n << 35n), (1n << 27n) | (1n << 36n)];

test("perft（合法手の数え上げ）が既知の値と一致", () => {
  const perft = (P, O, d, passed) => {
    if (d === 0) return 1;
    let m = BigInt.asUintN(64, x.legalMoves(P, O));
    if (!m) return passed ? 1 : perft(O, P, d - 1, true);
    let n = 0;
    for (let s = 0; s < 64; s++) if (m >> BigInt(s) & 1n) {
      const f = BigInt.asUintN(64, x.flips(P, O, s));
      n += perft(O ^ f, P | f | 1n << BigInt(s), d - 1, false);
    }
    return n;
  };
  assert.deepEqual([1, 2, 3, 4, 5, 6].map(d => perft(...INIT, d, false)), [4, 12, 56, 244, 1396, 8200]);
});

test("ニューラルネットの出力が PyTorch と一致（8 通りの対称変換を含む）", () => {
  let worst = 0;
  for (const { P, O, sym, policy, value } of ref.evals) {
    const v = x.evaluate(BigInt(P), BigInt(O), sym);
    const got = new Float32Array(x.memory.buffer, x.policyPtr.value, 65);
    worst = Math.max(worst, Math.abs(v - value), ...policy.map((p, i) => Math.abs(p - got[i])));
  }
  console.log("最大誤差", worst);
  assert.ok(worst < 1e-3, `誤差 ${worst}`);
});

test("完全読みの石差が一致", () => {
  for (const { P, O, score } of ref.solves) assert.equal(x.solve(BigInt(P), BigInt(O)), score);
});

test("従来型 AI の評価値が一致し、手もほぼ一致（同点の手の選び方だけが違う）", () => {
  let same = 0;
  for (const { P, O, depth, move, score } of ref.classic) {
    same += x.classicMove(BigInt(P), BigInt(O), depth) === move;
    assert.equal(x.classicScore(), score);
  }
  assert.ok(same / ref.classic.length > 0.95, `${same}/${ref.classic.length}`);
});

test("MCTS が指定回数だけ探索する", () => {
  x.seed(1);
  x.reset(...INIT);
  x.run(400);
  assert.equal(x.rootVisits(), 400);
  let n = 0, p = 0;
  for (let k = 0; k < x.rootCount(); k++) { n += x.rootN(k); p += x.rootPrior(k); }
  assert.equal(n, 400);
  assert.ok(Math.abs(p - 1) < 1e-5);
});
