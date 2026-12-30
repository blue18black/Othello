// 画面用のルール実装と wasm のエンジンが一致するか、ランダムな対局で確かめる。
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createEngine } from "../engine.js";
import { legalMoves, PASS, replay } from "../rules.js";

const x = await createEngine(readFileSync(new URL("../engine.wasm", import.meta.url)));
const bits = m => { const a = []; for (let s = 0; s < 64; s++) if (m >> BigInt(s) & 1n) a.push(s); return a; };

test("ランダムな 60 局で、合法手・パス・終局・石差が wasm と一致", () => {
  let seed = 1, passes = 0;
  const rnd = n => (seed = seed * 48271 % 2147483647) % n;
  for (let g = 0; g < 60; g++) {
    let st = replay([]);
    while (!st.over) {
      assert.deepEqual(st.legal, bits(x.legalMoves(st.P, st.O)));
      assert.ok(st.legal.length > 0);
      const n = st.moves.length;
      st = replay([...st.moves, st.legal[rnd(st.legal.length)]]);
      if (st.moves.length === n + 2) { assert.equal(st.moves.at(-1), PASS); passes++; }
    }
    assert.equal(bits(x.legalMoves(st.P, st.O)).length + bits(x.legalMoves(st.O, st.P)).length, 0);
    const s = x.finalScore(st.P, st.O);
    assert.equal(st.score, st.turn === "black" ? s : 0 - s);
  }
  assert.ok(passes > 10);
});

test("打てない手・不要なパスは拒否", () => {
  for (const moves of [[0], [27], [PASS], [19, 19]]) assert.throws(() => replay(moves));
  assert.equal(legalMoves(replay([]).P, replay([]).O).length, 4);
});
