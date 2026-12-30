import { readFileSync } from "node:fs";
import { createEngine } from "../engine.js";
const b = f => { const t = readFileSync(new URL(f, import.meta.url)); return t.buffer.slice(t.byteOffset, t.byteOffset + t.byteLength); };
const x = await createEngine(b("../engine.wasm"), b("../model.bin"));
const P = (1n << 28n) | (1n << 35n), O = (1n << 27n) | (1n << 36n);
for (let r = 0; r < 3; r++) {
  let t = performance.now(); for (let i = 0; i < 300; i++) x.evaluate(P, O, i & 7);
  const e = (performance.now() - t) / 300;
  x.reset(P, O); t = performance.now(); x.run(1000);
  console.log(`推論 ${e.toFixed(3)}ms/回  MCTS 1000回 ${(performance.now() - t).toFixed(0)}ms`);
}
