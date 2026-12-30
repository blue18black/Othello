// 推論だけを行う Worker（CPU のコア数に応じて複数起動する）。
import { createEngine } from "./engine.js";

let x;
self.onmessage = async ({ data }) => {
  if (data.wasm) {
    x = await createEngine(data.wasm, data.model);
    self.postMessage({ ready: true });
    return;
  }
  const v = x.evaluate(data.P, data.O, data.sym);
  // メモリが伸びると古いビューが無効になるので毎回作る
  self.postMessage({ id: data.id, gen: data.gen, v, logits: new Float32Array(x.memory.buffer, x.policyPtr.value, 65).slice() });
};
