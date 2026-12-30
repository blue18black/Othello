// engine.wasm の読み込み（ブラウザ・Node 共通）。
/** wasm と model のバイト列から、公開関数をまとめたオブジェクトを作る。 */
export async function createEngine(wasm, model) {
  const { instance } = await WebAssembly.instantiate(wasm, { env: { abort() { throw new Error("wasm abort"); } } });
  const x = instance.exports;
  if (model) {
    const p = x.alloc(model.byteLength + 16);
    new Uint8Array(x.memory.buffer).set(new Uint8Array(model), p);
    if (x.nnInit(p) !== model.byteLength) throw new Error("モデルファイルの形式が違います");
  }
  return x;
}
