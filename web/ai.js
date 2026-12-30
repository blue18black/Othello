// 画面側から AI（brain.js の Worker）を呼び出す窓口。
export class AI {
  #worker = new Worker(new URL("./brain.js", import.meta.url), { type: "module" });
  #waiting = new Map();
  #n = 0;

  constructor() {
    this.#worker.onmessage = ({ data }) => {
      const w = this.#waiting.get(data.id);
      if (!w) return;
      if ("progress" in data) return w.onProgress?.(data.progress);
      this.#waiting.delete(data.id);
      if (data.error) w.ng(new Error(data.error)); else w.ok(data.ok);
    };
    this.#worker.onerror = () => {
      for (const w of this.#waiting.values()) w.ng(new Error("AI が止まりました。ページを再読み込みしてください。"));
      this.#waiting.clear();
    };
    // スマホやタブレットでは、全コアを使うと画面の動きまで重くなるので 1 つ空けておく
    const cores = navigator.hardwareConcurrency || 2;
    this.ready = this.call("init", { workers: Math.max(1, Math.min(8, cores - 1)) });
    this.ready.catch(() => {}); // 失敗は使う側で扱う
  }
  call(type, data = {}, onProgress) {
    return new Promise((ok, ng) => {
      this.#waiting.set(++this.#n, { ok, ng, onProgress });
      this.#worker.postMessage({ id: this.#n, type, ...data });
    });
  }
  /** 計算中・順番待ちの依頼をすべて取り消す。 */
  cancel() { this.#worker.postMessage({ type: "cancel" }); }
}
