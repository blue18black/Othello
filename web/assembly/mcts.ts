// PUCT による MCTS（Othello リポジトリの othello/az/mcts.py の移植）。
// 複数の葉を同時に推論できる。結果待ちの訪問は I に数え、探索の広さの計算（訪問回数）にだけ含める（WU-UCT 方式）。
// virtualLoss > 0 なら、結果待ちの訪問をその重みで「負け」ともみなす。
import { finalScore, flips, legalMoves } from "./bitboard";
import { evaluate, policyPtr } from "./nn";

const MAX_NODES = 1 << 15, MAX_EDGES = 1 << 19; // 約 3 万回の探索まで
const NODE: usize = 48, EDGE: usize = 24;
// ノード: 0 P, 8 O, 16 親, 20 親の何番目の枝か(枝番号), 24 最初の枝, 28 枝の数, 32 訪問回数, 36 状態, 40 終局時の値, 44 結果待ちの訪問 I
// 枝: 0 手, 4 事前確率, 8 N, 12 W（親の手番視点の合計）, 16 子ノード(-1 = まだ無い), 20 結果待ちの訪問 I
const NEW = 0, PENDING = 1, EXPANDED = 2, TERMINAL = 3;

let nodes: usize = 0, edges: usize = 0, nNodes: i32 = 0, nEdges: i32 = 0;
let cPuct: f32 = 1.5, fpuReduction: f32 = 0.25, virtualLoss: f32 = 0;
let rngState: u32 = 12345;

export function setVirtualLoss(v: f32): void { virtualLoss = v; }
export function seed(s: u32): void { rngState = s | 1; }
export function randomSym(): i32 {
  rngState ^= rngState << 13; rngState ^= rngState >> 17; rngState ^= rngState << 5;
  return rngState >>> 29;
}
// @ts-ignore: decorator
@inline
function nd(i: i32): usize { return nodes + <usize>i * NODE; }
// @ts-ignore: decorator
@inline
function ed(i: i32): usize { return edges + <usize>i * EDGE; }

function newNode(P: u64, O: u64, parent: i32, edge: i32): i32 {
  const p = nd(nNodes);
  store<u64>(p, P); store<u64>(p, O, 8);
  store<i32>(p, parent, 16); store<i32>(p, edge, 20); store<i32>(p, -1, 24); store<i32>(p, 0, 28);
  store<f32>(p, 0, 32); store<i32>(p, NEW, 36); store<f32>(p, 0, 40); store<f32>(p, 0, 44);
  return nNodes++;
}

export function reset(P: u64, O: u64): void {
  if (!nodes) { nodes = heap.alloc(<usize>MAX_NODES * NODE); edges = heap.alloc(<usize>MAX_EDGES * EDGE); }
  nNodes = 0; nEdges = 0;
  newNode(P, O, -1, -1);
}

function pick(p: usize): i32 {
  const first = load<i32>(p, 24), n = load<i32>(p, 28), visits = load<f32>(p, 32);
  let fpu: f32 = 0;
  if (visits > 0) {
    let w: f32 = 0;
    for (let i = 0; i < n; i++) w += load<f32>(ed(first + i), 12);
    fpu = w / visits - fpuReduction;
  }
  const sq = cPuct * Mathf.sqrt(visits + load<f32>(p, 44) + 1);
  let best = first, bestS: f32 = -1e30;
  for (let i = first; i < first + n; i++) {
    const e = ed(i), N = load<f32>(e, 8), I = load<f32>(e, 20), loss = virtualLoss * I, D = N + loss;
    const s = (D > 0 ? (load<f32>(e, 12) - loss) / D : fpu) + sq * load<f32>(e, 4) / (1 + N + I);
    if (s > bestS) { bestS = s; best = i; }
  }
  return best;
}

/** 葉の値（葉の手番視点）を根まで伝える。結果待ちだった訪問が、ここで正式な訪問になる。 */
function backup(i: i32, v: f32): void {
  let p = nd(i);
  while (load<i32>(p, 16) >= 0) {
    v = -v;
    const e = ed(load<i32>(p, 20));
    store<f32>(e, load<f32>(e, 12) + v, 12);
    store<f32>(e, load<f32>(e, 8) + 1, 8);
    store<f32>(e, load<f32>(e, 20) - 1, 20);
    p = nd(load<i32>(p, 16));
    store<f32>(p, load<f32>(p, 32) + 1, 32);
    store<f32>(p, load<f32>(p, 44) - 1, 44);
  }
}

/** 葉を 1 つ選ぶ。戻り値: ノード番号 / -1 = 終局だったので処理済み / -2 = 推論待ちの葉に当たった / -3 = メモリの上限 */
export function select(): i32 {
  if (nNodes >= MAX_NODES - 1 || nEdges >= MAX_EDGES - 64) return -3;
  let i = 0, p = nd(0);
  while (load<i32>(p, 36) == EXPANDED) {
    const k = pick(p), e = ed(k);
    store<f32>(e, load<f32>(e, 20) + 1, 20);
    store<f32>(p, load<f32>(p, 44) + 1, 44);
    let c = load<i32>(e, 16);
    if (c < 0) {
      const P = load<u64>(p), O = load<u64>(p, 8), m = load<i32>(e);
      if (m == 64) c = newNode(O, P, i, k);
      else {
        const f = flips(P, O, m);
        c = newNode(O ^ f, P | f | ((<u64>1) << <u64>m), i, k);
      }
      store<i32>(e, c, 16);
    }
    i = c; p = nd(c);
  }
  if (load<i32>(p, 36) == PENDING) { // 選んだ道を元に戻す
    while (load<i32>(p, 16) >= 0) {
      const e = ed(load<i32>(p, 20));
      store<f32>(e, load<f32>(e, 20) - 1, 20);
      p = nd(load<i32>(p, 16));
      store<f32>(p, load<f32>(p, 44) - 1, 44);
    }
    return -2;
  }
  if (load<i32>(p, 36) == NEW) {
    const P = load<u64>(p), O = load<u64>(p, 8);
    if (legalMoves(P, O) || legalMoves(O, P)) { store<i32>(p, PENDING, 36); return i; }
    const s = finalScore(P, O);
    store<i32>(p, TERMINAL, 36);
    store<f32>(p, s > 0 ? 1 : s < 0 ? -1 : 0, 40);
  }
  backup(i, load<f32>(p, 40));
  return -1;
}

export function nodeP(i: i32): u64 { return load<u64>(nd(i)); }
export function nodeO(i: i32): u64 { return load<u64>(nd(i), 8); }

/** 葉を推論結果（logits のアドレスと価値）で展開し、値を根まで伝える。 */
export function expand(i: i32, logits: usize, value: f32): void {
  const p = nd(i);
  let m = legalMoves(load<u64>(p), load<u64>(p, 8));
  const first = nEdges;
  if (!m) {
    const e = ed(nEdges++);
    store<i32>(e, 64); store<f32>(e, 1, 4); store<f32>(e, 0, 8); store<f32>(e, 0, 12); store<i32>(e, -1, 16); store<f32>(e, 0, 20);
  } else {
    let mx: f32 = -1e30, sum: f32 = 0;
    for (let t = m; t; t &= t - 1) mx = max(mx, load<f32>(logits + <usize>ctz(t) * 4));
    for (; m; m &= m - 1) {
      const sq = <i32>ctz(m), e = ed(nEdges++);
      const pr = Mathf.exp(load<f32>(logits + <usize>sq * 4) - mx);
      sum += pr;
      store<i32>(e, sq); store<f32>(e, pr, 4); store<f32>(e, 0, 8); store<f32>(e, 0, 12); store<i32>(e, -1, 16); store<f32>(e, 0, 20);
    }
    for (let k = first; k < nEdges; k++) store<f32>(ed(k), load<f32>(ed(k), 4) / sum, 4);
  }
  store<i32>(p, first, 24); store<i32>(p, nEdges - first, 28); store<i32>(p, EXPANDED, 36);
  backup(i, value);
}

/** 推論もこのスレッドで行いながら、根の訪問回数が sims になるまで探索する。 */
export function run(sims: i32): void {
  while (<i32>load<f32>(nd(0), 32) < sims) {
    const i = select();
    if (i == -3) return;
    if (i < 0) { if (load<i32>(nd(0), 36) == TERMINAL) return; continue; }
    const v = evaluate(nodeP(i), nodeO(i), randomSym());
    expand(i, policyPtr, v);
  }
}

// ---- 根の情報
/** 根の訪問回数（結果待ちを含む）。 */
export function rootVisits(): i32 { return <i32>(load<f32>(nd(0), 32) + load<f32>(nd(0), 44)); }
export function rootCount(): i32 { return load<i32>(nd(0), 28); }
export function rootMove(k: i32): i32 { return load<i32>(ed(load<i32>(nd(0), 24) + k)); }
export function rootPrior(k: i32): f32 { return load<f32>(ed(load<i32>(nd(0), 24) + k), 4); }
export function rootN(k: i32): f32 { return load<f32>(ed(load<i32>(nd(0), 24) + k), 8); }
export function rootW(k: i32): f32 { return load<f32>(ed(load<i32>(nd(0), 24) + k), 12); }
