// 終盤の完全読み（Othello リポジトリの othello/endgame.py の移植）。PVS + 置換表。
import { finalScore, flips, legalMoves } from "./bitboard";

const TT_SIZE = 1 << 20, SMALL = 6, INF = 1000;
const CORNERS: u64 = 0x8100000000000081;
const Q0: u64 = 0x000000000f0f0f0f, Q1: u64 = 0x00000000f0f0f0f0, Q2: u64 = 0x0f0f0f0f00000000, Q3: u64 = 0xf0f0f0f000000000;

let tt: usize = 0; // 1 件 24 バイト: 0 P, 8 O, 16 下限, 17 上限, 18 手
let stack: usize = 0, sp: usize = 0; // 手の並びを置く場所（1 局面 40 件 × (手 i32, 点 i32)）
let nodeCount: i32 = 0, bestMove: i32 = 64;

// @ts-ignore: decorator
@inline
function oddQuadrants(e: u64): u64 {
  return (popcnt(e & Q0) & 1 ? Q0 : 0) | (popcnt(e & Q1) & 1 ? Q1 : 0) | (popcnt(e & Q2) & 1 ? Q2 : 0) | (popcnt(e & Q3) & 1 ? Q3 : 0);
}

function small(P: u64, O: u64, alpha: i32, beta: i32): i32 {
  nodeCount++;
  const empty = ~(P | O);
  if (empty && !(empty & (empty - 1))) { // 残り 1 マス
    const sq = <i32>ctz(empty);
    let f = flips(P, O, sq);
    if (f) return 2 * (<i32>popcnt(P | f) + 1) - 64;
    f = flips(O, P, sq);
    if (f) return 64 - 2 * (<i32>popcnt(O | f) + 1);
    return finalScore(P, O);
  }
  const moves = legalMoves(P, O);
  if (!moves) return legalMoves(O, P) ? -small(O, P, -beta, -alpha) : finalScore(P, O);
  const odd = oddQuadrants(empty);
  let best = -INF;
  for (let part = 0; part < 2; part++) {
    for (let m = part == 0 ? moves & odd : moves & ~odd; m; m &= m - 1) {
      const sq = <i32>ctz(m), f = flips(P, O, sq);
      const v = -small(O ^ f, P | f | ((<u64>1) << <u64>sq), -beta, -alpha);
      if (v > best) {
        best = v;
        if (v >= beta) return best;
        if (v > alpha) alpha = v;
      }
    }
  }
  return best;
}

/** 良さそうな順に out へ並べ、手数を返す。 */
function order(P: u64, O: u64, moves: u64, ttMove: i32, out: usize): i32 {
  const odd = oddQuadrants(~(P | O));
  let n = 0;
  for (; moves; moves &= moves - 1) {
    const sq = <i32>ctz(moves), bit: u64 = (<u64>1) << <u64>sq;
    let key = -100000;
    if (sq != ttMove) {
      const f = flips(P, O, sq), om = legalMoves(O ^ f, P | f | bit);
      key = 8 * (<i32>popcnt(om) + <i32>popcnt(om & CORNERS));
      if (bit & CORNERS) key -= 12;
      if (bit & odd) key -= 4;
    }
    let p = out + <usize>n * 8;
    while (p > out && load<i32>(p - 8, 4) > key) { store<u64>(p, load<u64>(p - 8)); p -= 8; }
    store<i32>(p, sq); store<i32>(p, key, 4);
    n++;
  }
  return n;
}

function solveNode(P: u64, O: u64, alpha: i32, beta: i32): i32 {
  const empty = ~(P | O);
  if (<i32>popcnt(empty) <= SMALL) return small(P, O, alpha, beta);
  nodeCount++;
  const moves = legalMoves(P, O);
  if (!moves) return legalMoves(O, P) ? -solveNode(O, P, -beta, -alpha) : finalScore(P, O);

  let h: u64 = (P * 0x9e3779b97f4a7c15) ^ (O * 0xc2b2ae3d27d4eb4f);
  h ^= h >> 32; h *= 0xd6e8feb86659fd93; h ^= h >> 32;
  const t = tt + <usize>(h & <u64>(TT_SIZE - 1)) * 24;
  let lo = -64, hi = 64, ttMove = -1;
  if (load<u64>(t) == P && load<u64>(t, 8) == O) {
    lo = load<i8>(t, 16); hi = load<i8>(t, 17); ttMove = load<i8>(t, 18);
    if (lo >= beta || lo == hi) return lo;
    if (hi <= alpha) return hi;
    if (lo > alpha) alpha = lo;
    if (hi < beta) beta = hi;
  }
  const out = stack + sp;
  sp += 320;
  const n = order(P, O, moves, ttMove, out);
  let a = alpha, best = -INF, bm = load<i32>(out);
  for (let i = 0; i < n; i++) {
    const sq = load<i32>(out + <usize>i * 8), f = flips(P, O, sq);
    const nP = O ^ f, nO = P | f | ((<u64>1) << <u64>sq);
    let v: i32;
    if (i == 0) v = -solveNode(nP, nO, -beta, -a);
    else {
      v = -solveNode(nP, nO, -a - 1, -a);
      if (a < v && v < beta) v = -solveNode(nP, nO, -beta, -v);
    }
    if (v > best) {
      best = v; bm = sq;
      if (v > a) { a = v; if (v >= beta) break; }
    }
  }
  sp -= 320;
  if (best < beta) hi = min(hi, best);
  if (best > alpha) lo = max(lo, best);
  store<u64>(t, P); store<u64>(t, O, 8);
  store<i8>(t, <i8>lo, 16); store<i8>(t, <i8>hi, 17); store<i8>(t, <i8>bm, 18);
  return best;
}

function root(P: u64, O: u64): i32 {
  const out = stack;
  sp = 320;
  const n = order(P, O, legalMoves(P, O), -1, out);
  let best = -INF;
  for (let i = 0; i < n; i++) {
    const sq = load<i32>(out + <usize>i * 8), f = flips(P, O, sq);
    const nP = O ^ f, nO = P | f | ((<u64>1) << <u64>sq);
    let v: i32;
    if (i == 0) v = -solveNode(nP, nO, -64, 64);
    else {
      v = -solveNode(nP, nO, -best - 1, -best);
      if (v > best) v = -solveNode(nP, nO, -64, -v);
    }
    if (v > best) { best = v; bestMove = sq; }
  }
  return best;
}

/** 手番視点の最終石差を返す。最善手は solvedMove()、打てなければ 64。 */
export function solve(P: u64, O: u64): i32 {
  if (!tt) {
    tt = heap.alloc(<usize>TT_SIZE * 24); memory.fill(tt, 0, <usize>TT_SIZE * 24);
    stack = heap.alloc(320 * 70);
  }
  nodeCount = 0; bestMove = 64;
  if (!legalMoves(P, O)) {
    if (!legalMoves(O, P)) return finalScore(P, O);
    const s = -root(O, P);
    bestMove = 64;
    return s;
  }
  return root(P, O);
}
export function solvedMove(): i32 { return bestMove; }
export function solvedNodes(): i32 { return nodeCount; }
