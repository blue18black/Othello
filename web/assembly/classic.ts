// 従来型の AI（Othello リポジトリの othello/evaluate.py と search.py の移植）。弱いレベルで使う。
// 評価 = 位置の重み + 着手可能数の差 + 確定石の差。
import { finalScore, flips, legalMoves } from "./bitboard";

const TERMINAL_SCALE = 10000, INF = 1 << 30, CORNERS: u64 = 0x8100000000000081;
const COL_A: u64 = 0x0101010101010101, COL_H: u64 = 0x8080808080808080, ROW_1: u64 = 0xff, ROW_8: u64 = 0xff00000000000000;
const BORDER: u64 = COL_A | COL_H | ROW_1 | ROW_8;

const WEIGHTS: i32[] = [
  100, -20, 10, 5, 5, 10, -20, 100,
  -20, -50, -2, -2, -2, -2, -50, -20,
  10, -2, -1, -1, -1, -1, -2, 10,
  5, -2, -1, -1, -1, -1, -2, 5,
  5, -2, -1, -1, -1, -1, -2, 5,
  10, -2, -1, -1, -1, -1, -2, 10,
  -20, -50, -2, -2, -2, -2, -50, -20,
  100, -20, 10, 5, 5, 10, -20, 100,
];

function line(r: i32, c: i32, dr: i32, dc: i32): u64 {
  let m: u64 = 0;
  while (r >= 0 && r < 8 && c >= 0 && c < 8) { m |= (<u64>1) << <u64>(r * 8 + c); r += dr; c += dc; }
  return m;
}
/** すべて埋まっている線の和集合（dr, dc は線の向き）。 */
function fullLines(occ: u64, dr: i32, dc: i32): u64 {
  let f: u64 = 0;
  for (let i = 0; i < 8; i++) {
    const a = dr == 0 ? line(i, 0, dr, dc) : line(0, i, dr, dc);
    if ((occ & a) == a) f |= a;
    if (dr && dc && i) {
      const b = line(i, dc > 0 ? 0 : 7, dr, dc);
      if ((occ & b) == b) f |= b;
    }
  }
  return f;
}
/** P の確定石（下界）。 */
function stable(P: u64, sh: u64, sv: u64, s9: u64, s7: u64): u64 {
  let st: u64 = 0;
  while (true) {
    const h = sh | ((st << 1) & ~COL_A) | ((st >> 1) & ~COL_H);
    const v = sv | (st << 8) | (st >> 8);
    const d9 = s9 | ((st << 9) & ~COL_A) | ((st >> 9) & ~COL_H);
    const d7 = s7 | ((st << 7) & ~COL_H) | ((st >> 7) & ~COL_A);
    const nx = P & h & v & d9 & d7;
    if (nx == st) return st;
    st = nx;
  }
}
// 隅が埋まったら、隣の X・C マスの重みを無視する
// @ts-ignore: decorator
@inline
function adjacent(occ: u64): u64 {
  let m: u64 = 0;
  if (occ & 1) m |= 0x302;
  if (occ & 0x80) m |= 0xc040;
  if (occ & 0x0100000000000000) m |= 0x0203000000000000;
  if (occ & 0x8000000000000000) m |= 0x40c0000000000000;
  return m;
}
function staticEval(P: u64, O: u64): i32 {
  const occ = P | O;
  let s = 0;
  for (let m = occ & ~adjacent(occ); m; m &= m - 1) {
    const sq = <i32>ctz(m);
    s += (P >> <u64>sq) & 1 ? unchecked(WEIGHTS[sq]) : -unchecked(WEIGHTS[sq]);
  }
  const sh = fullLines(occ, 0, 1) | COL_A | COL_H, sv = fullLines(occ, 1, 0) | ROW_1 | ROW_8;
  const s9 = fullLines(occ, 1, 1) | BORDER, s7 = fullLines(occ, 1, -1) | BORDER;
  return s + 8 * (<i32>popcnt(legalMoves(P, O)) - <i32>popcnt(legalMoves(O, P)))
    + 25 * (<i32>popcnt(stable(P, sh, sv, s9, s7)) - <i32>popcnt(stable(O, sh, sv, s9, s7)));
}

function negamax(P: u64, O: u64, depth: i32, alpha: i32, beta: i32): i32 {
  const moves = legalMoves(P, O);
  if (!moves) return legalMoves(O, P) ? -negamax(O, P, depth, -beta, -alpha) : finalScore(P, O) * TERMINAL_SCALE;
  if (depth <= 0) return staticEval(P, O);
  let best = -INF;
  for (let m = moves; m; m &= m - 1) {
    const sq = <i32>ctz(m), f = flips(P, O, sq);
    const v = -negamax(O ^ f, P | f | ((<u64>1) << <u64>sq), depth - 1, -beta, -alpha);
    if (v > best) {
      best = v;
      if (v > alpha) { alpha = v; if (alpha >= beta) break; }
    }
  }
  return best;
}

let score = 0;
/** depth 手読んだ最善手（打てる手があること）。同点なら、隅・相手の手が少なくなる手を選ぶ。 */
export function classicMove(P: u64, O: u64, depth: i32): i32 {
  let best = 64, bestV = -INF, bestKey = 0;
  for (let m = legalMoves(P, O); m; m &= m - 1) {
    const sq = <i32>ctz(m), f = flips(P, O, sq), bit: u64 = (<u64>1) << <u64>sq;
    const nP = O ^ f, nO = P | f | bit;
    const key = <i32>popcnt(legalMoves(nP, nO)) * 16 - (bit & CORNERS ? 1000 : 0);
    // 同点かどうかを正しく判定するため、窓を 1 広げて調べる
    const v = -negamax(nP, nO, depth - 1, -INF, best == 64 ? INF : -(bestV - 1));
    if (v > bestV || (v == bestV && key < bestKey)) { best = sq; bestV = v; bestKey = key; }
  }
  score = bestV;
  return best;
}
export function classicScore(): i32 { return score; }
