// ビットボード（Othello リポジトリの othello/bitboard.py の移植）。
// P = 手番側の石、O = 相手の石。マス番号 = 段*8 + 列、パス = 64。

const MASK_H: u64 = 0x7e7e7e7e7e7e7e7e; // 横方向の回り込みを防ぐ
const MASK_V: u64 = 0x00ffffffffffff00;
const MASK_D: u64 = 0x007e7e7e7e7e7e00;

// @ts-ignore: decorator
@inline
function movesL(P: u64, mo: u64, s: u64): u64 {
  let t = mo & (P << s);
  t |= mo & (t << s); t |= mo & (t << s); t |= mo & (t << s); t |= mo & (t << s); t |= mo & (t << s);
  return t << s;
}
// @ts-ignore: decorator
@inline
function movesR(P: u64, mo: u64, s: u64): u64 {
  let t = mo & (P >> s);
  t |= mo & (t >> s); t |= mo & (t >> s); t |= mo & (t >> s); t |= mo & (t >> s); t |= mo & (t >> s);
  return t >> s;
}

/** 手番側 P の合法手。 */
export function legalMoves(P: u64, O: u64): u64 {
  const oh = O & MASK_H, ov = O & MASK_V, od = O & MASK_D;
  const m = movesL(P, oh, 1) | movesR(P, oh, 1) | movesL(P, ov, 8) | movesR(P, ov, 8)
    | movesL(P, od, 7) | movesR(P, od, 7) | movesL(P, od, 9) | movesR(P, od, 9);
  return m & ~(P | O);
}

// @ts-ignore: decorator
@inline
function flipL(P: u64, mo: u64, x: u64, s: u64): u64 {
  let t: u64 = 0, c = x << s;
  while (c & mo) { t |= c; c <<= s; }
  return c & P ? t : 0;
}
// @ts-ignore: decorator
@inline
function flipR(P: u64, mo: u64, x: u64, s: u64): u64 {
  let t: u64 = 0, c = x >> s;
  while (c & mo) { t |= c; c >>= s; }
  return c & P ? t : 0;
}

/** sq に打ったときに返る石。 */
export function flips(P: u64, O: u64, sq: i32): u64 {
  const x: u64 = (<u64>1) << <u64>sq;
  const oh = O & MASK_H, ov = O & MASK_V, od = O & MASK_D;
  return flipL(P, oh, x, 1) | flipR(P, oh, x, 1) | flipL(P, ov, x, 8) | flipR(P, ov, x, 8)
    | flipL(P, od, x, 7) | flipR(P, od, x, 7) | flipL(P, od, x, 9) | flipR(P, od, x, 9);
}

/** 終局時の石差（手番側視点、空きマスは勝者に加算）。 */
export function finalScore(P: u64, O: u64): i32 {
  const p = <i32>popcnt(P), o = <i32>popcnt(O), e = 64 - p - o;
  return p > o ? p - o + e : p < o ? p - o - e : 0;
}

/** 対称変換 k（bit0: 左右反転, bit1: 上下反転, bit2: 転置 の順に適用）。 */
export function transform(x: u64, k: i32): u64 {
  if (k & 1) {
    x = ((x >> 1) & 0x5555555555555555) | ((x & 0x5555555555555555) << 1);
    x = ((x >> 2) & 0x3333333333333333) | ((x & 0x3333333333333333) << 2);
    x = ((x >> 4) & 0x0f0f0f0f0f0f0f0f) | ((x & 0x0f0f0f0f0f0f0f0f) << 4);
  }
  if (k & 2) {
    x = ((x >> 8) & 0x00ff00ff00ff00ff) | ((x & 0x00ff00ff00ff00ff) << 8);
    x = ((x >> 16) & 0x0000ffff0000ffff) | ((x & 0x0000ffff0000ffff) << 16);
    x = (x >> 32) | (x << 32);
  }
  if (k & 4) {
    let t: u64 = 0x0f0f0f0f00000000 & (x ^ (x << 28));
    x ^= t ^ (t >> 28);
    t = 0x3333000033330000 & (x ^ (x << 14));
    x ^= t ^ (t >> 14);
    t = 0x5500550055005500 & (x ^ (x << 7));
    x ^= t ^ (t >> 7);
  }
  return x;
}

/** マス番号に transform と同じ変換を適用する。 */
export function transformSquare(sq: i32, k: i32): i32 {
  let r = sq >> 3, c = sq & 7;
  if (k & 1) c = 7 - c;
  if (k & 2) r = 7 - r;
  if (k & 4) { const t = r; r = c; c = t; }
  return r * 8 + c;
}
