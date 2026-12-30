// ResNet（Othello リポジトリの AZNet）の推論。畳み込みは SIMD の行列積として計算する。
//
// 特徴マップは「10x10（外周は 0 のパディング）× チャネル」の順で持つ。
// 重みファイル（tools/export.py が書き出す）の畳み込みの重みは、出力 8 チャネルごとにまとめ、
// [ky][kx][入力ch][出力8ch] の順に並べてある。BatchNorm は畳み込みに畳み込み済み。
import { legalMoves, transform, transformSquare } from "./bitboard";

const PAD = 10;
let C: i32 = 0, BLOCKS: i32 = 0;
let wStem: usize = 0, wBody: usize = 0, wPConv: usize = 0, wPFc: usize = 0, wVConv: usize = 0, wV1: usize = 0, wV2: usize = 0;
let bufIn: usize = 0, bufA: usize = 0, bufB: usize = 0, bufT: usize = 0, headP: usize = 0, headV: usize = 0, hid: usize = 0;

/** 方策のロジット 65 個（元の座標）。 */
export const policyPtr: usize = memory.data(65 * 4, 16);

function zeros(bytes: usize): usize {
  const p = heap.alloc(bytes);
  memory.fill(p, 0, bytes);
  return p;
}
// @ts-ignore: decorator
@inline
function convBytes(cin: i32): usize { return <usize>(9 * cin + 1) * <usize>C * 4; }

export function alloc(bytes: usize): usize { return heap.alloc(bytes); }

/** 読み込んだ重みファイルの先頭アドレスを渡す。戻り値は必要なバイト数（検査用）、形式違いなら 0。 */
export function nnInit(p: usize): usize {
  if (load<u32>(p) != 0x3157544f || load<u32>(p, 4) != 1) return 0; // "OTW1", 版番号
  BLOCKS = load<i32>(p, 8);
  C = load<i32>(p, 12);
  let q = p + 16;
  wStem = q; q += convBytes(5);
  wBody = q; q += convBytes(C) * 2 * BLOCKS;
  wPConv = q; q += (2 * C + 2) * 4;
  wPFc = q; q += (65 * 128 + 65) * 4;
  wVConv = q; q += (C + 1) * 4;
  wV1 = q; q += (128 * 64 + 128) * 4;
  wV2 = q; q += (128 + 1) * 4;
  bufIn = zeros(PAD * PAD * 5 * 4);
  const fm: usize = PAD * PAD * C * 4;
  bufA = zeros(fm); bufB = zeros(fm); bufT = zeros(fm);
  headP = zeros(128 * 4); headV = zeros(64 * 4); hid = zeros(128 * 4);
  return q - p;
}

// @ts-ignore: decorator
@inline
function madd(a: v128, x: v128, w: v128): v128 { return f32x4.add(a, f32x4.mul(x, w)); }

/** 3x3 畳み込み + ReLU（resid != 0 なら、足してから ReLU）。横 4 マス × 出力 8 チャネルずつ計算する。 */
function conv3(inp: usize, out: usize, cin: i32, w: usize, resid: usize): void {
  const zero = f32x4.splat(0);
  const st: usize = cin * 4, outSt: usize = C * 4, k3 = 3 * cin;
  const panel: usize = 9 * cin * 32;
  const bias = w + panel * <usize>(C >> 3);
  for (let o = 0; o < C >> 3; o++) {
    const wp = w + panel * <usize>o, ob: usize = o * 32;
    const b0 = v128.load(bias + ob), b1 = v128.load(bias + ob, 16);
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c += 4) {
      let a0 = b0, a1 = b1, b_0 = b0, b_1 = b1, c0 = b0, c1 = b1, d0 = b0, d1 = b1;
      let wq = wp;
      for (let ky = 0; ky < 3; ky++) {
        let i0: usize = inp + <usize>((r + ky) * PAD + c) * st;
        let i1 = i0 + st, i2 = i1 + st, i3 = i2 + st;
        for (let k = 0; k < k3; k++) {
          const w0 = v128.load(wq), w1 = v128.load(wq, 16);
          let x = v128.load32_splat(i0);
          a0 = madd(a0, x, w0); a1 = madd(a1, x, w1);
          x = v128.load32_splat(i1);
          b_0 = madd(b_0, x, w0); b_1 = madd(b_1, x, w1);
          x = v128.load32_splat(i2);
          c0 = madd(c0, x, w0); c1 = madd(c1, x, w1);
          x = v128.load32_splat(i3);
          d0 = madd(d0, x, w0); d1 = madd(d1, x, w1);
          wq += 32; i0 += 4; i1 += 4; i2 += 4; i3 += 4;
        }
      }
      const off: usize = <usize>((r + 1) * PAD + c + 1) * outSt + ob;
      if (resid) {
        const q = resid + off;
        a0 = f32x4.add(a0, v128.load(q)); a1 = f32x4.add(a1, v128.load(q, 16));
        b_0 = f32x4.add(b_0, v128.load(q + outSt)); b_1 = f32x4.add(b_1, v128.load(q + outSt, 16));
        c0 = f32x4.add(c0, v128.load(q + outSt * 2)); c1 = f32x4.add(c1, v128.load(q + outSt * 2, 16));
        d0 = f32x4.add(d0, v128.load(q + outSt * 3)); d1 = f32x4.add(d1, v128.load(q + outSt * 3, 16));
      }
      const t = out + off;
      v128.store(t, f32x4.pmax(a0, zero)); v128.store(t, f32x4.pmax(a1, zero), 16);
      v128.store(t + outSt, f32x4.pmax(b_0, zero)); v128.store(t + outSt, f32x4.pmax(b_1, zero), 16);
      v128.store(t + outSt * 2, f32x4.pmax(c0, zero)); v128.store(t + outSt * 2, f32x4.pmax(c1, zero), 16);
      v128.store(t + outSt * 3, f32x4.pmax(d0, zero)); v128.store(t + outSt * 3, f32x4.pmax(d1, zero), 16);
    }
  }
}

function dot(a: usize, b: usize, n: i32): f32 {
  let s = f32x4.splat(0);
  for (let i = 0; i < n; i += 4) { s = madd(s, v128.load(a), v128.load(b)); a += 16; b += 16; }
  return f32x4.extract_lane(s, 0) + f32x4.extract_lane(s, 1) + f32x4.extract_lane(s, 2) + f32x4.extract_lane(s, 3);
}

/** 局面を評価する。戻り値は手番視点の価値（-1〜1）、方策のロジットは policyPtr に入る。sym は対称変換 0〜7。 */
export function evaluate(P: u64, O: u64, sym: i32): f32 {
  P = transform(P, sym); O = transform(O, sym);
  const lp = legalMoves(P, O), lo = legalMoves(O, P);
  for (let sq = 0; sq < 64; sq++) {
    const t = bufIn + <usize>((((sq >> 3) + 1) * PAD + (sq & 7) + 1) * 20);
    store<f32>(t, <f32>((P >> sq) & 1)); store<f32>(t, <f32>((O >> sq) & 1), 4);
    store<f32>(t, <f32>((lp >> sq) & 1), 8); store<f32>(t, <f32>((lo >> sq) & 1), 12); store<f32>(t, 1, 16);
  }
  conv3(bufIn, bufA, 5, wStem, 0);
  let x = bufA, y = bufB, w = wBody;
  const size = convBytes(C);
  for (let i = 0; i < BLOCKS; i++) {
    conv3(x, bufT, C, w, 0); w += size;
    conv3(bufT, y, C, w, x); w += size;
    const t = x; x = y; y = t;
  }
  const pb: usize = wPConv + <usize>(2 * C) * 4, vb: usize = wVConv + <usize>C * 4;
  for (let sq = 0; sq < 64; sq++) {
    const t = x + <usize>(((sq >> 3) + 1) * PAD + (sq & 7) + 1) * <usize>C * 4, s4: usize = sq * 4;
    store<f32>(headP + s4, max<f32>(0, dot(t, wPConv, C) + load<f32>(pb)));
    store<f32>(headP + s4, max<f32>(0, dot(t, wPConv + <usize>C * 4, C) + load<f32>(pb, 4)), 256);
    store<f32>(headV + s4, max<f32>(0, dot(t, wVConv, C) + load<f32>(vb)));
  }
  const fb: usize = wPFc + 65 * 128 * 4;
  for (let a = 0; a < 65; a++) {
    const at = a == 64 ? 64 : transformSquare(a, sym);
    store<f32>(policyPtr + <usize>a * 4, dot(headP, wPFc + <usize>at * 512, 128) + load<f32>(fb + <usize>at * 4));
  }
  const hb: usize = wV1 + 128 * 64 * 4;
  for (let i = 0; i < 128; i++)
    store<f32>(hid + <usize>i * 4, max<f32>(0, dot(headV, wV1 + <usize>i * 256, 64) + load<f32>(hb + <usize>i * 4)));
  return <f32>Math.tanh(dot(hid, wV2, 128) + load<f32>(wV2, 512));
}
