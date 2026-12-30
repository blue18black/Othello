// リバーシのルール（画面表示用）。マス番号 = 段*8 + 列（a1=0, h8=63）、パス = 64。
// 局面は手番側の石 P と相手の石 O（64bit の BigInt）で表す。
export const PASS = 64;
const INIT_BLACK = 1n << 28n | 1n << 35n, INIT_WHITE = 1n << 27n | 1n << 36n;
const DIRS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

const has = (b, s) => (b >> BigInt(s) & 1n) === 1n;
export const count = b => { let n = 0; for (; b; b &= b - 1n) n++; return n; };

/** s に打ったときに返る石（打てないなら 0n）。 */
export function flips(P, O, s) {
  if (has(P | O, s)) return 0n;
  let f = 0n;
  for (const [dr, dc] of DIRS) {
    let r = (s >> 3) + dr, c = (s & 7) + dc, line = 0n;
    while (r >= 0 && r < 8 && c >= 0 && c < 8 && has(O, r * 8 + c)) { line |= 1n << BigInt(r * 8 + c); r += dr; c += dc; }
    if (line && r >= 0 && r < 8 && c >= 0 && c < 8 && has(P, r * 8 + c)) f |= line;
  }
  return f;
}
export function legalMoves(P, O) {
  const out = [];
  for (let s = 0; s < 64; s++) if (flips(P, O, s)) out.push(s);
  return out;
}

/** 初手からの手順を再生した局面。次の手番が打てなければ、パスを手順に補う。 */
export function replay(moves) {
  let P = INIT_BLACK, O = INIT_WHITE;
  moves = [...moves];
  for (const m of moves) {
    const f = m === PASS ? 0n : flips(P, O, m);
    if (m === PASS ? legalMoves(P, O).length : !f) throw new Error("打てない手です");
    [P, O] = m === PASS ? [O, P] : [O ^ f, P | f | 1n << BigInt(m)];
  }
  let legal = legalMoves(P, O), over = false;
  if (!legal.length) {
    const opp = legalMoves(O, P);
    if (opp.length) { moves.push(PASS); [P, O] = [O, P]; legal = opp; }
    else over = true;
  }
  const turn = moves.length % 2 ? "white" : "black";
  const [B, W] = turn === "black" ? [P, O] : [O, P];
  const black = count(B), white = count(W), empties = 64 - black - white;
  return {
    P, O, moves, turn, legal, over, black, white,
    board: Array.from({ length: 64 }, (_, s) => has(B, s) ? "black" : has(W, s) ? "white" : null),
    // 終局時の黒から見た石差（空きマスは勝った側に数える）
    score: over ? black - white + Math.sign(black - white) * empties : null,
  };
}
