"""αβ探索用の静的評価関数（numba）。

評価 = 位置の重み + 着手可能数の差 + 確定石の差（すべて手番側視点、正なら手番側有利）。
値の大きさは |評価| < TERMINAL_SCALE に収まるようにしてあり、
探索では終局局面を「石差 × TERMINAL_SCALE」で評価して必ず優先させる。
"""
import numpy as np
from numba import njit, int64, uint64

from .bitboard import U64, legal_moves, popcount

TERMINAL_SCALE = 10000

# 古典的な位置の重みテーブル（行 = 1..8 段目、列 = a..h）
WEIGHTS = np.array(
    [
        [100, -20, 10, 5, 5, 10, -20, 100],
        [-20, -50, -2, -2, -2, -2, -50, -20],
        [10, -2, -1, -1, -1, -1, -2, 10],
        [5, -2, -1, -1, -1, -1, -2, 5],
        [5, -2, -1, -1, -1, -1, -2, 5],
        [10, -2, -1, -1, -1, -1, -2, 10],
        [-20, -50, -2, -2, -2, -2, -50, -20],
        [100, -20, 10, 5, 5, 10, -20, 100],
    ],
    dtype=np.int64,
).reshape(64)


def _build_weight_classes():
    """同じ重みのマスをまとめてビットマスク化（popcount で一括計算するため）。"""
    vals = sorted(set(int(v) for v in WEIGHTS))
    masks = []
    for v in vals:
        m = 0
        for sq in range(64):
            if WEIGHTS[sq] == v:
                m |= 1 << sq
        masks.append(m)
    return np.array(vals, dtype=np.int64), np.array(masks, dtype=np.uint64)


W_VALS, W_MASKS = _build_weight_classes()

# 隅ごとの (隅マス, 隣接する X/C マス)。隅が埋まったら隣接マスの負の重みは無効化する
_CORNERS = np.array([0, 7, 56, 63], dtype=np.int64)
_CORNER_ADJ = np.array(
    [
        (1 << 1) | (1 << 8) | (1 << 9),
        (1 << 6) | (1 << 15) | (1 << 14),
        (1 << 57) | (1 << 48) | (1 << 49),
        (1 << 62) | (1 << 55) | (1 << 54),
    ],
    dtype=np.uint64,
)

# 確定石計算用のマスク
_COL_A = U64(0x0101010101010101)
_COL_H = U64(0x8080808080808080)
_ROW_1 = U64(0x00000000000000FF)
_ROW_8 = U64(0xFF00000000000000)
_BORDER = _COL_A | _COL_H | _ROW_1 | _ROW_8

# 各項の重み
W_POS = 1
W_MOBILITY = 8
W_STABLE = 25


# ---------------------------------------------------------------- 確定石
def _build_lines():
    """横 8・縦 8・斜め 15×2 本の線をビットマスクで列挙（方向ごとに配列化）。"""
    def line(r, c, dr, dc):
        m = 0
        while 0 <= r < 8 and 0 <= c < 8:
            m |= 1 << (r * 8 + c)
            r, c = r + dr, c + dc
        return m

    h = [line(r, 0, 0, 1) for r in range(8)]
    v = [line(0, c, 1, 0) for c in range(8)]
    d9 = [line(0, c, 1, 1) for c in range(8)] + [line(r, 0, 1, 1) for r in range(1, 8)]
    d7 = [line(0, c, 1, -1) for c in range(8)] + [line(r, 7, 1, -1) for r in range(1, 8)]
    return tuple(np.array(x, dtype=np.uint64) for x in (h, v, d9, d7))


_LINES_H, _LINES_V, _LINES_D9, _LINES_D7 = _build_lines()


@njit(cache=True, inline="always")
def _full_lines(occ, lines):
    """lines のうち、すべて埋まっている線の和集合。"""
    f = U64(0)
    for i in range(lines.shape[0]):
        if occ & lines[i] == lines[i]:
            f |= lines[i]
    return f


@njit(uint64(uint64, uint64), cache=True)
def stable_discs(P, O):
    """P の確定石（下界）。

    4 方向（横・縦・斜め2つ）それぞれで「その線が埋まっている」「盤端に接している」
    「隣に自分の確定石がある」のいずれかを満たす石は返されない。これを不動点まで反復する。
    """
    occ = P | O
    full_h = _full_lines(occ, _LINES_H)
    full_v = _full_lines(occ, _LINES_V)
    full_d9 = _full_lines(occ, _LINES_D9)
    full_d7 = _full_lines(occ, _LINES_D7)
    safe_h = full_h | _COL_A | _COL_H
    safe_v = full_v | _ROW_1 | _ROW_8
    safe_d9 = full_d9 | _BORDER
    safe_d7 = full_d7 | _BORDER
    st = U64(0)
    while True:
        h = safe_h | ((st << U64(1)) & ~_COL_A) | ((st >> U64(1)) & ~_COL_H)
        v = safe_v | (st << U64(8)) | (st >> U64(8))
        d9 = safe_d9 | ((st << U64(9)) & ~_COL_A) | ((st >> U64(9)) & ~_COL_H)
        d7 = safe_d7 | ((st << U64(7)) & ~_COL_H) | ((st >> U64(7)) & ~_COL_A)
        new = P & h & v & d9 & d7
        if new == st:
            return st
        st = new


# ---------------------------------------------------------------- 評価関数本体
@njit(int64(uint64, uint64), cache=True)
def position_score(P, O):
    """位置の重みの差。隅が埋まっている場合、その隣の X/C マスは 0 点扱い。"""
    occ = P | O
    ignore = U64(0)
    for i in range(4):
        if (occ >> U64(_CORNERS[i])) & U64(1):
            ignore |= _CORNER_ADJ[i]
    s = 0
    for i in range(W_VALS.shape[0]):
        m = W_MASKS[i] & ~ignore
        s += W_VALS[i] * (popcount(P & m) - popcount(O & m))
    return s


@njit(int64(uint64, uint64), cache=True)
def evaluate(P, O):
    """静的評価値（手番側視点）。"""
    mob = popcount(legal_moves(P, O)) - popcount(legal_moves(O, P))
    stab = popcount(stable_discs(P, O)) - popcount(stable_discs(O, P))
    return W_POS * position_score(P, O) + W_MOBILITY * mob + W_STABLE * stab
