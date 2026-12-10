"""終盤の完全読みソルバー（numba）。最終石差を最大にする手を正確に求める。

- PVS（最善手候補以外は幅 1 の窓で「それより良いか」だけ調べる）
- 置換表（残り 7 マス以上のノード）
- 手順: 置換表の手 → 相手の着手可能数が少ない手 → 偶数理論（空きが奇数個の隅ブロックを先に）

注意: 再帰関数は numba のキャッシュを使うとクラッシュするため cache=False（search.py と同じ）。
"""
import numpy as np
from numba import int8, int64, njit, uint64
from numba.types import UniTuple

from .bitboard import PASS, U64, do_move, final_score, flips, legal_moves, lsb_index, popcount

TT_BITS = 20
SMALL = 6  # 残りがこの数以下なら置換表なしの軽い探索に切り替える
INF = 1000

_CORNERS = U64(0x8100000000000081)
_QUADS = np.array([0x000000000F0F0F0F, 0x00000000F0F0F0F0, 0x0F0F0F0F00000000, 0xF0F0F0F000000000], dtype=np.uint64)


@njit(uint64(uint64), cache=True)
def _odd_quadrants(empty):
    """空きマスが奇数個ある 4x4 ブロックのマスク（偶数理論: 奇数の所に先に打つと有利になりやすい）。"""
    m = U64(0)
    for i in range(4):
        if popcount(empty & _QUADS[i]) & 1:
            m |= _QUADS[i]
    return m


@njit(int64(uint64, uint64, int64, int64, int64[::1]), cache=False)
def _small(P, O, alpha, beta, stats):
    """残りわずかな局面用の αβ（手番視点の最終石差, fail-soft）。"""
    stats[0] += 1
    empty = ~(P | O)
    if empty & (empty - U64(1)) == U64(0) and empty != U64(0):  # 残り 1 マスは直接計算
        sq = lsb_index(empty)
        f = flips(P, O, sq)
        if f:
            return 2 * (popcount(P | f) + 1) - 64
        f = flips(O, P, sq)
        if f:
            return 64 - 2 * (popcount(O | f) + 1)
        return final_score(P, O)
    moves = legal_moves(P, O)
    if moves == U64(0):
        if legal_moves(O, P) == U64(0):
            return final_score(P, O)
        return -_small(O, P, -beta, -alpha, stats)
    odd = _odd_quadrants(empty)
    best = -INF
    for part in range(2):
        m = moves & odd if part == 0 else moves & ~odd
        while m:
            sq = lsb_index(m)
            m &= m - U64(1)
            nP, nO = do_move(P, O, sq)
            v = -_small(nP, nO, -beta, -alpha, stats)
            if v > best:
                best = v
                if v >= beta:
                    return best
                if v > alpha:
                    alpha = v
    return best


@njit(int64(uint64, uint64, uint64, int64, int64[::1]), cache=True)
def _order(P, O, moves, tt_move, out):
    """良さそうな順に out へ詰めて手数を返す。"""
    keys = np.empty(40, dtype=np.int64)
    odd = _odd_quadrants(~(P | O))
    n = 0
    while moves:
        sq = lsb_index(moves)
        moves &= moves - U64(1)
        bit = U64(1) << U64(sq)
        if sq == tt_move:
            key = -100000
        else:
            nP, nO = do_move(P, O, sq)
            om = legal_moves(nP, nO)
            # 相手の着手可能数（相手が隅に打てる場合は重く数える）
            key = 8 * (popcount(om) + popcount(om & _CORNERS))
            if bit & _CORNERS:
                key -= 12
            if bit & odd:
                key -= 4
        i = n
        while i > 0 and keys[i - 1] > key:
            keys[i] = keys[i - 1]
            out[i] = out[i - 1]
            i -= 1
        keys[i] = key
        out[i] = sq
        n += 1
    return n


@njit(int64(uint64, uint64, int64), cache=True)
def _tt_index(P, O, size):
    h = (P * U64(0x9E3779B97F4A7C15)) ^ (O * U64(0xC2B2AE3D27D4EB4F))
    h ^= h >> U64(32)
    h *= U64(0xD6E8FEB86659FD93)
    h ^= h >> U64(32)
    return int64(h & U64(size - 1))


_SIG = int64(uint64, uint64, int64, int64, uint64[::1], uint64[::1], int8[::1], int8[::1], int8[::1], int64[::1])


@njit(_SIG, cache=False)
def _solve(P, O, alpha, beta, ttP, ttO, ttlo, tthi, ttmv, stats):
    """手番視点の最終石差（fail-soft PVS + 置換表）。"""
    empty = ~(P | O)
    if popcount(empty) <= SMALL:
        return _small(P, O, alpha, beta, stats)
    stats[0] += 1
    moves = legal_moves(P, O)
    if moves == U64(0):
        if legal_moves(O, P) == U64(0):
            return final_score(P, O)
        return -_solve(O, P, -beta, -alpha, ttP, ttO, ttlo, tthi, ttmv, stats)

    # 置換表: 同じ局面で分かっている値の範囲 [lo, hi] を使う
    ti = _tt_index(P, O, ttP.shape[0])
    lo = -64
    hi = 64
    tt_move = -1
    if ttP[ti] == P and ttO[ti] == O:
        lo = int64(ttlo[ti])
        hi = int64(tthi[ti])
        tt_move = int64(ttmv[ti])
        if lo >= beta or lo == hi:
            return lo
        if hi <= alpha:
            return hi
        if lo > alpha:
            alpha = lo
        if hi < beta:
            beta = hi

    order = np.empty(40, dtype=np.int64)
    n = _order(P, O, moves, tt_move, order)
    a = alpha
    best = -INF
    best_move = order[0]
    for i in range(n):
        nP, nO = do_move(P, O, order[i])
        if i == 0:
            v = -_solve(nP, nO, -beta, -a, ttP, ttO, ttlo, tthi, ttmv, stats)
        else:
            v = -_solve(nP, nO, -a - 1, -a, ttP, ttO, ttlo, tthi, ttmv, stats)
            if a < v < beta:
                v = -_solve(nP, nO, -beta, -v, ttP, ttO, ttlo, tthi, ttmv, stats)
        if v > best:
            best = v
            best_move = order[i]
            if v > a:
                a = v
                if v >= beta:
                    break

    # 窓の中で決まれば正確な値、外れたら上限/下限だけが分かる
    if best < beta:
        hi = min(hi, best)
    if best > alpha:
        lo = max(lo, best)
    ttP[ti] = P
    ttO[ti] = O
    ttlo[ti] = lo
    tthi[ti] = hi
    ttmv[ti] = best_move
    return best


@njit(UniTuple(int64, 3)(uint64, uint64, uint64[::1], uint64[::1], int8[::1], int8[::1], int8[::1]), cache=False)
def _root(P, O, ttP, ttO, ttlo, tthi, ttmv):
    stats = np.zeros(1, dtype=np.int64)
    order = np.empty(40, dtype=np.int64)
    n = _order(P, O, legal_moves(P, O), -1, order)
    best = -INF
    best_move = order[0]
    for i in range(n):
        nP, nO = do_move(P, O, order[i])
        if i == 0:
            v = -_solve(nP, nO, -64, 64, ttP, ttO, ttlo, tthi, ttmv, stats)
        else:
            v = -_solve(nP, nO, -best - 1, -best, ttP, ttO, ttlo, tthi, ttmv, stats)
            if v > best:
                v = -_solve(nP, nO, -64, -v, ttP, ttO, ttlo, tthi, ttmv, stats)
        if v > best:
            best = v
            best_move = order[i]
    return best_move, best, stats[0]


_tables = None  # 置換表（プロセスごとに 1 つ。値は厳密なので局面をまたいで使い回せる）


def solve(P: int, O: int) -> tuple[int, int, int]:
    """完全読み。(最善手, 手番視点の最終石差, 探索ノード数) を返す。打つ手が無ければ手は PASS。"""
    global _tables
    if _tables is None:
        size = 1 << TT_BITS
        _tables = (np.zeros(size, dtype=np.uint64), np.zeros(size, dtype=np.uint64),
                   np.zeros(size, dtype=np.int8), np.zeros(size, dtype=np.int8), np.zeros(size, dtype=np.int8))
    if legal_moves(P, O) == 0:
        if legal_moves(O, P) == 0:
            return PASS, final_score(P, O), 1
        _, s, n = _root(O, P, *_tables)
        return PASS, -s, n
    return _root(P, O, *_tables)
