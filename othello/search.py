"""αβ探索（negamax 形式、numba）。

- 深さ指定。深さ 0 で evaluate() の静的評価、終局は 石差 × TERMINAL_SCALE
- パスは深さを消費しない（相手に手があるので無限ループにはならない）
- 手順並べ替え: 隅を最優先、次に「相手の着手可能数が少ない手」を先に読む（速さ優先探索）

注意: numba は再帰関数を cache=True でキャッシュ読み込みするとクラッシュするため、
      再帰する _negamax は cache=False（プロセス起動ごとに数秒のコンパイルが入る）。
"""
import numpy as np
from numba import int64, njit, uint64
from numba.types import UniTuple

from .bitboard import PASS, U64, do_move, final_score, legal_moves, lsb_index, popcount
from .evaluate import TERMINAL_SCALE, evaluate

INF = 1 << 40
_CORNER_MASK = U64(0x8100000000000081)
ORDER_MIN_DEPTH = 2  # この深さ以上のノードで手順並べ替えを行う


@njit(cache=True)
def _ordered_moves(P, O, moves, out):
    """合法手を良さそうな順に out へ詰め、手数を返す（挿入ソート）。"""
    keys = np.empty(64, dtype=np.int64)
    n = 0
    while moves:
        sq = lsb_index(moves)
        moves &= moves - U64(1)
        nP, nO = do_move(P, O, sq)
        # 子局面の手番は相手: 相手の着手可能数が少ないほど良い。隅は大きく優遇
        key = popcount(legal_moves(nP, nO)) * 16
        if (U64(1) << U64(sq)) & _CORNER_MASK:
            key -= 1000
        i = n
        while i > 0 and keys[i - 1] > key:
            keys[i] = keys[i - 1]
            out[i] = out[i - 1]
            i -= 1
        keys[i] = key
        out[i] = sq
        n += 1
    return n


@njit(cache=False)
def _negamax(P, O, depth, alpha, beta, stats):
    """手番側視点の評価値を返す。stats[0] に探索ノード数を加算。"""
    stats[0] += 1
    moves = legal_moves(P, O)
    if moves == 0:
        if legal_moves(O, P) == 0:
            return final_score(P, O) * TERMINAL_SCALE
        return -_negamax(O, P, depth, -beta, -alpha, stats)
    if depth <= 0:
        return evaluate(P, O)

    best = -INF
    if depth >= ORDER_MIN_DEPTH:
        order = np.empty(64, dtype=np.int64)
        n = _ordered_moves(P, O, moves, order)
        for i in range(n):
            nP, nO = do_move(P, O, order[i])
            v = -_negamax(nP, nO, depth - 1, -beta, -alpha, stats)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
    else:
        while moves:
            sq = lsb_index(moves)
            moves &= moves - U64(1)
            nP, nO = do_move(P, O, sq)
            v = -_negamax(nP, nO, depth - 1, -beta, -alpha, stats)
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
    return best


# 明示シグネチャ: Python の int（2^63 以上を含む）をそのまま渡せるようにする
@njit(UniTuple(int64, 3)(uint64, uint64, int64), cache=False)
def search_root(P, O, depth):
    """最善手と評価値・探索ノード数を返す: (move, score, nodes)。打てなければ PASS。"""
    stats = np.zeros(1, dtype=np.int64)
    moves = legal_moves(P, O)
    if moves == 0:
        if legal_moves(O, P) == 0:
            return PASS, final_score(P, O) * TERMINAL_SCALE, 1
        return PASS, -_negamax(O, P, depth, -INF, INF, stats), stats[0]
    order = np.empty(64, dtype=np.int64)
    n = _ordered_moves(P, O, moves, order)
    alpha = -INF
    best_move = order[0]
    for i in range(n):
        nP, nO = do_move(P, O, order[i])
        v = -_negamax(nP, nO, depth - 1, -INF, -alpha, stats)
        if v > alpha:
            alpha = v
            best_move = order[i]
    return best_move, alpha, stats[0]
