"""NN 入力プレーンの作成と、8 通りの対称変換によるデータ拡張（numba）。

入力プレーン（すべて手番視点, 8x8）:
  0: 自分の石  1: 相手の石  2: 自分の合法手  3: 相手の合法手  4: 全マス 1（盤端をネットに伝える）
方策は 65 次元（0..63 のマス + 64 = パス）。
"""
import numpy as np
from numba import njit

from ..bitboard import PASS, U64, legal_moves, transform, transform_square

N_PLANES = 5
N_ACTIONS = 65

# SYM_PERM[k, a] = 対称変換 k を適用したとき行動 a が移る先（パスは 64 のまま）
SYM_PERM = np.array([[transform_square(a, k) for a in range(N_ACTIONS)] for k in range(8)], dtype=np.int64)


@njit(cache=True)
def encode_batch(Ps, Os, syms, out):
    """(P, O) の配列を対称変換 syms[i] を掛けたうえで out[B, 5, 8, 8] に書き込む。"""
    for i in range(Ps.shape[0]):
        P = transform(Ps[i], syms[i])
        O = transform(Os[i], syms[i])
        lp = legal_moves(P, O)
        lo = legal_moves(O, P)
        for sq in range(64):
            r = sq >> 3
            c = sq & 7
            s = U64(sq)
            out[i, 0, r, c] = np.float32((P >> s) & U64(1))
            out[i, 1, r, c] = np.float32((O >> s) & U64(1))
            out[i, 2, r, c] = np.float32((lp >> s) & U64(1))
            out[i, 3, r, c] = np.float32((lo >> s) & U64(1))
            out[i, 4, r, c] = 1.0


@njit(cache=True)
def legal_mask_batch(Ps, Os, out):
    """合法手マスク out[B, 65]（打てる手が無ければパスのみ合法）。"""
    for i in range(Ps.shape[0]):
        m = legal_moves(Ps[i], Os[i])
        for sq in range(64):
            out[i, sq] = (m >> U64(sq)) & U64(1) != 0
        out[i, PASS] = m == 0


def encode(Ps, Os, syms=None):
    """便利関数: numpy 配列を受け取り (planes[B,5,8,8], legal_mask[B,65]) を返す。"""
    Ps = np.asarray(Ps, dtype=np.uint64)
    Os = np.asarray(Os, dtype=np.uint64)
    if syms is None:
        syms = np.zeros(len(Ps), dtype=np.int64)
    planes = np.empty((len(Ps), N_PLANES, 8, 8), dtype=np.float32)
    encode_batch(Ps, Os, np.asarray(syms, dtype=np.int64), planes)
    mask = np.empty((len(Ps), N_ACTIONS), dtype=np.bool_)
    legal_mask_batch(Ps, Os, mask)
    return planes, mask


def transform_policy(pi, syms):
    """方策ターゲット pi[B, 65] を対称変換: 戻り値[i, SYM_PERM[k, a]] = pi[i, a]。"""
    out = np.zeros_like(pi)
    np.put_along_axis(out, SYM_PERM[syms], pi, axis=1)
    return out
