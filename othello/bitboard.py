"""ビットボードによるオセロ盤面エンジンの中核（numba で JIT 高速化）。

盤面表現:
  - 64bit 符号なし整数 2 つ: P = 手番側の石, O = 相手の石（常に「手番視点」）
  - マス番号 sq = row * 8 + col   (a1=0, h1=7, a8=56, h8=63)
  - 着手は 0..63、パスは PASS(=64)

公開関数はすべて明示シグネチャ付きの njit なので、Python の int をそのまま渡せる。
戻り値の uint64 は Python の int として返る。
"""
import numpy as np
from numba import njit, uint64, int64, boolean
from numba.types import UniTuple

U64 = np.uint64
PASS = 64

# 端をまたぐ回り込みを防ぐためのマスク（相手石に掛ける）
MASK_H = U64(0x7E7E7E7E7E7E7E7E)  # 横方向: a列・h列を除外
MASK_V = U64(0x00FFFFFFFFFFFF00)  # 縦方向: 1段目・8段目を除外
MASK_D = U64(0x007E7E7E7E7E7E00)  # 斜め方向: 外周を除外

# 初期局面（黒番）: d5,e4 が黒 / d4,e5 が白
INIT_BLACK = (1 << 28) | (1 << 35)  # e4, d5
INIT_WHITE = (1 << 27) | (1 << 36)  # d4, e5

_PAIR = UniTuple(uint64, 2)


# ---------------------------------------------------------------- 基本ビット演算
@njit(int64(uint64), cache=True)
def popcount(x):
    """立っているビット数（SWAR 法）。"""
    x = x - ((x >> U64(1)) & U64(0x5555555555555555))
    x = (x & U64(0x3333333333333333)) + ((x >> U64(2)) & U64(0x3333333333333333))
    x = (x + (x >> U64(4))) & U64(0x0F0F0F0F0F0F0F0F)
    return int64((x * U64(0x0101010101010101)) >> U64(56))


@njit(int64(uint64), cache=True)
def lsb_index(x):
    """最下位ビットの位置（x != 0 前提）。"""
    return popcount((x & (~x + U64(1))) - U64(1))


# ---------------------------------------------------------------- 合法手生成
@njit(uint64(uint64, uint64, uint64), cache=True, inline="always")
def _moves_l(P, mo, s):
    """左シフト方向の合法手（P から相手石 mo を連続して辿った先）。"""
    t = mo & (P << s)
    t |= mo & (t << s)
    t |= mo & (t << s)
    t |= mo & (t << s)
    t |= mo & (t << s)
    t |= mo & (t << s)
    return t << s


@njit(uint64(uint64, uint64, uint64), cache=True, inline="always")
def _moves_r(P, mo, s):
    """右シフト方向の合法手。"""
    t = mo & (P >> s)
    t |= mo & (t >> s)
    t |= mo & (t >> s)
    t |= mo & (t >> s)
    t |= mo & (t >> s)
    t |= mo & (t >> s)
    return t >> s


@njit(uint64(uint64, uint64), cache=True)
def legal_moves(P, O):
    """手番側 P の合法手をビットマスクで返す。"""
    oh = O & MASK_H
    ov = O & MASK_V
    od = O & MASK_D
    m = _moves_l(P, oh, U64(1)) | _moves_r(P, oh, U64(1))
    m |= _moves_l(P, ov, U64(8)) | _moves_r(P, ov, U64(8))
    m |= _moves_l(P, od, U64(7)) | _moves_r(P, od, U64(7))
    m |= _moves_l(P, od, U64(9)) | _moves_r(P, od, U64(9))
    return m & ~(P | O)


# ---------------------------------------------------------------- 着手（反転計算）
@njit(uint64(uint64, uint64, uint64, uint64), cache=True, inline="always")
def _flip_l(P, mo, x, s):
    """x から左シフト方向に挟める相手石。"""
    t = U64(0)
    c = x << s
    while c & mo:
        t |= c
        c = c << s
    if c & P:
        return t
    return U64(0)


@njit(uint64(uint64, uint64, uint64, uint64), cache=True, inline="always")
def _flip_r(P, mo, x, s):
    """x から右シフト方向に挟める相手石。"""
    t = U64(0)
    c = x >> s
    while c & mo:
        t |= c
        c = c >> s
    if c & P:
        return t
    return U64(0)


@njit(uint64(uint64, uint64, int64), cache=True)
def flips(P, O, sq):
    """sq に打ったときに返る石のマスク（合法性はチェックしない）。"""
    x = U64(1) << U64(sq)
    oh = O & MASK_H
    ov = O & MASK_V
    od = O & MASK_D
    f = _flip_l(P, oh, x, U64(1)) | _flip_r(P, oh, x, U64(1))
    f |= _flip_l(P, ov, x, U64(8)) | _flip_r(P, ov, x, U64(8))
    f |= _flip_l(P, od, x, U64(7)) | _flip_r(P, od, x, U64(7))
    f |= _flip_l(P, od, x, U64(9)) | _flip_r(P, od, x, U64(9))
    return f


@njit(_PAIR(uint64, uint64, int64), cache=True)
def do_move(P, O, sq):
    """着手して「次の手番視点」の (P, O) を返す。sq == PASS ならパス。"""
    if sq == PASS:
        return O, P
    x = U64(1) << U64(sq)
    f = flips(P, O, sq)
    return O ^ f, P | x | f


@njit(boolean(uint64, uint64), cache=True)
def is_game_over(P, O):
    """双方とも打てなければ終局。"""
    return legal_moves(P, O) == 0 and legal_moves(O, P) == 0


@njit(int64(uint64, uint64), cache=True)
def final_score(P, O):
    """終局時の石差（手番側視点、空きマスは勝者に加算する世界ルール）。"""
    p = popcount(P)
    o = popcount(O)
    e = 64 - p - o
    if p > o:
        return p - o + e
    if p < o:
        return p - o - e
    return 0


# ---------------------------------------------------------------- 対称変換（データ拡張用）
@njit(uint64(uint64), cache=True)
def flip_vertical(x):
    """上下反転（row -> 7-row）。"""
    k1 = U64(0x00FF00FF00FF00FF)
    k2 = U64(0x0000FFFF0000FFFF)
    x = ((x >> U64(8)) & k1) | ((x & k1) << U64(8))
    x = ((x >> U64(16)) & k2) | ((x & k2) << U64(16))
    return (x >> U64(32)) | (x << U64(32))


@njit(uint64(uint64), cache=True)
def flip_horizontal(x):
    """左右反転（col -> 7-col）。"""
    k1 = U64(0x5555555555555555)
    k2 = U64(0x3333333333333333)
    k4 = U64(0x0F0F0F0F0F0F0F0F)
    x = ((x >> U64(1)) & k1) | ((x & k1) << U64(1))
    x = ((x >> U64(2)) & k2) | ((x & k2) << U64(2))
    return ((x >> U64(4)) & k4) | ((x & k4) << U64(4))


@njit(uint64(uint64), cache=True)
def transpose(x):
    """a1-h8 対角線での転置（(row, col) -> (col, row)）。"""
    k1 = U64(0x5500550055005500)
    k2 = U64(0x3333000033330000)
    k4 = U64(0x0F0F0F0F00000000)
    t = k4 & (x ^ (x << U64(28)))
    x ^= t ^ (t >> U64(28))
    t = k2 & (x ^ (x << U64(14)))
    x ^= t ^ (t >> U64(14))
    t = k1 & (x ^ (x << U64(7)))
    x ^= t ^ (t >> U64(7))
    return x


@njit(uint64(uint64, int64), cache=True)
def transform(x, k):
    """8 通りの対称変換 k=0..7（bit0: 左右反転, bit1: 上下反転, bit2: 転置 の順に適用）。"""
    if k & 1:
        x = flip_horizontal(x)
    if k & 2:
        x = flip_vertical(x)
    if k & 4:
        x = transpose(x)
    return x


@njit(int64(int64, int64), cache=True)
def transform_square(sq, k):
    """マス番号に transform と同じ対称変換を適用（PASS はそのまま）。"""
    if sq == PASS:
        return sq
    r = sq >> 3
    c = sq & 7
    if k & 1:
        c = 7 - c
    if k & 2:
        r = 7 - r
    if k & 4:
        r, c = c, r
    return r * 8 + c


# ---------------------------------------------------------------- 検証・ベンチ用
# 注意: numba は再帰関数を cache=True で読み込むとクラッシュするためキャッシュしない
@njit(int64(uint64, uint64, int64, boolean), cache=False)
def perft(P, O, depth, passed):
    """depth 手先までの葉ノード数（パスも 1 手と数え、終局は葉として数える）。"""
    if depth == 0:
        return 1
    moves = legal_moves(P, O)
    if moves == 0:
        if passed:
            return 1
        return perft(O, P, depth - 1, True)
    n = 0
    while moves:
        sq = lsb_index(moves)
        moves &= moves - U64(1)
        nP, nO = do_move(P, O, sq)
        n += perft(nP, nO, depth - 1, False)
    return n


@njit(cache=True)
def random_playouts(n_games, seed):
    """初期局面からランダムに n_games 局打ち切り、(黒勝, 白勝, 引分, 総手数) を返す。"""
    np.random.seed(seed)
    bw = 0
    ww = 0
    dr = 0
    plies = 0
    for _ in range(n_games):
        P = U64(INIT_BLACK)
        O = U64(INIT_WHITE)
        black_to_move = True
        while True:
            moves = legal_moves(P, O)
            if moves == 0:
                if legal_moves(O, P) == 0:
                    break
                P, O = O, P
                black_to_move = not black_to_move
                continue
            k = np.random.randint(popcount(moves))
            for _i in range(k):
                moves &= moves - U64(1)
            P, O = do_move(P, O, lsb_index(moves))
            black_to_move = not black_to_move
            plies += 1
        s = final_score(P, O)
        if not black_to_move:
            s = -s
        if s > 0:
            bw += 1
        elif s < 0:
            ww += 1
        else:
            dr += 1
    return bw, ww, dr, plies


def bits_to_list(x):
    """ビットマスク -> マス番号のリスト（Python 側の補助関数）。"""
    x = int(x)
    out = []
    while x:
        low = x & -x
        out.append(low.bit_length() - 1)
        x ^= low
    return out
