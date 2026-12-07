"""盤面エンジンの単体テスト。

素朴な 2 次元配列実装（参照実装）とビットボード実装をランダム対局で突き合わせるほか、
perft の既知値・既知局面・対称変換を検証する。
"""
import random

import pytest

from othello import BLACK, PASS, WHITE, Board, sq_to_str, str_to_sq
from othello import bitboard as bb

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------- 参照実装（遅いが自明に正しい）
def ref_flips(me: set, opp: set, sq: int) -> set:
    """sq に打ったとき返る石の集合。"""
    if sq in me or sq in opp:
        return set()
    r0, c0 = divmod(sq, 8)
    out = set()
    for dr, dc in DIRS:
        r, c, line = r0 + dr, c0 + dc, []
        while 0 <= r < 8 and 0 <= c < 8 and r * 8 + c in opp:
            line.append(r * 8 + c)
            r, c = r + dr, c + dc
        if line and 0 <= r < 8 and 0 <= c < 8 and r * 8 + c in me:
            out.update(line)
    return out


def ref_legal(me: set, opp: set) -> set:
    return {sq for sq in range(64) if ref_flips(me, opp, sq)}


def to_set(x: int) -> set:
    return set(bb.bits_to_list(x))


# ---------------------------------------------------------------- 初期局面
def test_initial_position():
    b = Board()
    assert b.count() == (2, 2)
    assert b.color == BLACK
    assert sorted(sq_to_str(m) for m in b.legal_moves()) == ["c4", "d3", "e6", "f5"]
    assert not b.is_game_over()
    assert b.empties() == 60


def test_first_move_flips():
    b = Board().play(str_to_sq("f5"))
    assert b.count() == (4, 1)
    assert b.color == WHITE
    # 白の応手は d6, f4, f6 の 3 通り
    assert sorted(sq_to_str(m) for m in b.legal_moves()) == ["d6", "f4", "f6"]


# ---------------------------------------------------------------- perft（既知値）
@pytest.mark.parametrize(
    "depth,expected",
    [(1, 4), (2, 12), (3, 56), (4, 244), (5, 1396), (6, 8200), (7, 55092), (8, 390216), (9, 3005288)],
)
def test_perft(depth, expected):
    b = Board()
    assert bb.perft(b.P, b.O, depth, False) == expected


# ---------------------------------------------------------------- 参照実装との突き合わせ
def test_random_games_match_reference():
    rng = random.Random(12345)
    for _ in range(300):
        b = Board()
        black, white = to_set(b.black), to_set(b.white)
        while not b.is_game_over():
            me, opp = (black, white) if b.color == BLACK else (white, black)
            legal = ref_legal(me, opp)
            assert to_set(b.legal_mask()) == legal
            if not legal:
                assert b.legal_moves() == [PASS]
                b = b.play(PASS)
                continue
            sq = rng.choice(sorted(legal))
            assert to_set(bb.flips(b.P, b.O, sq)) == ref_flips(me, opp, sq)
            f = ref_flips(me, opp, sq)
            me |= f | {sq}
            opp -= f
            b = b.play(sq)
            assert to_set(b.black) == black and to_set(b.white) == white
        # 終局: 双方打てない
        assert not ref_legal(black, white) and not ref_legal(white, black)
        nb, nw = len(black), len(white)
        assert b.count() == (nb, nw)
        e = 64 - nb - nw
        expected = nb - nw + (e if nb > nw else -e if nb < nw else 0)
        assert b.score_black() == expected


# ---------------------------------------------------------------- 既知局面
def test_edge_no_wraparound():
    """h列から次の段の a列へ回り込んで合法手と判定しないこと。"""
    # 黒: h1, 白: a2 → 黒が b2 に打てるように見えるが、実際は回り込みなので不正
    b = Board.from_string("-------X" + "O-------" + "-" * 48 + " X")
    assert b.legal_mask() == 0


def test_multi_direction_flip():
    """複数方向を同時に返す局面。"""
    s = (
        "--------"  # 1段目
        "-X-X----"  # 2段目: 黒 b2, d2
        "--OO----"  # 3段目: 白 c3, d3
        "-XO-O---"  # 4段目: 黒 b4, 白 c4, (d4 空), 白 e4
        + "-" * 32
    )
    # 黒番 d4: 左(c4)・上(d3)・左上(c3) が返る。右の e4 は先に黒が無いので返らない
    b = Board.from_string(s + " X")
    d4 = str_to_sq("d4")
    assert to_set(bb.flips(b.P, b.O, d4)) == {str_to_sq(m) for m in ["c4", "d3", "c3"]}
    nb = b.play(d4)
    assert nb.count() == (7, 1)


def test_pass_and_game_over():
    # 黒しかいない盤面 → 双方打てず終局、空き 63 は黒に加算
    b = Board.from_string("X" + "-" * 63 + " O")
    assert b.is_game_over()
    assert b.legal_moves() == []
    assert b.score_black() == 64
    assert b.winner() == BLACK

    # 白番で打てないが黒は打てる → パスのみ
    b = Board.from_string("XO" + "-" * 62 + " O")
    assert b.legal_moves() == [PASS]
    assert b.must_pass()
    nb = b.play(PASS)
    assert nb.color == BLACK and nb.legal_moves() == [str_to_sq("c1")]
    with pytest.raises(ValueError):
        Board().play(PASS)


def test_string_roundtrip():
    b = Board()
    for sq in [str_to_sq(m) for m in ["f5", "d6", "c3", "d3", "c4"]]:
        b = b.play(sq)
    assert Board.from_string(b.to_string()) == b


# ---------------------------------------------------------------- 対称変換
def test_symmetry_square_consistency():
    for k in range(8):
        img = {bb.transform_square(sq, k) for sq in range(64)}
        assert img == set(range(64))  # 全単射
        for sq in range(64):
            assert bb.transform(1 << sq, k) == 1 << bb.transform_square(sq, k)


def test_symmetry_preserves_legality():
    rng = random.Random(7)
    for _ in range(50):
        b = Board()
        for _ in range(rng.randint(0, 40)):
            if b.is_game_over():
                break
            b = b.play(rng.choice(b.legal_moves()))
        for k in range(8):
            P, O = bb.transform(b.P, k), bb.transform(b.O, k)
            assert bb.legal_moves(P, O) == bb.transform(b.legal_mask(), k)


def test_notation():
    assert str_to_sq("a1") == 0 and str_to_sq("H8") == 63 and str_to_sq("d3") == 19
    assert all(str_to_sq(sq_to_str(i)) == i for i in range(65))
