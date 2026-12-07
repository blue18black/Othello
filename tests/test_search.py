"""評価関数・αβ探索・対戦機能のテスト。"""
import random

import pytest

from othello import PASS, Board
from othello import bitboard as bb
from othello.evaluate import TERMINAL_SCALE, evaluate, stable_discs
from othello.match import play_game, random_openings, run_match
from othello.players import AlphaBetaPlayer, RandomPlayer, make_player
from othello.search import search_root


def random_position(rng, plies):
    b = Board()
    for _ in range(plies):
        if b.is_game_over():
            break
        b = b.play(rng.choice(b.legal_moves()))
    return b


def minimax(P, O, depth):
    """枝刈りなしの negamax（search と同じ評価・パス規則）。"""
    moves = bb.legal_moves(P, O)
    if moves == 0:
        if bb.legal_moves(O, P) == 0:
            return bb.final_score(P, O) * TERMINAL_SCALE
        return -minimax(O, P, depth)
    if depth == 0:
        return evaluate(P, O)
    return max(-minimax(*bb.do_move(P, O, sq), depth - 1) for sq in bb.bits_to_list(moves))


def exact_score(P, O):
    """全探索による終局石差（手番側視点）。"""
    moves = bb.legal_moves(P, O)
    if moves == 0:
        if bb.legal_moves(O, P) == 0:
            return bb.final_score(P, O)
        return -exact_score(O, P)
    return max(-exact_score(*bb.do_move(P, O, sq)) for sq in bb.bits_to_list(moves))


# ---------------------------------------------------------------- 評価関数
def test_initial_eval_is_zero():
    b = Board()
    assert evaluate(b.P, b.O) == 0
    assert stable_discs(b.P, b.O) == 0


def test_stable_edge_from_corner():
    # 黒 a1,b1,c1 / 白 d1（e1 が空なので白 d1 は返され得る）
    b = Board.from_string("XXXO----" + "X-------" + "-" * 48 + " X")
    assert set(bb.bits_to_list(stable_discs(b.P, b.O))) == {0, 1, 2, 8}
    assert stable_discs(b.O, b.P) == 0


def test_stable_discs_are_never_flipped():
    """確定石と判定した石は、その後のどんな展開でも色が変わらない（健全性）。"""
    rng = random.Random(3)
    for _ in range(200):
        b = Board()
        history = []
        while not b.is_game_over():
            history.append((b.black, b.white, stable_discs(b.black, b.white), stable_discs(b.white, b.black)))
            b = b.play(rng.choice(b.legal_moves()))
        for _, _, sb, sw in history:
            assert sb & b.black == sb
            assert sw & b.white == sw


def test_eval_is_bounded():
    rng = random.Random(5)
    for _ in range(300):
        b = random_position(rng, rng.randint(0, 59))
        assert abs(evaluate(b.P, b.O)) < TERMINAL_SCALE


# ---------------------------------------------------------------- 探索
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_alphabeta_equals_minimax(depth):
    rng = random.Random(depth)
    for _ in range(25):
        b = random_position(rng, rng.randint(0, 50))
        if b.is_game_over():
            continue
        _, score, _ = search_root(b.P, b.O, depth)
        assert score == minimax(b.P, b.O, depth)


def test_endgame_exact():
    """残り数マスで深さ十分なら、評価値は正確な終局石差と一致する。"""
    rng = random.Random(11)
    checked = 0
    while checked < 30:
        b = random_position(rng, rng.randint(52, 58))  # 残り 2〜8 マス程度
        if b.is_game_over() or b.empties() > 8:
            continue
        move, score, _ = search_root(b.P, b.O, 20)
        assert score == exact_score(b.P, b.O) * TERMINAL_SCALE
        assert b.is_legal(move)
        checked += 1


def test_pass_position():
    b = Board.from_string("XO" + "-" * 62 + " O")
    move, _, _ = search_root(b.P, b.O, 4)
    assert move == PASS
    assert AlphaBetaPlayer(4).select_move(b) == PASS


# ---------------------------------------------------------------- 対戦
def test_alphabeta_beats_random():
    res = run_match("ab:2", "random", n_games=20, workers=1, progress=False)
    assert res.games == 20
    assert res.score_rate >= 0.9


def test_play_game_and_openings():
    ops = random_openings(10, 4, seed=0)
    assert len(set(ops)) == 10 and all(len(o) == 4 for o in ops)
    r = play_game(RandomPlayer(1), RandomPlayer(2), ops[0], seed=0)
    assert r.moves[:4] == list(ops[0])
    assert -64 <= r.score_black <= 64


def test_make_player():
    assert make_player("ab:3").depth == 3
    assert make_player("random").name == "random"
    with pytest.raises(ValueError):
        make_player("unknown")
