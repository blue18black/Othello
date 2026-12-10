"""終盤完全読みと Edax 連携（偽エンジンを使用）のテスト。"""
import os
import random
import sys

import pytest

from othello import PASS, Board, str_to_sq
from othello import bitboard as bb
from othello.az.games import MCTSAgent, run_games
from othello.az.network import UniformEvaluator
from othello.edax import EdaxError, EdaxPlayer, GtpEngine, find_edax
from othello.endgame import solve
from othello.evaluate import TERMINAL_SCALE
from othello.match import play_game, random_openings
from othello.players import AlphaBetaPlayer, RandomPlayer, make_player, parse_options
from othello.search import search_root

FAKE = [sys.executable, os.path.join(os.path.dirname(__file__), "fake_edax.py")]


def random_position(rng, plies):
    b = Board()
    for _ in range(plies):
        if b.is_game_over():
            break
        b = b.play(rng.choice(b.legal_moves()))
    return b


# ---------------------------------------------------------------- 完全読み
def test_solve_matches_full_alphabeta():
    """別実装（search.py の αβ を終局まで読ませたもの）と石差が一致し、返す手でその石差を実現できる。"""
    rng = random.Random(2)
    n = 0
    while n < 100:
        b = random_position(rng, rng.randint(50, 59))
        if b.legal_mask() == 0:
            continue
        move, score, _ = solve(b.P, b.O)
        assert search_root(b.P, b.O, 30)[1] == score * TERMINAL_SCALE
        assert b.is_legal(move)
        assert -solve(*bb.do_move(b.P, b.O, move))[1] == score
        n += 1


def test_solve_ffo40():
    """FFO ベンチマーク #40（残り 20 マス、黒番 a2 で +38 が正解）。"""
    b = Board.from_string("O--OOOOX-OOOOOOXOOXXOOOXOOXOOOXXOOOOOOXX---OOOOX----O--X-------- X")
    move, score, _ = solve(b.P, b.O)
    assert (move, score) == (str_to_sq("a2"), 38)


def test_solve_pass_and_game_over():
    b = Board.from_string("X" + "-" * 63 + " O")
    assert solve(b.P, b.O)[:2] == (PASS, -64)
    # 白番パス: 黒は b が打てる局面
    b = Board.from_string("X" * 56 + "XXXXXXO-" + " O")
    move, score, _ = solve(b.P, b.O)
    assert move == PASS and score == -64


def test_endgame_option_never_loses_a_won_game():
    """残り 12 マスで勝ちなら、ランダム相手にも αβ 相手にも必ず勝ち切る（石差も読みどおり以上）。"""
    for opp in (RandomPlayer(0), AlphaBetaPlayer(3)):
        for op in random_openings(10, 48, seed=1):
            b = Board()
            for m in op:
                b = b.play(m)
            if b.is_game_over() or b.empties() > 14:
                continue
            _, score, _ = solve(b.P, b.O)
            me = AlphaBetaPlayer(1, endgame_empties=14)
            r = play_game(me, opp, op) if b.color == 0 else play_game(opp, me, op)
            got = r.score_black if b.color == 0 else -r.score_black
            assert got >= score


def test_parse_options():
    assert parse_options("400,e14", 200) == (400, 14)
    assert parse_options("e12", 200) == (200, 12)
    assert parse_options("", 200) == (200, 0)
    assert make_player("ab:6,e14").endgame_empties == 14


def test_mcts_agent_with_endgame():
    agent = MCTSAgent("m", simulations=8, endgame_empties=14)
    res = run_games(lambda i: (agent, RandomPlayer(i), (), i), 4, {"m": UniformEvaluator()}, seed=0)
    assert len(res) == 4


# ---------------------------------------------------------------- Edax 連携
@pytest.fixture
def edax():
    p = EdaxPlayer(command=FAKE, timeout=20)
    yield p
    p.close()


def test_edax_full_games(edax):
    """序盤つき・先後入替・パスありで最後まで同期が崩れない（崩れれば EdaxError になる）。"""
    passes = 0
    for i, op in enumerate(random_openings(15, 4, seed=0)):
        opp = RandomPlayer(i)
        for r in (play_game(edax, opp, op), play_game(opp, edax, op)):
            passes += r.moves.count(PASS)
    assert passes > 5  # パスを含む対局を実際に検証できていること


def test_edax_in_batched_games(edax):
    """複数局を同時進行する run_games で、1 つの Edax を共有しても混線しない。"""
    agent = MCTSAgent("m", simulations=8)
    res = run_games(lambda i: (agent, edax, (), i) if i % 2 else (edax, agent, (), i), 6,
                    {"m": UniformEvaluator()}, concurrent=6, seed=0)
    assert len(res) == 6


def test_edax_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("EDAX_PATH", str(tmp_path / "none.exe"))
    with pytest.raises(EdaxError):
        find_edax()
    e = GtpEngine([sys.executable, "-c", "pass"], timeout=10)  # すぐ終了するエンジン
    with pytest.raises(EdaxError):
        e.send("protocol_version")
    e = GtpEngine([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.5)  # 無応答
    with pytest.raises(EdaxError):
        e.send("protocol_version")
    assert e.proc.wait(timeout=5) is not None
