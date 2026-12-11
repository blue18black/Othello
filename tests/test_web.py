"""ブラウザ対戦サーバーのテスト（NN の代わりに一様な評価器を使うので GPU 不要）。"""
import random

import pytest

from othello import PASS, Board, str_to_sq
from othello.az.network import UniformEvaluator
from othello.web import LEVELS, Engine, create_app


@pytest.fixture(scope="module")
def client():
    return create_app(Engine("", evaluator=UniformEvaluator())).test_client()


def post(client, path, **body):
    return client.post(path, json=body)


def moves_until(pred, seed_limit=500):
    """条件 pred(board) を満たす局面までのランダムな手順を探す。"""
    for seed in range(seed_limit):
        rng, b, moves = random.Random(seed), Board(), []
        while True:
            if pred(b):
                return moves, b
            legal = b.legal_moves()
            if not legal:
                break
            moves.append(rng.choice(legal))
            b = b.play(moves[-1])
    raise AssertionError("見つからなかった")


def test_index_and_config(client):
    assert "オセロ" in client.get("/").get_data(as_text=True)
    assert [lv["id"] for lv in client.get("/api/config").json["levels"]] == list(LEVELS)


def test_state(client):
    s = post(client, "/api/state", moves=[]).json
    assert s["turn"] == "black" and len(s["legal"]) == 4 and (s["black"], s["white"]) == (2, 2)
    s = post(client, "/api/state", moves=[str_to_sq("f5")]).json
    assert s["turn"] == "white" and s["board"][str_to_sq("f5")] == "X" and (s["black"], s["white"]) == (4, 1)


@pytest.mark.parametrize("moves", [[0], [-1], [64], [999], ["f5"], [True], [1.0], None, "f5", [37] * 200, [[37]]])
def test_bad_moves(client, moves):
    r = post(client, "/api/state", moves=moves)
    assert r.status_code == 400 and r.json["error"]


def test_bad_requests(client):
    assert post(client, "/api/ai", moves=[], level="9").status_code == 400
    assert post(client, "/api/ai", moves=[], level=["1"]).status_code == 400
    assert client.post("/api/ai", json=[1]).status_code == 400
    assert client.post("/api/ai", data="{}").status_code == 415
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403


def test_pass_is_filled_in(client):
    moves, b = moves_until(lambda b: b.must_pass())
    s = post(client, "/api/state", moves=moves).json
    assert s["moves"] == moves + [PASS] and s["legal"]
    assert s["turn"] == ("black" if len(s["moves"]) % 2 == 0 else "white")


def test_hint_and_eval_agree_in_endgame(client):
    moves, b = moves_until(lambda b: b.empties() == 8 and len(b.legal_moves()) >= 3 and not b.must_pass())
    hints = post(client, "/api/hint", moves=moves).json["hints"]
    assert {h["move"] for h in hints} == set(b.legal_moves())
    exact = post(client, "/api/eval", moves=moves).json["exact"]
    assert hints[0]["best"] and hints[0]["score"] == (exact if b.color == 0 else -exact)
    # 最善手を打っても結論は変わらない
    assert post(client, "/api/eval", moves=moves + [hints[0]["move"]]).json["exact"] == exact


def test_hint_midgame(client):
    hints = post(client, "/api/hint", moves=[]).json["hints"]
    assert len(hints) == 4 and [h["best"] for h in hints] == [True, False, False, False]
    assert all(0 <= h["win"] <= 1 for h in hints)


def test_game_over(client):
    moves, b = moves_until(lambda b: b.is_game_over())
    s = post(client, "/api/state", moves=moves).json
    assert s["over"] and s["legal"] == [] and s["score"] == b.score_black()
    assert post(client, "/api/ai", moves=moves, level="1").status_code == 400
    assert post(client, "/api/hint", moves=moves).json["hints"] == []
    assert post(client, "/api/eval", moves=moves).json["exact"] == b.score_black()


@pytest.mark.parametrize("level", ["1", "2", "3", "4"])
def test_full_game(client, level):
    """ランダムな人間（白）と AI（黒）が終局まで打てる。"""
    rng = random.Random(int(level))
    s = post(client, "/api/state", moves=[]).json
    while not s["over"]:
        if s["turn"] == "black":
            n = len(s["moves"])
            s = post(client, "/api/ai", moves=s["moves"], level=level).json
            assert s["moves"][n] == s["move"]
        else:
            s = post(client, "/api/state", moves=s["moves"] + [rng.choice(s["legal"])]).json
    assert s["score"] is not None
