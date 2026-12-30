"""ブラウザ対戦画面のサーバー（Flask）。

サーバーは対局の状態を持たない。ブラウザが初手からの手順 moves（パス=64 込み）を毎回送り、
サーバーはそれを再生して局面を返す。「待った」はブラウザ側で moves を短くするだけで済む。

AI の計算（GPU・numba）はすべて 1 本のスレッドで順番に行う。
"""
from __future__ import annotations

import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from flask import Flask, abort, jsonify, request, send_file

from .az.mcts import search
from .board import BLACK, PASS, Board, sq_to_str
from .endgame import solve
from .players import AlphaBetaPlayer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX_HTML = os.path.join(ROOT, "local", "index.html")

EVAL_SIMS = 200  # 形勢グラフ用の探索回数
HINT_SIMS = 800  # ヒント用の探索回数
EXACT_EMPTIES = 14  # 形勢・ヒントを完全読みに切り替える残りマス数
OPENING_PLIES = 6  # 最強以外は、この手数まで手をばらつかせる（毎回同じ棋譜になるのを防ぐ）


@dataclass(frozen=True)
class Level:
    name: str
    note: str
    depth: int = 0  # >0 なら αβ（この深さ）
    random_rate: float = 0.0  # この確率でランダムに打つ
    sims: int = 0  # MCTS のシミュレーション回数
    endgame: int = 0  # 完全読みに切り替える残りマス数
    vary: bool = True  # 序盤の手をばらつかせる


LEVELS = {
    "1": Level("入門", "ときどきでたらめに打つ", depth=1, random_rate=0.3),
    "2": Level("初級", "3手先まで読む", depth=3),
    "3": Level("中級", "1手20通り読む", sims=20),
    "4": Level("上級", "1手100通り読む＋終盤10マス読み切り", sims=100, endgame=10),
    "5": Level("最強", "1手4000通り読む＋終盤18マス読み切り", sims=4000, endgame=18, vary=False),
}


class BadMoves(ValueError):
    """手順が不正（範囲外・合法でない手など）。"""


def replay(moves) -> tuple[Board, list[int]]:
    """手順を再生する。次の手番が打てなければパスも補う。戻り値: (局面, 補完後の手順)。"""
    if not isinstance(moves, list) or len(moves) > 128:
        raise BadMoves("moves が不正です")
    b, out = Board(), []
    for m in moves:
        if type(m) is not int or not b.is_legal(m):
            raise BadMoves(f"打てない手です: {m!r}")
        b = b.play(m)
        out.append(m)
    if b.must_pass():
        b = b.play(PASS)
        out.append(PASS)
    return b, out


def state_of(b: Board, moves: list[int]) -> dict:
    """画面に表示する内容。"""
    black, white = b.count()
    over = b.is_game_over()
    return {
        "moves": moves,
        "board": b.to_string()[:64],  # X=黒 O=白 -=空き
        "turn": "black" if b.color == BLACK else "white",
        "legal": [] if over else [m for m in b.legal_moves() if m != PASS],
        "black": black,
        "white": white,
        "over": over,
        "score": b.score_black() if over else None,  # 黒から見た石差（空きマスは勝者に加算）
    }


class Engine:
    """学習済みモデルを使った着手・形勢判断・ヒント。呼び出しは Engine.run 経由で 1 スレッドに集める。"""

    def __init__(self, model_path: str, device: str = "auto", evaluator=None):
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="engine")
        self._evaluator = evaluator
        self._model_path, self._device = model_path, device
        self.rng = random.Random()
        self.ready = threading.Event()
        self._warm = self._pool.submit(self._load)

    def run(self, fn, *args):
        self._warm.result()  # 読み込みに失敗していたらここで例外になる
        return self._pool.submit(fn, *args).result()

    def _load(self):
        """モデルの読み込みと、初回だけ時間のかかる処理（numba のコンパイルなど）を済ませておく。"""
        if self._evaluator is None:
            from .az.network import Evaluator, load_model, resolve_device

            self._evaluator = Evaluator(load_model(self._model_path, resolve_device(self._device)))
        b = Board()
        search(self._evaluator, b.P, b.O, 16)
        AlphaBetaPlayer(1).select_move(b)
        while b.empties() > 10 and not b.is_game_over():
            b = b.play(b.legal_moves()[0])
        if not b.is_game_over():
            solve(b.P, b.O)
        self.ready.set()

    # ---- 以下は engine スレッドで動く
    def move(self, b: Board, ply: int, lv: Level) -> int:
        """レベル lv の AI の手。"""
        legal = b.legal_moves()
        if len(legal) == 1:
            return legal[0]
        if lv.vary and ply < OPENING_PLIES:
            return search(self._evaluator, b.P, b.O, 50).choose_move(1.0)
        if self.rng.random() < lv.random_rate:
            return self.rng.choice(legal)
        if lv.depth:
            return AlphaBetaPlayer(lv.depth).select_move(b)
        if b.empties() <= lv.endgame:
            return int(solve(b.P, b.O)[0])
        return search(self._evaluator, b.P, b.O, lv.sims).choose_move()

    def evaluate(self, b: Board) -> dict:
        """形勢: black = 黒の勝率（0〜1）、exact = 両者最善のときの黒から見た石差（終盤のみ）。"""
        sign = 1 if b.color == BLACK else -1
        if b.is_game_over():
            s = b.score_black()
        elif b.empties() <= EXACT_EMPTIES:
            s = sign * int(solve(b.P, b.O)[1])
        else:
            v = sign * search(self._evaluator, b.P, b.O, EVAL_SIMS).root_value()
            return {"black": round((v + 1) / 2, 4), "exact": None}
        return {"black": 1.0 if s > 0 else 0.0 if s < 0 else 0.5, "exact": s}

    def hint(self, b: Board) -> list[dict]:
        """合法手ごとの評価（手番側から見た勝率。終盤は石差）。良い順。"""
        out = []
        if b.empties() <= EXACT_EMPTIES:
            for m in b.legal_moves():
                c = b.play(m)
                s = c.score_black() if c.is_game_over() else None
                if s is None:
                    s = int(solve(c.P, c.O)[1]) * (1 if c.color == BLACK else -1)
                out.append({"move": m, "score": s if b.color == BLACK else -s, "win": None})
            best = max(h["score"] for h in out)
            for h in out:
                h["best"] = h["score"] == best
            return sorted(out, key=lambda h: -h["score"])
        r = search(self._evaluator, b.P, b.O, HINT_SIMS).root
        for k in np.argsort(-r.N, kind="stable"):
            # ほとんど読まれなかった手の勝率は当てにならないので、値を出さない
            win = round((float(r.W[k] / r.N[k]) + 1) / 2, 4) if r.N[k] >= 8 else None
            out.append({"move": int(r.moves[k]), "score": None, "win": win, "best": len(out) == 0})
        return out


def create_app(engine: Engine) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    @app.before_request
    def _local_only():
        # 他サイトのページから（DNS リバインディングなどで）呼ばれないよう、宛先をこの PC に限る
        if request.host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost"):
            abort(403)

    @app.errorhandler(BadMoves)
    def _bad(e):
        return jsonify(error=str(e)), 400

    def body() -> dict:
        d = request.get_json()  # JSON 以外は 415 / 400
        if not isinstance(d, dict):
            raise BadMoves("リクエストが不正です")
        return d

    @app.get("/")
    def index():
        return send_file(INDEX_HTML, max_age=0)

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    @app.get("/api/config")
    def config():
        return jsonify(levels=[{"id": k, "name": v.name, "note": v.note} for k, v in LEVELS.items()])

    @app.post("/api/state")
    def state():
        """手順を再生した局面（人間が打った直後に呼ばれる。すぐ返す）。"""
        return jsonify(state_of(*replay(body().get("moves"))))

    @app.post("/api/eval")
    def evaluate():
        b, _ = replay(body().get("moves"))
        return jsonify(engine.run(engine.evaluate, b))

    @app.post("/api/ai")
    def ai():
        d = body()
        b, moves = replay(d.get("moves"))
        lv = LEVELS.get(str(d.get("level")))
        if lv is None:
            raise BadMoves("level が不正です")
        if b.is_game_over():
            raise BadMoves("対局は終わっています")
        m = int(engine.run(engine.move, b, len(moves), lv))
        return jsonify(move=m, name=sq_to_str(m), **state_of(*replay(moves + [m])))

    @app.post("/api/hint")
    def hint():
        b, _ = replay(body().get("moves"))
        return jsonify(hints=[] if b.is_game_over() else engine.run(engine.hint, b))

    return app
