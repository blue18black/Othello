"""AI プレイヤーの共通インターフェースと、文字列指定からの生成。

プレイヤー指定の例（arena.py などで使う）:
  random        ランダム
  ab:4          αβ探索 深さ4（alphabeta:4 も可）
  ab:4,e14      同上 + 残り 14 マスから完全読み
  az:<モデルのパス>@400       学習済みモデル + MCTS（400 シミュレーション、省略時 200）
  az:<モデルのパス>@400,e14   同上 + 残り 14 マスから完全読み
  edax:5        外部エンジン Edax のレベル 5（準備は othello/edax.py を参照）
"""
from __future__ import annotations

import random
from typing import Callable

from .bitboard import PASS
from .board import Board


class Player:
    """すべての AI の基底クラス。"""

    name = "player"
    needs_history = False  # True なら select_move の前に set_history が呼ばれる

    def reset(self, seed: int | None = None) -> None:
        """対局開始時に呼ばれる（乱数の種の設定など）。"""

    def set_history(self, moves: list[int]) -> None:
        """初手からの手順（パス込み）を受け取る。局面だけでは同期できない外部エンジン用。"""

    def select_move(self, board: Board) -> int:
        """合法手（0..63 または PASS）を返す。終局局面では呼ばれない。"""
        raise NotImplementedError


class RandomPlayer(Player):
    """合法手から一様ランダムに選ぶ。"""

    def __init__(self, seed: int | None = None):
        self.name = "random"
        self.rng = random.Random(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def select_move(self, board):
        return self.rng.choice(board.legal_moves())


class AlphaBetaPlayer(Player):
    """評価関数＋αβ探索。last_score / last_nodes に直前の探索結果を残す。

    endgame_empties > 0 なら、残りマス数がそれ以下になったら完全読みに切り替える。
    """

    def __init__(self, depth: int = 4, endgame_empties: int = 0):
        from . import search  # numba のコンパイルを必要になるまで遅らせる

        self._search = search
        self.depth = depth
        self.endgame_empties = endgame_empties
        self.name = f"ab{depth}"
        self.last_score = 0
        self.last_nodes = 0

    def select_move(self, board):
        if board.legal_mask() == 0:
            return PASS
        if board.empties() <= self.endgame_empties:
            from . import endgame

            move, score, nodes = endgame.solve(board.P, board.O)
            self.last_score, self.last_nodes = score * self._search.TERMINAL_SCALE, nodes
            return int(move)
        move, score, nodes = self._search.search_root(board.P, board.O, self.depth)
        self.last_score, self.last_nodes = int(score), int(nodes)
        return int(move)


# ---------------------------------------------------------------- 文字列指定 → プレイヤー
_FACTORIES: dict[str, Callable[[str], Player]] = {}


def register_player(prefix: str, factory: Callable[[str], Player]) -> None:
    """'prefix:引数' 形式のプレイヤーを登録する（factory は引数文字列を受け取る）。"""
    _FACTORIES[prefix] = factory


def parse_options(arg: str, default: int) -> tuple[int, int]:
    """'400,e14' -> (400, 14)。e は完全読みに切り替える残りマス数（省略時 0 = 使わない）。"""
    value, endgame = default, 0
    for part in filter(None, arg.split(",")):
        if part[0] == "e":
            endgame = int(part[1:])
        else:
            value = int(part)
    return value, endgame


register_player("random", lambda arg: RandomPlayer(int(arg) if arg else None))
register_player("ab", lambda arg: AlphaBetaPlayer(*parse_options(arg, 4)))
register_player("alphabeta", lambda arg: AlphaBetaPlayer(*parse_options(arg, 4)))


def _make_az(arg: str) -> Player:
    from .az.player import from_spec  # PyTorch の読み込みを必要になるまで遅らせる

    return from_spec(arg)


def _make_edax(arg: str) -> Player:
    from .edax import from_spec

    return from_spec(arg)


register_player("az", _make_az)
register_player("edax", _make_edax)


def make_player(spec: str) -> Player:
    """'ab:6' のような指定文字列からプレイヤーを生成する。"""
    prefix, _, arg = spec.partition(":")
    if prefix not in _FACTORIES:
        raise ValueError(f"unknown player '{spec}'. 使えるもの: {sorted(_FACTORIES)}")
    return _FACTORIES[prefix](arg)
