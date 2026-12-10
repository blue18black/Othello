"""AI プレイヤーの共通インターフェースと、文字列指定からの生成。

プレイヤー指定の例（arena.py などで使う）:
  random        ランダム
  ab:4          αβ探索 深さ4（alphabeta:4 も可）
  az:<モデルのパス>@400   学習済みモデル + MCTS（400 シミュレーション、省略時 200）
"""
from __future__ import annotations

import random
from typing import Callable

from .bitboard import PASS
from .board import Board


class Player:
    """すべての AI の基底クラス。"""

    name = "player"

    def reset(self, seed: int | None = None) -> None:
        """対局開始時に呼ばれる（乱数の種の設定など）。"""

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
    """評価関数＋αβ探索。last_score / last_nodes に直前の探索結果を残す。"""

    def __init__(self, depth: int = 4):
        from . import search  # numba のコンパイルを必要になるまで遅らせる

        self._search = search
        self.depth = depth
        self.name = f"ab{depth}"
        self.last_score = 0
        self.last_nodes = 0

    def select_move(self, board):
        if board.legal_mask() == 0:
            return PASS
        move, score, nodes = self._search.search_root(board.P, board.O, self.depth)
        self.last_score, self.last_nodes = int(score), int(nodes)
        return int(move)


# ---------------------------------------------------------------- 文字列指定 → プレイヤー
_FACTORIES: dict[str, Callable[[str], Player]] = {}


def register_player(prefix: str, factory: Callable[[str], Player]) -> None:
    """'prefix:引数' 形式のプレイヤーを登録する（factory は引数文字列を受け取る）。"""
    _FACTORIES[prefix] = factory


register_player("random", lambda arg: RandomPlayer(int(arg) if arg else None))
register_player("ab", lambda arg: AlphaBetaPlayer(int(arg or 4)))
register_player("alphabeta", lambda arg: AlphaBetaPlayer(int(arg or 4)))


def _make_az(arg: str) -> Player:
    from .az.player import from_spec  # PyTorch の読み込みを必要になるまで遅らせる

    return from_spec(arg)


register_player("az", _make_az)


def make_player(spec: str) -> Player:
    """'ab:6' のような指定文字列からプレイヤーを生成する。"""
    prefix, _, arg = spec.partition(":")
    if prefix not in _FACTORIES:
        raise ValueError(f"unknown player '{spec}'. 使えるもの: {sorted(_FACTORIES)}")
    return _FACTORIES[prefix](arg)
