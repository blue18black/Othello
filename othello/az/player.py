"""学習済みモデル + MCTS の Player（arena.py などから 'az:<モデルのパス>@<シミュレーション数>' で使う）。

末尾に ',e14' を付けると残り 14 マスから完全読みに切り替える。
"""
from __future__ import annotations

import os

from ..endgame import solve
from ..players import Player, parse_options
from .mcts import search
from .network import Evaluator, load_model, resolve_device


class AZPlayer(Player):
    def __init__(self, path: str, simulations: int = 200, endgame_empties: int = 0, device: str = "auto"):
        self.evaluator = Evaluator(load_model(path, resolve_device(device)))
        self.simulations = simulations
        self.endgame_empties = endgame_empties
        self.name = f"az({os.path.basename(path)}@{simulations})"
        self.last_value = 0.0  # 直前の探索での勝率評価（手番視点 -1..1）

    def select_move(self, board):
        legal = board.legal_moves()
        if len(legal) == 1:
            return legal[0]
        if board.empties() <= self.endgame_empties:
            move, score, _ = solve(board.P, board.O)
            self.last_value = float((score > 0) - (score < 0))
            return move
        tree = search(self.evaluator, board.P, board.O, self.simulations)
        self.last_value = tree.root_value()
        return tree.choose_move()


def from_spec(arg: str) -> AZPlayer:
    """'path' / 'path@400' / 'path@400,e14' から作る。"""
    path, sep, opts = arg.rpartition("@")
    return AZPlayer(path, *parse_options(opts, 200)) if sep else AZPlayer(arg)
