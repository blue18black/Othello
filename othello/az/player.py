"""学習済みモデル + MCTS の Player（arena.py などから 'az:<モデルのパス>@<シミュレーション数>' で使う）。"""
from __future__ import annotations

import os

from ..players import Player
from .mcts import search
from .network import Evaluator, load_model, resolve_device


class AZPlayer(Player):
    def __init__(self, path: str, simulations: int = 200, device: str = "auto"):
        self.evaluator = Evaluator(load_model(path, resolve_device(device)))
        self.simulations = simulations
        self.name = f"az({os.path.basename(path)}@{simulations})"
        self.last_value = 0.0  # 直前の探索での勝率評価（手番視点 -1..1）

    def select_move(self, board):
        legal = board.legal_moves()
        if len(legal) == 1:
            return legal[0]
        tree = search(self.evaluator, board.P, board.O, self.simulations)
        self.last_value = tree.root_value()
        return tree.choose_move()


def from_spec(arg: str) -> AZPlayer:
    """'path' または 'path@400' から作る。"""
    path, sep, sims = arg.rpartition("@")
    return AZPlayer(path, int(sims)) if sep else AZPlayer(arg)
