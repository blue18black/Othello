"""複数局を同時に進め、MCTS の葉をまとめてバッチ推論する対局ランナー。

自己対局（学習データ生成）にも、新旧モデルの対戦・αβ との評価対戦にも使う。
各局の手番側エージェントは
  - MCTSAgent: NN + MCTS（evaluator_key で使う Evaluator を指定）
  - Player    : 通常のプレイヤー（αβ など。その場で手を返す）
のどちらか。
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .. import bitboard as bb
from ..bitboard import PASS
from ..board import BLACK, Board
from ..endgame import solve
from ..players import Player
from .mcts import MCTS


@dataclass(eq=False)
class MCTSAgent:
    evaluator_key: str
    simulations: int = 200
    c_puct: float = 1.5
    fpu_reduction: float = 0.25
    add_noise: bool = False
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    temperature_moves: int = 0  # この手数（通算 ply）までは訪問回数に比例して確率的に選ぶ
    endgame_empties: int = 0  # 残りマス数がこれ以下なら MCTS の代わりに完全読み（0 = 使わない）
    fresh_sims: bool = False  # True なら、再利用した木の訪問回数とは別に毎手 simulations 回を新たに探索する
    record: bool = False  # 学習データとして (局面, 方策) を記録するか


@dataclass
class GameResult:
    tag: object  # 呼び出し側が付けた識別子
    score_black: int
    plies: int
    # 学習データ: (P, O, 方策65, 手番の色) のリスト。勝敗は呼び出し側で付ける
    samples: list = field(default_factory=list)


class _Game:
    def __init__(self, black, white, opening, tag, rng):
        self.agents = (black, white)
        self.board = Board()
        self.moves = list(opening)  # 初手からの手順（パス込み）
        for m in opening:
            self.board = self.board.play(m)
        self.tag = tag
        self.rng = rng
        self.trees: dict[int, MCTS] = {}  # id(agent) -> 木（自己対局なら両者で 1 本を共有）
        self.samples = []
        self.ply = len(opening)
        self.goal = None  # 今の手番の探索を打ち切る根の訪問回数

    def tree_for(self, agent: MCTSAgent) -> MCTS:
        t = self.trees.get(id(agent))
        if t is None:
            t = MCTS(self.board.P, self.board.O, agent.c_puct, agent.fpu_reduction,
                     agent.add_noise, agent.dirichlet_alpha, agent.dirichlet_eps, self.rng)
            self.trees[id(agent)] = t
        return t

    def play(self, move: int) -> None:
        self.board = self.board.play(move)
        self.moves.append(move)
        self.ply += 1
        self.goal = None
        for t in self.trees.values():
            t.advance(move)


def run_games(make_game, n_games: int, evaluators: dict, concurrent: int = 64, seed=None, on_finish=None):
    """n_games 局を最大 concurrent 局同時に打ち、GameResult のリストを返す。

    make_game(i) -> (黒エージェント, 白エージェント, 序盤手順, tag)
    evaluators: evaluator_key -> Evaluator
    """
    rng = np.random.default_rng(seed)
    pending = deque(range(n_games))
    active: list[_Game] = []
    results = []

    while active or pending:
        while pending and len(active) < concurrent:
            black, white, opening, tag = make_game(pending.popleft())
            active.append(_Game(black, white, opening, tag, rng))

        requests = defaultdict(list)  # evaluator_key -> [(木, 葉)]
        still = []
        for g in active:
            finished = False
            while True:
                b = g.board
                mask = bb.legal_moves(b.P, b.O)
                if mask == 0 and bb.legal_moves(b.O, b.P) == 0:
                    finished = True
                    break
                agent = g.agents[b.color]
                if not isinstance(agent, MCTSAgent):
                    if agent.needs_history:
                        agent.set_history(g.moves)
                    g.play(agent.select_move(b))
                    continue
                if mask & (mask - 1) == 0:  # 一手しかない（パス含む）なら探索しない
                    g.play(PASS if mask == 0 else mask.bit_length() - 1)
                    continue
                if agent.endgame_empties and b.empties() <= agent.endgame_empties:
                    m = solve(b.P, b.O)[0]
                    if agent.record:  # 方策の教師は完全読みの最善手
                        pi = np.zeros(65, dtype=np.float32)
                        pi[m] = 1.0
                        g.samples.append((b.P, b.O, pi, b.color))
                    g.play(m)
                    continue
                tree = g.tree_for(agent)
                if g.goal is None:
                    g.goal = agent.simulations + (tree.root.visits if agent.fresh_sims else 0)
                if tree.root.visits >= g.goal:
                    if agent.record:
                        g.samples.append((b.P, b.O, tree.policy(), b.color))
                    temp = 1.0 if g.ply < agent.temperature_moves else 0.0
                    g.play(tree.choose_move(temp))
                    continue
                leaf = tree.select_leaf()
                if leaf is None:  # 終局ノードに当たった（内部でバックアップ済み）
                    continue
                requests[agent.evaluator_key].append((tree, leaf))
                break
            if finished:
                r = GameResult(g.tag, g.board.score_black(), g.ply, g.samples)
                results.append(r)
                if on_finish:
                    on_finish(r)
            else:
                still.append(g)
        active = still

        for key, reqs in requests.items():
            Ps = np.fromiter((leaf.P for _, leaf in reqs), dtype=np.uint64, count=len(reqs))
            Os = np.fromiter((leaf.O for _, leaf in reqs), dtype=np.uint64, count=len(reqs))
            pri, val = evaluators[key].evaluate(Ps, Os)
            for (tree, leaf), p, v in zip(reqs, pri, val):
                tree.expand_backup(leaf, p, v)
    return results


def outcome_targets(result: GameResult):
    """GameResult の samples に勝敗（各局面の手番視点 +1/0/-1）を付けて配列化。"""
    s = result.score_black
    zb = float((s > 0) - (s < 0))
    n = len(result.samples)
    P = np.empty(n, dtype=np.uint64)
    O = np.empty(n, dtype=np.uint64)
    pi = np.empty((n, 65), dtype=np.float32)
    z = np.empty(n, dtype=np.float32)
    for i, (p, o, pol, color) in enumerate(result.samples):
        P[i], O[i], pi[i] = p, o, pol
        z[i] = zb if color == BLACK else -zb
    return P, O, pi, z
