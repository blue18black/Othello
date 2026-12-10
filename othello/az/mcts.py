"""PUCT による MCTS（AlphaZero 方式）。

外部からバッチ推論を差し込めるように、1 回のシミュレーションを
  leaf = tree.select_leaf()          # 葉を選ぶ（終局なら内部で即バックアップして None）
  tree.expand_backup(leaf, pri, v)   # 推論結果で展開・逆伝播
の 2 段階に分けている。複数局の木から葉を集めて 1 回で推論するのは games.py の役目。

値はすべて「そのノードの手番側から見た値」（+1 勝ち / -1 負け）。
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .. import bitboard as bb
from ..bitboard import PASS, U64


@njit(cache=True)
def _puct_select(N, W, prior, visits, c_puct, fpu_reduction):
    """PUCT スコア最大の子の番号（numpy の小配列演算より 1 桁速い）。"""
    if visits > 0:
        fpu = W.sum() / visits - fpu_reduction
    else:
        fpu = 0.0
    sq = c_puct * math.sqrt(visits + 1)
    best = 0
    best_s = -1e30
    for i in range(N.shape[0]):
        q = W[i] / N[i] if N[i] > 0 else fpu
        s = q + sq * prior[i] / (1.0 + N[i])
        if s > best_s:
            best_s = s
            best = i
    return best


@njit(cache=True)
def _moves_array(m):
    """合法手ビットマスク -> マス番号の配列。"""
    out = np.empty(bb.popcount(m), dtype=np.int64)
    i = 0
    while m:
        out[i] = bb.lsb_index(m)
        m &= m - U64(1)
        i += 1
    return out


class Node:
    """探索木のノード。子の統計は配列でまとめて持つ（PUCT をベクトル演算するため）。"""

    __slots__ = ("P", "O", "moves", "prior", "N", "W", "children", "visits", "terminal")

    def __init__(self, P: int, O: int):
        self.P = P
        self.O = O
        self.moves = None  # 合法手の配列（パスのみなら [64]）
        self.prior = None  # 展開済みなら事前確率の配列
        self.N = None  # 子ごとの訪問回数
        self.W = None  # 子ごとの価値の合計（このノードの手番視点）
        self.children = None
        self.visits = 0  # 子の訪問回数の合計
        self.terminal = None  # 終局なら手番視点の結果（+1/0/-1）

    def prepare(self) -> None:
        """合法手を求め、終局かどうかを判定する（展開前に 1 回だけ）。"""
        if self.moves is not None or self.terminal is not None:
            return
        m = bb.legal_moves(self.P, self.O)
        if m:
            self.moves = _moves_array(U64(m))
        elif bb.legal_moves(self.O, self.P):
            self.moves = np.array([PASS], dtype=np.int64)
        else:
            s = bb.final_score(self.P, self.O)
            self.terminal = float((s > 0) - (s < 0))


class MCTS:
    """1 局面を根とする探索木。advance() で根を子に移して木を再利用する。"""

    def __init__(self, P: int, O: int, c_puct=1.5, fpu_reduction=0.25,
                 add_noise=False, dirichlet_alpha=0.3, dirichlet_eps=0.25, rng=None):
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.add_noise = add_noise
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng if rng is not None else np.random.default_rng()
        self.root = Node(P, O)
        self._path = None

    # ---- 根の操作
    def advance(self, move: int) -> None:
        """着手 move を打った局面に根を移す（探索済みの部分木はそのまま再利用）。"""
        r = self.root
        child = None
        if r.prior is not None:
            idx = np.flatnonzero(r.moves == move)
            if len(idx):
                child = r.children[idx[0]]
        if child is None:
            P, O = bb.do_move(r.P, r.O, move)
            child = Node(P, O)
        self.root = child
        if self.add_noise and child.prior is not None:
            self._apply_noise(child)

    def _apply_noise(self, node: Node) -> None:
        """根の事前確率にディリクレノイズを混ぜる（自己対局の探索の多様性のため）。"""
        if len(node.prior) > 1:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(node.prior))
            node.prior = ((1 - self.dirichlet_eps) * node.prior + self.dirichlet_eps * noise).astype(np.float32)

    # ---- シミュレーション
    def _select_child(self, node: Node) -> int:
        """PUCT スコア最大の子の番号。未訪問の子の Q は親の平均値 - fpu_reduction。"""
        return _puct_select(node.N, node.W, node.prior, node.visits, self.c_puct, self.fpu_reduction)

    def select_leaf(self) -> Node | None:
        """根から PUCT で降りて未展開の葉を返す。終局に着いたら即バックアップして None。"""
        node = self.root
        path = []
        while node.prior is not None:
            idx = self._select_child(node)
            child = node.children[idx]
            if child is None:
                P, O = bb.do_move(node.P, node.O, int(node.moves[idx]))
                child = Node(P, O)
                node.children[idx] = child
            path.append((node, idx))
            node = child
        node.prepare()
        if node.terminal is not None:
            self._backup(path, node.terminal)
            return None
        self._path = path
        return node

    def expand_backup(self, leaf: Node, priors: np.ndarray, value: float) -> None:
        """葉を推論結果（65 次元の事前確率と手番視点の価値）で展開し、値を根まで伝える。"""
        if leaf.prior is None:  # 同じ葉が二重に来た場合は統計だけ更新
            p = priors[leaf.moves].astype(np.float32)
            s = p.sum()
            leaf.prior = p / s if s > 0 else np.full(len(p), 1 / len(p), dtype=np.float32)
            n = len(p)
            leaf.N = np.zeros(n, dtype=np.float32)
            leaf.W = np.zeros(n, dtype=np.float32)
            leaf.children = [None] * n
            if leaf is self.root and self.add_noise:
                self._apply_noise(leaf)
        self._backup(self._path, float(value))
        self._path = None

    @staticmethod
    def _backup(path, value: float) -> None:
        """value は葉の手番視点。1 段上がるごとに手番が替わるので符号を反転する。"""
        v = value
        for node, idx in reversed(path):
            v = -v
            node.N[idx] += 1
            node.W[idx] += v
            node.visits += 1

    # ---- 結果の取り出し
    def policy(self) -> np.ndarray:
        """根の訪問回数分布（65 次元）。学習の方策ターゲットになる。"""
        pi = np.zeros(65, dtype=np.float32)
        r = self.root
        if r.N is not None and r.visits > 0:
            pi[r.moves] = r.N / r.N.sum()
        return pi

    def choose_move(self, temperature: float = 0.0) -> int:
        """temperature>0 なら訪問回数^(1/T) に比例して確率的に、0 なら最多訪問手。"""
        r = self.root
        if temperature > 0:
            w = r.N.astype(np.float64) ** (1.0 / temperature)
            return int(r.moves[self.rng.choice(len(w), p=w / w.sum())])
        best = np.flatnonzero(r.N == r.N.max())
        if len(best) > 1:  # 同数なら事前確率の高い方
            best = best[np.argmax(r.prior[best])]
        else:
            best = best[0]
        return int(r.moves[best])

    def root_value(self) -> float:
        """根の平均価値（手番視点）。"""
        r = self.root
        return float(r.W.sum() / r.visits) if r.visits else 0.0


def search(evaluator, P: int, O: int, simulations: int, **kw) -> MCTS:
    """1 局面だけを探索する簡易関数（バッチ 1 で推論）。"""
    tree = MCTS(P, O, **kw)
    while tree.root.visits < simulations:
        leaf = tree.select_leaf()
        if leaf is None:
            if tree.root.terminal is not None:
                break
            continue
        pri, v = evaluator.evaluate(np.array([leaf.P], dtype=np.uint64), np.array([leaf.O], dtype=np.uint64))
        tree.expand_backup(leaf, pri[0], v[0])
    return tree
