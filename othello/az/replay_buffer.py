"""自己対局データのリプレイバッファ（リングバッファ）と学習バッチの作成。

1 局面 = (P, O, 方策65, 勝敗z) で約 280 バイト。対称変換は取り出し時にランダムに掛けるので、
8 倍に増やして保存する必要はない。
"""
from __future__ import annotations

import numpy as np

from .encode import N_PLANES, encode_batch, transform_policy


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.P = np.zeros(capacity, dtype=np.uint64)
        self.O = np.zeros(capacity, dtype=np.uint64)
        self.pi = np.zeros((capacity, 65), dtype=np.float32)
        self.z = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.pos = 0  # 次に書き込む位置
        self.total_added = 0

    def __len__(self):
        return self.size

    def add(self, P, O, pi, z) -> None:
        n = len(P)
        if n == 0:
            return
        if n > self.capacity:  # 入り切らない分は古い方を捨てる
            P, O, pi, z = P[-self.capacity:], O[-self.capacity:], pi[-self.capacity:], z[-self.capacity:]
            n = self.capacity
        idx = (self.pos + np.arange(n)) % self.capacity
        self.P[idx], self.O[idx], self.pi[idx], self.z[idx] = P, O, pi, z
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)
        self.total_added += n

    def sample(self, batch_size: int, rng: np.random.Generator, augment: bool = True):
        """ランダムに取り出し、8 通りの対称変換からランダムに 1 つ掛けて (入力, 方策, 価値) を返す。"""
        idx = rng.integers(0, self.size, batch_size)
        syms = rng.integers(0, 8, batch_size) if augment else np.zeros(batch_size, dtype=np.int64)
        planes = np.empty((batch_size, N_PLANES, 8, 8), dtype=np.float32)
        encode_batch(self.P[idx], self.O[idx], syms, planes)
        pi = transform_policy(self.pi[idx], syms)
        return planes, pi, self.z[idx]

    # ---- 保存・読み込み（学習の再開用）
    def save(self, path: str) -> None:
        # 書き込み順に並べ直して保存（読み込み時に容量が変わっても新しい方から残る）
        order = (self.pos - self.size + np.arange(self.size)) % self.capacity
        np.savez(path, P=self.P[order], O=self.O[order], pi=self.pi[order].astype(np.float16),
                 z=self.z[order], total_added=self.total_added)

    def load(self, path: str) -> None:
        d = np.load(path)
        self.size = self.pos = 0
        self.add(d["P"], d["O"], d["pi"].astype(np.float32), d["z"])
        self.total_added = int(d["total_added"])
