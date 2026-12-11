"""モデル同士の総当たり戦と、複数モデルの重みの平均化（学習後に最強モデルを選ぶためのもの）。

参加者は "モデルのパス" または "パス|c_puct=2.0|fpu_reduction=0.1" のように探索設定を付けた文字列で表す。
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .worker import _agent, get_evaluator


def parse_entry(entry: str) -> tuple[str, dict]:
    """参加者の文字列 -> (モデルのパス, 探索設定の上書き)。"""
    path, *opts = entry.split("|")
    return path, {k: float(v) for k, v in (o.split("=") for o in opts)}


def pair_task(args):
    """参加者 a, b の対戦（ワーカーで実行）。各序盤で先後を入れ替え、a 視点の石差のリストを返す。"""
    from .games import run_games

    a, b, openings, sims, mcts_cfg, seed, endgame_empties = args
    evaluators, agents = {}, []
    for entry in (a, b):
        path, opts = parse_entry(entry)
        evaluators[path] = get_evaluator(path, seed)
        agents.append(_agent(path, mcts_cfg | {"simulations": sims} | opts, endgame_empties=endgame_empties))

    def make(i):
        x, y = agents if i % 2 == 0 else agents[::-1]
        return x, y, openings[i // 2], i % 2 == 0

    results = run_games(make, 2 * len(openings), evaluators, 128, seed)
    return [r.score_black if r.tag else -r.score_black for r in results]


def ratings(entries: list[str], points: dict) -> dict[str, float]:
    """対戦結果 points[(a, b)] = (a の得点, 局数) から Elo を推定する（Bradley-Terry、平均 0）。"""
    n = len(entries)
    idx = {e: i for i, e in enumerate(entries)}
    win, games = np.zeros((n, n)), np.zeros((n, n))
    for (a, b), (s, g) in points.items():
        i, j = idx[a], idx[b]
        win[i, j] += s + 0.5  # 全勝・全敗でも発散しないよう、引き分け 1 局分を足す
        win[j, i] += g - s + 0.5
        games[i, j] += g + 1
        games[j, i] += g + 1
    w = np.ones(n)
    for _ in range(2000):
        w = win.sum(1) / (games / (w[:, None] + w[None, :])).sum(1)
        w /= np.exp(np.log(w).mean())
    return {e: 400 * math.log10(w[idx[e]]) for e in entries}


def round_robin(pool, entries: list[str], openings, sims: int, mcts_cfg: dict, seed: int,
                endgame_empties: int = 14, on_pair=None, pairs=None) -> dict:
    """総当たり（pairs を渡せばその組だけ）。戻り値: {(a, b): (a の得点, 局数)}。"""
    from concurrent.futures import as_completed

    pairs = list(pairs if pairs is not None else itertools.combinations(entries, 2))
    futs = {pool.submit(pair_task, (a, b, openings, sims, mcts_cfg, seed + k, endgame_empties)): (a, b)
            for k, (a, b) in enumerate(pairs)}
    points = {}
    for f in as_completed(futs):
        s = f.result()
        points[futs[f]] = (sum((x > 0) + 0.5 * (x == 0) for x in s), len(s))
        if on_pair:
            on_pair(futs[f], points[futs[f]], len(points), len(pairs))
    return points


def average_models(paths: list[str], out: str, buffer_path: str, device, batches: int = 200, batch_size: int = 1024) -> None:
    """重みを平均したモデル（SWA）を作る。BatchNorm の統計は自己対局の局面で取り直す。"""
    import torch

    from .encode import N_PLANES, encode_batch
    from .network import load_model, save_model

    models = [load_model(p) for p in paths]
    avg = models[0]
    with torch.no_grad():
        for name, p in avg.named_parameters():
            p.copy_(torch.stack([dict(m.named_parameters())[name] for m in models]).mean(0))
    avg.to(device).train()
    for m in avg.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # 移動平均ではなく全バッチの単純平均にする
    d = np.load(buffer_path)
    P, O = d["P"], d["O"]
    rng = np.random.default_rng(0)
    with torch.no_grad():
        for _ in range(batches):
            k = rng.integers(0, len(P), batch_size)
            planes = np.empty((batch_size, N_PLANES, 8, 8), dtype=np.float32)
            encode_batch(P[k], O[k], rng.integers(0, 8, batch_size), planes)
            avg(torch.from_numpy(planes).to(device))
    avg.cpu().eval()
    save_model(avg, out, averaged=len(paths))
