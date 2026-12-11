"""モデルの総当たり戦・重みの平均化のテスト。"""
import numpy as np
import pytest
import torch

from othello.az import worker
from othello.az.network import AZNet, load_model, save_model
from othello.az.tournament import average_models, pair_task, parse_entry, ratings
from othello.match import random_openings

MCTS_CFG = {"simulations": 8, "c_puct": 1.5, "fpu_reduction": 0.25, "dirichlet_alpha": 0.3, "dirichlet_eps": 0.25}


def test_parse_entry():
    assert parse_entry("a/b.pt") == ("a/b.pt", {})
    assert parse_entry("a/b.pt|c_puct=2|fpu_reduction=0.1") == ("a/b.pt", {"c_puct": 2.0, "fpu_reduction": 0.1})


def test_ratings_recover_known_gap():
    # a は b に 200 Elo 分（勝率 76%）勝ち越し、c は b と互角
    elo = ratings(["a", "b", "c"], {("a", "b"): (760, 1000), ("b", "c"): (500, 1000), ("c", "a"): (240, 1000)})
    assert elo["a"] - elo["b"] == pytest.approx(200, abs=5)
    assert elo["b"] == pytest.approx(elo["c"], abs=1)


def test_pair_task_and_average(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_device", torch.device("cpu"))
    worker._evaluators.clear()
    paths = []
    for s in range(2):
        torch.manual_seed(s)
        save_model(AZNet(1, 8), p := str(tmp_path / f"m{s}.pt"))
        paths.append(p)

    # 結果は a 視点で、局数は序盤 × 先後 2 局
    scores = pair_task((paths[0], paths[1] + "|c_puct=3", random_openings(3, 6, 0), 8, MCTS_CFG, 1, 8))
    assert len(scores) == 6 and all(-64 <= s <= 64 for s in scores)
    worker._evaluators.clear()

    # 重みが平均になり、BatchNorm の統計が取り直されている
    rng = np.random.default_rng(0)
    P = rng.integers(0, 2**63, 500, dtype=np.uint64)
    O = rng.integers(0, 2**63, 500, dtype=np.uint64) & ~P
    np.savez(tmp_path / "buffer.npz", P=P, O=O)
    out = str(tmp_path / "avg.pt")
    average_models(paths, out, str(tmp_path / "buffer.npz"), torch.device("cpu"), batches=4, batch_size=64)
    a, b, m = (load_model(p) for p in (*paths, out))
    assert torch.allclose(m.p_fc.weight, (a.p_fc.weight + b.p_fc.weight) / 2)
    assert m.stem[1].running_mean.abs().sum() > 0
