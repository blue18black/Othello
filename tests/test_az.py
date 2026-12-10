"""AlphaZero 部分のテスト（CPU でも動く。GPU があれば CUDA Graph も検証する）。"""
import os
import random

import numpy as np
import pytest
import torch

from othello import PASS, Board, str_to_sq
from othello import bitboard as bb
from othello.az.config import load_config
from othello.az.encode import SYM_PERM, encode, transform_policy
from othello.az.games import MCTSAgent, outcome_targets, run_games
from othello.az.mcts import MCTS, search
from othello.az.network import AZNet, Evaluator, UniformEvaluator, load_model, save_model
from othello.az.replay_buffer import ReplayBuffer

ROOT = os.path.join(os.path.dirname(__file__), "..")


def random_position(rng, plies):
    b = Board()
    for _ in range(plies):
        if b.is_game_over():
            break
        b = b.play(rng.choice(b.legal_moves()))
    return b


def positions(n, seed=0):
    """打てる手のある局面を n 個。"""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = random_position(rng, rng.randint(0, 55))
        if b.legal_mask():
            out.append(b)
    return np.array([b.P for b in out], dtype=np.uint64), np.array([b.O for b in out], dtype=np.uint64)


def exact_result(P, O):
    """全探索による勝敗（手番視点 +1/0/-1）。"""
    moves = bb.legal_moves(P, O)
    if moves == 0:
        if bb.legal_moves(O, P) == 0:
            s = bb.final_score(P, O)
            return (s > 0) - (s < 0)
        return -exact_result(O, P)
    return max(-exact_result(*bb.do_move(P, O, sq)) for sq in bb.bits_to_list(moves))


# ---------------------------------------------------------------- 入力・対称変換
def test_encode_planes():
    b = Board().play(str_to_sq("f5"))
    planes, mask = encode([b.P], [b.O])
    for k, bits in enumerate([b.P, b.O, b.legal_mask(), bb.legal_moves(b.O, b.P)]):
        assert set(np.flatnonzero(planes[0, k].reshape(64))) == set(bb.bits_to_list(bits))
    assert (planes[0, 4] == 1).all()
    assert set(np.flatnonzero(mask[0])) == set(b.legal_moves())
    # 打てる手が無い局面はパスだけが合法
    p = Board.from_string("XO" + "-" * 62 + " O")
    assert list(np.flatnonzero(encode([p.P], [p.O])[1][0])) == [PASS]


def test_policy_transform_matches_planes():
    """方策の変換が盤面の変換と同じ向きであること（合法手プレーンと突き合わせ）。"""
    Ps, Os = positions(40)
    for k in range(8):
        syms = np.full(len(Ps), k)
        planes, mask = encode(Ps, Os, syms)
        t = transform_policy(mask.astype(np.float32), syms)
        assert (t[:, :64] == planes[:, 2].reshape(-1, 64)).all()
        assert (t[:, PASS] == mask[:, PASS]).all()
        # 推論側の逆変換で元に戻る
        assert (np.take_along_axis(t, SYM_PERM[syms], axis=1) == mask).all()


# ---------------------------------------------------------------- ネットワーク
def test_evaluator_output():
    ev = Evaluator(AZNet(1, 8), "cpu")
    Ps, Os = positions(20)
    pri, v = ev.evaluate(Ps, Os)
    _, mask = encode(Ps, Os)
    assert np.allclose(pri.sum(1), 1, atol=1e-5) and (pri[~mask] == 0).all()
    assert (np.abs(v) <= 1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU なし")
def test_cuda_graph_matches_plain_forward():
    """CUDA Graph の出力が、バッチサイズが変わっても通常の順伝播と一致する。"""
    torch.manual_seed(0)
    net = AZNet(2, 16).cuda()
    a = Evaluator(net, random_symmetry=False, cuda_graph=True, amp=False)
    b = Evaluator(net, random_symmetry=False, cuda_graph=False, amp=False)
    for n, seed in [(5, 1), (64, 2), (3, 3), (64, 4), (1500, 5), (5, 6)]:
        Ps, Os = positions(n, seed)
        (pa, va), (pb, vb) = a.evaluate(Ps, Os), b.evaluate(Ps, Os)
        assert np.allclose(pa, pb, atol=1e-4) and np.allclose(va, vb, atol=1e-4)


def test_model_save_load(tmp_path):
    net = AZNet(1, 8).eval()
    path = str(tmp_path / "m.pt")
    save_model(net, path, iteration=3)
    net2 = load_model(path)
    x = torch.randn(4, 5, 8, 8)
    with torch.inference_mode():
        assert torch.equal(net(x)[0], net2(x)[0])


# ---------------------------------------------------------------- MCTS
def test_mcts_visit_count_and_legality():
    for P, O in zip(*positions(10)):
        tree = search(UniformEvaluator(), int(P), int(O), 50)
        pi = tree.policy()
        assert tree.root.visits == 50 and pi.sum() == pytest.approx(1)
        assert set(np.flatnonzero(pi)) <= set(bb.bits_to_list(bb.legal_moves(int(P), int(O))))


def test_mcts_solves_endgame():
    """NN なしでも、終盤なら十分な探索で勝敗を保つ手を選ぶ（符号の反転やパスの扱いの検証）。"""
    rng = random.Random(1)
    checked = 0
    while checked < 30:
        b = random_position(rng, rng.randint(53, 57))
        if b.empties() > 7 or len(b.legal_moves()) < 2:
            continue
        kids = {m: -exact_result(*bb.do_move(b.P, b.O, m)) for m in b.legal_moves()}
        if len(set(kids.values())) == 1:  # どの手でも結果が同じ局面は検証にならない
            continue
        tree = search(UniformEvaluator(), b.P, b.O, 4000)
        assert kids[tree.choose_move()] == max(kids.values()), b
        checked += 1


def test_mcts_tree_reuse():
    b = Board()
    tree = search(UniformEvaluator(), b.P, b.O, 100)
    m = tree.choose_move()
    nb = b.play(m)
    tree.advance(m)
    assert (tree.root.P, tree.root.O) == (nb.P, nb.O) and tree.root.visits > 0
    fresh = MCTS(b.P, b.O)  # 未探索の木でも進められる
    fresh.advance(m)
    assert (fresh.root.P, fresh.root.O) == (nb.P, nb.O)


# ---------------------------------------------------------------- 自己対局・バッファ
def test_selfplay_samples():
    agent = MCTSAgent("m", simulations=16, add_noise=True, temperature_moves=10, record=True)
    res = run_games(lambda i: (agent, agent, (), i), 6, {"m": UniformEvaluator()}, concurrent=4, seed=0)
    assert sorted(r.tag for r in res) == list(range(6))
    for r in res:
        P, O, pi, z = outcome_targets(r)
        _, mask = encode(P, O)
        assert len(P) > 20 and np.allclose(pi.sum(1), 1, atol=1e-5) and (pi[~mask] == 0).all()
        # 先頭は初期局面（黒番）なので、z は黒の勝敗と一致
        assert z[0] == np.sign(r.score_black)


def test_selfplay_with_endgame_and_fresh_sims():
    """完全読みに入った後も全手番が記録され、その区間の z は完全読みの結果と一致する。"""
    from othello.endgame import solve

    ev = UniformEvaluator()
    agent = MCTSAgent("m", simulations=16, add_noise=True, record=True, endgame_empties=12, fresh_sims=True)
    res = run_games(lambda i: (agent, agent, (), i), 4, {"m": ev}, seed=0)
    late = 0
    for r in res:
        for p, o, pi, z in zip(*outcome_targets(r)):
            p, o = int(p), int(o)
            if 64 - bb.popcount(p | o) <= 12:
                assert z == np.sign(solve(p, o)[1]) and pi.max() == 1
                late += 1
    assert late > 10
    # fresh_sims: 探索した手番では必ず 16 回以上の新規シミュレーションが走る（終局ノードは推論しないので下限は緩め）
    searched = sum(len(r.samples) for r in res) - late
    assert ev.n_evals > 15 * searched


def test_replay_buffer(tmp_path):
    buf = ReplayBuffer(100)
    Ps, Os = positions(70)
    pi = np.eye(65, dtype=np.float32)[np.arange(70) % 65]
    buf.add(Ps, Os, pi, np.full(70, 1, dtype=np.float32))
    buf.add(Ps, Os, pi, np.full(70, -1, dtype=np.float32))
    assert len(buf) == 100 and buf.total_added == 140 and (buf.z == -1).sum() == 70
    path = str(tmp_path / "b.npz")
    buf.save(path)
    b2 = ReplayBuffer(80)  # 容量が減っても新しい方が残る
    b2.load(path)
    assert len(b2) == 80 and (b2.z == -1).sum() == 70 and b2.total_added == 140
    x, p, z = b2.sample(32, np.random.default_rng(0))
    assert x.shape == (32, 5, 8, 8) and p.shape == (32, 65) and np.allclose(p.sum(1), 1)


# ---------------------------------------------------------------- 学習ループ全体
def test_training_loop_and_resume(tmp_path):
    """極小設定で 1 イテレーション → 再開して 2 イテレーション目まで通す。"""
    from othello.az.trainer import Trainer

    ov = ["run_name=t", "device=cpu", "model.blocks=1", "model.channels=8", "mcts.simulations=8",
          "selfplay.workers=2", "selfplay.games_per_iteration=4", "train.min_buffer=10", "train.batch_size=32",
          "gating.games=4", "gating.simulations=4", "evaluation.interval=1", "evaluation.games=2",
          "evaluation.simulations=4", 'evaluation.opponents=["ab:1"]',
          f"paths.checkpoint_dir='{tmp_path / 'ck'}'", f"paths.log_dir='{tmp_path / 'runs'}'",
          f"paths.results='{tmp_path / 'r.jsonl'}'"]
    cfg_path = os.path.join(ROOT, "config.yaml")
    Trainer(load_config(cfg_path, ov + ["iterations=1"])).run()
    with pytest.raises(SystemExit):  # 既存データを誤って上書きしない
        Trainer(load_config(cfg_path, ov))
    t = Trainer(load_config(cfg_path, ov + ["iterations=2"]), resume=True)
    assert t.iteration == 1 and t.step > 0 and len(t.buffer) > 0
    t.run()
    assert t.iteration == 2
    assert (tmp_path / "r.jsonl").read_text(encoding="utf-8").count("\n") == 2
    load_model(str(tmp_path / "ck" / "t" / "best.pt"))
