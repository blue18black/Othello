"""学習済みモデルを Web 用の重みファイルに変換する。Othello リポジトリの .venv の Python で実行する。

  ..\\Othello\\.venv\\Scripts\\python tools\\export.py ..\\Othello\\checkpoints\\az6x64\\best.pt

model.bin と、移植の検証用データ test/reference.json を書き出す。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OTHELLO = os.environ.get("OTHELLO_DIR", os.path.join(ROOT, "..", "Othello"))
sys.path.insert(0, OTHELLO)

import torch  # noqa: E402

from othello import Board  # noqa: E402
from othello.az.encode import SYM_PERM, encode  # noqa: E402
from othello.az.network import load_model  # noqa: E402
from othello.endgame import solve  # noqa: E402
from othello.search import search_root  # noqa: E402


def fuse(conv, bn):
    """畳み込みと BatchNorm を 1 つの畳み込み（重み, バイアス）にまとめる。"""
    s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).view(-1, 1, 1, 1)
    return (conv.weight * s).numpy(), (bn.bias - bn.running_mean * s.flatten()).numpy()


def pack3(w, b):
    """[出力, 入力, ky, kx] -> 出力 8 チャネルごとに [ky, kx, 入力, 出力8]。"""
    o, i, kh, kw = w.shape
    return [w.reshape(o // 8, 8, i, kh, kw).transpose(0, 3, 4, 2, 1), b]


@torch.no_grad()
def main():
    path = sys.argv[1]
    m = load_model(path)
    out = pack3(*fuse(m.stem[0], m.stem[1]))
    for blk in m.body:
        out += pack3(*fuse(blk.c1, blk.b1)) + pack3(*fuse(blk.c2, blk.b2))
    for head, fcs in ((m.p_conv, [m.p_fc]), (m.v_conv, [m.v_fc[0], m.v_fc[2]])):
        out += list(fuse(head[0], head[1]))
        for fc in fcs:
            out += [fc.weight.numpy(), fc.bias.numpy()]
    head = np.array([0x3157544F, 1, m.arch["blocks"], m.arch["channels"]], dtype="<u4")
    data = head.tobytes() + b"".join(np.ascontiguousarray(a, dtype="<f4").tobytes() for a in out)
    with open(os.path.join(ROOT, "model.bin"), "wb") as f:
        f.write(data)

    # 検証用: ランダムな局面での推論結果（8 通りの対称変換を順に）と、終盤局面の完全読みの結果
    rng = np.random.default_rng(0)
    evals, solves, classic = [], [], []
    while len(evals) < 200 or len(solves) < 60:
        b = Board()
        target = int(rng.integers(0, 56))
        while 60 - b.empties() < target and not b.is_game_over():
            b = b.play(int(rng.choice(b.legal_moves())))
        if b.is_game_over():
            continue
        if len(evals) < 200:
            k = len(evals) % 8  # 対称変換して推論し、方策を元の座標に戻したもの
            p, v = m(torch.from_numpy(encode([b.P], [b.O], [k])[0]))
            evals.append({"P": str(b.P), "O": str(b.O), "sym": k, "policy": p[0].numpy()[SYM_PERM[k]].tolist(),
                          "value": v.item()})
            if b.legal_mask():
                for d in (1, 3):
                    mv, s, _ = search_root(b.P, b.O, d)
                    classic.append({"P": str(b.P), "O": str(b.O), "depth": d, "move": int(mv), "score": int(s)})
        if b.empties() <= 14 and len(solves) < 60:
            mv, s, _ = solve(b.P, b.O)
            solves.append({"P": str(b.P), "O": str(b.O), "score": int(s)})
    os.makedirs(os.path.join(ROOT, "test"), exist_ok=True)
    with open(os.path.join(ROOT, "test", "reference.json"), "w") as f:
        json.dump({"evals": evals, "solves": solves, "classic": classic}, f)
    print(f"{path} -> model.bin ({len(data):,} バイト, {m.arch})")


if __name__ == "__main__":
    main()
