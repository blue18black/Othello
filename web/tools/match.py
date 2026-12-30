"""Web 版エンジンと Python 版エンジンを対戦させ、強さが変わっていないか確かめる。

  ..\\Othello\\.venv\\Scripts\\python tools\\match.py --games 100 --sims 4000
"""
import argparse
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OTHELLO = os.environ.get("OTHELLO_DIR", os.path.join(HERE, "..", "..", "Othello"))
sys.path.insert(0, OTHELLO)

_py = _web = _args = None


def init(args):
    global _py, _web, _args
    import torch

    from othello.az.player import AZPlayer

    torch.set_num_threads(1)
    _args = args
    _py = AZPlayer(os.path.join(OTHELLO, "checkpoints", "az6x64", "best.pt"), args.sims, args.endgame)
    _web = subprocess.Popen(["node", os.path.join(HERE, "engine-cli.mjs")], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, bufsize=1)


def web_move(b):
    _web.stdin.write(f"{b.P} {b.O} {_args.sims} {_args.flight} {_args.endgame}\n")
    _web.stdin.flush()
    return int(_web.stdout.readline())


def play(job):
    """1 局打ち、Web 版から見た石差を返す。"""
    from othello import Board

    opening, web_black = job
    b = Board()
    for m in opening:
        b = b.play(m)
    while not b.is_game_over():
        legal = b.legal_moves()
        web = (b.color == 0) == web_black
        b = b.play(legal[0] if len(legal) == 1 else web_move(b) if web else _py.select_move(b))
    return b.score_black() if web_black else -b.score_black()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--endgame", type=int, default=18)
    ap.add_argument("--flight", type=int, default=16, help="Web 版が同時に推論する葉の数")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()
    from othello.match import random_openings

    jobs = [(op, c) for op in random_openings(args.games // 2, 6, args.seed) for c in (True, False)]
    t, s = time.time(), []
    with mp.get_context("spawn").Pool(args.workers, init, (args,)) as pool:
        for d in pool.imap_unordered(play, jobs):
            s.append(d)
            w, l = sum(x > 0 for x in s), sum(x < 0 for x in s)
            if len(s) % 10 == 0 or len(s) == len(jobs):
                r = (w + (len(s) - w - l) / 2) / len(s)
                h = 1.96 * math.sqrt(r * (1 - r) / len(s))
                print(f"[{len(s)}/{len(jobs)}] Web 版 {w}勝 {len(s) - w - l}分 {l}敗  得点率 {r * 100:.1f}% ±{h * 100:.0f}"
                      f"  平均石差 {sum(s) / len(s):+.2f}  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
