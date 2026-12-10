"""終盤完全読みの速度計測（「残り何マスから完全読みにするか」を決めるため）。

例: python scripts/bench_endgame.py 12 14 16      # 残りマス数を指定
αβ（深さ4）同士の対局から局面を 30 個ずつ取り出して解く。
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402

from othello import Board  # noqa: E402
from othello import endgame  # noqa: E402
from othello.match import random_openings  # noqa: E402
from othello.players import make_player  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = make_player("ab:4")
    for e in [int(x) for x in sys.argv[1:]] or [10, 12, 14, 16]:
        times, nodes = [], 0
        for op in random_openings(200, 6, seed=e):
            b = Board()
            for m in op:
                b = b.play(m)
            while not b.is_game_over() and b.empties() > e:
                b = b.play(p.select_move(b))
            if b.is_game_over() or b.empties() != e:
                continue
            endgame._tables = None  # 毎回まっさらな置換表で測る
            t = time.perf_counter()
            nodes += endgame.solve(b.P, b.O)[2]
            times.append(time.perf_counter() - t)
            if len(times) >= 30:
                break
        t = np.array(times)
        print(f"残り{e:2d}マス: 平均 {t.mean():.3f}s  中央値 {np.median(t):.3f}s  最大 {t.max():.3f}s  "
              f"({nodes / t.sum() / 1e6:.1f} M nodes/s, {len(t)}局面)", flush=True)


if __name__ == "__main__":
    main()
