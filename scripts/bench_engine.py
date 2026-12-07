"""盤面エンジンの速度計測。

使い方: python scripts/bench_engine.py
  - perft: 合法手生成＋着手の純粋な速度（numba 内で完結）
  - random playouts (numba): ゲーム 1 局を丸ごと numba 内で回す速度
  - random playouts (Python API): Board クラス経由（MCTS など Python 側から呼ぶ場合の目安）
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from othello import Board  # noqa: E402
from othello import bitboard as bb  # noqa: E402


def main():
    b = Board()
    # JIT ウォームアップ（初回コンパイル時間を計測から除外）
    bb.perft(b.P, b.O, 3, False)
    bb.random_playouts(10, 0)

    depth = 9
    t = time.perf_counter()
    n = bb.perft(b.P, b.O, depth, False)
    dt = time.perf_counter() - t
    print(f"perft({depth}) = {n:,}  {dt:.2f}s  ({n / dt / 1e6:.1f} M leaves/s)")

    games = 100_000
    t = time.perf_counter()
    bw, ww, dr, plies = bb.random_playouts(games, 1)
    dt = time.perf_counter() - t
    print(
        f"random playouts (numba): {games:,} games {dt:.2f}s  ({games / dt:,.0f} games/s, "
        f"{plies / dt / 1e6:.1f} M moves/s)  黒勝 {bw} / 白勝 {ww} / 引分 {dr}"
    )

    games = 2_000
    rng = random.Random(0)
    plies = 0
    t = time.perf_counter()
    for _ in range(games):
        b = Board()
        while True:
            moves = b.legal_moves()
            if not moves:
                break
            b = b.play(rng.choice(moves))
            plies += 1
    dt = time.perf_counter() - t
    print(f"random playouts (Python API): {games:,} games {dt:.2f}s  ({games / dt:,.0f} games/s, {plies / dt:,.0f} moves/s)")


if __name__ == "__main__":
    main()
