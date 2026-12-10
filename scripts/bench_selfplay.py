"""自己対局の速度計測（config.yaml の selfplay.workers / concurrent_games を決めるため）。

例: python scripts/bench_selfplay.py 4x64 6x128 8x128      # <ワーカー数>x<同時対局数>
"""
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from othello.az.config import load_config, to_dict  # noqa: E402
from othello.az.network import AZNet, save_model  # noqa: E402
from othello.az.worker import init_worker, selfplay_task  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.pt")
        save_model(AZNet(cfg.model.blocks, cfg.model.channels), path)
        for spec in sys.argv[1:] or [f"{cfg.selfplay.workers}x{cfg.selfplay.concurrent_games}"]:
            w, c = map(int, spec.split("x"))
            with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"),
                                     initializer=init_worker, initargs=(cfg.device,)) as pool:
                warm = dict(to_dict(cfg.mcts), simulations=20)
                list(pool.map(selfplay_task, [(path, warm, c, c, 12, i, 14, False) for i in range(w)]))  # 起動・JIT の時間を除く
                t = time.perf_counter()
                fs = [pool.submit(selfplay_task, (path, to_dict(cfg.mcts), c, c, 12, i, cfg.selfplay.endgame_empties, cfg.selfplay.fresh_simulations)) for i in range(w)]
                st = [f.result()[4] for f in fs]
                dt = time.perf_counter() - t
                try:
                    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip()
                except OSError:
                    mem = "-"
            g = sum(s["games"] for s in st)
            print(f"workers={w:2d} concurrent={c:3d}: {g / dt:5.1f} games/s  {sum(s['evals'] for s in st) / dt:8,.0f} evals/s"
                  f"  (GPU メモリ {mem})", flush=True)


if __name__ == "__main__":
    main()
