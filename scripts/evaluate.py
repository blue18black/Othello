"""学習済みモデルを αβ などと対戦させて強さを測る（バッチ推論なので arena.py より大幅に速い）。

例:
  python scripts/evaluate.py checkpoints/az6x64/best.pt
  python scripts/evaluate.py checkpoints/az6x64/best.pt --opponents ab:8 ab:10 --sims 800 --endgame 14
  python scripts/evaluate.py checkpoints/az6x64/best.pt --opponents az:checkpoints/az6x64/iter_00010.pt
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from othello.az.config import load_config, to_dict  # noqa: E402
from othello.az.worker import init_worker, run_model_match  # noqa: E402


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """勝率の 95% 信頼区間（Wilson 法）。"""
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="学習済みモデルの強さを測る")
    ap.add_argument("model", help="モデルのパス（例: checkpoints/az6x64/best.pt）")
    ap.add_argument("--opponents", nargs="+", default=["ab:4", "ab:6", "ab:8"])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=200, help="1 手あたりの MCTS シミュレーション回数")
    ap.add_argument("--endgame", type=int, default=0, metavar="N", help="残り N マスから完全読み（0 = 使わない）")
    ap.add_argument("--opening-plies", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "evaluate.jsonl"), help="結果を追記するファイル")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        ap.error(f"モデルがありません: {args.model}")
    cfg = load_config(args.config)
    print(f"{args.model}  {args.sims}シミュレーション/手  完全読み: {f'残り{args.endgame}マスから' if args.endgame else 'なし'}", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker, initargs=(cfg.device,)) as pool:
        for opp in args.opponents:
            t = time.perf_counter()
            r = run_model_match(pool, args.workers, args.model, opp, args.games, args.sims, args.opening_plies,
                                to_dict(cfg.mcts), 128, args.seed, args.endgame)
            lo, hi = wilson(r.score_rate, r.games)
            print(f"  vs {opp}: {r.wins}勝 {r.draws}分 {r.losses}敗  勝率 {r.score_rate * 100:.1f}% "
                  f"(95%区間 {lo * 100:.0f}〜{hi * 100:.0f}%)  Elo差 {r.elo_diff:+.0f}  "
                  f"平均石差 {r.disc_diff_sum / r.games:+.1f}  [{time.perf_counter() - t:.0f}s]", flush=True)
            d = r.to_dict()
            rec = {"model": args.model, "simulations": args.sims, "endgame": args.endgame, "opponent": opp,
                   **{k: d[k] for k in ("games", "wins", "draws", "losses", "score_rate", "elo_diff", "avg_disc_diff")},
                   "ci95": [round(lo, 3), round(hi, 3)], "opening_plies": args.opening_plies, "seed": args.seed,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
