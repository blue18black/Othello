"""学習で保存したモデルを総当たりで対戦させ、一番強いものを選ぶ。

ゲーティング（64 局）だけでは誤差が大きいので、学習が終わったあとに使う。

例:
  python scripts/select_best.py checkpoints/az6x64 --iters 160 170 180 190 200 --average 181-200
  python scripts/select_best.py checkpoints/az6x64 --entries "checkpoints/az6x64/best.pt" "checkpoints/az6x64/best.pt|c_puct=2.5"
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from othello.az.config import load_config, to_dict  # noqa: E402
from othello.az.tournament import average_models, ratings, round_robin  # noqa: E402
from othello.az.worker import init_worker  # noqa: E402
from othello.match import random_openings  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="モデルの総当たり戦")
    ap.add_argument("dir", help="チェックポイントのフォルダ（例: checkpoints/az6x64）")
    ap.add_argument("--iters", type=int, nargs="*", default=[], help="参加させるイテレーション番号")
    ap.add_argument("--average", nargs="*", default=[], metavar="A-B", help="A〜B 回目の重みを平均したモデルも参加させる")
    ap.add_argument("--entries", nargs="*", default=[], help="その他の参加者（パス、または 'パス|c_puct=2.0'）")
    ap.add_argument("--games", type=int, default=64, help="1 組あたりの局数")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--endgame", type=int, default=14)
    ap.add_argument("--opening-plies", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--against-first", action="store_true", help="総当たりではなく、1 番目の参加者との対戦だけ行う")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tournament.jsonl"))
    args = ap.parse_args()

    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    entries = list(args.entries) + [f"{args.dir}/iter_{i:05d}.pt" for i in args.iters]
    for rng in args.average:
        a, b = map(int, rng.split("-"))
        out = f"{args.dir}/avg_{a}-{b}.pt"
        if not os.path.exists(out):
            from othello.az.network import resolve_device

            average_models([f"{args.dir}/iter_{i:05d}.pt" for i in range(a, b + 1)], out,
                           f"{args.dir}/buffer.npz", resolve_device(cfg.device))
            print(f"重みの平均を作成: {out}", flush=True)
        entries.append(out)
    missing = [e for e in entries if not os.path.isfile(e.split("|")[0])]
    if missing:
        ap.error(f"モデルがありません: {missing}")

    def show(e):
        return os.path.basename(e)

    t = time.perf_counter()
    openings = random_openings(args.games // 2, args.opening_plies, args.seed)
    pairs = [(entries[0], e) for e in entries[1:]] if args.against_first else None
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker, initargs=(cfg.device,)) as pool:
        points = round_robin(
            pool, entries, openings, args.sims, to_dict(cfg.mcts), args.seed, args.endgame, pairs=pairs,
            on_pair=lambda p, r, k, n: print(f"  [{k}/{n}] {show(p[0])} vs {show(p[1])}: {r[0]:g}/{r[1]}"
                                             f"  ({time.perf_counter() - t:.0f}s)", flush=True))
    elo = ratings(entries, points)
    print(f"\n順位（1 組 {args.games} 局, {args.sims} シミュレーション, 完全読み {args.endgame}）")
    for k, e in enumerate(sorted(entries, key=lambda e: -elo[e]), 1):
        s = sum(r[0] if e == p[0] else r[1] - r[0] for p, r in points.items() if e in p)
        g = sum(r[1] for p, r in points.items() if e in p)
        print(f"{k:3d}. {show(e):32s} Elo {elo[e]:+6.0f}  得点率 {s / g * 100:.1f}% ({g}局)")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sims": args.sims, "endgame": args.endgame,
                            "seed": args.seed, "elo": elo, "pairs": [[*p, *r] for p, r in points.items()]},
                           ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
