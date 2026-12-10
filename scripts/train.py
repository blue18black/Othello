"""AlphaZero の学習を実行する。

例:
  python scripts/train.py                          # config.yaml で新規に学習開始
  python scripts/train.py --resume                 # 続きから（Ctrl+C で中断してもよい）
  python scripts/train.py --set run_name=test --set mcts.simulations=50
  tensorboard --logdir runs                        # 学習の様子をブラウザで見る
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description="AlphaZero 学習")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--resume", action="store_true", help="保存済みの状態から再開する")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="設定の上書き（例: mcts.simulations=100）")
    args = ap.parse_args()

    from othello.az.config import load_config
    from othello.az.trainer import Trainer

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config(args.config, args.set)
    os.chdir(ROOT)  # checkpoints/ や runs/ は常にプロジェクト直下に作る
    Trainer(cfg, args.resume).run()


if __name__ == "__main__":
    main()
