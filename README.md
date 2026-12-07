# Othello

8x8 オセロの強い AI を機械学習（AlphaZero 方式）で作るプロジェクト。

## セットアップ（Windows / PowerShell）

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# GPU を使う場合は先に CUDA 版 PyTorch を入れる（RTX 50 系は cu128 以降が必要）
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest
```

## ディレクトリ構成

```
othello/
  bitboard.py    [P1] numba ビットボード中核（合法手・反転・対称変換・perft）
  board.py       [P1] Python 用 Board クラス（棋譜表記・表示・文字列入出力）
  evaluate.py    [P2] 評価関数（位置重み＋着手可能数＋確定石）
  search.py      [P2] αβ探索
  endgame.py     [P4] 終盤完全読み
  players.py     [P2] 共通インターフェース Player.select_move(board) -> int
  edax.py        [P4] Edax 連携
  az/            [P3] AlphaZero（encode / network / mcts / selfplay / replay_buffer / trainer）
scripts/         arena.py, train.py, bench_engine.py, export_onnx.py
tests/           pytest
web/             [P5] ブラウザ対戦 UI
```

## 盤面表現

- `P` = 手番側の石、`O` = 相手の石（常に手番視点の 64bit 整数 2 つ）
- マス番号 `sq = row * 8 + col`（a1=0, h1=7, a8=56, h8=63）、パス = 64
- `Board` はイミュータブル。`board.play(sq)` が新しい盤面を返す

```python
from othello import Board, str_to_sq, sq_to_str
b = Board()
b = b.play(str_to_sq("f5"))
print(b)                                   # * は合法手
print([sq_to_str(m) for m in b.legal_moves()])
```

## AI 同士の対戦

```powershell
python scripts/arena.py ab:6 ab:4 --games 200 --workers 8 --out results/arena.jsonl
```

プレイヤー指定: `random` / `ab:<深さ>`。序盤 4 手をランダムに作り、各序盤で先後を入れ替えて 2 局ずつ打つ。

## 進捗

- [x] フェーズ1: 盤面エンジン（`python scripts/bench_engine.py` で速度計測）
- [x] フェーズ2: ランダム AI・αβ AI・arena
- [ ] フェーズ3: AlphaZero 学習
- [ ] フェーズ4: 評価・Edax 連携・終盤完全読み
- [ ] フェーズ5: ブラウザ UI
