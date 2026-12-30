# Othello

<img src="web/images/app/192.png" width="96" alt="リバーシ — AI と対戦 のアイコン">

https://blue18black.github.io/Othello/

8x8 オセロの強い AI を機械学習（AlphaZero 方式）で作るプロジェクト。

公開している対戦ページは [web/](web/) にある。

## ダウンロードして遊ぶ

[公開ページ](https://blue18black.github.io/Othello/)を開き、ブラウザのメニューの「ホーム画面に追加」や「アプリをインストール」で、スマホやパソコンに入れられます。中身はブラウザ版と同じで、全画面で開きます。電波があるときに一度開いておくと、電波がないときも遊べます。

ブラウザのまま遊ぶときも、スマホでは画面を押すと全画面になります（iPhone の Safari は対応していないことがあります。ホーム画面に追加してください）。

## セットアップ（Windows / PowerShell）

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# GPU を使う場合は先に CUDA 版 PyTorch を入れる（RTX 50 系は cu128 以降が必要）
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest
```

## 手元の PC で対戦する（Python 版）

```powershell
.venv\Scripts\python scripts\play.py
```

ブラウザが自動で開く（この PC からだけ開ける）。終了は Ctrl+C。先に学習済みモデル `checkpoints/az6x64/best.pt` が必要。

| 強さ | 内容 |
|---|---|
| 入門 | αβ 深さ 1、3 割はランダム |
| 初級 | αβ 深さ 3 |
| 中級 | 学習済みモデル 20 シミュレーション |
| 上級 | 同 100 シミュレーション + 残り 10 マスから完全読み |
| 最強 | 同 4000 シミュレーション + 残り 18 マスから完全読み（RTX 5050 で 1 手 2 秒前後） |

## ディレクトリ構成

```
config.yaml        学習設定
othello/
  bitboard.py      numba ビットボード中核（合法手・反転・対称変換・perft）
  board.py         Python 用 Board クラス（棋譜表記・表示・文字列入出力）
  evaluate.py      αβ 用の評価関数（位置重み＋着手可能数＋確定石）
  search.py        αβ 探索
  endgame.py       終盤の完全読み
  edax.py          外部エンジン Edax との連携（GTP）
  players.py       共通インターフェース Player.select_move(board) -> int
  match.py         N 局対戦・勝率集計
  web.py           ブラウザ対戦画面のサーバー（Flask）
  az/              AlphaZero
    encode.py        入力プレーン・対称変換
    network.py       ResNet と、バッチ推論 Evaluator（CUDA Graph）
    mcts.py          PUCT MCTS
    games.py         複数局を同時に進めてバッチ推論する対局ランナー
    worker.py        ワーカープロセスのタスク（自己対局・対戦）
    replay_buffer.py リプレイバッファ
    trainer.py       学習ループ
    tournament.py    モデルの総当たり戦・重みの平均化
    player.py        学習済みモデルの Player
web/               公開している対戦ページ（説明は web/README.md）
local/index.html   ブラウザ対戦画面（この PC 用。play.py で開く）
scripts/           play.py, train.py, evaluate.py, select_best.py, arena.py, bench_*.py（速度計測）
tests/             pytest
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

序盤 4 手をランダムに作り、各序盤で先後を入れ替えて 2 局ずつ打つ。プレイヤー指定は次のとおり。

| 指定 | 内容 |
|---|---|
| `random` | ランダム |
| `ab:6` | αβ探索 深さ 6 |
| `ab:6,e14` | 同上 + 残り 14 マスから完全読み |
| `az:checkpoints/az6x64/best.pt@200` | 学習済みモデル（1 手 200 シミュレーション） |
| `az:checkpoints/az6x64/best.pt@200,e14` | 同上 + 残り 14 マスから完全読み |
| `edax:5` | Edax レベル 5（要準備、下記） |

## AlphaZero の学習

```powershell
python scripts/train.py              # 新規に開始（設定は config.yaml）
python scripts/train.py --resume     # 続きから（Ctrl+C で中断してよい。終わったイテレーションまでは保存済み）
tensorboard --logdir runs            # 損失・勝率のグラフ
```

設定は `--set mcts.simulations=100` のように上書きできる。最強モデルは `checkpoints/<run_name>/best.pt`。
`python scripts/bench_selfplay.py 4x128 6x128 8x128` で、自分の PC に合うワーカー数を調べられる。

## 強さの評価

```powershell
python scripts/evaluate.py checkpoints/az6x64/best.pt --opponents ab:6 ab:8 --games 200 --sims 200 --endgame 14
```

結果は `results/evaluate.jsonl` に追記される（バッチ推論なので `arena.py` よりかなり速い）。

### 学習後に最強のモデルを選ぶ

```powershell
python scripts/select_best.py checkpoints/az6x64 --iters 170 180 190 200 --entries checkpoints/az6x64/best.pt
```

ゲーティング（64 局）は誤差が大きいので、学習後に候補を総当たりで対戦させて選び直す。

### Edax と対戦する

1. [Edax](https://github.com/abulmo/edax-reversi/releases) の実行ファイルと `data/eval.dat` を `tools/edax/` に置く（または環境変数 `EDAX_PATH` で実行ファイルを指定する）
2. `python scripts/evaluate.py checkpoints/az6x64/best.pt --opponents edax:1 edax:5 --games 40 --endgame 14`

## 進捗

- [x] フェーズ1: 盤面エンジン（`python scripts/bench_engine.py` で速度計測）
- [x] フェーズ2: ランダム AI・αβ AI・arena
- [x] フェーズ3: AlphaZero 学習
- [x] フェーズ4: 評価・Edax 連携・終盤完全読み
- [x] フェーズ5: ブラウザ対戦画面
