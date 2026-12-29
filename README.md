# othello-web

<img src="images/app/192.png" width="96" alt="リバーシ — AI と対戦 のアイコン">

https://blue18black.github.io/Reversi-Web/

https://github.com/blue18black/Reversi-Web

ブラウザで遊べるリバーシの対戦アプリです。
AI は AlphaZero 方式で学習したニューラルネットワークで、遊ぶ人のブラウザの中だけで動きます。サーバー側の計算は不要です。

## 遊び方

Node.js が必要です。

```
npm start
```

ブラウザで http://127.0.0.1:8080/ を開きます。止めるときは Ctrl + C です。

| 強さ | AI の中身 |
| --- | --- |
| 入門・初級 | 従来型の探索（1手・3手先読み） |
| 中級 | ニューラルネットワーク + 20回の探索 |
| 上級 | 同 100回 + 終盤10マスの読み切り |
| 最強 | 同 8000回 + 終盤18マスの読み切り |

## ダウンロードして遊ぶ

[公開ページ](https://blue18black.github.io/Reversi-Web/)を開き、ブラウザのメニューの「ホーム画面に追加」や「アプリをインストール」で、スマホやパソコンに入れられます。中身はブラウザ版と同じで、全画面で開きます。電波があるときに一度開いておくと、電波がないときも遊べます。

ブラウザのまま遊ぶときも、スマホでは画面を押すと全画面になります（iPhone の Safari は対応していないことがあります。ホーム画面に追加してください）。

## 構成

| 場所 | 内容 |
| --- | --- |
| `index.html` | 画面の見た目 |
| `app.js` | 画面と対局の進行 |
| `view3d.js` | 3D の盤（[Three.js](https://threejs.org/) を CDN から読み込む。使えない時は平らな盤で遊べる） |
| `brain.js` | 探索をする Worker |
| `eval-worker.js` | ニューラルネットワークを計算する Worker（複数） |
| `engine.wasm` | `assembly/` をビルドしたもの |
| `model.bin` | 学習済みの重み |
| `assembly/` | 盤面・推論・探索・終盤読み切り（AssemblyScript） |
| `test/` | テスト |
| `tools/` | 開発用の道具 |

## 開発

```
npm install      # 最初の1回
npm run build    # assembly/ を変えたら実行
npm test
```

学習済みモデルを差し替えるときは、隣に置いた Othello リポジトリの Python で重みを書き出します（Git Bash の場合）。

```
PYTHONIOENCODING=utf-8 ../Othello/.venv/Scripts/python tools/export.py ../Othello/checkpoints/az6x64/best.pt
npm test
```

## 公開

https://blue18black.github.io/Reversi-Web/

GitHub Pages が `main` ブランチの一番上（root）を配信します。`main` にプッシュすると反映されます。
