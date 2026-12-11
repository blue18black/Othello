"""ブラウザで学習済み AI と対戦する。

例:
  python scripts/play.py
  python scripts/play.py --model checkpoints/az6x64/best.pt --port 5000

ブラウザが自動で開く。終了は Ctrl+C。
"""
import argparse
import logging
import os
import sys
import threading
import webbrowser

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="ブラウザで AI と対戦する")
    ap.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "az6x64", "best.pt"))
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--no-browser", action="store_true", help="ブラウザを自動で開かない")
    args = ap.parse_args()
    if not os.path.isfile(args.model):
        ap.error(f"モデルがありません: {args.model}（先に scripts/train.py で学習してください）")

    from werkzeug.serving import BaseWSGIServer, make_server

    from othello.web import Engine, create_app

    if os.name == "nt":  # Windows の SO_REUSEADDR は使用中のポートにも二重に割り込めてしまうので使わない
        BaseWSGIServer.allow_reuse_address = False
    engine = Engine(args.model, args.device)
    try:
        server = make_server("127.0.0.1", args.port, create_app(engine), threaded=True)
    except (OSError, SystemExit):  # werkzeug はポート使用中だと SystemExit を送出する
        print(f"ポート {args.port} は使用中です。--port {args.port + 1} のように別の番号を指定してください。", flush=True)
        os._exit(1)  # AI の準備スレッドの完了を待たずに終える
    print("AI を準備しています…", flush=True)
    engine.run(lambda: None)  # 準備が終わるまで待つ（失敗したらここで分かる）
    url = f"http://127.0.0.1:{args.port}/"
    print(f"準備完了: {url}  （終了は Ctrl+C）", flush=True)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    server.serve_forever()  # Ctrl+C で戻ってくる
    print("終了しました")


if __name__ == "__main__":
    main()
