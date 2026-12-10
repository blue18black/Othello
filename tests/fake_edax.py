"""テスト用の偽 Edax。実物の GTP モード（src/gtp.c）と同じ規則で応答し、手はランダムに選ぶ。

  - 指定された色が手番でないとき: 手番側が打てなければ自動でパス、そうでなければ '? wrong color'
  - 'play <色> pass' は受け付けない
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from othello import BLACK, PASS, WHITE, Board, sq_to_str, str_to_sq  # noqa: E402


def main():
    rng = random.Random(0)
    b = Board()

    def send(s, ok=True):
        print(("= " if ok else "? ") + s + "\n", flush=True)

    print("some startup message", flush=True)
    for line in sys.stdin:
        cmd, *args = line.split()
        if cmd == "quit":
            return
        if cmd == "clear_board":
            b = Board()
            send("")
        elif cmd in ("play", "genmove"):
            color = BLACK if args[0] == "black" else WHITE
            if color != b.color:
                if not b.must_pass():
                    send("wrong color", False)
                    continue
                b = b.play(PASS)
            m = rng.choice(b.legal_moves()) if cmd == "genmove" else str_to_sq(args[1])
            if m == PASS or not b.is_legal(m):
                send("illegal move", False)
                continue
            b = b.play(m)
            send(sq_to_str(m) if cmd == "genmove" else "")
        else:
            send("2")


if __name__ == "__main__":
    main()
