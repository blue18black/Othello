"""外部エンジン Edax との連携（GTP モードのサブプロセス）。

準備: Edax (https://github.com/abulmo/edax-reversi) の実行ファイル一式を tools/edax/ に置くか、
      環境変数 EDAX_PATH に実行ファイルのパスを設定する。評価データは <実行ファイルの場所>/data/eval.dat。
使い方: python scripts/arena.py az:checkpoints/az6x64/best.pt@200,e14 edax:5 --games 20

GTP は局面を直接送れないので、初手からの手順（set_history で受け取る）を送って同期する。
パスは Edax 側が自動で処理するため送らない（送ると不正な手として拒否される）。
"""
from __future__ import annotations

import glob
import os
import queue
import subprocess
import threading

from .bitboard import PASS
from .board import BLACK, Board, sq_to_str, str_to_sq
from .players import Player

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class EdaxError(RuntimeError):
    pass


def find_edax() -> str:
    """Edax の実行ファイルを探す（EDAX_PATH → tools/edax/ の順）。"""
    path = os.environ.get("EDAX_PATH")
    if path:
        if not os.path.isfile(path):
            raise EdaxError(f"EDAX_PATH のファイルがありません: {path}")
        return os.path.abspath(path)
    hits = sorted(p for p in glob.glob(os.path.join(ROOT, "tools", "edax", "**", "*dax*"), recursive=True)
                  if os.path.isfile(p) and (p.lower().endswith(".exe") or (os.name != "nt" and os.access(p, os.X_OK))))
    if not hits:
        raise EdaxError("Edax が見つかりません。tools/edax/ に置くか、環境変数 EDAX_PATH で指定してください。")
    return hits[0]


class GtpEngine:
    """GTP でやり取りするサブプロセス。応答が timeout 秒来なければ EdaxError。"""

    def __init__(self, command: list[str], cwd: str | None = None, timeout: float = 120.0):
        self.timeout = timeout
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                     bufsize=1, creationflags=flags)
        self._lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self._lines.put(line.rstrip("\r\n"))
        self._lines.put(None)  # プロセス終了

    def send(self, cmd: str) -> str:
        """コマンドを送って応答本文を返す。'?'（エラー応答）なら EdaxError。"""
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise EdaxError(f"Edax が終了しています（'{cmd}' 送信時, 終了コード {self.proc.poll()}）") from e
        body, started = [], False
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self.close()
                raise EdaxError(f"Edax の応答がありません（{self.timeout}秒, '{cmd}'）") from None
            if line is None:
                raise EdaxError(f"Edax が終了しました（'{cmd}' の応答待ち, 終了コード {self.proc.poll()}）。"
                                "data/eval.dat があるか確認してください。")
            if not started:
                if line[:1] == "?":
                    raise EdaxError(f"Edax がコマンドを拒否しました: '{cmd}' -> {line}")
                if line[:1] != "=":  # 起動メッセージなどは読み飛ばす
                    continue
                started = True
                body.append(line[1:].strip())
            elif line == "":  # 空行が応答の終わり
                return "\n".join(body).strip()
            else:
                body.append(line)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()  # EOF で Edax は自分で終了する
                self.proc.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


class EdaxPlayer(Player):
    """Edax のレベル指定プレイヤー（level は探索の深さに相当。21 が Edax の既定値）。"""

    needs_history = True

    def __init__(self, level: int = 5, command: list[str] | None = None, timeout: float = 120.0):
        self.name = f"edax{level}"
        cwd = None
        if command is None:
            exe = find_edax()
            cwd = os.path.dirname(exe)  # data/eval.dat は作業フォルダからの相対パスで読まれる
            command = [exe, "-gtp", "-q", "-level", str(level), "-n-tasks", "1",
                       "-book-usage", "off", "-ponder", "off"]
        self.engine = GtpEngine(command, cwd, timeout)
        self._history: list[int] = []
        self._synced: list[int] | None = None  # エンジンに送り済みの手順
        self.engine.send("protocol_version")  # 起動確認

    def set_history(self, moves):
        self._history = list(moves)

    def _sync(self, board: Board) -> None:
        """エンジンの局面を手順 self._history の局面に合わせる（差分だけ送れるならそうする）。"""
        n = len(self._synced) if self._synced is not None else -1
        if n < 0 or self._history[:n] != self._synced:
            self.engine.send("clear_board")
            n = 0
        b = Board()
        for i, m in enumerate(self._history):
            if i >= n and m != PASS:
                self.engine.send(f"play {'black' if b.color == BLACK else 'white'} {sq_to_str(m)}")
            b = b.play(m)
        if b != board:
            raise EdaxError("手順と局面が一致しません（set_history を呼び忘れていませんか）")
        self._synced = list(self._history)

    def select_move(self, board):
        if board.legal_mask() == 0:
            return PASS
        try:
            self._sync(board)
            ans = self.engine.send(f"genmove {'black' if board.color == BLACK else 'white'}")
            m = str_to_sq(ans)
            if not board.is_legal(m):
                raise EdaxError(f"Edax が不正な手を返しました: {ans}\n{board}")
        except (EdaxError, ValueError, IndexError):
            self._synced = None  # 次回は最初から同期し直す
            raise
        self._synced.append(m)  # genmove で打った手はエンジン側の盤面にも反映済み
        return m

    def close(self):
        self.engine.close()


def from_spec(arg: str) -> EdaxPlayer:
    """'5' のようなレベル指定から作る。"""
    return EdaxPlayer(int(arg or 5))
