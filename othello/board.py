"""Python から扱いやすい Board クラス（中身は bitboard の numba 関数を呼ぶだけ）。

Board はイミュータブル: play() は新しい Board を返す（MCTS の木で扱いやすいように）。
"""
from __future__ import annotations

from . import bitboard as bb
from .bitboard import PASS

BLACK, WHITE = 0, 1
COLS = "abcdefgh"


def sq_to_str(sq: int) -> str:
    """マス番号 -> 棋譜表記（例: 19 -> 'd3', 64 -> 'pass'）。"""
    if sq == PASS:
        return "pass"
    return COLS[sq & 7] + str((sq >> 3) + 1)


def str_to_sq(s: str) -> int:
    """棋譜表記 -> マス番号（大文字小文字どちらも可）。"""
    s = s.strip().lower()
    if s in ("pass", "pa", "ps", "--"):
        return PASS
    return (int(s[1]) - 1) * 8 + COLS.index(s[0])


class Board:
    """手番視点の (P, O) と手番の色 color を持つ盤面。"""

    __slots__ = ("P", "O", "color")

    def __init__(self, P: int | None = None, O: int | None = None, color: int = BLACK):
        if P is None:
            P, O = bb.INIT_BLACK, bb.INIT_WHITE
        self.P = int(P)
        self.O = int(O)
        self.color = color

    # ---- 色ごとの石
    @property
    def black(self) -> int:
        return self.P if self.color == BLACK else self.O

    @property
    def white(self) -> int:
        return self.O if self.color == BLACK else self.P

    # ---- 合法手・着手
    def legal_mask(self) -> int:
        return bb.legal_moves(self.P, self.O)

    def legal_moves(self) -> list[int]:
        """合法手のリスト。打てる手が無ければ [PASS]（終局なら []）。"""
        m = self.legal_mask()
        if m:
            return bb.bits_to_list(m)
        if bb.legal_moves(self.O, self.P):
            return [PASS]
        return []

    def is_legal(self, sq: int) -> bool:
        if sq == PASS:
            return self.legal_mask() == 0 and not self.is_game_over()
        return 0 <= sq < 64 and bool(self.legal_mask() >> sq & 1)

    def play(self, sq: int) -> "Board":
        """着手した新しい盤面を返す（不正な手は ValueError）。"""
        if not self.is_legal(sq):
            raise ValueError(f"illegal move: {sq_to_str(sq)}\n{self}")
        P, O = bb.do_move(self.P, self.O, sq)
        return Board(P, O, 1 - self.color)

    def must_pass(self) -> bool:
        return self.legal_mask() == 0 and not self.is_game_over()

    def is_game_over(self) -> bool:
        return bool(bb.is_game_over(self.P, self.O))

    # ---- 石数・勝敗
    def count(self) -> tuple[int, int]:
        """(黒の石数, 白の石数)。"""
        return bb.popcount(self.black), bb.popcount(self.white)

    def empties(self) -> int:
        return 64 - bb.popcount(self.P | self.O)

    def score_black(self) -> int:
        """終局時の黒視点の石差（空きマスは勝者に加算）。"""
        s = bb.final_score(self.P, self.O)
        return s if self.color == BLACK else -s

    def winner(self) -> int | None:
        """終局時の勝者 BLACK / WHITE、引き分けは None。"""
        s = self.score_black()
        return None if s == 0 else (BLACK if s > 0 else WHITE)

    # ---- 文字列入出力
    def to_string(self) -> str:
        """64 文字（a1..h8 の順, X=黒 O=白 -=空）+ 空白 + 手番(X/O)。Edax の局面表記と同形式。"""
        b, w = self.black, self.white
        cells = ["X" if b >> i & 1 else "O" if w >> i & 1 else "-" for i in range(64)]
        return "".join(cells) + " " + ("X" if self.color == BLACK else "O")

    @classmethod
    def from_string(cls, s: str) -> "Board":
        """to_string 形式（空白・改行は無視、'*' や '.' も可）から盤面を作る。"""
        s = "".join(s.split())
        cells, side = s[:64], (s[64:65] or "X").upper()
        b = w = 0
        for i, ch in enumerate(cells):
            if ch in "Xx*":
                b |= 1 << i
            elif ch in "Oo":
                w |= 1 << i
        if side in ("X", "*", "B"):
            return cls(b, w, BLACK)
        return cls(w, b, WHITE)

    def __str__(self) -> str:
        b, w, legal = self.black, self.white, self.legal_mask()
        lines = ["  a b c d e f g h"]
        for r in range(8):
            row = []
            for c in range(8):
                i = r * 8 + c
                row.append("X" if b >> i & 1 else "O" if w >> i & 1 else "*" if legal >> i & 1 else ".")
            lines.append(f"{r + 1} " + " ".join(row))
        nb, nw = self.count()
        # コンソールの文字コードに依存しないよう表示は ASCII のみ
        lines.append(f"X(black)={nb} O(white)={nw}  to move: {'X' if self.color == BLACK else 'O'}")
        return "\n".join(lines)

    def __eq__(self, other) -> bool:
        return isinstance(other, Board) and (self.P, self.O, self.color) == (other.P, other.O, other.color)

    def __hash__(self) -> int:
        return hash((self.P, self.O, self.color))

    def __repr__(self) -> str:
        return f"Board('{self.to_string()}')"
