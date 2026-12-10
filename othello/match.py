"""AI 同士の対局と、N 局の対戦（勝率・Elo 差の集計）。

公平にするため、ランダムに作った序盤局面ごとに先後を入れ替えて 2 局ずつ打つ。
（決定的な AI 同士だと毎回同じ棋譜になるのを防ぐ目的もある）
"""
from __future__ import annotations

import math
import multiprocessing as mp
import random
import time
from dataclasses import dataclass, field

from .board import BLACK, Board
from .players import Player, make_player


@dataclass
class GameResult:
    score_black: int  # 黒視点の石差（空きマスは勝者に加算）
    moves: list[int]
    time_black: float  # 黒の思考時間合計 [秒]
    time_white: float


def play_game(black: Player, white: Player, opening=(), seed: int | None = None) -> GameResult:
    """1 局打つ。opening の手順を打った局面から開始する。"""
    black.reset(seed)
    white.reset(None if seed is None else seed + 1)
    b = Board()
    moves = []
    for m in opening:
        b = b.play(m)
        moves.append(m)
    t = [0.0, 0.0]
    while not b.is_game_over():
        player = black if b.color == BLACK else white
        if player.needs_history:
            player.set_history(moves)
        t0 = time.perf_counter()
        m = player.select_move(b)
        t[b.color] += time.perf_counter() - t0
        b = b.play(m)  # 不正な手なら ValueError
        moves.append(m)
    return GameResult(b.score_black(), moves, t[0], t[1])


def random_openings(n: int, plies: int, seed: int) -> list[tuple[int, ...]]:
    """重複しないランダムな序盤手順を n 個作る（可能な数が足りなければ重複を許す）。"""
    rng = random.Random(seed)
    seen: set[tuple[int, ...]] = set()
    out = []
    for _ in range(n * 50):
        if len(out) >= n:
            break
        b, seq = Board(), []
        for _ in range(plies):
            if b.is_game_over():
                break
            m = rng.choice(b.legal_moves())
            b = b.play(m)
            seq.append(m)
        if tuple(seq) not in seen:
            seen.add(tuple(seq))
            out.append(tuple(seq))
    while len(out) < n:
        out.append(out[len(out) % max(1, len(seen))] if out else ())
    return out


# ---------------------------------------------------------------- 並列対戦
_worker_players: dict[str, Player] = {}


def _get_player(spec: str) -> Player:
    """ワーカープロセス内でプレイヤーを使い回す（モデル読込などを 1 回で済ませる）。"""
    if spec not in _worker_players:
        _worker_players[spec] = make_player(spec)
    return _worker_players[spec]


def _play_task(task):
    """(A の指定, B の指定, A が黒か, 序盤, 種) を受け取り A 視点の結果を返す。"""
    spec_a, spec_b, a_is_black, opening, seed = task
    a = _get_player(spec_a)
    b = _get_player(spec_b) if spec_b != spec_a else make_player(spec_b)
    if a_is_black:
        r = play_game(a, b, opening, seed)
        return r.score_black, r.time_black, r.time_white, len(r.moves)
    r = play_game(b, a, opening, seed)
    return -r.score_black, r.time_white, r.time_black, len(r.moves)


@dataclass
class MatchResult:
    spec_a: str
    spec_b: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    disc_diff_sum: int = 0
    time_a: float = 0.0
    time_b: float = 0.0
    plies: int = 0
    scores: list[int] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score_rate(self) -> float:
        """勝率（引き分けは 0.5 勝）。"""
        return (self.wins + 0.5 * self.draws) / max(1, self.games)

    @property
    def elo_diff(self) -> float:
        """A から見た推定 Elo 差（全勝・全敗は ±800 で打ち切り）。"""
        p = min(max(self.score_rate, 1e-3), 1 - 1e-3)
        return max(-800.0, min(800.0, -400 * math.log10(1 / p - 1)))

    def summary(self) -> str:
        n = max(1, self.games)
        return (
            f"{self.spec_a} vs {self.spec_b}: {self.wins}勝 {self.draws}分 {self.losses}敗 "
            f"(勝率 {self.score_rate * 100:.1f}%, Elo差 {self.elo_diff:+.0f}, 平均石差 {self.disc_diff_sum / n:+.1f}) "
            f"思考時間/局 A={self.time_a / n:.2f}s B={self.time_b / n:.2f}s"
        )

    def to_dict(self) -> dict:
        return {
            "a": self.spec_a, "b": self.spec_b, "games": self.games,
            "wins": self.wins, "draws": self.draws, "losses": self.losses,
            "score_rate": round(self.score_rate, 4), "elo_diff": round(self.elo_diff, 1),
            "avg_disc_diff": round(self.disc_diff_sum / max(1, self.games), 2),
            "time_a_per_game": round(self.time_a / max(1, self.games), 3),
            "time_b_per_game": round(self.time_b / max(1, self.games), 3),
        }


def run_match(
    spec_a: str,
    spec_b: str,
    n_games: int = 100,
    opening_plies: int = 4,
    workers: int = 1,
    seed: int = 0,
    progress: bool = True,
) -> MatchResult:
    """A と B を n_games 局（偶数に切り上げ）対戦させる。workers>1 ならプロセス並列。"""
    pairs = (n_games + 1) // 2
    openings = random_openings(pairs, opening_plies, seed)
    tasks = []
    for i, op in enumerate(openings):
        tasks.append((spec_a, spec_b, True, op, seed * 100003 + 2 * i))
        tasks.append((spec_a, spec_b, False, op, seed * 100003 + 2 * i + 1))

    res = MatchResult(spec_a, spec_b)
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=len(tasks), desc=f"{spec_a} vs {spec_b}", ncols=100)

    def collect(out):
        score, ta, tb, plies = out
        res.scores.append(score)
        res.disc_diff_sum += score
        res.time_a += ta
        res.time_b += tb
        res.plies += plies
        if score > 0:
            res.wins += 1
        elif score < 0:
            res.losses += 1
        else:
            res.draws += 1
        if bar:
            bar.update(1)
            bar.set_postfix_str(f"{res.wins}-{res.draws}-{res.losses}")

    if workers <= 1:
        for t in tasks:
            collect(_play_task(t))
    else:
        # Windows は spawn 方式。呼び出し側は if __name__ == "__main__": で守ること
        with mp.get_context("spawn").Pool(workers) as pool:
            for out in pool.imap_unordered(_play_task, tasks, chunksize=1):
                collect(out)
    if bar:
        bar.close()
    return res
