"""AlphaZero の学習ループ。

1 イテレーション = 自己対局（現最強モデル） → 学習 → ゲーティング（新 vs 現最強） → 定期評価（αβ） → 保存

checkpoints/<run_name>/
  iter_00000.pt   初期モデル。以後イテレーションごとの学習後モデル（ワーカーはこのパスで読み込む）
  best.pt         現最強モデルのコピー（対戦や UI からはこれを使う）
  state.pt        再開用: 学習中モデル・オプティマイザ・イテレーション番号など
  buffer.npz      再開用: リプレイバッファ
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from ..match import MatchResult, random_openings
from .config import dumps, to_dict
from .network import AZNet, resolve_device, save_model
from .replay_buffer import ReplayBuffer
from .worker import init_worker, match_task, selfplay_task


def lr_at(schedule, step: int) -> float:
    """[[開始ステップ, 学習率], ...] の区分定数から現在の学習率を求める。"""
    lr = schedule[0][1]
    for s, v in schedule:
        if step >= s:
            lr = v
    return lr


class Trainer:
    def __init__(self, cfg, resume: bool = False):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.dir = os.path.join(cfg.paths.checkpoint_dir, cfg.run_name)
        self.mcts_cfg = to_dict(cfg.mcts)
        state_path = os.path.join(self.dir, "state.pt")
        if os.path.exists(state_path) and not resume:
            raise SystemExit(f"{self.dir} に学習途中のデータがあります。続きからなら --resume を、"
                             "新しく始めるなら --set run_name=別名 を指定してください。")
        if resume and not os.path.exists(state_path):
            raise SystemExit(f"{state_path} が無いので再開できません（--resume を外してください）。")
        os.makedirs(self.dir, exist_ok=True)

        self.model = AZNet(cfg.model.blocks, cfg.model.channels).to(self.device)
        self.opt = self._make_optimizer()
        self.buffer = ReplayBuffer(cfg.train.buffer_size)
        self.iteration = 0
        self.step = 0
        if resume:
            self._load_state(state_path)
        else:
            self.best_path = self._model_path(0)
            save_model(self.model, self.best_path)
            shutil.copyfile(self.best_path, os.path.join(self.dir, "best.pt"))

        from torch.utils.tensorboard import SummaryWriter

        self.tb = SummaryWriter(os.path.join(cfg.paths.log_dir, cfg.run_name), purge_step=self.iteration + 1)
        self.tb.add_text("config", "```\n" + dumps(cfg) + "\n```", self.iteration)

    # ---------------------------------------------------------------- 保存・再開
    def _model_path(self, it: int) -> str:
        return os.path.join(self.dir, f"iter_{it:05d}.pt")

    def _make_optimizer(self):
        t = self.cfg.train
        lr = t.lr_schedule[0][1]
        if t.optimizer == "adamw":
            return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=t.weight_decay)
        return torch.optim.SGD(self.model.parameters(), lr=lr, momentum=t.momentum,
                               weight_decay=t.weight_decay, nesterov=True)

    def _save_state(self) -> None:
        """一時ファイルに書いてから置き換える（保存中に落ちても前回分が壊れないように）。"""
        buf = os.path.join(self.dir, "buffer.npz")
        self.buffer.save(buf + ".tmp.npz")
        os.replace(buf + ".tmp.npz", buf)
        path = os.path.join(self.dir, "state.pt")
        torch.save({"arch": self.model.arch, "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "iteration": self.iteration, "step": self.step,
                    "best": os.path.basename(self.best_path)}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _load_state(self, path: str) -> None:
        st = torch.load(path, map_location=self.device, weights_only=True)
        if st["arch"] != self.model.arch:
            raise SystemExit(f"モデル構成が保存時と違います: 保存={st['arch']} 設定={self.model.arch}")
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.iteration, self.step = st["iteration"], st["step"]
        self.best_path = os.path.join(self.dir, st["best"])
        self.buffer.load(os.path.join(self.dir, "buffer.npz"))
        print(f"再開: iteration={self.iteration} step={self.step} buffer={len(self.buffer):,} best={st['best']}")

    # ---------------------------------------------------------------- 各工程
    def _selfplay(self, pool, it: int) -> dict:
        sp = self.cfg.selfplay
        per = -(-sp.games_per_iteration // sp.workers)
        t = time.perf_counter()
        futs = [pool.submit(selfplay_task, (self.best_path, self.mcts_cfg, per, sp.concurrent_games,
                                            sp.temperature_moves, [self.cfg.seed, it, w]))
                for w in range(sp.workers)]
        tot = {k: 0 for k in ("games", "plies", "black_wins", "white_wins", "draws", "evals", "positions")}
        for f in futs:  # 完了順でなく投入順に受け取り、再現性を保つ
            P, O, pi, z, st = f.result()
            self.buffer.add(P, O, pi, z)
            tot["positions"] += len(P)
            for k in st:
                if k in tot:
                    tot[k] += st[k]
        tot["seconds"] = time.perf_counter() - t
        return tot

    def _train(self, new_positions: int, rng) -> dict | None:
        c = self.cfg.train
        if len(self.buffer) < c.min_buffer:
            return None
        n_steps = max(1, round(new_positions * c.sample_reuse / c.batch_size))
        t = time.perf_counter()
        self.model.train()
        amp = c.amp and self.device.type == "cuda"
        losses = []
        for _ in range(n_steps):
            lr = lr_at(c.lr_schedule, self.step)
            for g in self.opt.param_groups:
                g["lr"] = lr
            x, pi, z = (torch.from_numpy(a).to(self.device) for a in self.buffer.sample(c.batch_size, rng))
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                logits, v = self.model(x)
            lp = -(pi * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            lv = F.mse_loss(v.float(), z)
            loss = lp + c.value_loss_weight * lv
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            self.step += 1
            losses.append(torch.stack([lp.detach(), lv.detach()]))
        lp, lv = torch.stack(losses).mean(0).tolist()
        if not np.isfinite(lp + lv):
            raise RuntimeError(f"損失が発散しました (policy={lp}, value={lv})。学習率を下げて --resume してください。")
        return {"policy": lp, "value": lv, "lr": lr, "steps": n_steps, "seconds": time.perf_counter() - t}

    def _match(self, pool, path_a: str, opponent: str, games: int, sims: int, opening_plies: int, seed) -> MatchResult:
        """モデル path_a と opponent の対戦をワーカーに分配する。"""
        openings = random_openings((games + 1) // 2, opening_plies, seed)
        # 細かく分けると推論バッチが小さくなり GPU を奪い合うだけなので、1 タスク 16 ペア（32 局）以上にまとめる
        w = min(self.cfg.selfplay.workers, max(1, len(openings) // 16))
        futs = [pool.submit(match_task, (path_a, opponent, openings[i::w], sims, sims, self.mcts_cfg,
                                         self.cfg.selfplay.concurrent_games, seed + i))
                for i in range(w) if openings[i::w]]
        res = MatchResult("az:" + path_a, opponent)
        for f in futs:
            for s in f.result():
                res.scores.append(s)
                res.disc_diff_sum += s
                res.wins += s > 0
                res.losses += s < 0
                res.draws += s == 0
        return res

    def _set_best(self, path: str) -> None:
        self.best_path = path
        dst = os.path.join(self.dir, "best.pt")
        shutil.copyfile(path, dst + ".tmp")
        os.replace(dst + ".tmp", dst)

    # ---------------------------------------------------------------- メインループ
    def run(self) -> None:
        cfg = self.cfg
        print(f"device={self.device}  workers={cfg.selfplay.workers}  保存先={self.dir}", flush=True)
        # 異常終了したワーカーがあれば例外になる ProcessPoolExecutor を使う（mp.Pool だと無限に待ってしまう）
        pool = ProcessPoolExecutor(cfg.selfplay.workers, mp_context=mp.get_context("spawn"),
                                   initializer=init_worker, initargs=(cfg.device,))
        try:
            while self.iteration < cfg.iterations:
                self._run_iteration(pool, self.iteration + 1)
        except KeyboardInterrupt:
            print("\n中断しました。保存済みの最後のイテレーションから --resume で再開できます。", flush=True)
        finally:
            for p in list((pool._processes or {}).values()):  # 計算中のワーカーを待たずに止める
                p.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
            self.tb.close()

    def _run_iteration(self, pool, it: int) -> None:
        cfg, tb = self.cfg, self.tb
        t0 = time.perf_counter()
        rng = np.random.default_rng([cfg.seed, it, 999])

        # 1. 自己対局
        sp = self._selfplay(pool, it)
        g = sp["games"]
        tb.add_scalar("selfplay/games_per_sec", g / sp["seconds"], it)
        tb.add_scalar("selfplay/evals_per_sec", sp["evals"] / sp["seconds"], it)
        tb.add_scalar("selfplay/black_score_rate", (sp["black_wins"] + sp["draws"] / 2) / g, it)
        tb.add_scalar("selfplay/draw_rate", sp["draws"] / g, it)
        tb.add_scalar("selfplay/avg_plies", sp["plies"] / g, it)
        tb.add_scalar("buffer/size", len(self.buffer), it)
        msg = f"[{it:4d}] 自己対局 {g}局 {sp['seconds']:.0f}s ({g / sp['seconds']:.1f}局/s, {sp['evals'] / sp['seconds']:,.0f}評価/s)"

        # 2. 学習
        tr = self._train(sp["positions"], rng)
        if tr is None:
            msg += f" | バッファ {len(self.buffer):,}/{cfg.train.min_buffer:,}（学習待ち）"
        else:
            tb.add_scalar("loss/policy", tr["policy"], it)
            tb.add_scalar("loss/value", tr["value"], it)
            tb.add_scalar("train/lr", tr["lr"], it)
            tb.add_scalar("train/step", self.step, it)
            msg += f" | 学習 {tr['steps']}step {tr['seconds']:.0f}s 方策損失{tr['policy']:.3f} 価値損失{tr['value']:.3f}"

            # 3. ゲーティング
            cand = self._model_path(it)
            save_model(self.model, cand, iteration=it, step=self.step)
            if cfg.gating.enabled:
                gt = cfg.gating
                r = self._match(pool, cand, "az:" + self.best_path, gt.games, gt.simulations, gt.opening_plies,
                                cfg.seed * 100003 + it)
                accepted = r.score_rate >= gt.threshold
                tb.add_scalar("gating/score_rate", r.score_rate, it)
                tb.add_scalar("gating/accepted", int(accepted), it)
                msg += f" | 新旧対戦 {r.score_rate * 100:.0f}% {'採用' if accepted else '不採用'}"
            else:
                accepted = True
            if accepted:
                self._set_best(cand)
            # 学習が進んだ回でだけ定期評価
            if it % cfg.evaluation.interval == 0:
                print(msg, flush=True)
                msg = f"[{it:4d}] 評価"
                ev = cfg.evaluation
                for opp in ev.opponents:
                    r = self._match(pool, self.best_path, opp, ev.games, ev.simulations, ev.opening_plies,
                                    cfg.seed * 100003 + 7919)
                    tb.add_scalar(f"eval/{opp.replace(':', '')}", r.score_rate, it)
                    msg += f" | vs {opp}: {r.wins}勝{r.draws}分{r.losses}敗 ({r.score_rate * 100:.0f}%)"
                    self._log_result(it, r)

        # 4. 保存
        self.iteration = it
        self._save_state()
        tb.add_scalar("time/iteration_sec", time.perf_counter() - t0, it)
        tb.flush()
        print(f"{msg} | 計{time.perf_counter() - t0:.0f}s", flush=True)

    def _log_result(self, it: int, r: MatchResult) -> None:
        path = self.cfg.paths.results
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        d = r.to_dict()
        rec = {"run": self.cfg.run_name, "iteration": it, "best": os.path.basename(self.best_path),
               "opponent": r.spec_b, "simulations": self.cfg.evaluation.simulations,
               **{k: d[k] for k in ("games", "wins", "draws", "losses", "score_rate", "elo_diff", "avg_disc_diff")},
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
