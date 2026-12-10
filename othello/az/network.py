"""AlphaZero 用の小さな ResNet と、バッチ推論を行う Evaluator。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import N_ACTIONS, N_PLANES, SYM_PERM, encode


class ResBlock(nn.Module):
    """conv-bn-relu-conv-bn + スキップ接続。"""

    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class AZNet(nn.Module):
    """入力 [B, 5, 8, 8] → (方策ロジット [B, 65], 価値 [B] ∈ [-1, 1]（手番視点）)。"""

    def __init__(self, blocks: int = 6, channels: int = 64):
        super().__init__()
        self.arch = {"blocks": blocks, "channels": channels}
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # 方策ヘッド
        self.p_conv = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.p_fc = nn.Linear(2 * 64, N_ACTIONS)
        # 価値ヘッド
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        h = self.body(self.stem(x))
        p = self.p_fc(self.p_conv(h).flatten(1))
        v = torch.tanh(self.v_fc(self.v_conv(h).flatten(1))).squeeze(1)
        return p, v


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' なら CUDA があれば GPU、無ければ CPU。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_model(model: AZNet, path: str, **extra) -> None:
    torch.save({"arch": model.arch, "model": model.state_dict(), **extra}, path)


def load_model(path: str, device="cpu") -> AZNet:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = AZNet(**ck["arch"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class Evaluator:
    """(P, O) の配列をまとめて推論し、合法手に限った事前確率と価値を返す。

    - random_symmetry=True なら局面ごとにランダムな対称変換を掛けて推論する（評価のばらつきを減らす）
    - GPU では CUDA Graph を使う。Windows はカーネル起動のオーバーヘッドが大きく、
      6x64 / バッチ64 で 1 回 2.3ms → 0.5ms 程度に短縮できる。
      バッチサイズは BUCKETS のいずれかに切り上げ、サイズごとにグラフを 1 回だけ記録する。
    """

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

    def __init__(self, model: AZNet, device=None, random_symmetry: bool = True, cuda_graph: bool = True,
                 amp: bool = True, seed=None):
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.random_symmetry = random_symmetry
        self.use_graph = cuda_graph and self.device.type == "cuda"
        self.amp = amp and self.device.type == "cuda"  # bf16 自動混合精度
        self.rng = np.random.default_rng(seed)
        self._graphs: dict[int, tuple] = {}
        self.n_evals = 0

    # ---- 順伝播（CUDA Graph あり/なし）
    def _capture(self, bucket: int):
        """バッチサイズ bucket 用の CUDA Graph を記録する。"""
        static_x = torch.zeros((bucket, N_PLANES, 8, 8), device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode(), self._autocast():
            for _ in range(3):  # ウォームアップ（cuDNN のアルゴリズム選択など）
                self.model(static_x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph), self._autocast():
            out_p, out_v = self.model(static_x)
            out_p, out_v = out_p.float(), out_v.float()
        self._graphs[bucket] = (graph, static_x, out_p, out_v)
        return self._graphs[bucket]

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    @torch.inference_mode()
    def _forward(self, planes: np.ndarray):
        n = len(planes)
        if not self.use_graph:
            with self._autocast():
                p, v = self.model(torch.from_numpy(planes).to(self.device))
            return p.float().cpu().numpy(), v.float().cpu().numpy()
        if n > self.BUCKETS[-1]:  # 大きすぎるバッチは分割
            k = self.BUCKETS[-1]
            parts = [self._forward(planes[i:i + k]) for i in range(0, n, k)]
            return np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
        bucket = next(b for b in self.BUCKETS if b >= n)
        graph, static_x, out_p, out_v = self._graphs.get(bucket) or self._capture(bucket)
        static_x[:n].copy_(torch.from_numpy(planes))
        graph.replay()
        return out_p[:n].cpu().numpy(), out_v[:n].cpu().numpy()

    def evaluate(self, Ps, Os):
        """戻り値: priors[B, 65]（非合法手は 0、合計 1）, values[B]（手番視点）。"""
        n = len(Ps)
        syms = self.rng.integers(0, 8, n) if self.random_symmetry else np.zeros(n, dtype=np.int64)
        planes, mask = encode(Ps, Os, syms)
        logits_t, v = self._forward(planes)
        # 変換後の座標で出た方策を元の座標に戻す: logits[i, a] = logits_t[i, SYM_PERM[k_i, a]]
        logits = np.take_along_axis(logits_t, SYM_PERM[syms], axis=1)
        logits = np.where(mask, logits, -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        pri = np.exp(logits)
        pri /= pri.sum(axis=1, keepdims=True)
        self.n_evals += n
        return pri.astype(np.float32), v.astype(np.float32)


class UniformEvaluator:
    """NN なし: 合法手に一様な事前確率、価値 0（テストやデバッグ用）。"""

    def __init__(self):
        self.n_evals = 0

    def evaluate(self, Ps, Os):
        _, mask = encode(Ps, Os)
        pri = mask.astype(np.float32)
        pri /= pri.sum(axis=1, keepdims=True)
        self.n_evals += len(Ps)
        return pri, np.zeros(len(Ps), dtype=np.float32)
