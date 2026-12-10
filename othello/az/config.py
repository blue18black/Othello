"""config.yaml の読み込み（属性アクセスできる入れ子の SimpleNamespace にする）。"""
from __future__ import annotations

import json
from types import SimpleNamespace

import yaml


def _to_ns(x):
    if isinstance(x, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_to_ns(v) for v in x]
    return x


def to_dict(ns):
    """SimpleNamespace -> dict（保存・ログ用）。"""
    if isinstance(ns, SimpleNamespace):
        return {k: to_dict(v) for k, v in vars(ns).items()}
    if isinstance(ns, list):
        return [to_dict(v) for v in ns]
    return ns


def load_config(path: str, overrides: list[str] | None = None) -> SimpleNamespace:
    """YAML を読み、'a.b=値' 形式の上書き（値は YAML として解釈）を適用する。"""
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        cur = d
        parts = key.strip().split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(val)
    return _to_ns(d)


def dumps(ns) -> str:
    return json.dumps(to_dict(ns), ensure_ascii=False, indent=2)
