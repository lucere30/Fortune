"""Search-space expansion (grid), sampling (random) and Optuna suggestion from :class:`ParamSpec`."""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from ..config.schema import ParamSpec


def _grid_values(spec: ParamSpec, n_points: int) -> list[Any]:
    if spec.type == "categorical":
        return list(spec.choices or [])
    if spec.type == "bool":
        return [False, True]
    lo, hi = float(spec.low), float(spec.high)  # type: ignore[arg-type]
    if spec.step:
        vals = np.arange(lo, hi + spec.step * 0.5, spec.step)
    elif spec.log:
        vals = np.geomspace(lo, hi, n_points)
    else:
        vals = np.linspace(lo, hi, n_points)
    if spec.type == "int":
        return sorted({int(round(v)) for v in vals})
    return [float(round(v, 12)) for v in vals]


def grid(space: dict[str, ParamSpec], n_points: int = 10) -> list[dict[str, Any]]:
    keys = list(space)
    axes = [_grid_values(space[k], n_points) for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*axes)]


def grid_size(space: dict[str, ParamSpec], n_points: int = 10) -> int:
    return math.prod(len(_grid_values(s, n_points)) for s in space.values()) if space else 1


def sample(space: dict[str, ParamSpec], n: int, seed: int = 0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p: dict[str, Any] = {}
        for k, s in space.items():
            if s.type == "categorical":
                p[k] = s.choices[int(rng.integers(len(s.choices)))]  # type: ignore[index]
            elif s.type == "bool":
                p[k] = bool(rng.integers(2))
            else:
                lo, hi = float(s.low), float(s.high)  # type: ignore[arg-type]
                v = math.exp(rng.uniform(math.log(lo), math.log(hi))) if s.log else rng.uniform(lo, hi)
                if s.step:
                    v = lo + round((v - lo) / s.step) * s.step
                    v = min(max(v, lo), hi)
                p[k] = int(round(v)) if s.type == "int" else float(v)
        out.append(p)
    return out


def suggest(trial, space: dict[str, ParamSpec]) -> dict[str, Any]:
    p: dict[str, Any] = {}
    for k, s in space.items():
        if s.type == "categorical":
            p[k] = trial.suggest_categorical(k, s.choices)
        elif s.type == "bool":
            p[k] = trial.suggest_categorical(k, [False, True])
        elif s.type == "int":
            p[k] = trial.suggest_int(k, int(s.low), int(s.high), step=int(s.step or 1), log=s.log and not s.step)
        else:
            p[k] = trial.suggest_float(k, float(s.low), float(s.high), step=s.step, log=s.log and not s.step)
    return p
