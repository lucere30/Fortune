"""Parallel parameter search (grid / random / Optuna) over a shared, pre-loaded Backtester.

Workers are forked *after* the market data and JIT-compiled kernels are loaded in the parent, so they
share memory copy-on-write and start instantly. Each trial re-validates the full config, so search
spaces can touch any of strategy / portfolio / execution / universe / backtest parameters.
"""
from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import polars as pl
from pydantic import ValidationError

from ..config.loader import config_with
from ..config.schema import Config, OptimizeConfig
from ..engine.backtest import Backtester
from . import space as S
from .overfit import deflated_sharpe, pbo_cscv, sharpe_per_bar

log = logging.getLogger(__name__)

# state inherited by forked workers
_STATE: dict[str, Any] = {}


@dataclass
class Trial:
    number: int
    params: dict[str, Any]
    metrics: dict[str, float]
    returns: np.ndarray | None
    ok: bool = True
    error: str | None = None
    seconds: float = 0.0


@dataclass
class OptimizationResult:
    trials: list[Trial]
    table: pl.DataFrame
    best_params: dict[str, Any]
    best_metrics: dict[str, float]
    objective: list[str]
    directions: list[str]
    overfit: dict[str, Any] = field(default_factory=dict)
    elapsed: float = 0.0

    def top(self, n: int = 20) -> pl.DataFrame:
        col = "robust_score" if "robust_score" in self.table.columns else "score"
        return self.table.filter(pl.col("feasible")).sort(col, descending=True, nulls_last=True).head(n)


# ---------------------------------------------------------------------------- evaluation
def _evaluate(number: int, params: dict[str, Any]) -> Trial:
    bt: Backtester = _STATE["bt"]
    base: Config = _STATE["cfg"]
    a, b = _STATE["rows"]
    t0 = time.perf_counter()
    try:
        cfg = config_with(base, params)
        res = bt.run(cfg, a, b, light=True)
        rets = res.returns.astype(np.float32) if _STATE["store_returns"] else None
        return Trial(number, params, res.metrics, rets, True, None, time.perf_counter() - t0)
    except (ValidationError, ValueError, KeyError) as e:
        return Trial(number, params, {}, None, False, f"{type(e).__name__}: {e}".splitlines()[0][:300],
                     time.perf_counter() - t0)


def _evaluate_star(args):
    return _evaluate(*args)


def _n_jobs(n: int) -> int:
    cpus = os.cpu_count() or 1
    return cpus if n in (-1, 0) else max(1, min(n, cpus))


def _worker_init(threads: int) -> None:
    """Split cores between processes and numba threads (avoid n_jobs x n_cores oversubscription)."""
    import numba

    numba.set_num_threads(threads)


class _Pool:
    """fork()-based pool: workers inherit the loaded data and compiled kernels copy-on-write.

    Python >= 3.12 warns when forking a process that has threads. Here the only threads are idle
    numba 'workqueue' workers (fork-safe, see fortune/__init__.py) and polars' pool, which the worker
    code path deliberately never touches (calendar maths is numpy-only, files are read in the parent).
    """

    def __init__(self, n_jobs: int) -> None:
        import warnings

        self.n = n_jobs
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*use of fork\\(\\) may lead to deadlocks.*",
                                    category=DeprecationWarning)
            self.pool = (mp.get_context("fork").Pool(n_jobs, initializer=_worker_init,
                                                     initargs=(max(1, (os.cpu_count() or 1) // n_jobs),))
                         if n_jobs > 1 else None)

    def map(self, items: list[tuple[int, dict]]) -> list[Trial]:
        if self.pool is None:
            return [_evaluate(*it) for it in items]
        return self.pool.map(_evaluate_star, items, chunksize=max(1, len(items) // (self.n * 4)))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()


# ---------------------------------------------------------------------------- scoring
def _objectives(oc: OptimizeConfig) -> tuple[list[str], list[str]]:
    objs = [oc.objective] if isinstance(oc.objective, str) else list(oc.objective)
    dirs = [oc.direction] * len(objs) if isinstance(oc.direction, str) else list(oc.direction)
    if len(dirs) != len(objs):
        raise ValueError("optimize.direction must match optimize.objective length")
    return objs, dirs


def _feasible(t: Trial, oc: OptimizeConfig) -> bool:
    if not t.ok:
        return False
    for k, c in oc.constraints.items():
        v = t.metrics.get(k, float("nan"))
        if not np.isfinite(v):
            return False
        if c.min is not None and v < c.min:
            return False
        if c.max is not None and v > c.max:
            return False
    return True


def _score(t: Trial, objs: list[str], dirs: list[str]) -> float:
    """Scalar used for ranking: first objective, sign-adjusted so higher is better."""
    v = t.metrics.get(objs[0], float("nan"))
    if not np.isfinite(v):
        return -math.inf
    return v if dirs[0] == "maximize" else -v


def _neighborhood_scores(df: pl.DataFrame, keys: list[str], k: int) -> np.ndarray:
    """Average score of each trial and its k nearest neighbours in normalised parameter space."""
    n = df.height
    if n == 0:
        return np.array([])
    cols = []
    for key in keys:
        s = df[key]
        if s.dtype.is_numeric() and s.dtype != pl.Boolean:
            x = s.cast(pl.Float64).to_numpy()
            rng = np.nanmax(x) - np.nanmin(x)
            cols.append((x - np.nanmin(x)) / rng if rng > 0 else np.zeros(n))
        else:
            codes = s.cast(pl.Utf8).to_numpy()
            cols.append(codes)
    score = df["score"].to_numpy()
    out = np.empty(n)
    for i in range(n):
        d = np.zeros(n)
        for c in cols:
            if c.dtype.kind == "f":
                d += (c - c[i]) ** 2
            else:
                d += (c != c[i]).astype(float)
        nn = np.argsort(d)[: k + 1]
        vals = score[nn]
        vals = vals[np.isfinite(vals)]
        out[i] = vals.mean() if len(vals) else -np.inf
    return out


# ---------------------------------------------------------------------------- main
def optimize(cfg: Config, bt: Backtester | None = None, rows: tuple[int | None, int | None] = (None, None),
             progress: Callable[[int, int, Trial], None] | None = None) -> OptimizationResult:
    oc = cfg.optimize
    if not oc.space:
        raise ValueError("optimize.space is empty")
    bt = bt or Backtester(cfg)
    objs, dirs = _objectives(oc)
    _STATE.update(bt=bt, cfg=cfg, rows=rows, store_returns=oc.store_returns)
    t_start = time.perf_counter()

    # warm-up in the parent: JIT compile + feature cache, inherited by forked workers
    _evaluate(-1, {})

    n_jobs = _n_jobs(oc.n_jobs)
    trials: list[Trial] = []
    pool = _Pool(n_jobs)
    try:
        if oc.method in ("grid", "random"):
            plist = S.grid(oc.space, oc.grid_points) if oc.method == "grid" else S.sample(oc.space, oc.n_trials, oc.seed)
            if oc.method == "grid" and len(plist) > 100_000:
                log.warning("grid has %d points; consider method=random/optuna", len(plist))
            batch = max(n_jobs * 8, 32)
            for i in range(0, len(plist), batch):
                chunk = [(i + j, p) for j, p in enumerate(plist[i:i + batch])]
                for t in pool.map(chunk):
                    trials.append(t)
                    if progress:
                        progress(len(trials), len(plist), t)
        else:
            trials = _optuna(oc, objs, dirs, pool, n_jobs, progress)
    finally:
        pool.close()

    keys = list(oc.space)
    rows_ = []
    for t in trials:
        row = {"trial": t.number, **{k: t.params.get(k) for k in keys}, **t.metrics, "ok": t.ok,
               "error": t.error, "seconds": t.seconds}
        row["feasible"] = _feasible(t, oc)
        row["score"] = _score(t, objs, dirs) if row["feasible"] else -math.inf
        rows_.append(row)
    table = pl.DataFrame(rows_, infer_schema_length=None)
    if oc.select == "neighborhood" and table.height:
        table = table.with_columns(pl.Series("robust_score", _neighborhood_scores(table, keys, oc.neighborhood_k)))
        rank_col = "robust_score"
    else:
        rank_col = "score"
    feas = table.filter(pl.col("feasible"))
    if feas.height == 0:
        raise RuntimeError("no feasible trial (check constraints / errors column)")
    best_row = feas.sort(rank_col, descending=True).row(0, named=True)
    best = next(t for t in trials if t.number == best_row["trial"])

    overfit: dict[str, Any] = {}
    if oc.store_returns:
        ok = [t for t in trials if t.ok and t.returns is not None]
        if len(ok) >= 2:
            R = np.column_stack([t.returns for t in ok]).astype(np.float64)
            srs = np.array([sharpe_per_bar(R[:, i]) for i in range(R.shape[1])])
            overfit["deflated_sharpe"] = deflated_sharpe(best.returns.astype(np.float64), srs, len(ok))
            overfit["pbo"] = pbo_cscv(R, oc.pbo_splits)
    return OptimizationResult(trials, table, best.params, best.metrics, objs, dirs, overfit,
                              time.perf_counter() - t_start)


def _optuna(oc: OptimizeConfig, objs, dirs, pool: _Pool, n_jobs: int, progress) -> list[Trial]:
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise ImportError("method=optuna needs `pip install optuna`") from e
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    samplers = {
        "tpe": lambda: optuna.samplers.TPESampler(seed=oc.seed, multivariate=True, constant_liar=True),
        "cmaes": lambda: optuna.samplers.CmaEsSampler(seed=oc.seed),
        "random": lambda: optuna.samplers.RandomSampler(seed=oc.seed),
        "nsga2": lambda: optuna.samplers.NSGAIISampler(seed=oc.seed),
        "qmc": lambda: optuna.samplers.QMCSampler(seed=oc.seed),
    }
    multi = len(objs) > 1
    study = optuna.create_study(directions=dirs if multi else None, direction=None if multi else dirs[0],
                                sampler=samplers[oc.sampler]())
    batch = oc.batch_size or n_jobs
    trials: list[Trial] = []
    worst = [(-1e12 if d == "maximize" else 1e12) for d in dirs]
    while len(trials) < oc.n_trials:
        k = min(batch, oc.n_trials - len(trials))
        ots = [study.ask() for _ in range(k)]
        items = [(ot.number, S.suggest(ot, oc.space)) for ot in ots]
        for ot, t in zip(ots, pool.map(items)):
            vals = []
            for o, w in zip(objs, worst):
                v = t.metrics.get(o, float("nan")) if t.ok else float("nan")
                vals.append(v if np.isfinite(v) and _feasible(t, oc) else w)
            study.tell(ot, vals if multi else vals[0])
            trials.append(t)
            if progress:
                progress(len(trials), oc.n_trials, t)
    return trials
