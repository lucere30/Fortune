"""Walk-forward optimisation: optimise on a train window, trade the next test window out-of-sample."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ..analytics.metrics import compute_metrics
from ..config.loader import config_with
from ..config.schema import Config
from ..engine.backtest import Backtester
from .search import make_pool, optimize

log = logging.getLogger(__name__)


@dataclass
class Fold:
    k: int
    train: tuple[int, int]
    test: tuple[int, int]
    best_params: dict[str, Any]
    is_metrics: dict[str, float]
    oos_metrics: dict[str, float]


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    oos_index: np.ndarray
    oos_returns: np.ndarray
    oos_metrics: dict[str, float]
    summary: dict[str, Any] = field(default_factory=dict)

    def table(self) -> pl.DataFrame:
        rows = []
        for f in self.folds:
            rows.append({"fold": f.k, "train_start": f.train[0], "train_end": f.train[1], "test_start": f.test[0],
                         "test_end": f.test[1], **{f"p:{k}": v for k, v in f.best_params.items()},
                         "is_sharpe": f.is_metrics.get("sharpe"), "oos_sharpe": f.oos_metrics.get("sharpe"),
                         "oos_return": f.oos_metrics.get("total_return"),
                         "oos_mdd": f.oos_metrics.get("max_drawdown")})
        return pl.DataFrame(rows, infer_schema_length=None)


def fold_ranges(a: int, b: int, train: int, test: int, step: int, anchored: bool) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    out = []
    s = a
    while True:
        tr_lo = a if anchored else s
        tr_hi = s + train
        te_hi = min(tr_hi + test, b)
        if tr_hi >= b or te_hi <= tr_hi:
            break
        out.append(((tr_lo, tr_hi), (tr_hi, te_hi)))
        s += step
    return out


def walk_forward(cfg: Config, bt: Backtester | None = None, progress=None, should_stop=None) -> WalkForwardResult:
    bt = bt or Backtester(cfg)
    wf = cfg.walk_forward
    a, b = bt.eval_range(cfg)
    folds_r = fold_ranges(a, b, wf.train_bars, wf.test_bars, wf.step_bars or wf.test_bars, wf.anchored)
    if len(folds_r) < wf.min_folds:
        raise ValueError(f"only {len(folds_r)} folds fit in the data; reduce train_bars/test_bars")
    pool = make_pool(cfg, bt)  # one worker pool for all folds (spawned workers start only once)
    try:
        return _run_folds(cfg, bt, folds_r, pool, progress, should_stop)
    finally:
        pool.close()


def _run_folds(cfg, bt, folds_r, pool, progress, should_stop) -> WalkForwardResult:
    folds: list[Fold] = []
    oos_r: list[np.ndarray] = []
    oos_i: list[np.ndarray] = []
    bpy = bt.bars_per_year(cfg)
    for k, ((tl, th), (sl, sh)) in enumerate(folds_r):
        opt = optimize(cfg, bt, rows=(tl, th), pool=pool, should_stop=should_stop)
        best_cfg = config_with(cfg, opt.best_params)
        res = bt.run(best_cfg, sl, sh, light=True)
        folds.append(Fold(k, (tl, th), (sl, sh), opt.best_params, opt.best_metrics, res.metrics))
        oos_r.append(res.returns)
        oos_i.append(res.index)
        if progress:
            progress(k + 1, len(folds_r), folds[-1])
        log.info("fold %d: IS sharpe %.2f -> OOS sharpe %.2f  %s", k, opt.best_metrics.get("sharpe", np.nan),
                 res.metrics.get("sharpe", np.nan), opt.best_params)
    R = np.concatenate(oos_r)
    I = np.concatenate(oos_i)
    m = compute_metrics(R, bpy, cfg.backtest.risk_free)
    is_sr = np.array([f.is_metrics.get("sharpe", np.nan) for f in folds])
    oos_sr = np.array([f.oos_metrics.get("sharpe", np.nan) for f in folds])
    summary = {
        "n_folds": len(folds),
        "mean_is_sharpe": float(np.nanmean(is_sr)),
        "mean_oos_sharpe": float(np.nanmean(oos_sr)),
        "walk_forward_efficiency": float(np.nanmean(oos_sr) / np.nanmean(is_sr)) if np.nanmean(is_sr) else float("nan"),
        "share_positive_oos_folds": float(np.mean(oos_sr > 0)),
        "param_stability": _param_stability([f.best_params for f in folds]),
    }
    return WalkForwardResult(folds, I, R, m, summary)


def _param_stability(params: list[dict[str, Any]]) -> dict[str, float]:
    """Coefficient of variation of each numeric parameter across folds (lower = more stable)."""
    out = {}
    if not params:
        return out
    for k in params[0]:
        vals = [p.get(k) for p in params]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            arr = np.array(vals, dtype=float)
            mu = arr.mean()
            out[k] = float(arr.std() / abs(mu)) if mu else float("nan")
    return out
