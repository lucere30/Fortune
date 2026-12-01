import sys

import numpy as np
import pytest

from fortune.config import config_with
from fortune.optimize import deflated_sharpe, fold_ranges, grid, optimize, pbo_cscv, walk_forward
from fortune.optimize.overfit import expected_max_sharpe
from fortune.config.schema import ParamSpec
from fortune.ml.models import purged_walk_forward


def test_grid_expansion():
    sp = {"a": ParamSpec(type="int", low=1, high=5, step=2), "b": ParamSpec(type="categorical", choices=["x", "y"]),
          "c": ParamSpec(type="float", low=0.1, high=1.0, log=True)}
    g = grid(sp, n_points=3)
    assert len(g) == 3 * 2 * 3
    assert {p["a"] for p in g} == {1, 3, 5}


@pytest.mark.parametrize("method", ["grid", "random", "optuna"])
def test_optimize_parallel(bt, small_cfg, method):
    cfg = config_with(small_cfg, {"optimize": {
        "method": method, "n_trials": 12, "n_jobs": 2, "grid_points": 3, "pbo_splits": 6,
        "space": {"strategy.params.fast": {"type": "int", "low": 5, "high": 15, "step": 5},
                  "strategy.params.slow": {"type": "int", "low": 30, "high": 60, "step": 15}}}})
    res = optimize(cfg, bt)
    assert res.table.height == (9 if method == "grid" else 12)
    assert set(res.best_params) == {"strategy.params.fast", "strategy.params.slow"}
    assert "pbo" in res.overfit and 0 <= res.overfit["pbo"]["pbo"] <= 1
    # best trial is reproducible single-process
    again = bt.run(config_with(cfg, res.best_params), light=True)
    assert again.metrics["sharpe"] == pytest.approx(res.best_metrics["sharpe"], rel=1e-9)


def test_invalid_trials_are_recorded_not_fatal(bt, small_cfg):
    cfg = config_with(small_cfg, {"optimize": {"method": "grid", "n_jobs": 1, "store_returns": False, "space": {
        "strategy.params.fast": {"type": "int", "low": 10, "high": 50, "step": 40},
        "strategy.params.slow": {"type": "int", "low": 40, "high": 40}}}})
    res = optimize(cfg, bt)
    assert res.table.filter(~res.table["ok"]).height == 1  # fast=50 >= slow=40 fails validation


def test_neighborhood_selection(bt, small_cfg):
    cfg = config_with(small_cfg, {"optimize": {"method": "grid", "n_jobs": 2, "select": "neighborhood",
                                               "neighborhood_k": 2, "store_returns": False, "space": {
        "strategy.params.fast": {"type": "int", "low": 5, "high": 20, "step": 5}}}})
    res = optimize(cfg, bt)
    assert "robust_score" in res.table.columns


def test_pbo_and_dsr_on_noise():
    r = np.random.default_rng(0).normal(0, 0.01, (2000, 50))
    p = pbo_cscv(r, 10)
    assert 0.2 < p["pbo"] < 0.8              # pure noise: best IS is a coin flip OOS
    srs = r.mean(0) / r.std(0, ddof=1)
    best = int(np.argmax(srs))
    d = deflated_sharpe(r[:, best], srs, 50)
    assert d["dsr"] < 0.9                    # the "best" noise strategy is not significant after deflation
    assert expected_max_sharpe(srs.var(ddof=1), 50) > 0


def test_pbo_low_for_real_skill():
    g = np.random.default_rng(1)
    r = g.normal(0, 0.01, (2000, 30))
    r += np.linspace(0, 0.002, 30)          # monotone true skill across configurations
    assert pbo_cscv(r, 10)["pbo"] < 0.1


def test_fold_ranges_and_purge():
    f = fold_ranges(0, 1000, 300, 100, 100, False)
    assert f[0] == ((0, 300), (300, 400)) and f[-1][1][1] == 1000
    for tr, te in purged_walk_forward(500, 100, 50, horizon=5, embargo=2):
        assert tr.max() + 5 + 2 < te.min()


def test_walk_forward(bt, small_cfg):
    cfg = config_with(small_cfg, {
        "optimize": {"method": "grid", "n_jobs": 2, "store_returns": False,
                     "space": {"strategy.params.fast": {"type": "int", "low": 5, "high": 15, "step": 10}}},
        "walk_forward": {"train_bars": 300, "test_bars": 150}})
    wf = walk_forward(cfg, bt)
    assert len(wf.folds) == 3 and len(wf.oos_returns) == 400   # last test window is partial (600-700)
    assert np.isfinite(wf.oos_metrics["sharpe"])


@pytest.mark.parametrize("method", ["grid", "optuna"])
def test_spawn_workers_match_fork(bt, small_cfg, method, monkeypatch):
    """Windows / macOS path: spawned workers memory-map the parent's data and give identical results."""
    cfg = config_with(small_cfg, {"optimize": {
        "method": method, "n_trials": 6, "n_jobs": 2, "grid_points": 3, "seed": 1, "pbo_splits": 6,
        "space": {"strategy.params.fast": {"type": "int", "low": 5, "high": 15, "step": 5}}}})
    monkeypatch.setenv("FORTUNE_MP_START", "spawn")
    b = optimize(cfg, bt)
    if sys.platform.startswith("linux"):
        monkeypatch.setenv("FORTUNE_MP_START", "fork")
        a = optimize(cfg, bt)
    else:  # no fork on Windows: compare with an in-process run instead
        a = optimize(config_with(cfg, {"optimize.n_jobs": 1}), bt)
    assert a.best_params == b.best_params
    sa = a.table.sort("trial")["sharpe"].to_numpy()
    sb = b.table.sort("trial")["sharpe"].to_numpy()
    np.testing.assert_allclose(sa, sb, rtol=1e-12)


def test_spawn_walk_forward(bt, small_cfg, monkeypatch):
    monkeypatch.setenv("FORTUNE_MP_START", "spawn")
    cfg = config_with(small_cfg, {
        "optimize": {"method": "grid", "n_jobs": 2, "store_returns": False,
                     "space": {"strategy.params.fast": {"type": "int", "low": 5, "high": 15, "step": 10}}},
        "walk_forward": {"train_bars": 300, "test_bars": 150}})
    wf = walk_forward(cfg, bt)
    assert len(wf.folds) == 3


def test_cancel_optimisation(bt, small_cfg):
    from fortune.optimize.search import Cancelled
    cfg = config_with(small_cfg, {"optimize": {"method": "grid", "n_jobs": 1, "store_returns": False, "space": {
        "strategy.params.fast": {"type": "int", "low": 5, "high": 35, "step": 1}}}})
    with pytest.raises(Cancelled):
        optimize(cfg, bt, should_stop=lambda: True)
