"""Every strategy (and the portfolio layer) must be causal: changing data after row t0 must not change
any output at rows <= t0."""
import numpy as np
import pytest

from fortune.config import load_config
from fortune.config.schema import PortfolioConfig, UniverseConfig
from fortune.data.bundle import DataBundle
from fortune.data.panel import Panel
from fortune.data.sources.synthetic import generate_daily, generate_intraday
from fortune.config.schema import SyntheticConfig
from fortune.data.universe import build_universe
from fortune.portfolio.construct import build_targets
from fortune.strategy import make_strategy

UNI = UniverseConfig(min_price=1, min_dollar_volume=1e5, min_history=20, top_n_liquid=40, warn_survivorship=False)


def perturb(p: Panel, t0: int, seed: int = 5) -> Panel:
    r = np.random.default_rng(seed)
    f = {k: np.array(v, dtype=np.float64, copy=True) for k, v in p.fields.items()}
    shock = np.exp(r.normal(0, 0.2, (p.T - t0 - 1, p.N)))
    for k in ("open", "high", "low", "close"):
        f[k][t0 + 1:] *= shock
    f["volume"][t0 + 1:] *= r.uniform(0.2, 5, (p.T - t0 - 1, p.N))
    return Panel(p.index.copy(), p.symbols, f, p.freq)


def bundle(p: Panel, extras=None) -> DataBundle:
    return DataBundle(p, extras or {}, build_universe(p, UNI, "synthetic"), "synthetic")


@pytest.fixture(scope="module")
def daily():
    return generate_daily(SyntheticConfig(n_assets=50, n_bars=600, seed=9, cointegrated_pairs=3))


CASES = [
    ("ma_cross", {"fast": 5, "slow": 30, "band": 0.01, "sizing": "inverse_vol"}, {}),
    ("ma_cross", {"fast": 5, "slow": 30, "sizing": "vol_target", "allow_short": True}, {"vol_target": 0.1}),
    ("donchian", {"entry_window": 30, "exit_window": 10, "stop_atr": 2, "allow_short": True}, {}),
    ("rsi_reversion", {"trend_filter": 50, "max_hold": 10, "sizing": "equal_active"}, {"smoothing_halflife": 3}),
    ("multi_factor", {"factors": [
        {"name": "momentum", "params": {"lookback": 60, "skip": 5}},
        {"name": "residual_momentum", "params": {"lookback": 60, "skip": 5, "beta_window": 60}},
        {"name": "low_volatility"}, {"name": "volume_trend"}, {"name": "atr_pct"}, {"name": "price_to_high"},
        {"name": "zscore_price"}, {"name": "ma_ratio"}, {"name": "vol_adj_momentum", "params": {"lookback": 60}}],
        "smoothing_span": 5},
     {"scheme": "top_k", "long_k": 5, "short_k": 5, "long_only": False, "weighting": "inverse_vol", "rebalance": "W",
      "vol_target": 0.1}),
    ("multi_factor", {"transform": "rank"}, {"scheme": "rank", "long_only": False}),
    ("pairs", {"pairs": [["S0001", "S0000"], ["S0003", "S0002"]]}, {}),
    ("pairs", {"formation_window": 120, "reselect_every": 40, "min_corr": 0.3, "max_pairs": 4}, {}),
    ("ml_signal", {"train_window": 150, "retrain_every": 30, "horizon": 3}, {"scheme": "quantile", "long_only": False}),
]


@pytest.mark.parametrize("name,params,port", CASES)
@pytest.mark.parametrize("t0", [350, 470])
def test_daily_strategies_causal(daily, name, params, port, t0):
    strat = make_strategy(name, params)
    pc = PortfolioConfig(**port)
    a = bundle(daily)
    b = bundle(perturb(daily, t0))
    ra, rb = strat.generate(a), strat.generate(b)
    np.testing.assert_allclose(ra[: t0 + 1], rb[: t0 + 1], equal_nan=True, err_msg=f"{name} raw output leaks")
    wa, _ = build_targets(ra, strat.output, a.primary, a.universe, pc)
    wb, _ = build_targets(rb, strat.output, b.primary, b.universe, pc)
    np.testing.assert_allclose(wa[: t0 + 1], wb[: t0 + 1], equal_nan=True, err_msg=f"{name} targets leak")


def test_mixed_frequency_causal(daily):
    d = daily.select(list(daily.symbols[:12]))
    intr = generate_intraday(d, "15m", seed=1)
    t0 = intr.T - 200
    # perturb intraday bars after t0 and the daily bars whose sessions end after t0
    intr2 = perturb(intr, t0)
    cut = int(np.searchsorted(d.index, intr.index[t0], side="left"))
    d2 = perturb(d, cut - 1) if cut > 0 else d
    strat = make_strategy("daily_select_intraday", {"top_k": 3, "timing_window": 8,
                                                    "select_factors": [{"name": "momentum", "params": {"lookback": 20, "skip": 1}}]})
    ra = strat.generate(DataBundle(intr, {"1d": d}, None))
    rb = strat.generate(DataBundle(intr2, {"1d": d2}, None))
    np.testing.assert_allclose(ra[: t0 + 1], rb[: t0 + 1])
    assert np.abs(ra).sum() > 0


def test_align_uses_completed_bars_only(daily):
    d = daily.select(list(daily.symbols[:3]))
    intr = generate_intraday(d, "30m", seed=2)
    b = DataBundle(intr, {"1d": d}, None)
    aligned = b.align(np.asarray(d.close), "1d")
    # every intraday bar sees a daily close whose timestamp is <= the intraday bar's end
    pos = np.searchsorted(d.index, intr.index, side="right") - 1
    ok = pos >= 0
    np.testing.assert_allclose(aligned[ok], np.asarray(d.close)[pos[ok]])
    assert (d.index[pos[ok]] <= intr.index[ok]).all()
