import numpy as np
import pytest

from fortune.config import config_with, load_config
from fortune.config.schema import ExecutionConfig
from fortune.data.bundle import DataBundle
from fortune.data.panel import Panel
from fortune.engine import Backtester


def one_asset(prices_open, prices_close, volume=1e9):
    T = len(prices_close)
    idx = (np.arange(T) + 1) * 86_400_000_000_000
    f = {"open": np.array(prices_open, float)[:, None], "close": np.array(prices_close, float)[:, None],
         "high": np.maximum(prices_open, prices_close)[:, None] * 1.0, "low": np.minimum(prices_open, prices_close)[:, None] * 1.0,
         "volume": np.full((T, 1), volume)}
    return Panel(idx, np.array(["A"]), f, "1d")


class Const:  # minimal strategy stub
    pass


def run_const(panel, weight, **ex):
    from fortune.strategy.base import Strategy, StrategyParams, register

    @register("_const_test")
    class C(Strategy):
        Params = StrategyParams

        def generate(self, data):
            return np.full(data.primary.shape, weight)

    cfg = load_config(tree={"strategy": {"name": "_const_test"},
                            "universe": {"warn_survivorship": False},
                            "execution": {"slippage_bps": 0, "commission_bps": 0, "commission_per_share": 0,
                                          "min_commission": 0, **ex}})
    bt = Backtester(cfg, DataBundle(panel, {}, np.isfinite(panel.close), "synthetic"))
    return bt.run(cfg)


def test_buy_and_hold_matches_prices():
    o = [10, 11, 12, 13, 14]
    c = [10.5, 11.5, 12.5, 13.5, 14.5]
    res = run_const(one_asset(o, c), 1.0)
    # signal at bar 0 close, filled at bar 1 open (11), then marked at closes
    shares = 1e6 / 11
    np.testing.assert_allclose(res.equity[1:], 1e6 + shares * (np.array(c[1:]) - 11), rtol=1e-12)
    assert res.equity[0] == 1e6
    assert res.metrics["n_trades"] == 1


def test_costs_reduce_equity_exactly():
    o = [10, 10, 10, 10]
    c = [10, 10, 10, 10]
    res = run_const(one_asset(o, c), 1.0, slippage_bps=10, commission_bps=5, rebalance_threshold=0.01)
    assert res.metrics["n_trades"] == 1
    fill = 10 * 1.001
    q = 1e6 / 10
    expected = 1e6 - q * (fill - 10) - q * fill * 5e-4
    np.testing.assert_allclose(res.equity[-1], expected, rtol=1e-12)


def test_no_short_when_disallowed():
    res = run_const(one_asset([10] * 5, [10, 9, 8, 7, 6]), -1.0, allow_short=False)
    assert res.metrics["n_trades"] == 0 and res.equity[-1] == 1e6


def test_short_profits_on_decline():
    res = run_const(one_asset([10] * 5, [10, 9, 8, 7, 6]), -1.0, allow_short=True)
    assert res.equity[-1] > 1e6


def test_participation_cap_limits_fill():
    res = run_const(one_asset([10] * 4, [10] * 4, volume=1000), 1.0, max_participation=0.1)
    pos = res.positions[:, 0]
    assert pos[1] == pytest.approx(100) and pos[2] == pytest.approx(200)


def test_lots_and_delisting():
    o = [10, 10, 10, np.nan, np.nan]
    c = [10, 10, 10, np.nan, np.nan]
    p = one_asset(o, c)
    res = run_const(p, 1.0, fractional=False, lot_size=100)
    assert res.positions[1, 0] % 100 == 0
    assert res.positions[2, 0] == 0  # liquidated on its last trading bar
    assert res.equity[-1] == pytest.approx(1e6)


def test_weights_engine_close_to_shares_engine(bt, small_cfg):
    cfg = config_with(small_cfg, {"execution.max_participation": None, "execution.impact_coef": 0.0,
                                  "execution.commission_per_share": 0.0, "execution.min_commission": 0.0,
                                  "execution.rebalance_threshold": 0.0, "execution.slippage_bps": 2.0})
    a = bt.run(cfg)
    b = bt.run(config_with(cfg, {"backtest.engine": "weights"}))
    assert abs(a.metrics["total_return"] - b.metrics["total_return"]) < 0.02 * (1 + abs(a.metrics["total_return"]))
    assert np.corrcoef(np.nan_to_num(a.returns), np.nan_to_num(b.returns))[0, 1] > 0.98


def test_eval_window(bt, small_cfg):
    cfg = config_with(small_cfg, {"backtest.start": "2016-01-04"})
    r = bt.run(cfg)
    assert r.index[0] >= np.datetime64("2016-01-04").astype("datetime64[ns]").astype(np.int64)
    assert r.equity[0] == pytest.approx(cfg.backtest.init_cash, rel=1e-6)
