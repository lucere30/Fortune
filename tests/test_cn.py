"""China A-share rules: boards, limits, fees, T+1, lots, calendar, adjustment maths, paper parity."""
import numpy as np
import polars as pl
import pytest

from fortune.config import config_with, load_config
from fortune.data.bundle import DataBundle
from fortune.data.calendar import local_day_time_ns, regular_session_mask, session_bar_offsets
from fortune.data.panel import Panel, bars_per_year
from fortune.engine import Backtester
from fortune.market import cn as CN
from fortune.strategy.base import Strategy, StrategyParams, register


def day(s):
    return int(np.datetime64(s, "D").astype(np.int64))


# ---------------------------------------------------------------------------- symbols / boards
@pytest.mark.parametrize("raw,norm,board", [
    ("sh600000", "600000.SH", "main"), ("sz.000001", "000001.SZ", "main"), ("300750", "300750.SZ", "chinext"),
    ("688981.SH", "688981.SH", "star"), ("bj830799", "830799.BJ", "bse"), ("002594", "002594.SZ", "main"),
    ("sh000300", "000300.SH", "index"),
])
def test_symbols_and_boards(raw, norm, board):
    assert CN.normalize_symbol(raw) == norm
    assert CN.board_of(raw) == board
    assert CN.to_tencent(norm) == norm.split(".")[1].lower() + norm.split(".")[0]


# ---------------------------------------------------------------------------- limits by date
def lim(board, st, d, k=-1, listing="1990-01-01"):
    up, dn = CN.limit_pcts(np.array([[board]]), np.array([[float(st)]]), np.array([day(d)]),
                           np.array([[k]]), np.array([[day(listing)]]))
    return float(up[0, 0]), float(dn[0, 0])


def test_limit_table():
    assert lim("main", 0, "2024-01-02") == (0.10, 0.10)
    assert lim("main", 1, "2026-07-03") == (0.05, 0.05)          # ST before the 2026-07-06 change
    assert lim("main", 1, "2026-07-06") == (0.10, 0.10)
    assert lim("chinext", 0, "2020-08-21") == (0.10, 0.10)
    assert lim("chinext", 0, "2020-08-24") == (0.20, 0.20)
    assert lim("chinext", 1, "2024-01-02") == (0.20, 0.20)
    assert lim("star", 0, "2021-01-04") == (0.20, 0.20)
    assert lim("bse", 1, "2023-01-04") == (0.30, 0.30)
    # new listings
    assert lim("star", 0, "2021-01-06", k=4, listing="2021-01-04") == (np.inf, np.inf)
    assert lim("star", 0, "2021-01-11", k=5, listing="2021-01-04") == (0.20, 0.20)
    assert lim("main", 0, "2023-04-10", k=0, listing="2023-04-10") == (np.inf, np.inf)
    assert lim("main", 0, "2022-03-01", k=0, listing="2022-03-01") == (0.44, 0.36)
    assert lim("main", 0, "2022-03-02", k=1, listing="2022-03-01") == (0.10, 0.10)
    assert lim("bse", 0, "2022-03-01", k=0, listing="2022-03-01") == (np.inf, np.inf)
    assert lim("bse", 0, "2022-03-02", k=1, listing="2022-03-01") == (0.30, 0.30)


def test_fee_schedules():
    d = np.array([day("2023-08-25"), day("2023-08-28"), day("2022-04-28"), day("2022-04-29")])
    np.testing.assert_allclose(CN.sell_tax_rate(d[:2]), [1e-3, 5e-4])
    np.testing.assert_allclose(CN.transfer_fee_rate(d[2:]), [2e-5, 1e-5])
    np.testing.assert_allclose(CN.sell_tax_rate(d, override_bps=3), 3e-4)


# ---------------------------------------------------------------------------- calendar
def test_cn_sessions():
    np.testing.assert_array_equal(session_bar_offsets(30, "cn"), [600, 630, 660, 690, 810, 840, 870, 900])
    assert bars_per_year("30m", "cn") == 242 * 8 and bars_per_year("1d", "cn") == 242
    ns = local_day_time_ns(np.array([day("2024-07-01")]), np.array([600.0, 700.0, 810.0, 900.0, 905.0]), "Asia/Shanghai")[0]
    np.testing.assert_array_equal(regular_session_mask(ns, 30, "cn"), [True, False, True, True, False])
    assert np.datetime64(int(ns[3]), "ns") == np.datetime64("2024-07-01T07:00")   # 15:00 Beijing = 07:00 UTC


# ---------------------------------------------------------------------------- engine with A-share rules
@register("_cn_const")
class _Const(Strategy):
    class Params(StrategyParams):
        w: float = 1.0
        flip_at: int = -1          # row from which the target becomes 0

    def generate(self, data):
        out = np.full(data.primary.shape, self.p.w)
        if self.p.flip_at >= 0:
            out[self.p.flip_at:] = 0.0
        return out


def cn_panel(opens, closes, days, sym="600000.SH", volume=1e9, minutes=900.0, preclose=None):
    idx = local_day_time_ns(np.array([day(d) for d in days]), minutes, "Asia/Shanghai")
    o = np.array(opens, float)[:, None]
    c = np.array(closes, float)[:, None]
    f = {"open": o, "close": c, "high": np.maximum(o, c), "low": np.minimum(o, c),
         "volume": np.full(c.shape, volume)}
    if preclose is not None:
        f["preclose_raw"] = np.array(preclose, float)[:, None]
    return Panel(idx, np.array([sym]), f, "1d", {"market": "cn"})


def run(panel, **kw):
    params = kw.pop("params", {})
    cfg = load_config(tree={"data": {"market": "cn"}, "strategy": {"name": "_cn_const", "params": params},
                            "universe": {"warn_survivorship": False},
                            "execution": {"slippage_bps": 0, "commission_bps": 0, "min_commission": 0, **kw}})
    return Backtester(cfg, DataBundle(panel, {}, np.isfinite(panel.close), "synthetic")).run(cfg)


def test_limit_up_open_blocks_buy():
    # day 2 opens at limit-up (10.00 * 1.1 = 11.00): no buy; day 3 opens normally: buy
    p = cn_panel([10, 11.0, 11.1, 11.2], [10, 11.0, 11.2, 11.3], ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04"])
    r = run(p)
    assert r.positions[1, 0] == 0 and r.positions[2, 0] > 0
    assert r.positions[2, 0] % 100 == 0


def test_limit_down_blocks_sell_and_suspension():
    p = cn_panel([10, 10, 9.0, 9.0, 9.1], [10, 10, 9.0, 9.1, 9.2],
                 ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05"])
    r = run(p, params={"flip_at": 1})           # buy on day 2, target 0 from row 1 -> sell on day 3
    assert r.positions[1, 0] > 0
    assert r.positions[2, 0] == r.positions[1, 0]  # day 3 opens at limit-down 9.00: cannot sell
    assert r.positions[3, 0] == 0                  # sold the next day


def test_stamp_duty_and_transfer_fee_exact():
    p = cn_panel([10] * 4, [10] * 4, ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04"])
    r = run(p, params={"flip_at": 2})              # buy on row 1, sell on row 3
    q = r.positions[1, 0]
    assert q == 100_000
    notional = q * 10
    expected = 1e6 - notional * 1e-5 - notional * 1e-5 - notional * 5e-4   # fee both ways + stamp duty on sell
    np.testing.assert_allclose(r.equity[-1], expected, rtol=1e-12)


def test_t_plus_one_intraday():
    # two 30-minute sessions on two days: buy at the 2nd bar of day 1, target 0 right after
    offs = session_bar_offsets(30, "cn")[:3]
    ds = [day("2024-07-01"), day("2024-07-02")]
    idx = local_day_time_ns(np.array(ds), offs, "Asia/Shanghai").ravel()
    n = len(idx)
    px = np.full((n, 1), 10.0)
    p = Panel(idx, np.array(["600000.SH"]), {"open": px, "close": px.copy(), "high": px.copy(), "low": px.copy(),
                                             "volume": np.full((n, 1), 1e9)}, "30m", {"market": "cn"})
    r = run(p, params={"flip_at": 1})
    pos = r.positions[:, 0]
    assert pos[1] > 0                     # bought at the 2nd bar of day 1
    assert pos[2] == pos[1]               # same session: T+1 forbids selling
    assert pos[3] == 0                    # first bar of day 2: sold
    r2 = run(p, params={"flip_at": 1}, t_plus_one=False)
    assert r2.positions[2, 0] == 0        # with the rule off it sells immediately


def test_odd_lot_full_exit_and_lot_rounding():
    p = cn_panel([10] * 5, [10] * 5, ["2024-07-01", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05"])
    r = run(p, params={"w": 0.1234})
    assert r.positions[1, 0] == 12300     # 0.1234 * 1e6 / 10 = 12340 -> 12300 (whole lots)


def test_adjustment_maths():
    from fortune.data.sources.cn import apply_factors, factor_asof
    raw = pl.DataFrame({"date": [np.datetime64("2024-06-12"), np.datetime64("2024-06-13"), np.datetime64("2024-06-14")],
                        "open": [10.8, 10.85, 10.1], "high": [10.9, 10.9, 10.2], "low": [10.7, 10.7, 10.0],
                        "close": [10.88, 10.80, 10.18], "volume": [1e6, 1e6, 1e6]}).with_columns(pl.col("date").cast(pl.Date))
    f = factor_asof(raw["date"], np.array([day("2023-06-14"), day("2024-06-14")]), np.array([126.6304912492630, 135.6620678000239]))
    out = apply_factors(raw, f, "000001.SZ")
    assert out["preclose_raw"].to_list()[1:] == [10.88, 10.08]       # 10.80 - 0.719 dividend -> 10.08
    np.testing.assert_allclose(out["close"].to_numpy(), raw["close"].to_numpy() * f)


# ---------------------------------------------------------------------------- whole-system checks
@pytest.fixture(scope="module")
def cn_bt(tmp_path_factory):
    cfg = load_config(tree={"data": {"market": "cn", "cache_dir": str(tmp_path_factory.mktemp("c")),
                                     "synthetic": {"n_assets": 60, "n_bars": 500, "seed": 5, "st_prob": 0.2,
                                                   "suspend_prob": 0.01}},
                            "strategy": {"name": "multi_factor", "params": {"factors": [
                                {"name": "momentum", "params": {"lookback": 40, "skip": 2}}]}},
                            "portfolio": {"scheme": "top_k", "long_k": 8, "rebalance": "W"},
                            "universe": {"exclude_st": True}})
    return Backtester(cfg)


def test_synthetic_cn_respects_limits(cn_bt):
    P = cn_bt.data.primary
    chg = np.asarray(P.close) / np.asarray(P["preclose_raw"]) - 1
    boards = np.array([CN.board_of(s) for s in P.symbols])
    for b, cap in (("main", 0.1), ("chinext", 0.2), ("star", 0.2), ("bse", 0.3)):
        if (boards == b).any():
            assert np.nanmax(np.abs(chg[:, boards == b])) <= cap + 0.006
    ticks = np.asarray(P.close) * 100
    assert np.nanmax(np.abs(ticks - np.round(ticks))) < 1e-6


def test_cn_backtest_rules_hold(cn_bt):
    r = cn_bt.run()
    t = r.trades
    assert t.height > 0
    buys = t.filter(pl.col("qty") > 0)["qty"].to_numpy()
    assert np.all(np.mod(buys, 100) == 0)
    assert r.positions.min() >= 0                              # never short
    uni = cn_bt.data.universe
    st = np.nan_to_num(np.asarray(cn_bt.data.primary["is_st"])) > 0
    assert not (uni & st).any()                                # exclude_st honoured


def test_cn_paper_replay_matches_backtest(cn_bt, tmp_path):
    from fortune.execution import SimBroker
    from fortune.live.runner import LiveRunner, ReplayFeed
    cfg = config_with(cn_bt.base_cfg, {"paper.lookback_bars": 10_000, "paper.state_dir": str(tmp_path),
                                       "execution.max_participation": None, "execution.impact_coef": 0.0})
    res = cn_bt.run(cfg)
    broker = SimBroker(cfg.backtest.init_cash, cfg.execution, 242.0, t_plus_one=True, use_limits=True)
    runner = LiveRunner(cfg, ReplayFeed(cn_bt.data, 0, cn_bt.data.primary.T), broker)
    runner.warmup = 1
    eq = np.array([e for _, e in runner.run()])
    runner.close()
    np.testing.assert_allclose(eq, res.equity, rtol=1e-9)
    st = runner.status()
    assert st["state"] == "stopped" and st["bars"] == cn_bt.data.primary.T
