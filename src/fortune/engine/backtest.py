"""High-level backtest orchestration: config -> strategy -> targets -> simulation -> metrics."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ..analytics.metrics import compute_metrics, relative_metrics
from ..config.schema import Config
from ..data.bundle import DataBundle, load_bundle
from ..data.panel import bars_per_year, to_ns
from ..data.universe import build_universe
from ..features.library import realized_vol
from ..portfolio.construct import build_targets
from ..strategy.base import make_strategy
from .core import simulate_shares, simulate_weights

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    index: np.ndarray
    symbols: np.ndarray
    returns: np.ndarray
    equity: np.ndarray
    gross: np.ndarray
    net: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    metrics: dict[str, float]
    cash: np.ndarray | None = None
    positions: np.ndarray | None = None
    targets: np.ndarray | None = None
    trades: pl.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        m = self.metrics
        keys = ["total_return", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "calmar",
                "avg_gross", "ann_turnover", "ann_cost", "n_trades", "final_equity"]
        lines = [f"{k:>14}: {m.get(k, float('nan')):,.4f}" for k in keys if k in m]
        for k in ("beta", "alpha_ann", "info_ratio"):
            if k in m:
                lines.append(f"{k:>14}: {m[k]:,.4f}")
        return "\n".join(lines)

    def equity_frame(self) -> pl.DataFrame:
        return pl.DataFrame({
            "ts": self.index.astype("datetime64[ns]"), "equity": self.equity, "returns": self.returns,
            "gross": self.gross, "net": self.net, "turnover": self.turnover, "costs": self.costs,
        })


class Backtester:
    """Holds market data once and runs any number of configs against it (used by the optimisers)."""

    def __init__(self, cfg: Config, data: DataBundle | None = None) -> None:
        self.base_cfg = cfg
        self.data = data if data is not None else load_bundle(cfg)
        self._universe_cache: dict[str, np.ndarray] = {}
        self._sigma: np.ndarray | None = None
        self._last_valid: np.ndarray | None = None
        self._constraints: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._day_id: np.ndarray | None = None

    @property
    def market(self) -> str:
        return self.data.primary.meta.get("market", "us")

    def market_rules(self, cfg: Config, a: int, b: int) -> tuple:
        """Arrays for the kernel's market-rule arguments over rows [a, b)."""
        from ..data.calendar import market_tz, session_dates
        from ..market import cn as CN

        ex, P = cfg.execution, self.data.primary
        cn = self.market == "cn"
        use_limits = ex.price_limits if ex.price_limits is not None else cn
        t1 = ex.t_plus_one if ex.t_plus_one is not None else cn
        if self._day_id is None:
            self._day_id = session_dates(P.index, market_tz(self.market))
        days = self._day_id[a:b]
        if cn:
            tax = CN.sell_tax_rate(days, ex.sell_tax_bps)
            fee = CN.transfer_fee_rate(days, ex.transfer_fee_bps)
        else:
            tax = np.full(len(days), (ex.sell_tax_bps or 0.0) * 1e-4)
            fee = np.full(len(days), (ex.transfer_fee_bps or 0.0) * 1e-4)
        if use_limits:
            if ex.price not in self._constraints:
                if cn:
                    self._constraints[ex.price] = CN.trade_constraints(P, ex.price)
                else:  # generic: only suspended / zero-volume bars are blocked
                    v = np.asarray(P["volume"], dtype=np.float64) if "volume" in P else np.ones(P.shape)
                    blocked = np.isfinite(v) & (v <= 0)
                    self._constraints[ex.price] = (blocked, blocked)
            nb, ns = self._constraints[ex.price]
            nb, ns = np.ascontiguousarray(nb[a:b]), np.ascontiguousarray(ns[a:b])
        else:
            nb = ns = np.zeros((1, 1), dtype=np.bool_)
        return (bool(use_limits), nb, ns, bool(t1), np.ascontiguousarray(days, dtype=np.int64),
                np.ascontiguousarray(tax, dtype=np.float64), np.ascontiguousarray(fee, dtype=np.float64))

    # ------------------------------------------------------------------ helpers
    def _universe(self, cfg: Config) -> np.ndarray:
        key = json.dumps(cfg.universe.model_dump(), sort_keys=True)
        if key == json.dumps(self.base_cfg.universe.model_dump(), sort_keys=True) and self.data.universe is not None:
            return self.data.universe
        if key not in self._universe_cache:
            self._universe_cache[key] = build_universe(self.data.primary, cfg.universe, self.data.source, warn=False)
        return self._universe_cache[key]

    def _last_valid_rows(self) -> np.ndarray:
        if self._last_valid is None:
            fin = np.isfinite(np.asarray(self.data.primary.close))
            T = fin.shape[0]
            last = T - 1 - np.argmax(fin[::-1], axis=0)
            last[~fin.any(0)] = -1
            last[last == T - 1] = -1  # still trading at the end of the data: not a delisting
            self._last_valid = last.astype(np.int64)
        return self._last_valid

    def bars_per_year(self, cfg: Config) -> float:
        return cfg.backtest.bars_per_year or bars_per_year(self.data.primary.freq, self.data.primary.meta.get("market", "us"))

    def eval_range(self, cfg: Config) -> tuple[int, int]:
        idx = self.data.primary.index
        a = 0 if cfg.backtest.start is None else int(np.searchsorted(idx, to_ns(cfg.backtest.start), "left"))
        b = len(idx) if cfg.backtest.end is None else int(np.searchsorted(idx, to_ns(cfg.backtest.end, True), "right"))
        return a, b

    # ------------------------------------------------------------------ main entry points
    def targets(self, cfg: Config) -> tuple[np.ndarray, np.ndarray, Any]:
        strat = make_strategy(cfg.strategy.name, cfg.strategy.params)
        uni = self._universe(cfg)
        bundle = self.data if uni is self.data.universe else DataBundle(self.data.primary, self.data.extras, uni,
                                                                         self.data.source)
        raw = strat.generate(bundle)
        w, reb = build_targets(raw, strat.output, bundle.primary, uni, cfg.portfolio)
        return w, reb, strat

    def run(self, cfg: Config | None = None, a: int | None = None, b: int | None = None,
            light: bool = False) -> BacktestResult:
        """Run a backtest. ``[a, b)`` restricts the *evaluation* rows (signals still use earlier data).
        ``light`` skips positions / trades recording (used in optimisation)."""
        cfg = cfg or self.base_cfg
        w, reb, strat = self.targets(cfg)
        ea, eb = self.eval_range(cfg)
        a = ea if a is None else max(a, ea)
        b = eb if b is None else min(b, eb)
        return self.simulate(cfg, w, reb, a, b, light, strategy_name=strat.name)

    def simulate(self, cfg: Config, w: np.ndarray, reb: np.ndarray, a: int, b: int, light: bool = False,
                 strategy_name: str = "") -> BacktestResult:
        P = self.data.primary
        ex, bt = cfg.execution, cfg.backtest
        bpy = self.bars_per_year(cfg)
        msgs: list[str] = []
        if ex.delay == 0 and ex.price == "close":
            msgs.append("execution.delay=0 with price=close fills at the signal bar's close: look-ahead risk")
        sl = slice(a, b)
        close = np.ascontiguousarray(P.close[sl], dtype=np.float64)
        opens = np.ascontiguousarray(P["open"][sl] if "open" in P else P.close[sl], dtype=np.float64)
        rebs = np.ascontiguousarray(reb[sl])
        tw = np.ascontiguousarray(w[sl])
        rules = self.market_rules(cfg, a, b)
        if bt.engine == "weights":
            # approximation: proportional costs only (no lots / limits / T+1); taxes averaged per unit traded
            cost = (ex.slippage_bps + ex.commission_bps) * 1e-4 + 0.5 * float(np.mean(rules[5])) + float(np.mean(rules[6]))
            ret, gross, net, turn = simulate_weights(tw, rebs, opens, close, ex.delay, ex.price == "open", cost,
                                                     ex.allow_short, ex.borrow_bps_annual * 1e-4 / bpy)
            equity = bt.init_cash * np.cumprod(1 + ret)
            costs = turn * cost * np.r_[bt.init_cash, equity[:-1]]
            metrics = compute_metrics(ret, bpy, bt.risk_free, gross, net, turn, turn * cost, None, bt.init_cash)
            res = BacktestResult(P.index[sl], P.symbols, ret, equity, gross, net, turn, costs, metrics, warnings=msgs,
                                 targets=None if light else tw)
        else:
            vol = np.ascontiguousarray(P["volume"][sl] if "volume" in P else np.full(close.shape, np.nan), dtype=np.float64)
            if ex.impact_coef > 0:
                if self._sigma is None:
                    self._sigma = realized_vol(P.close, 20)
                sigma = np.ascontiguousarray(self._sigma[sl])
            else:
                sigma = np.empty((1, 1))
            last_valid = self._last_valid_rows() - a
            last_valid[(last_valid < 0) | (last_valid >= b - a)] = -1
            px = opens if ex.price == "open" else close
            rec_pos = bt.record_positions and not light
            rec_tr = bt.record_trades and not light
            (equity, cash, gross, net, turn, costs, pos, tt, ta, tq, tp, tc, overflow) = simulate_shares(
                tw, rebs, px, close, vol, sigma, last_valid,
                bt.init_cash, ex.delay, ex.commission_bps, ex.commission_per_share, ex.min_commission,
                ex.slippage_bps, ex.impact_coef, ex.max_participation or 0.0, ex.rebalance_threshold,
                ex.min_trade_value, ex.fractional, ex.lot_size, ex.allow_short,
                ex.borrow_bps_annual * 1e-4 / bpy, ex.cash_rate_annual / bpy, ex.margin_rate_annual / bpy,
                ex.close_on_delist, rec_pos, rec_tr, bt.max_trades if rec_tr else 1, *rules)
            if overflow:
                msgs.append(f"trade log truncated at backtest.max_trades={bt.max_trades}")
            prev = np.r_[bt.init_cash, equity[:-1]]
            with np.errstate(invalid="ignore", divide="ignore"):
                ret = np.where(prev > 0, equity / prev - 1.0, np.nan)
                cost_frac = np.where(prev > 0, costs / prev, 0.0)
            trades = None
            if rec_tr:
                trades = pl.DataFrame({
                    "ts": P.index[sl][tt].astype("datetime64[ns]"), "symbol": P.symbols[ta], "qty": tq,
                    "price": tp, "commission": tc,
                })
            metrics = compute_metrics(ret, bpy, bt.risk_free, gross, net, turn, cost_frac,
                                      len(tt) if rec_tr else None, bt.init_cash)
            res = BacktestResult(P.index[sl], P.symbols, ret, equity, gross, net, turn, costs, metrics, cash=cash,
                                 positions=pos if rec_pos else None, targets=None if light else tw, trades=trades,
                                 warnings=msgs)
        if bt.benchmark and bt.benchmark in set(P.symbols):
            j = int(np.flatnonzero(P.symbols == bt.benchmark)[0])
            c = np.asarray(P.close[sl, j], dtype=np.float64)
            bench = np.r_[np.nan, c[1:] / c[:-1] - 1]
            res.metrics.update(relative_metrics(res.returns, bench, bpy))
            res.meta["benchmark_returns"] = bench
        res.meta.update({"strategy": strategy_name, "bars_per_year": bpy, "freq": P.freq, "rows": (a, b)})
        for m in msgs:
            log.warning(m)
        return res


def run_backtest(cfg: Config, data: DataBundle | None = None) -> BacktestResult:
    return Backtester(cfg, data).run()
