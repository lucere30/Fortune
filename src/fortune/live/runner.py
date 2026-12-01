"""Bar-by-bar runner shared by paper trading and (later) live trading.

Every completed bar: update broker -> append to a rolling window -> run the *same* strategy and
portfolio code as the backtester on that window -> send the last row's target weights to the broker.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..config.schema import Config
from ..data.bundle import DataBundle
from ..data.calendar import market_tz, period_keys, session_dates
from ..data.panel import Panel, bars_per_year, freq_minutes, is_intraday
from ..data.universe import build_universe
from ..execution.broker import Broker, SimBroker
from ..portfolio.construct import build_targets
from ..strategy.base import make_strategy

log = logging.getLogger(__name__)


@dataclass
class BarEvent:
    ts: int                              # bar-complete time, ns UTC
    row: dict[str, np.ndarray]           # field -> (N,)
    next_ts: int | None                  # expected next bar-complete time (for calendar rebalancing)
    abs_index: int                       # running bar counter (aligns integer rebalance rules)
    delisted: set[str]


class ReplayFeed:
    """Replays a historical bundle bar by bar (paper-trading rehearsal / backtest parity checks)."""

    def __init__(self, bundle: DataBundle, start: int = 0, stop_row: int | None = None,
                 stop: threading.Event | None = None, pace_seconds: float = 0.0) -> None:
        self.bundle = bundle
        self.start, self.stop_row = start, (stop_row if stop_row is not None else bundle.primary.T)
        self.stop = stop or threading.Event()
        self.pace = pace_seconds
        P = bundle.primary
        fin = np.isfinite(np.asarray(P.close))
        T = fin.shape[0]
        last = T - 1 - np.argmax(fin[::-1], axis=0)
        last[~fin.any(0)] = -1
        last[last == T - 1] = -1
        self.last_valid = last

    @property
    def symbols(self) -> np.ndarray:
        return self.bundle.primary.symbols

    def history(self) -> tuple[Panel, int]:
        """Bars before the replay start (pre-loaded warm-up window)."""
        return self.bundle.primary.islice(0, self.start), 0

    def __iter__(self) -> Iterator[BarEvent]:
        P = self.bundle.primary
        for t in range(self.start, self.stop_row):
            if self.stop.is_set():
                return
            row = {f: np.asarray(v[t], dtype=np.float64) for f, v in P.fields.items()}
            nxt = int(P.index[t + 1]) if t + 1 < P.T else None
            dl = {P.symbols[j] for j in np.flatnonzero(self.last_valid == t)}
            yield BarEvent(int(P.index[t]), row, nxt, t, dl)
            if self.pace > 0:
                self.stop.wait(self.pace)


class PollingFeed:
    """Polls a data source for newly *completed* bars (primary frequency only).

    ``source``: 'alpaca' (US) or 'akshare' / 'baostock' (A-shares). Live polling has not been
    exercised end-to-end from this repository; replay mode is what the tests cover.
    """

    def __init__(self, cfg: Config, symbols: list[str], source: str, stop: threading.Event | None = None) -> None:
        self.cfg = cfg
        self.source = source
        self.symbols_ = np.array(symbols)
        self.freq = cfg.data.freq
        self.step_ns = int(freq_minutes(self.freq) * 60e9) if is_intraday(self.freq) else 86_400 * 10**9
        self.last_ts: int | None = None
        self.counter = 0
        self.stop = stop or threading.Event()

    @property
    def symbols(self) -> np.ndarray:
        return self.symbols_

    def _fetch(self, start: str):
        from ..data.store import long_to_panel
        d = self.cfg.data
        if self.source == "alpaca":
            from ..data.sources.remote import fetch_alpaca
            df = fetch_alpaca(list(self.symbols_), self.freq, start + "T00:00:00Z", None, feed=d.alpaca_feed,
                              adjustment=d.adjustment, base_url=self.cfg.paper.alpaca_data_url)
        else:
            from ..data.sources.cn import fetch_cn
            df = fetch_cn(self.source, list(self.symbols_), self.freq, start, None)
        fields = ["open", "high", "low", "close", "volume"]
        if self.cfg.data.market == "cn":
            from ..data.store import EXTRA_COLUMNS
            fields += [c for c in EXTRA_COLUMNS if c in df.columns]
        return long_to_panel(df, self.freq, fields, list(self.symbols_)) if df.height else None

    def history(self) -> tuple[Panel, int]:
        days = max(10, int(self.cfg.paper.lookback_bars * min(freq_minutes(self.freq), 390) / 240 * 1.6) + 10)
        start = str(np.datetime64("today") - np.timedelta64(days, "D"))
        p = self._fetch(start)
        if p is None:
            raise RuntimeError("no history returned by the data source")
        p.meta["market"] = self.cfg.data.market
        self.last_ts = int(p.index[-1]) if p.T else None
        self.counter = p.T
        return p, 0

    def __iter__(self) -> Iterator[BarEvent]:
        while not self.stop.is_set():
            since = np.datetime64(int(self.last_ts or 0) - self.step_ns, "ns").astype("datetime64[D]")
            try:
                p = self._fetch(str(since))
            except Exception as e:  # network hiccup: log and retry next poll
                log.warning("poll failed: %s", e)
                p = None
            now_ns = time.time_ns()
            if p is not None:
                for t in range(p.T):
                    ts = int(p.index[t])
                    if (self.last_ts is not None and ts <= self.last_ts) or ts > now_ns:
                        continue  # already seen, or bar not complete yet
                    self.last_ts = ts
                    self.counter += 1
                    yield BarEvent(ts, {f: v[t] for f, v in p.fields.items()}, ts + self.step_ns, self.counter, set())
            self.stop.wait(self.cfg.paper.poll_seconds)


AlpacaPollingFeed = PollingFeed  # backwards-compatible name


class LiveRunner:
    """Runs a strategy bar by bar against a feed and a broker; thread-safe ``status()`` for the UI."""

    def __init__(self, cfg: Config, feed, broker: Broker, extras: dict[str, Panel] | None = None,
                 stop: threading.Event | None = None) -> None:
        self.cfg = cfg
        self.feed = feed
        self.broker = broker
        self.strategy = make_strategy(cfg.strategy.name, cfg.strategy.params)
        self.extras = extras or {}
        self.L = cfg.paper.lookback_bars
        self.symbols = np.asarray(feed.symbols)
        self.index: list[int] = []
        self.rows: dict[str, list[np.ndarray]] = {}
        self.equity: list[tuple[int, float]] = []
        self.state_dir = Path(cfg.paper.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._log = open(self.state_dir / "events.jsonl", "a", encoding="utf-8")
        self.warmup = self.strategy.warmup()
        rule = cfg.portfolio.rebalance.strip().upper()
        self.int_rule = int(rule) if rule.isdigit() else None
        self.cal_rule = None if rule.isdigit() else rule
        self._uni_source = cfg.data.source
        self._warned = False
        self.market = cfg.data.market
        self.tz = market_tz(self.market)
        ex = cfg.execution
        self.use_limits = ex.price_limits if ex.price_limits is not None else self.market == "cn"
        self.stop = stop or getattr(feed, "stop", None) or threading.Event()
        self.lock = threading.Lock()
        self.recent_orders: deque = deque(maxlen=200)
        self.state = "idle"
        self.error: str | None = None
        self.bars = 0

    # ------------------------------------------------------------------ window
    def _append(self, ts: int, row: dict[str, np.ndarray]) -> None:
        self.index.append(ts)
        for f, v in row.items():
            self.rows.setdefault(f, []).append(np.asarray(v, dtype=np.float64))
        if len(self.index) > self.L:
            self.index = self.index[-self.L:]
            for f in self.rows:
                self.rows[f] = self.rows[f][-self.L:]

    def _panel(self) -> Panel:
        return Panel(np.array(self.index, dtype=np.int64), self.symbols,
                     {f: np.vstack(v) for f, v in self.rows.items()}, self.cfg.data.freq,
                     {"market": self.market})

    def _is_rebalance(self, ev: BarEvent) -> bool:
        if self.int_rule is not None:
            n = max(self.int_rule, 1)
            return (ev.abs_index - self.cfg.portfolio.rebalance_offset) % n == 0
        if ev.next_ts is None:
            return True
        k = period_keys(np.array([ev.ts, ev.next_ts], dtype=np.int64), self.cal_rule, self.tz)
        return bool(k[0] != k[1])

    def targets_now(self) -> np.ndarray:
        panel = self._panel()
        extras = {}
        for f, e in self.extras.items():
            extras[f] = e.islice(0, int(np.searchsorted(e.index, panel.index[-1], side="right")))
        # warn about survivorship once, not on every bar
        uni = build_universe(panel, self.cfg.universe, self._uni_source, warn=not self._warned)
        self._warned = True
        bundle = DataBundle(panel, extras, uni, "live")
        raw = self.strategy.generate(bundle)
        w, _ = build_targets(raw, self.strategy.output, panel, uni, self.cfg.portfolio)
        return w[-1]

    def _market_info(self, ev: BarEvent) -> dict:
        """Day id, limit/suspension sets and fee rates for the bar being filled (A-share rules)."""
        day = int(session_dates(np.array([ev.ts]), self.tz)[0])
        info: dict = {"day": day, "no_buy": set(), "no_sell": set(), "sell_tax": 0.0, "both_fee": 0.0}
        ex = self.cfg.execution
        if self.market == "cn":
            from ..market import cn as CN
            info["sell_tax"] = float(CN.sell_tax_rate(np.array([day]), ex.sell_tax_bps)[0])
            info["both_fee"] = float(CN.transfer_fee_rate(np.array([day]), ex.transfer_fee_bps)[0])
            if self.use_limits:
                tmp = Panel(np.array(self.index + [ev.ts], dtype=np.int64), self.symbols,
                            {f: np.vstack(self.rows.get(f, []) + [np.asarray(ev.row[f], dtype=np.float64)])
                             for f in ev.row}, self.cfg.data.freq, {"market": "cn"})
                nb, ns = CN.trade_constraints(tmp, ex.price)
                info["no_buy"] = set(self.symbols[nb[-1]])
                info["no_sell"] = set(self.symbols[ns[-1]])
        else:
            info["sell_tax"] = (ex.sell_tax_bps or 0.0) * 1e-4
            info["both_fee"] = (ex.transfer_fee_bps or 0.0) * 1e-4
        return info

    # ------------------------------------------------------------------ loop
    def run(self, max_bars: int | None = None) -> list[tuple[int, float]]:
        self.state = "running"
        try:
            hist, _ = self.feed.history()
            for t in range(hist.T):
                self._append(int(hist.index[t]), {f: v[t] for f, v in hist.fields.items()})
            n = 0
            for ev in self.feed:
                if self.stop.is_set():
                    break
                self.step(ev)
                n += 1
                if max_bars is not None and n >= max_bars:
                    break
            self.state = "stopped"
        except Exception as e:
            self.state, self.error = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            self._log.flush()
        return self.equity

    def step(self, ev: BarEvent) -> None:
        if isinstance(self.broker, SimBroker):
            info = self._market_info(ev)
            n_fills = len(self.broker.fills)
            acct = self.broker.on_bar(
                ev.ts, _todict(self.symbols, ev.row.get("open", ev.row["close"])), _todict(self.symbols, ev.row["close"]),
                _todict(self.symbols, ev.row.get("volume", np.full(len(self.symbols), np.nan))), ev.delisted, **info)
            fills = self.broker.fills[n_fills:]
        else:
            acct = self.broker.account()
            fills = []
        self._append(ev.ts, ev.row)
        orders = []
        if len(self.index) >= min(self.warmup, self.L) and self._is_rebalance(ev):
            w = self.targets_now()
            weights = {str(s): float(x) for s, x in zip(self.symbols, w) if x != 0 and np.isfinite(x)}
            prices = _todict(self.symbols, ev.row["close"])
            orders = self.broker.submit_targets(weights, prices, self.cfg.execution, self.cfg.paper.max_order_value)
        with self.lock:
            self.equity.append((ev.ts, acct.equity))
            self.bars += 1
            self.last_account = acct
            self.last_close = _todict(self.symbols, ev.row["close"])
            for f in fills:
                self.recent_orders.append({"ts": int(f.ts), "symbol": f.symbol, "qty": f.qty, "price": f.price,
                                           "commission": f.commission, "kind": "fill"})
            for o in orders:
                self.recent_orders.append({"ts": int(ev.ts), "symbol": o.symbol, "qty": o.qty, "kind": "order"})
        self._log.write(json.dumps({"ts": int(ev.ts), "equity": acct.equity, "cash": acct.cash,
                                    "n_positions": len(acct.positions),
                                    "fills": [[f.symbol, f.qty, f.price] for f in fills],
                                    "orders": [[o.symbol, o.qty] for o in orders]}) + "\n")

    def status(self, max_points: int = 2000) -> dict:
        """Snapshot for the UI (thread-safe)."""
        with self.lock:
            eq = list(self.equity)
            acct = getattr(self, "last_account", None)
            px = dict(getattr(self, "last_close", {}))
            orders = list(self.recent_orders)[-100:]
        step = max(1, len(eq) // max_points)
        pos = []
        if acct is not None:
            for sym, q in sorted(acct.positions.items()):
                p = px.get(sym, float("nan"))
                pos.append({"symbol": sym, "qty": q, "price": p,
                            "value": q * p if np.isfinite(p) else None,
                            "weight": q * p / acct.equity if acct.equity and np.isfinite(p) else None})
        return {"state": self.state, "error": self.error, "bars": self.bars,
                "equity": [[int(t), float(v)] for t, v in eq[::step]] + ([[int(eq[-1][0]), float(eq[-1][1])]] if eq else []),
                "cash": None if acct is None else acct.cash,
                "equity_now": None if acct is None else acct.equity,
                "positions": pos, "orders": orders[::-1]}

    def close(self) -> None:
        self._log.close()


def _todict(symbols: np.ndarray, arr: np.ndarray) -> dict[str, float]:
    return {str(s): float(v) for s, v in zip(symbols, arr) if np.isfinite(v)}


def make_runner(cfg: Config, bundle: DataBundle | None = None, stop: threading.Event | None = None) -> LiveRunner:
    from ..data.bundle import load_bundle
    from ..data.panel import to_ns

    pc = cfg.paper
    stop = stop or threading.Event()
    if pc.feed == "replay":
        bundle = bundle or load_bundle(cfg)
        P = bundle.primary
        a = 0 if pc.replay_start is None else int(np.searchsorted(P.index, to_ns(pc.replay_start), "left"))
        b = P.T if pc.replay_end is None else int(np.searchsorted(P.index, to_ns(pc.replay_end, True), "right"))
        feed = ReplayFeed(bundle, a, b, stop=stop, pace_seconds=pc.replay_pace_seconds)
        extras = bundle.extras
    else:
        syms = cfg.data.symbols or []
        if not syms:
            raise ValueError("live feed needs data.symbols")
        if cfg.data.extra_freqs:
            raise NotImplementedError("mixed-frequency strategies are supported in replay mode only for now")
        if (pc.feed == "alpaca") != (cfg.data.market == "us"):
            raise ValueError("paper.feed alpaca is for market us; use akshare / baostock for market cn")
        feed = PollingFeed(cfg, syms, pc.feed, stop)
        extras = {}
    ex = cfg.execution
    market = cfg.data.market
    if pc.broker == "sim":
        broker: Broker = SimBroker(cfg.backtest.init_cash, ex,
                                   cfg.backtest.bars_per_year or bars_per_year(cfg.data.freq, market),
                                   t_plus_one=ex.t_plus_one if ex.t_plus_one is not None else market == "cn",
                                   use_limits=ex.price_limits if ex.price_limits is not None else market == "cn")
    else:
        if market != "us":
            raise ValueError("the Alpaca broker trades US equities only; use paper.broker=sim for A-shares")
        from ..execution.alpaca import AlpacaBroker
        broker = AlpacaBroker(pc)
    return LiveRunner(cfg, feed, broker, extras, stop)


__all__ = ["LiveRunner", "ReplayFeed", "PollingFeed", "AlpacaPollingFeed", "BarEvent", "make_runner", "is_intraday"]
