"""Bar-by-bar runner shared by paper trading and (later) live trading.

Every completed bar: update broker -> append to a rolling window -> run the *same* strategy and
portfolio code as the backtester on that window -> send the last row's target weights to the broker.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..config.schema import Config
from ..data.bundle import DataBundle
from ..data.calendar import period_keys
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

    def __init__(self, bundle: DataBundle, start: int = 0, stop: int | None = None) -> None:
        self.bundle = bundle
        self.start, self.stop = start, (stop if stop is not None else bundle.primary.T)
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
        for t in range(self.start, self.stop):
            row = {f: np.asarray(v[t], dtype=np.float64) for f, v in P.fields.items()}
            nxt = int(P.index[t + 1]) if t + 1 < P.T else None
            dl = {P.symbols[j] for j in np.flatnonzero(self.last_valid == t)}
            yield BarEvent(int(P.index[t]), row, nxt, t, dl)


class AlpacaPollingFeed:
    """Polls Alpaca for newly completed bars (UNTESTED against the live service; primary freq only)."""

    def __init__(self, cfg: Config, symbols: list[str]) -> None:
        self.cfg = cfg
        self.symbols_ = np.array(symbols)
        self.freq = cfg.data.freq
        self.step_ns = int(freq_minutes(self.freq) * 60e9)
        self.last_ts: int | None = None
        self.counter = 0

    @property
    def symbols(self) -> np.ndarray:
        return self.symbols_

    def history(self) -> tuple[Panel, int]:
        from ..data.sources.remote import fetch_alpaca
        from ..data.store import long_to_panel
        days = max(5, int(self.cfg.paper.lookback_bars * freq_minutes(self.freq) / 390 * 1.6) + 5)
        start = (np.datetime64("now") - np.timedelta64(days, "D")).astype("datetime64[s]").astype(str) + "Z"
        df = fetch_alpaca(list(self.symbols_), self.freq, start, None, feed=self.cfg.data.alpaca_feed,
                          adjustment=self.cfg.data.adjustment, base_url=self.cfg.paper.alpaca_data_url)
        p = long_to_panel(df, self.freq, ["open", "high", "low", "close", "volume"], list(self.symbols_))
        self.last_ts = int(p.index[-1]) if p.T else None
        self.counter = p.T
        return p, 0

    def __iter__(self) -> Iterator[BarEvent]:
        from ..data.sources.remote import fetch_alpaca
        from ..data.store import long_to_panel
        while True:
            start = np.datetime64(int(self.last_ts or 0) - self.step_ns, "ns").astype("datetime64[s]").astype(str) + "Z"
            df = fetch_alpaca(list(self.symbols_), self.freq, start, None, feed=self.cfg.data.alpaca_feed,
                              adjustment=self.cfg.data.adjustment, base_url=self.cfg.paper.alpaca_data_url)
            now_ns = int(time.time() * 1e9)
            if df.height:
                p = long_to_panel(df, self.freq, ["open", "high", "low", "close", "volume"], list(self.symbols_))
                for t in range(p.T):
                    ts = int(p.index[t])
                    if (self.last_ts is not None and ts <= self.last_ts) or ts > now_ns:
                        continue  # already seen, or bar not complete yet
                    self.last_ts = ts
                    self.counter += 1
                    yield BarEvent(ts, {f: v[t] for f, v in p.fields.items()}, ts + self.step_ns, self.counter, set())
            time.sleep(self.cfg.paper.poll_seconds)


class LiveRunner:
    def __init__(self, cfg: Config, feed, broker: Broker, extras: dict[str, Panel] | None = None) -> None:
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
                     {f: np.vstack(v) for f, v in self.rows.items()}, self.cfg.data.freq)

    def _is_rebalance(self, ev: BarEvent) -> bool:
        if self.int_rule is not None:
            n = max(self.int_rule, 1)
            return (ev.abs_index - self.cfg.portfolio.rebalance_offset) % n == 0
        if ev.next_ts is None:
            return True
        k = period_keys(np.array([ev.ts, ev.next_ts], dtype=np.int64), self.cal_rule)
        return bool(k[0] != k[1])

    def targets_now(self) -> np.ndarray:
        panel = self._panel()
        extras = {}
        for f, e in self.extras.items():
            extras[f] = e.islice(0, int(np.searchsorted(e.index, panel.index[-1], side="right")))
        # warn about survivorship once, not on every bar
        uni = build_universe(panel, self.cfg.universe, "synthetic" if self._warned else self._uni_source)
        self._warned = True
        bundle = DataBundle(panel, extras, uni, "live")
        raw = self.strategy.generate(bundle)
        w, _ = build_targets(raw, self.strategy.output, panel, uni, self.cfg.portfolio)
        return w[-1]

    # ------------------------------------------------------------------ loop
    def run(self, max_bars: int | None = None) -> list[tuple[int, float]]:
        hist, _ = self.feed.history()
        for t in range(hist.T):
            self._append(int(hist.index[t]), {f: v[t] for f, v in hist.fields.items()})
        n = 0
        for ev in self.feed:
            if isinstance(self.broker, SimBroker):
                acct = self.broker.on_bar(
                    ev.ts, _todict(self.symbols, ev.row.get("open", ev.row["close"])), _todict(self.symbols, ev.row["close"]),
                    _todict(self.symbols, ev.row.get("volume", np.full(len(self.symbols), np.nan))), ev.delisted)
            else:
                acct = self.broker.account()
            self._append(ev.ts, ev.row)
            self.equity.append((ev.ts, acct.equity))
            orders = []
            if len(self.index) >= min(self.warmup, self.L) and self._is_rebalance(ev):
                w = self.targets_now()
                weights = {s: float(x) for s, x in zip(self.symbols, w) if x != 0 and np.isfinite(x)}
                prices = _todict(self.symbols, ev.row["close"])
                orders = self.broker.submit_targets(weights, prices, self.cfg.execution, self.cfg.paper.max_order_value)
            self._log.write(json.dumps({"ts": int(ev.ts), "equity": acct.equity, "cash": acct.cash,
                                        "n_positions": len(acct.positions),
                                        "orders": [[o.symbol, o.qty] for o in orders]}) + "\n")
            n += 1
            if max_bars is not None and n >= max_bars:
                break
        self._log.flush()
        return self.equity

    def close(self) -> None:
        self._log.close()


def _todict(symbols: np.ndarray, arr: np.ndarray) -> dict[str, float]:
    return {s: float(v) for s, v in zip(symbols, arr) if np.isfinite(v)}


def make_runner(cfg: Config, bundle: DataBundle | None = None) -> LiveRunner:
    from ..data.bundle import load_bundle
    from ..data.panel import to_ns

    pc = cfg.paper
    if pc.feed == "replay":
        bundle = bundle or load_bundle(cfg)
        P = bundle.primary
        a = 0 if pc.replay_start is None else int(np.searchsorted(P.index, to_ns(pc.replay_start), "left"))
        b = P.T if pc.replay_end is None else int(np.searchsorted(P.index, to_ns(pc.replay_end, True), "right"))
        feed = ReplayFeed(bundle, a, b)
        extras = bundle.extras
    else:
        syms = cfg.data.symbols or []
        if not syms:
            raise ValueError("live feed needs data.symbols")
        if cfg.data.extra_freqs:
            raise NotImplementedError("mixed-frequency strategies are supported in replay mode only for now")
        feed = AlpacaPollingFeed(cfg, syms)
        extras = {}
    if pc.broker == "sim":
        broker: Broker = SimBroker(cfg.backtest.init_cash, cfg.execution,
                                   cfg.backtest.bars_per_year or bars_per_year(cfg.data.freq))
    else:
        from ..execution.alpaca import AlpacaBroker
        broker = AlpacaBroker(pc)
    return LiveRunner(cfg, feed, broker, extras)


__all__ = ["LiveRunner", "ReplayFeed", "AlpacaPollingFeed", "BarEvent", "make_runner", "is_intraday"]
