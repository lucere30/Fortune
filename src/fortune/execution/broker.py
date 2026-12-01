"""Broker abstraction + local simulated broker (same fill / cost model as the backtest kernel)."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..config.schema import ExecutionConfig


@dataclass
class Order:
    symbol: str
    qty: float                                  # signed: >0 buy, <0 sell
    type: Literal["market", "limit"] = "market"
    limit_price: float | None = None
    time_in_force: str = "day"
    client_id: str | None = None


@dataclass
class Fill:
    ts: int
    symbol: str
    qty: float
    price: float
    commission: float


@dataclass
class Account:
    equity: float
    cash: float
    positions: dict[str, float] = field(default_factory=dict)


class Broker(ABC):
    @abstractmethod
    def account(self) -> Account: ...

    @abstractmethod
    def submit(self, orders: list[Order]) -> list[str]: ...

    @abstractmethod
    def cancel_all(self) -> None: ...

    def submit_targets(self, weights: dict[str, float], ref_prices: dict[str, float],
                       ex: ExecutionConfig, max_order_value: float | None = None) -> list[Order]:
        """Default: convert target weights to share orders at reference prices and submit them."""
        acct = self.account()
        orders = plan_orders(weights, acct.positions, ref_prices, acct.equity, ex, max_order_value)
        if orders:
            self.submit(orders)
        return orders


def plan_orders(weights: dict[str, float], positions: dict[str, float], prices: dict[str, float], equity: float,
                ex: ExecutionConfig, max_order_value: float | None = None) -> list[Order]:
    """Share orders that move current positions to target weights (threshold, lots, shorts, caps)."""
    if equity <= 0:
        return []
    out: list[Order] = []
    for sym in sorted(set(weights) | {s for s, q in positions.items() if q}):
        p = prices.get(sym)
        if p is None or not math.isfinite(p) or p <= 0:
            continue
        w = weights.get(sym, 0.0)
        w = 0.0 if not math.isfinite(w) else w
        if not ex.allow_short and w < 0:
            w = 0.0
        cur = positions.get(sym, 0.0)
        if abs(w - cur * p / equity) < ex.rebalance_threshold and w != 0 and cur != 0:
            continue
        desired = w * equity / p
        if not ex.fractional:
            desired = math.trunc(desired / ex.lot_size) * ex.lot_size
        d = desired - cur
        if max_order_value and abs(d) * p > max_order_value:
            d = math.copysign(max_order_value / p, d)
            if not ex.fractional:
                d = math.trunc(d / ex.lot_size) * ex.lot_size
        if d == 0 or abs(d) * p < ex.min_trade_value or abs(d) * p < 1e-9 * equity:
            continue
        out.append(Order(sym, d))
    return out


class SimBroker(Broker):
    """Paper broker that fills at the next bar (open or close) with the backtest's cost model.

    ``submit_targets`` is resolved *at fill time* (like the backtest kernel), so a replay through
    :class:`~fortune.live.runner.LiveRunner` reproduces the vectorised backtest.
    """

    def __init__(self, init_cash: float, ex: ExecutionConfig, bars_per_year: float,
                 t_plus_one: bool = False, use_limits: bool = False) -> None:
        self.ex = ex
        self.t_plus_one = t_plus_one
        self.use_limits = use_limits
        self.bought_today: dict[str, float] = {}
        self.day: int | None = None
        self._tax = 0.0
        self._fee = 0.0
        self.cash = init_cash
        self.pos: dict[str, float] = {}
        self.last_px: dict[str, float] = {}
        self.pending_orders: list[Order] = []
        self.pending_targets: dict[str, float] | None = None
        self.fills: list[Fill] = []
        self.bpy = bars_per_year
        self.prev_volume: dict[str, float] = {}
        self.n_bars = 0

    # ------------------------------------------------------------------ Broker API
    def account(self) -> Account:
        val = sum(q * self.last_px.get(s, 0.0) for s, q in self.pos.items())
        return Account(self.cash + val, self.cash, dict(self.pos))

    def submit(self, orders: list[Order]) -> list[str]:
        self.pending_orders.extend(orders)
        return [o.client_id or f"sim-{len(self.pending_orders)}" for o in orders]

    def cancel_all(self) -> None:
        self.pending_orders.clear()
        self.pending_targets = None

    def submit_targets(self, weights, ref_prices, ex, max_order_value=None) -> list[Order]:
        self.pending_targets = dict(weights)
        return []

    # ------------------------------------------------------------------ bar processing
    def _fill(self, ts: int, sym: str, d: float, p: float) -> None:
        ex = self.ex
        slip = ex.slippage_bps * 1e-4
        fill = p * (1 + slip) if d > 0 else p * (1 - slip)
        notional = abs(d) * fill
        comm = notional * ex.commission_bps * 1e-4 + abs(d) * ex.commission_per_share
        comm = max(comm, ex.min_commission) + notional * self._fee + (notional * self._tax if d < 0 else 0.0)
        self.cash -= d * fill + comm
        if self.t_plus_one and d > 0:
            self.bought_today[sym] = self.bought_today.get(sym, 0.0) + d
        q = self.pos.get(sym, 0.0) + d
        if abs(q) < 1e-12:
            self.pos.pop(sym, None)
        else:
            self.pos[sym] = q
        self.fills.append(Fill(ts, sym, d, fill, comm))

    def _allowed(self, sym: str, d: float, no_buy: set, no_sell: set) -> float:
        """Apply limit / suspension blocks, T+1 and lot rules (same order as the backtest kernel)."""
        ex = self.ex
        if self.use_limits and ((d > 0 and sym in no_buy) or (d < 0 and sym in no_sell)):
            return 0.0
        cur = self.pos.get(sym, 0.0)
        if self.t_plus_one and d < 0 and cur > 0:
            sellable = cur - self.bought_today.get(sym, 0.0)
            if sellable <= 0:
                return 0.0
            d = max(d, -sellable)
        return d

    def _round_lots(self, sym: str, d: float) -> float:
        ex = self.ex
        if not ex.fractional and d != 0 and (d > 0 or self.pos.get(sym, 0.0) + d != 0):
            d = math.trunc(d / ex.lot_size) * ex.lot_size
        return d

    def on_bar(self, ts: int, open_: dict[str, float], close: dict[str, float], volume: dict[str, float],
               delisted: set[str] = frozenset(), day: int | None = None, no_buy: set = frozenset(),
               no_sell: set = frozenset(), sell_tax: float = 0.0, both_fee: float = 0.0) -> Account:
        ex = self.ex
        self._tax, self._fee = sell_tax, both_fee
        if day is not None and day != self.day:
            self.bought_today = {}
            self.day = day
        # financing for the position held since the previous bar
        if self.n_bars > 0:
            short_val = sum(-q * self.last_px.get(s, 0.0) for s, q in self.pos.items() if q < 0)
            fin = -short_val * ex.borrow_bps_annual * 1e-4 / self.bpy
            fin += self.cash * ((ex.cash_rate_annual if self.cash > 0 else ex.margin_rate_annual) / self.bpy)
            self.cash += fin
        px = open_ if ex.price == "open" else close
        if self.pending_targets is not None:
            ref = {s: (px.get(s) if _ok(px.get(s)) else self.last_px.get(s)) for s in set(self.pos) | set(px)}
            eq = self.cash + sum(q * ref[s] for s, q in self.pos.items() if ref.get(s) is not None)
            if eq > 0:
                for sym in sorted(set(self.pending_targets) | set(self.pos)):
                    p = px.get(sym)
                    if not _ok(p):
                        continue
                    w = self.pending_targets.get(sym, 0.0)
                    w = 0.0 if not math.isfinite(w) or (not ex.allow_short and w < 0) else w
                    cur = self.pos.get(sym, 0.0)
                    if abs(w - cur * p / eq) < ex.rebalance_threshold and w != 0 and cur != 0:
                        continue
                    desired = w * eq / p
                    if not ex.fractional:
                        desired = math.trunc(desired / ex.lot_size) * ex.lot_size
                    d = self._allowed(sym, desired - cur, no_buy, no_sell)
                    if ex.max_participation and sym in self.prev_volume and _ok(self.prev_volume[sym]):
                        cap = ex.max_participation * self.prev_volume[sym]
                        if abs(d) > cap:
                            d = math.copysign(cap, d)
                    d = self._round_lots(sym, d)
                    if d == 0 or abs(d) * p < ex.min_trade_value or abs(d) * p < 1e-9 * eq:
                        continue
                    self._fill(ts, sym, d, p)
            self.pending_targets = None
        for o in self.pending_orders:
            p = px.get(o.symbol)
            if not _ok(p):
                continue
            if o.type == "limit" and o.limit_price is not None:
                if (o.qty > 0 and p > o.limit_price) or (o.qty < 0 and p < o.limit_price):
                    continue
            d = self._round_lots(o.symbol, self._allowed(o.symbol, o.qty, no_buy, no_sell))
            if d:
                self._fill(ts, o.symbol, d, p)
        self.pending_orders = []
        if ex.close_on_delist:
            for sym in delisted:
                q = self.pos.get(sym, 0.0)
                if q and _ok(close.get(sym)):
                    self._fill(ts, sym, -q, close[sym])
        for s, c in close.items():
            if _ok(c):
                self.last_px[s] = c
        self.prev_volume = dict(volume)
        self.n_bars += 1
        return self.account()


def _ok(p) -> bool:
    return p is not None and isinstance(p, (int, float, np.floating)) and math.isfinite(p) and p > 0
