"""Alpaca Trading API broker (paper by default).

Request/response fields were checked against Alpaca's published Trading API OpenAPI spec (v2.0.1:
``/v2/account``, ``/v2/positions``, ``POST/DELETE /v2/orders``, headers ``APCA-API-KEY-ID`` /
``APCA-API-SECRET-KEY``). Exercised against a real paper account for reading the account and in
dry-run mode (orders planned, not sent); actual order submission has not been exercised yet.

Live trading requires BOTH ``paper.allow_live: true`` in the config AND the environment variable
``FORTUNE_ALLOW_LIVE=1``; otherwise the paper endpoint is always used.
"""
from __future__ import annotations

import logging
import math
import os
import uuid

from ..config.schema import PaperConfig
from ..data.sources.remote import alpaca_keys
from .broker import Account, Broker, Order, plan_orders

log = logging.getLogger(__name__)


class AlpacaBroker(Broker):
    def __init__(self, cfg: PaperConfig, session=None) -> None:
        import requests  # optional dependency

        live = cfg.allow_live and os.environ.get("FORTUNE_ALLOW_LIVE") == "1"
        if cfg.allow_live and not live:
            log.warning("paper.allow_live is set but FORTUNE_ALLOW_LIVE!=1: using the PAPER endpoint")
        self.base = cfg.alpaca_live_url if live else cfg.alpaca_paper_url
        self.live = live
        self.cfg = cfg
        key, sec = alpaca_keys()
        self.s = session or requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
        log.info("AlpacaBroker using %s (%s)", self.base, "LIVE" if live else "paper")

    def _get(self, path: str):
        r = self.s.get(f"{self.base}{path}", timeout=30)
        r.raise_for_status()
        return r.json()

    def account(self) -> Account:
        a = self._get("/v2/account")
        pos = {}
        for p in self._get("/v2/positions"):
            # the spec documents qty as "the number of shares" with a separate side (long/short):
            # take the direction from `side` so shorts are negative whatever the sign of qty
            q = abs(float(p["qty"]))
            pos[p["symbol"]] = -q if str(p.get("side", "long")).lower() == "short" else q
        return Account(float(a["equity"]), float(a["cash"]), pos)

    def submit_targets(self, weights, ref_prices, ex, max_order_value=None) -> list[Order]:
        """Plan share orders, apply paper.* order settings, split orders that cross zero, then submit."""
        acct = self.account()
        planned = plan_orders(weights, acct.positions, ref_prices, acct.equity, ex, max_order_value)
        orders: list[Order] = []
        for o in planned:
            cur = acct.positions.get(o.symbol, 0.0)
            legs = [o.qty]
            if cur != 0 and (cur + o.qty) * cur < 0:          # long -> short or short -> long
                legs = [-cur, o.qty + cur]                     # close first, then open the other side
            for q in legs:
                orders.append(self._shape(Order(o.symbol, q), ref_prices.get(o.symbol)))
        orders = [o for o in orders if o.qty != 0]
        if orders:
            self.submit(orders)
        return orders

    def _shape(self, o: Order, ref: float | None) -> Order:
        c = self.cfg
        o.type = c.order_type
        o.time_in_force = c.time_in_force
        if o.type == "limit" and ref:
            off = c.limit_offset_bps * 1e-4
            o.limit_price = ref * (1 + off) if o.qty > 0 else ref * (1 - off)
        # Alpaca: fractional quantities only for market orders with time_in_force=day
        if (o.type != "market" or o.time_in_force != "day") and not float(o.qty).is_integer():
            o.qty = float(math.trunc(o.qty))
        return o

    def submit(self, orders: list[Order]) -> list[str]:
        ids = []
        for o in orders:
            if o.qty == 0:
                continue
            body = {"symbol": str(o.symbol), "qty": _fmt_qty(abs(o.qty)), "side": "buy" if o.qty > 0 else "sell",
                    "type": o.type, "time_in_force": o.time_in_force,
                    "client_order_id": o.client_id or f"fortune-{uuid.uuid4().hex[:20]}"}
            if o.type == "limit" and o.limit_price is not None:
                body["limit_price"] = f"{o.limit_price:.2f}"
            if self.cfg.dry_run:
                log.info("[dry-run] %s", body)
                ids.append(body["client_order_id"])
                continue
            r = self.s.post(f"{self.base}/v2/orders", json=body, timeout=30)
            if r.status_code >= 400:
                log.error("order rejected %s: %s", body, r.text[:300])
                continue
            ids.append(r.json().get("id", body["client_order_id"]))
        return ids

    def cancel_all(self) -> None:
        if not self.cfg.dry_run:
            self.s.delete(f"{self.base}/v2/orders", timeout=30)


def _fmt_qty(q: float) -> str:
    return f"{q:.6f}".rstrip("0").rstrip(".")
