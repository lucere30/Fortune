"""Alpaca Trading API broker (paper by default).

UNTESTED against the live service from this repository: the request/response field names follow
Alpaca's public v2 Trading API as commonly documented (``/v2/account``, ``/v2/positions``,
``/v2/orders``; headers ``APCA-API-KEY-ID`` / ``APCA-API-SECRET-KEY``). Verify with a paper
account (``paper.dry_run: true`` first) before relying on it.

Live trading requires BOTH ``paper.allow_live: true`` in the config AND the environment variable
``FORTUNE_ALLOW_LIVE=1``; otherwise the paper endpoint is always used.
"""
from __future__ import annotations

import logging
import os
import uuid

from ..config.schema import PaperConfig
from ..data.sources.remote import alpaca_keys
from .broker import Account, Broker, Order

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
        pos = {p["symbol"]: float(p["qty"]) for p in self._get("/v2/positions")}
        return Account(float(a["equity"]), float(a["cash"]), pos)

    def submit(self, orders: list[Order]) -> list[str]:
        ids = []
        for o in orders:
            body = {"symbol": o.symbol, "qty": str(abs(o.qty)), "side": "buy" if o.qty > 0 else "sell",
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
