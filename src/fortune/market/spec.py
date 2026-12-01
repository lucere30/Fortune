from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketSpec:
    name: str
    tz: str
    sessions: tuple[tuple[int, int], ...]      # (open, close) in minutes after local midnight
    trading_days: int                          # annualisation default (override: backtest.bars_per_year)
    currency: str

    @property
    def session_minutes(self) -> int:
        return sum(b - a for a, b in self.sessions)

    @property
    def close_minute(self) -> int:
        return self.sessions[-1][1]


MARKETS: dict[str, MarketSpec] = {
    # NYSE / Nasdaq regular session 09:30-16:00 New York time
    "us": MarketSpec("us", "America/New_York", ((570, 960),), 252, "USD"),
    # SSE / SZSE / BSE continuous trading 09:30-11:30 and 13:00-15:00 Beijing time.
    # ~242 trading days a year is an approximation (holidays vary by year).
    "cn": MarketSpec("cn", "Asia/Shanghai", ((570, 690), (780, 900)), 242, "CNY"),
}


def get_market(name: str | None) -> MarketSpec:
    return MARKETS[(name or "us").lower()]


def panel_market(panel) -> MarketSpec:
    return get_market(getattr(panel, "meta", {}).get("market", "us"))
