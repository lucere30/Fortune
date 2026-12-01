"""Session / calendar helpers for each market (US: America/New_York, CN: Asia/Shanghai).

Pure numpy + zoneinfo: these run inside optimisation workers (forked on Linux), where touching
libraries with their own thread pools (e.g. polars) after fork() can deadlock.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

from ..market.spec import get_market
from .panel import Panel

TZ = "America/New_York"          # default (US) for backwards compatibility
DAY_NS = 86_400 * 1_000_000_000
MIN_NS = 60 * 1_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def market_tz(market: str | None) -> str:
    return get_market(market).tz


def panel_tz(panel: Panel) -> str:
    return market_tz(panel.meta.get("market", "us"))


@lru_cache(maxsize=None)
def _offset_ns(day: int, tz: str) -> int:
    """UTC offset (ns) of ``tz`` at 12:00 UTC of a given UTC day (no market switches DST near noon UTC)."""
    dt = _EPOCH + timedelta(days=int(day), hours=12)
    return int(dt.astimezone(ZoneInfo(tz)).utcoffset().total_seconds()) * 1_000_000_000


def local_ns(index_ns: np.ndarray, tz: str = TZ) -> np.ndarray:
    idx = np.asarray(index_ns, dtype=np.int64)
    days, inv = np.unique(idx // DAY_NS, return_inverse=True)
    offs = np.array([_offset_ns(d, tz) for d in days], dtype=np.int64)
    return idx + offs[inv.ravel()]


def session_dates(index_ns: np.ndarray, tz: str = TZ) -> np.ndarray:
    """Exchange-local calendar date of each bar (int days since epoch)."""
    return (local_ns(index_ns, tz) // DAY_NS).astype(np.int64)


def period_keys(index_ns: np.ndarray, period: str, tz: str = TZ) -> np.ndarray:
    """Integer key per bar identifying its local calendar period ('D', 'W', 'M', 'Q', 'Y')."""
    p = period.upper()
    d = session_dates(index_ns, tz)
    if p == "D":
        return d
    if p == "W":
        return (d + 3) // 7          # 1970-01-01 was a Thursday -> weeks start on Monday
    months = d.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    if p == "M":
        return months
    if p == "Q":
        return months // 3
    if p == "Y":
        return months // 12
    raise ValueError(f"unknown calendar period '{period}'")


def period_end_mask(index_ns: np.ndarray, period: str, tz: str = TZ) -> np.ndarray:
    """True on the last bar of each calendar period (the bar whose close triggers a rebalance)."""
    keys = period_keys(index_ns, period, tz)
    mask = np.zeros(len(keys), dtype=bool)
    if len(keys):
        mask[:-1] = keys[1:] != keys[:-1]
        mask[-1] = True
    return mask


def regular_session_mask(index_ns: np.ndarray, bar_minutes: float, market: str = "us") -> np.ndarray:
    """Bars whose whole span [end - bar_minutes, end] lies inside one continuous-trading session."""
    spec = get_market(market)
    minutes = (local_ns(index_ns, spec.tz) % DAY_NS) / 60e9
    ok = np.zeros(len(minutes), dtype=bool)
    for a, b in spec.sessions:
        ok |= (minutes > a) & (minutes <= b) & (minutes - bar_minutes >= a - 1e-9)
    return ok


def session_bar_offsets(bar_minutes: float, market: str = "us") -> np.ndarray:
    """Bar-end offsets (minutes after local midnight) for one trading day, e.g. 09:35, 09:40, ... ."""
    spec = get_market(market)
    ends: list[float] = []
    for a, b in spec.sessions:
        t = a + bar_minutes
        while t < b - 1e-9:
            ends.append(t)
            t += bar_minutes
        ends.append(b)                # last bar of a session ends at the session close
    return np.array(ends)


def local_day_time_ns(days: np.ndarray, minutes: np.ndarray | float, tz: str) -> np.ndarray:
    """UTC ns for local dates (int days since epoch) at local clock time(s) ``minutes`` after midnight."""
    days = np.asarray(days, dtype=np.int64)
    mins = np.atleast_1d(np.asarray(minutes, dtype=np.float64))
    local = days[:, None] * DAY_NS + (mins[None, :] * MIN_NS).astype(np.int64)
    # local -> UTC: subtract the zone offset of that day (taken at noon UTC, see _offset_ns)
    offs = np.array([_offset_ns(int(d), tz) for d in days], dtype=np.int64)
    out = local - offs[:, None]
    return out[:, 0] if np.ndim(minutes) == 0 else out


def session_close_ns(days: np.ndarray, market: str = "us") -> np.ndarray:
    spec = get_market(market)
    return local_day_time_ns(days, float(spec.close_minute), spec.tz)


def resample_to_daily(panel: Panel) -> Panel:
    """Aggregate an intraday panel into session (daily) bars. Index = last intraday bar end of the day."""
    from ..features.kernels import group_ohlcv  # local import to avoid cycles

    days = session_dates(panel.index, panel_tz(panel))
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    ends = np.r_[starts[1:], len(days)]
    fields = {}
    how = {"open": 0, "high": 1, "low": 2, "close": 3, "volume": 4, "open_raw": 0, "high_raw": 1, "low_raw": 2,
           "close_raw": 3, "preclose_raw": 0, "is_st": 0, "tradestatus": 1}
    for name, arr in panel.fields.items():
        if name in how:
            fields[name] = group_ohlcv(np.ascontiguousarray(arr, dtype=np.float64), starts, ends, how[name])
    return Panel(panel.index[ends - 1], panel.symbols, fields, "1d", dict(panel.meta))
