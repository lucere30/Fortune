"""Session / calendar helpers (US equities, America/New_York).

Pure numpy + zoneinfo: these run inside forked optimisation workers, where touching libraries with
their own thread pools (e.g. polars) after fork() can deadlock.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

from .panel import Panel

TZ = "America/New_York"
DAY_NS = 86_400 * 1_000_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@lru_cache(maxsize=None)
def _offset_ns(day: int) -> int:
    """UTC offset (ns) of New York at 12:00 UTC of a given UTC day (DST switches happen ~06:00-07:00 UTC)."""
    dt = _EPOCH + timedelta(days=int(day), hours=12)
    return int(dt.astimezone(ZoneInfo(TZ)).utcoffset().total_seconds()) * 1_000_000_000


def local_ns(index_ns: np.ndarray) -> np.ndarray:
    idx = np.asarray(index_ns, dtype=np.int64)
    days, inv = np.unique(idx // DAY_NS, return_inverse=True)
    offs = np.array([_offset_ns(d) for d in days], dtype=np.int64)
    return idx + offs[inv.ravel()]


def session_dates(index_ns: np.ndarray) -> np.ndarray:
    """Exchange-local calendar date of each bar (int days since epoch)."""
    return (local_ns(index_ns) // DAY_NS).astype(np.int64)


def period_keys(index_ns: np.ndarray, period: str) -> np.ndarray:
    """Integer key per bar identifying its local calendar period ('D', 'W', 'M', 'Q', 'Y')."""
    p = period.upper()
    d = session_dates(index_ns)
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


def period_end_mask(index_ns: np.ndarray, period: str) -> np.ndarray:
    """True on the last bar of each calendar period (the bar whose close triggers a rebalance)."""
    keys = period_keys(index_ns, period)
    mask = np.zeros(len(keys), dtype=bool)
    if len(keys):
        mask[:-1] = keys[1:] != keys[:-1]
        mask[-1] = True
    return mask


def regular_session_mask(index_ns: np.ndarray, bar_minutes: float) -> np.ndarray:
    """Bars whose *end* time lies within 09:30 < end <= 16:00 New York time."""
    minutes = (local_ns(index_ns) % DAY_NS) / 60e9
    open_m, close_m = 9 * 60 + 30, 16 * 60
    return (minutes > open_m) & (minutes <= close_m) & (minutes - bar_minutes >= open_m - 1e-9)


def resample_to_daily(panel: Panel) -> Panel:
    """Aggregate an intraday panel into session (daily) bars. Index = last intraday bar end of the day."""
    from ..features.kernels import group_ohlcv  # local import to avoid cycles

    days = session_dates(panel.index)
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    ends = np.r_[starts[1:], len(days)]
    fields = {}
    for name, how in (("open", 0), ("high", 1), ("low", 2), ("close", 3), ("volume", 4)):
        if name in panel.fields:
            fields[name] = group_ohlcv(np.ascontiguousarray(panel.fields[name], dtype=np.float64), starts, ends, how)
    return Panel(panel.index[ends - 1], panel.symbols, fields, "1d", dict(panel.meta))
