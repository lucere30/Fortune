"""Dense, aligned (time x asset) market data container.

Convention (important for look-ahead safety): ``index`` holds the timestamp at which each bar is
*complete* (bar end / session close), as int64 nanoseconds since epoch, UTC. A value at row ``t`` is
therefore knowable at time ``index[t]`` and never earlier.

Arrays are C-contiguous ``(T, N)``: a row is one cross-section, which is what the simulation
kernel walks over.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

NS_PER_MIN = 60 * 1_000_000_000
REGULAR_SESSION_MINUTES = 390
TRADING_DAYS = 252


def freq_minutes(freq: str) -> float:
    f = freq.strip().lower()
    units = {"m": 1, "min": 1, "h": 60, "d": REGULAR_SESSION_MINUTES, "w": REGULAR_SESSION_MINUTES * 5}
    for suffix in sorted(units, key=len, reverse=True):
        if f.endswith(suffix):
            num = f[: -len(suffix)] or "1"
            return float(num) * units[suffix]
    raise ValueError(f"unrecognised frequency '{freq}'")


def is_intraday(freq: str) -> bool:
    return freq_minutes(freq) < REGULAR_SESSION_MINUTES


def bars_per_year(freq: str, market: str | None = "us") -> float:
    """Annualisation factor. ``freq`` units: 'd' = one full session, 'w' = 5 sessions."""
    from ..market.spec import get_market

    spec = get_market(market)
    m = freq_minutes(freq)
    if m >= REGULAR_SESSION_MINUTES:
        return spec.trading_days * REGULAR_SESSION_MINUTES / m
    per_session = sum(int(np.ceil((b - a) / m)) for a, b in spec.sessions)
    return spec.trading_days * per_session


def panel_bars_per_year(panel: "Panel") -> float:
    return bars_per_year(panel.freq, panel.meta.get("market", "us"))


@dataclass
class Panel:
    index: np.ndarray                       # (T,) int64 ns UTC, bar-complete time, strictly increasing
    symbols: np.ndarray                     # (N,) str
    fields: dict[str, np.ndarray]           # name -> (T, N)
    freq: str = "1d"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = np.asarray(self.index, dtype=np.int64)
        self.symbols = np.asarray(self.symbols).astype(str)
        T, N = len(self.index), len(self.symbols)
        for k, v in self.fields.items():
            if v.shape != (T, N):
                raise ValueError(f"field {k} has shape {v.shape}, expected {(T, N)}")
        if T > 1 and np.any(np.diff(self.index) <= 0):
            raise ValueError("panel index must be strictly increasing")

    # ------------------------------------------------------------------ access
    def __getitem__(self, name: str) -> np.ndarray:
        return self.fields[name]

    def __contains__(self, name: str) -> bool:
        return name in self.fields

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.index), len(self.symbols)

    @property
    def T(self) -> int:
        return len(self.index)

    @property
    def N(self) -> int:
        return len(self.symbols)

    @property
    def close(self) -> np.ndarray:
        return self.fields["close"]

    def dates(self) -> np.ndarray:
        return self.index.astype("datetime64[ns]")

    def symbol_index(self, symbols: Iterable[str]) -> np.ndarray:
        lookup = {s: i for i, s in enumerate(self.symbols)}
        return np.array([lookup[s] for s in symbols], dtype=np.int64)

    # ------------------------------------------------------------------ slicing (views, no copies)
    def islice(self, start: int | None = None, stop: int | None = None) -> "Panel":
        sl = slice(start, stop)
        return Panel(self.index[sl], self.symbols, {k: v[sl] for k, v in self.fields.items()}, self.freq, dict(self.meta))

    def time_slice(self, start: str | np.datetime64 | None = None, end: str | np.datetime64 | None = None) -> "Panel":
        a, b = self.locate(start, end)
        return self.islice(a, b)

    def locate(self, start=None, end=None) -> tuple[int, int]:
        a = 0 if start is None else int(np.searchsorted(self.index, to_ns(start), side="left"))
        b = self.T if end is None else int(np.searchsorted(self.index, to_ns(end, end_of_day=True), side="right"))
        return a, b

    def select(self, symbols: Iterable[str]) -> "Panel":
        idx = self.symbol_index(symbols)
        return Panel(self.index, self.symbols[idx], {k: np.ascontiguousarray(v[:, idx]) for k, v in self.fields.items()},
                     self.freq, dict(self.meta))

    def astype(self, dtype) -> "Panel":
        return Panel(self.index, self.symbols, {k: v.astype(dtype, copy=False) for k, v in self.fields.items()},
                     self.freq, dict(self.meta))

    def __repr__(self) -> str:  # pragma: no cover
        span = ""
        if self.T:
            span = f", {self.dates()[0]} .. {self.dates()[-1]}"
        return f"Panel(freq={self.freq}, T={self.T}, N={self.N}, fields={list(self.fields)}{span})"


def to_ns(x, end_of_day: bool = False) -> int:
    """Parse a date/datetime-like value to int64 ns. Bare dates with ``end_of_day`` include the whole day."""
    if isinstance(x, (int, np.integer)):
        return int(x)
    s = str(x)
    dt = np.datetime64(s, "ns")
    if end_of_day and len(s) <= 10:
        dt = dt + np.timedelta64(1, "D") - np.timedelta64(1, "ns")
    return int(dt.astype(np.int64))


# ---------------------------------------------------------------------------- multi-frequency helpers
def align_index(src_index: np.ndarray, dst_index: np.ndarray, lag: int = 0) -> np.ndarray:
    """For each dst bar, the row of the latest src bar that is complete at that time (``-1`` if none).

    ``lag`` shifts by additional *src* bars for extra conservatism.
    """
    pos = np.searchsorted(src_index, dst_index, side="right") - 1 - lag
    pos[pos < 0] = -1
    return pos


def align_to(src_values: np.ndarray, src_index: np.ndarray, dst_index: np.ndarray, lag: int = 0,
             fill=np.nan) -> np.ndarray:
    """Forward-fill a lower-frequency (or any) array onto another index without look-ahead."""
    pos = align_index(src_index, dst_index, lag)
    out = src_values[np.clip(pos, 0, None)]
    if out.dtype.kind == "f":
        out = out.copy()
        out[pos < 0] = fill
    else:
        out = out.astype(np.float64)
        out[pos < 0] = fill
    return out
