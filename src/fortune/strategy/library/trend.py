"""Single-asset timing / CTA-style strategies (applied independently to every asset)."""
from __future__ import annotations

from typing import Literal

import numpy as np
from numba import njit, prange
from pydantic import Field, model_validator

from ...data.bundle import DataBundle
from ...features import kernels as K
from ...features.library import atr, ma, rmax, rmin, sma
from ..base import Strategy, StrategyParams, register
from ._common import hysteresis, size_positions


class _Sizing(StrategyParams):
    allow_short: bool = False
    sizing: Literal["equal", "equal_active", "inverse_vol", "vol_target"] = "equal"
    vol_lookback: int = Field(20, ge=2)
    asset_vol_target: float = Field(0.15, gt=0, description="Annualised vol per position for sizing=vol_target")


# ============================================================================ moving-average crossover
class MACrossParams(_Sizing):
    fast: int = Field(20, ge=1)
    slow: int = Field(100, ge=2)
    ma_type: Literal["sma", "ema"] = "sma"
    band: float = Field(0.0, ge=0, description="Hysteresis band on fast/slow-1 (e.g. 0.01 = 1%)")

    @model_validator(mode="after")
    def _order(self):
        if self.fast >= self.slow:
            raise ValueError("fast must be < slow")
        return self


@register("ma_cross")
class MACross(Strategy):
    Params = MACrossParams
    output = "weights"
    description = "Fast/slow moving-average trend following with hysteresis band and vol-aware sizing."

    def warmup(self) -> int:
        return self.p.slow + self.p.vol_lookback

    def generate(self, data: DataBundle) -> np.ndarray:
        p, panel = self.p, data.primary
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = ma(panel.close, p.fast, p.ma_type) / ma(panel.close, p.slow, p.ma_type) - 1.0
        pos = hysteresis(np.ascontiguousarray(ratio), p.band, -p.band, p.allow_short)
        return size_positions(pos, panel, data.universe, p.sizing, p.vol_lookback, p.asset_vol_target)


# ============================================================================ Donchian breakout + ATR stop
@njit(parallel=True, cache=True, nogil=True)
def _donchian(close, hh, ll, xh, xl, atr_, stop_atr, allow_short):
    T, N = close.shape
    out = np.zeros((T, N))
    for j in prange(N):
        pos = 0.0
        stop = np.nan
        for t in range(T):
            c = close[t, j]
            if c != c:
                pos = 0.0
                continue
            a = atr_[t, j]
            if pos > 0:
                if (xl[t, j] == xl[t, j] and c < xl[t, j]) or (stop == stop and c < stop):
                    pos = 0.0
                elif a == a and stop_atr > 0:
                    stop = max(stop, c - stop_atr * a) if stop == stop else c - stop_atr * a
            elif pos < 0:
                if (xh[t, j] == xh[t, j] and c > xh[t, j]) or (stop == stop and c > stop):
                    pos = 0.0
                elif a == a and stop_atr > 0:
                    stop = min(stop, c + stop_atr * a) if stop == stop else c + stop_atr * a
            if pos == 0.0:
                stop = np.nan
                if hh[t, j] == hh[t, j] and c > hh[t, j]:
                    pos = 1.0
                    if a == a and stop_atr > 0:
                        stop = c - stop_atr * a
                elif allow_short and ll[t, j] == ll[t, j] and c < ll[t, j]:
                    pos = -1.0
                    if a == a and stop_atr > 0:
                        stop = c + stop_atr * a
            out[t, j] = pos
    return out


class DonchianParams(_Sizing):
    entry_window: int = Field(55, ge=2)
    exit_window: int = Field(20, ge=2)
    atr_window: int = Field(20, ge=2)
    stop_atr: float = Field(2.0, ge=0, description="Trailing stop in ATRs (0 = off)")


@register("donchian")
class Donchian(Strategy):
    Params = DonchianParams
    output = "weights"
    description = "Donchian channel breakout with channel exit and ATR trailing stop."

    def warmup(self) -> int:
        return max(self.p.entry_window, self.p.exit_window, self.p.atr_window) + 1

    def generate(self, data: DataBundle) -> np.ndarray:
        p, panel = self.p, data.primary
        hi = np.ascontiguousarray(panel["high"], dtype=np.float64)
        lo = np.ascontiguousarray(panel["low"], dtype=np.float64)
        # channels from *previous* bars so the current bar can break them
        hh = K.shift(rmax(hi, p.entry_window), 1)
        ll = K.shift(rmin(lo, p.entry_window), 1)
        xh = K.shift(rmax(hi, p.exit_window), 1)
        xl = K.shift(rmin(lo, p.exit_window), 1)
        pos = _donchian(np.ascontiguousarray(panel.close, dtype=np.float64), hh, ll, xh, xl,
                        atr(panel, p.atr_window), p.stop_atr, p.allow_short)
        return size_positions(pos, panel, data.universe, p.sizing, p.vol_lookback, p.asset_vol_target)


# ============================================================================ RSI mean reversion
@njit(parallel=True, cache=True, nogil=True)
def _rsi_states(r, trend_ok_long, trend_ok_short, lower, upper, exit_level, max_hold, allow_short):
    T, N = r.shape
    out = np.zeros((T, N))
    for j in prange(N):
        pos = 0.0
        held = 0
        for t in range(T):
            v = r[t, j]
            if v != v:
                pos = 0.0
                held = 0
                continue
            if pos > 0 and (v >= exit_level or (max_hold > 0 and held >= max_hold)):
                pos = 0.0
            elif pos < 0 and (v <= exit_level or (max_hold > 0 and held >= max_hold)):
                pos = 0.0
            if pos == 0.0:
                held = 0
                if v < lower and trend_ok_long[t, j]:
                    pos = 1.0
                elif allow_short and v > upper and trend_ok_short[t, j]:
                    pos = -1.0
            else:
                held += 1
            out[t, j] = pos
    return out


class RSIParams(_Sizing):
    window: int = Field(14, ge=2)
    lower: float = Field(30.0, ge=0, le=100)
    upper: float = Field(70.0, ge=0, le=100)
    exit_level: float = Field(50.0, ge=0, le=100)
    max_hold: int = Field(0, ge=0, description="Force exit after N bars (0 = off)")
    trend_filter: int = Field(0, ge=0, description="Only buy dips above an N-bar SMA (sell rips below it); 0 = off")


@register("rsi_reversion")
class RSIReversion(Strategy):
    Params = RSIParams
    output = "weights"
    description = "RSI oversold/overbought mean reversion with optional trend filter and max holding period."

    def warmup(self) -> int:
        return max(self.p.window * 3, self.p.trend_filter, self.p.vol_lookback)

    def generate(self, data: DataBundle) -> np.ndarray:
        p, panel = self.p, data.primary
        c = np.ascontiguousarray(panel.close, dtype=np.float64)
        r = K.rsi(c, p.window)
        if p.trend_filter:
            m = sma(c, p.trend_filter)
            up, dn = c > m, c < m
        else:
            up = dn = np.ones(c.shape, dtype=bool)
        pos = _rsi_states(r, up, dn, p.lower, p.upper, p.exit_level, p.max_hold, p.allow_short)
        return size_positions(pos, panel, data.universe, p.sizing, p.vol_lookback, p.asset_vol_target)
