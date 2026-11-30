"""Named, parameterised features/factors computed from a Panel.

Each feature is ``fn(panel, **params) -> (T, N) float64`` and uses only data available at row t.
Results are memoised (see :mod:`fortune.features.cache`), so parameter sweeps reuse work.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..data.panel import Panel
from . import kernels as K
from .cache import cached

FEATURES: dict[str, Callable[..., np.ndarray]] = {}


def feature(name: str):
    def deco(fn):
        c = cached(fn)
        FEATURES[name] = c
        return c
    return deco


def compute(name: str, panel: Panel, **params) -> np.ndarray:
    if name not in FEATURES:
        raise KeyError(f"unknown feature '{name}'. Available: {sorted(FEATURES)}")
    return FEATURES[name](panel, **params)


def _f64(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


# ---------------------------------------------------------------------------- primitives (cached)
@cached
def sma(x: np.ndarray, window: int, minp: int | None = None) -> np.ndarray:
    return K.rolling_mean(_f64(x), int(window), int(minp if minp is not None else window))


@cached
def ema(x: np.ndarray, span: float, minp: int | None = None) -> np.ndarray:
    return K.ewm_mean(_f64(x), 2.0 / (float(span) + 1.0), int(minp if minp is not None else max(1, int(span))))


@cached
def rstd(x: np.ndarray, window: int, minp: int | None = None) -> np.ndarray:
    return K.rolling_std(_f64(x), int(window), int(minp if minp is not None else window), 1)


@cached
def rmax(x: np.ndarray, window: int) -> np.ndarray:
    return K.rolling_max(_f64(x), int(window), int(window))


@cached
def rmin(x: np.ndarray, window: int) -> np.ndarray:
    return K.rolling_min(_f64(x), int(window), int(window))


@cached
def returns(x: np.ndarray, n: int = 1) -> np.ndarray:
    return K.pct_change(_f64(x), int(n))


@cached
def log_returns(x: np.ndarray, n: int = 1) -> np.ndarray:
    return K.log_return(_f64(x), int(n))


@cached
def realized_vol(x: np.ndarray, window: int) -> np.ndarray:
    """Per-bar volatility of log returns over ``window`` bars."""
    return rstd(log_returns(x, 1), int(window), max(2, int(window) // 2))


def ma(x: np.ndarray, window: int, kind: str = "sma") -> np.ndarray:
    return ema(x, window) if kind == "ema" else sma(x, window)


# ---------------------------------------------------------------------------- factor library
@feature("momentum")
def momentum(panel: Panel, lookback: int = 252, skip: int = 21) -> np.ndarray:
    c = _f64(panel.close)
    past = K.shift(c, int(lookback))
    recent = K.shift(c, int(skip)) if skip > 0 else c
    with np.errstate(invalid="ignore", divide="ignore"):
        return recent / past - 1.0


@feature("vol_adj_momentum")
def vol_adj_momentum(panel: Panel, lookback: int = 252, skip: int = 21, vol_window: int = 63) -> np.ndarray:
    m = momentum(panel, lookback=lookback, skip=skip)
    v = realized_vol(panel.close, vol_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        return m / (v * np.sqrt(max(lookback - skip, 1)))


@feature("reversal")
def reversal(panel: Panel, lookback: int = 5) -> np.ndarray:
    return -returns(panel.close, int(lookback))


@feature("volatility")
def volatility(panel: Panel, window: int = 20) -> np.ndarray:
    return realized_vol(panel.close, window)


@feature("low_volatility")
def low_volatility(panel: Panel, window: int = 60) -> np.ndarray:
    return -realized_vol(panel.close, window)


@feature("rsi")
def rsi_feature(panel: Panel, window: int = 14) -> np.ndarray:
    return K.rsi(_f64(panel.close), int(window))


@feature("ma_ratio")
def ma_ratio(panel: Panel, fast: int = 20, slow: int = 100, kind: str = "sma") -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return ma(panel.close, fast, kind) / ma(panel.close, slow, kind) - 1.0


@feature("price_to_high")
def price_to_high(panel: Panel, window: int = 252) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return _f64(panel.close) / rmax(panel.close, window) - 1.0


@feature("zscore_price")
def zscore_price(panel: Panel, window: int = 20) -> np.ndarray:
    c = _f64(panel.close)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (c - sma(c, window)) / rstd(c, window)


@feature("volume_trend")
def volume_trend(panel: Panel, short: int = 5, long: int = 60) -> np.ndarray:
    v = _f64(panel["volume"])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(sma(v, short, max(1, short // 2)) / sma(v, long, max(1, long // 2)))


@feature("dollar_volume")
def dollar_volume(panel: Panel, window: int = 20) -> np.ndarray:
    dv = _dv(panel)
    return sma(dv, window, max(1, window // 2))


@cached
def _dv(panel: Panel) -> np.ndarray:
    return _f64(panel.close) * _f64(panel["volume"])


@feature("atr_pct")
def atr_pct(panel: Panel, window: int = 14) -> np.ndarray:
    tr = _tr(panel)
    with np.errstate(invalid="ignore", divide="ignore"):
        return K.ewm_mean(tr, 1.0 / window, window) / _f64(panel.close)


@cached
def _tr(panel: Panel) -> np.ndarray:
    return K.true_range(_f64(panel["high"]), _f64(panel["low"]), _f64(panel.close))


@feature("market_beta")
def market_beta(panel: Panel, window: int = 120) -> np.ndarray:
    r = returns(panel.close, 1)
    mkt = np.broadcast_to(_row_mean(r), r.shape).copy()
    beta, _, _ = K.rolling_cov_beta(r, mkt, int(window), max(10, int(window) // 2))
    return beta


@feature("residual_momentum")
def residual_momentum(panel: Panel, lookback: int = 252, skip: int = 21, beta_window: int = 120) -> np.ndarray:
    """Momentum net of market exposure: mom - beta * market_mom."""
    m = momentum(panel, lookback=lookback, skip=skip)
    b = market_beta(panel, window=beta_window)
    return m - b * _row_mean(m)


def _row_mean(x: np.ndarray) -> np.ndarray:
    """NaN-aware cross-sectional mean (NaN for empty rows, no warnings)."""
    ok = np.isfinite(x)
    cnt = ok.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, np.where(ok, x, 0.0).sum(1, keepdims=True) / cnt, np.nan)


def atr(panel: Panel, window: int = 14) -> np.ndarray:
    return K.ewm_mean(_tr(panel), 1.0 / window, window)
