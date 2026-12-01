from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numba import njit, prange
from pydantic import BaseModel, ConfigDict, Field

from ...data.panel import Panel, panel_bars_per_year
from ...features import kernels as K
from ...features.cache import cached
from ...features.library import compute, realized_vol


class FactorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    weight: float = 1.0
    params: dict[str, Any] = Field(default_factory=dict)


_MODES = {"zscore": 0, "rank": 1, "raw": 2}


@cached
def standardized_factor(panel: Panel, universe: np.ndarray | None, name: str, params: dict,
                        transform: str, winsor: float) -> np.ndarray:
    """Factor restricted to the universe and cross-sectionally transformed (memoised across trials)."""
    x = np.ascontiguousarray(compute(name, panel, **params), dtype=np.float64)
    use = universe is not None
    m = universe if use else np.ones((1, 1), dtype=np.bool_)
    return K.cs_standardize_masked(x, m, use, _MODES[transform], float(winsor))


def combine_factors(panel: Panel, factors: list[FactorSpec], universe: np.ndarray | None,
                    transform: Literal["zscore", "rank", "raw"] = "zscore", winsor: float = 3.0,
                    min_coverage: float = 0.0) -> np.ndarray:
    """Weighted mean of cross-sectionally standardised factors, restricted to the universe.

    A factor that is missing for an asset is skipped (its weight is dropped) rather than counted as 0.
    """
    if not factors:
        raise ValueError("at least one factor required")
    acc = np.zeros(panel.shape)
    wpresent = np.zeros(panel.shape)
    for f in factors:
        x = standardized_factor(panel, universe, f.name, f.params, transform, winsor)
        K.weighted_accumulate(acc, wpresent, x, float(f.weight))
    out = K.safe_divide(acc, wpresent)
    if min_coverage > 0:
        cov = np.isfinite(out).sum(1) / max(out.shape[1], 1)
        out[cov < min_coverage] = np.nan
    return out


def size_positions(pos: np.ndarray, panel: Panel, universe: np.ndarray | None, sizing: str,
                   vol_lookback: int, asset_vol_target: float) -> np.ndarray:
    """Turn directional positions (-1/0/+1, or fractional) into weights.

    * equal       : pos / (# eligible assets)          (fraction of capital per name = 1/N universe)
    * equal_active: pos / (# assets with a position)   (fully invested across active signals)
    * inverse_vol : pos * (1/vol) / sum_eligible(1/vol)
    * vol_target  : pos * asset_vol_target / annual_vol / (# eligible assets)
    """
    pos = np.nan_to_num(pos)
    elig = np.isfinite(panel.close) if universe is None else universe
    n = np.maximum(elig.sum(1, keepdims=True), 1)
    if sizing == "equal":
        return np.where(elig, pos / n, 0.0)
    if sizing == "equal_active":
        act = np.maximum(((pos != 0) & elig).sum(1, keepdims=True), 1)
        return np.where(elig, pos / act, 0.0)
    vol = realized_vol(panel.close, vol_lookback) * np.sqrt(panel_bars_per_year(panel))
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(elig & (vol > 0), 1.0 / vol, 0.0)
    if sizing == "inverse_vol":
        s = np.maximum(inv.sum(1, keepdims=True), 1e-12)
        return pos * inv / s
    if sizing == "vol_target":
        return pos * asset_vol_target * inv / n
    raise ValueError(f"unknown sizing '{sizing}'")


@njit(parallel=True, cache=True, nogil=True)
def hysteresis(sig, upper, lower, allow_short):
    """Stateful position from a signal: enter long when sig > upper, exit when sig < lower;
    symmetric for shorts (sig < -upper enter, sig > -lower exit)."""
    T, N = sig.shape
    out = np.zeros((T, N))
    for j in prange(N):
        p = 0.0
        for t in range(T):
            s = sig[t, j]
            if s != s:
                p = 0.0
            elif p == 0.0:
                if s > upper:
                    p = 1.0
                elif allow_short and s < -upper:
                    p = -1.0
            elif p > 0:
                if s < lower:
                    p = 0.0
                    if allow_short and s < -upper:
                        p = -1.0
            else:
                if s > -lower:
                    p = 0.0
                    if s > upper:
                        p = 1.0
            out[t, j] = p
    return out


def annual_factor(panel: Panel) -> float:
    return float(np.sqrt(panel_bars_per_year(panel)))
