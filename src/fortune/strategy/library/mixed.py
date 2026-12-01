"""Mixed-frequency example: daily cross-sectional selection + intraday timing on the primary grid."""
from __future__ import annotations

import numpy as np
from pydantic import Field

from ...data.bundle import DataBundle
from ...data.calendar import panel_tz, session_dates
from ...features.library import sma
from ..base import Strategy, StrategyParams, register
from ._common import FactorSpec, combine_factors


class DailySelectIntradayParams(StrategyParams):
    daily_freq: str = "1d"
    select_factors: list[FactorSpec] = Field(
        default_factory=lambda: [FactorSpec(name="momentum", params={"lookback": 60, "skip": 5})])
    top_k: int = Field(10, ge=1)
    daily_lag: int = Field(0, ge=0, description="Extra daily bars of delay on the selection")
    timing_window: int = Field(30, ge=2, description="Intraday SMA window (primary bars)")
    timing_band: float = Field(0.0, ge=0)
    flatten_at_close: bool = Field(True, description="Zero weights on the last bar of each session (no overnight risk)")


@register("daily_select_intraday")
class DailySelectIntraday(Strategy):
    Params = DailySelectIntradayParams
    output = "weights"
    description = "Pick top-k names on daily factors, hold them intraday only while price > intraday SMA."

    def required_freqs(self) -> list[str]:
        return [self.p.daily_freq]

    def warmup(self) -> int:
        return self.p.timing_window + 1

    def generate(self, data: DataBundle) -> np.ndarray:
        p = self.p
        daily = data.panel(p.daily_freq)
        score_d = combine_factors(daily, p.select_factors, None, "zscore", 3.0)
        # top-k mask on the daily grid
        ranked = np.where(np.isfinite(score_d), -score_d, np.inf)
        order = np.argsort(ranked, axis=1)[:, : p.top_k]
        sel_d = np.zeros(score_d.shape)
        rows = np.arange(score_d.shape[0])[:, None]
        sel_d[rows, order] = np.isfinite(score_d[rows, order])
        sel = np.nan_to_num(data.align(sel_d, p.daily_freq, lag=p.daily_lag))       # no look-ahead
        c = np.asarray(data.primary.close, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            timing = c > sma(c, p.timing_window) * (1 + p.timing_band)
        w = sel * timing / p.top_k
        if data.universe is not None:
            w[~data.universe] = 0.0
        if p.flatten_at_close:
            d = session_dates(data.primary.index, panel_tz(data.primary))
            last = np.r_[d[1:] != d[:-1], True]
            w[last] = 0.0
        return w
