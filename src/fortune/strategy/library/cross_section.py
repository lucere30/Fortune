"""Cross-sectional multi-factor stock selection (emits scores; portfolio layer picks/weights)."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from ...data.bundle import DataBundle
from ...features import kernels as K
from ..base import Strategy, StrategyParams, register
from ._common import FactorSpec, combine_factors


def _default_factors() -> list[FactorSpec]:
    return [FactorSpec(name="momentum", weight=1.0, params={"lookback": 252, "skip": 21})]


class MultiFactorParams(StrategyParams):
    factors: list[FactorSpec] = Field(default_factory=_default_factors)
    transform: Literal["zscore", "rank", "raw"] = "zscore"
    winsor: float = Field(3.0, ge=0, description="Winsorise z-scores at +-winsor (0 = off)")
    smoothing_span: float = Field(0.0, ge=0, description="EMA span applied to the combined score (0 = off)")
    min_coverage: float = Field(0.0, ge=0, le=1, description="Drop rows where fewer than this share of assets have a score")


@register("multi_factor")
class MultiFactor(Strategy):
    Params = MultiFactorParams
    output = "score"
    description = "Weighted combination of cross-sectionally standardised factors from the feature library."

    def warmup(self) -> int:
        lb = 0
        for f in self.p.factors:
            lb = max(lb, *[int(v) for v in f.params.values() if isinstance(v, (int, float))], 0)
        return lb + 5

    def generate(self, data: DataBundle) -> np.ndarray:
        p = self.p
        score = combine_factors(data.primary, p.factors, data.universe, p.transform, p.winsor, p.min_coverage)
        if p.smoothing_span > 0:
            score = K.ewm_mean(score, 2.0 / (p.smoothing_span + 1.0), 1)
            if data.universe is not None:
                score[~data.universe] = np.nan
        return score
