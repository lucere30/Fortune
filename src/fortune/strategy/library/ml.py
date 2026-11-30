"""Machine-learning signal with purged, embargoed walk-forward training (no look-ahead)."""
from __future__ import annotations

import importlib
from typing import Any, Literal

import numpy as np
from pydantic import Field

from ...data.bundle import DataBundle
from ...features import kernels as K
from ...features.library import compute
from ...ml.models import RidgeModel
from ..base import Strategy, StrategyParams, register
from ._common import FactorSpec


def _default_features() -> list[FactorSpec]:
    return [
        FactorSpec(name="momentum", params={"lookback": 120, "skip": 5}),
        FactorSpec(name="momentum", params={"lookback": 20, "skip": 0}),
        FactorSpec(name="reversal", params={"lookback": 5}),
        FactorSpec(name="volatility", params={"window": 20}),
        FactorSpec(name="rsi", params={"window": 14}),
        FactorSpec(name="volume_trend", params={"short": 5, "long": 60}),
        FactorSpec(name="price_to_high", params={"window": 120}),
    ]


class MLParams(StrategyParams):
    features: list[FactorSpec] = Field(default_factory=_default_features)
    feature_transform: Literal["zscore", "rank", "raw"] = "zscore"
    horizon: int = Field(5, ge=1, description="Forward-return label horizon (bars)")
    label: Literal["raw", "rank", "zscore"] = "rank"
    train_window: int = Field(504, ge=20, description="Bars of history per training set")
    retrain_every: int = Field(21, ge=1)
    embargo: int | None = Field(None, ge=0, description="Extra gap after purging (default = horizon)")
    model: str = Field("ridge", description="'ridge' or 'module:Class' with fit/predict (e.g. sklearn.ensemble:HistGradientBoostingRegressor)")
    model_params: dict[str, Any] = Field(default_factory=dict)
    ridge_alpha: float = Field(1.0, ge=0)
    max_train_samples: int = Field(200_000, ge=100)
    min_train_samples: int = Field(500, ge=10)
    seed: int = 0


@register("ml_signal")
class MLSignal(Strategy):
    Params = MLParams
    output = "score"
    description = "Pooled cross-sectional model on library features, retrained on a rolling window."

    def warmup(self) -> int:
        return self.p.train_window + self.p.horizon + 300

    def _model(self):
        p = self.p
        if p.model == "ridge":
            return RidgeModel(alpha=p.ridge_alpha)
        mod, cls = p.model.split(":", 1)
        return getattr(importlib.import_module(mod), cls)(**p.model_params)

    def feature_tensor(self, data: DataBundle) -> np.ndarray:
        p, panel = self.p, data.primary
        feats = []
        for f in p.features:
            x = np.array(compute(f.name, panel, **f.params), dtype=np.float64, copy=True)
            if data.universe is not None:
                x[~data.universe] = np.nan
            if p.feature_transform == "zscore":
                x = K.cs_zscore(x, 5.0)
            elif p.feature_transform == "rank":
                x = K.cs_rank(x, True) - 0.5
            feats.append(x)
        return np.stack(feats, axis=-1)  # (T, N, F)

    def generate(self, data: DataBundle) -> np.ndarray:
        p, panel = self.p, data.primary
        T, N = panel.shape
        X = self.feature_tensor(data)
        y = K.forward_return(np.ascontiguousarray(panel.close, dtype=np.float64), p.horizon)
        if data.universe is not None:
            y[~data.universe] = np.nan
        if p.label == "rank":
            y = K.cs_rank(y, True) - 0.5
        elif p.label == "zscore":
            y = K.cs_zscore(y, 5.0)
        gap = p.horizon + (p.embargo if p.embargo is not None else p.horizon)
        rng = np.random.default_rng(p.seed)
        out = np.full((T, N), np.nan)
        first = p.train_window + gap
        for t0 in range(first, T, p.retrain_every):
            # training rows s satisfy s + horizon <= t0 - embargo: their labels are fully known at t0
            hi = t0 - gap + 1
            lo = max(0, hi - p.train_window)
            Xtr = X[lo:hi].reshape(-1, X.shape[-1])
            ytr = y[lo:hi].reshape(-1)
            ok = np.isfinite(ytr) & np.isfinite(Xtr).all(1)
            if ok.sum() < p.min_train_samples:
                continue
            idx = np.flatnonzero(ok)
            if len(idx) > p.max_train_samples:
                idx = rng.choice(idx, p.max_train_samples, replace=False)
            model = self._model()
            model.fit(Xtr[idx], ytr[idx])
            t1 = min(t0 + p.retrain_every, T)
            Xte = X[t0:t1].reshape(-1, X.shape[-1])
            okte = np.isfinite(Xte).all(1)
            pred = np.full(Xte.shape[0], np.nan)
            if okte.any():
                pred[okte] = np.asarray(model.predict(Xte[okte]), dtype=np.float64).ravel()
            out[t0:t1] = pred.reshape(t1 - t0, N)
        return out
