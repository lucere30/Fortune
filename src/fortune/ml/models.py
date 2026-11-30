"""Lightweight models and purged cross-validation splitters."""
from __future__ import annotations

from typing import Iterator

import numpy as np


class RidgeModel:
    """Closed-form ridge regression with intercept (no external deps)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeModel":
        xm = X.mean(0)
        ym = y.mean()
        Xc = X - xm
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])  # same convention as sklearn Ridge
        self.coef_ = np.linalg.solve(A, Xc.T @ (y - ym))
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None, "fit first"
        return X @ self.coef_ + self.intercept_


def purged_walk_forward(n: int, train: int, test: int, horizon: int, embargo: int = 0,
                        anchored: bool = False) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Index splits where training labels (which look ``horizon`` bars ahead) never overlap the test block."""
    gap = horizon + embargo
    start = train + gap
    while start < n:
        stop = min(start + test, n)
        hi = start - gap
        lo = 0 if anchored else max(0, hi - train)
        yield np.arange(lo, hi), np.arange(start, stop)
        start = stop
