"""Factor / signal diagnostics: IC, rank IC, quantile spreads, decay."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ..features import kernels as K


def ic_series(score: np.ndarray, fwd: np.ndarray, method: str = "spearman", min_count: int = 10) -> np.ndarray:
    a = np.ascontiguousarray(score, dtype=np.float64)
    b = np.ascontiguousarray(fwd, dtype=np.float64)
    if method == "spearman":
        mask = np.isfinite(a) & np.isfinite(b)
        a = K.cs_rank(np.where(mask, a, np.nan), False)
        b = K.cs_rank(np.where(mask, b, np.nan), False)
    return K.row_corr(a, b, min_count)


@njit(parallel=True, cache=True, nogil=True)
def _quantile_means(score, fwd, nq):
    T, N = score.shape
    out = np.full((T, nq), np.nan)
    for t in prange(T):
        m = 0
        for i in range(N):
            if score[t, i] == score[t, i] and fwd[t, i] == fwd[t, i]:
                m += 1
        if m < nq:
            continue
        vals = np.empty(m)
        rets = np.empty(m)
        c = 0
        for i in range(N):
            if score[t, i] == score[t, i] and fwd[t, i] == fwd[t, i]:
                vals[c] = score[t, i]
                rets[c] = fwd[t, i]
                c += 1
        order = np.argsort(vals)
        for q in range(nq):
            lo = q * m // nq
            hi = (q + 1) * m // nq
            s = 0.0
            for k in range(lo, hi):
                s += rets[order[k]]
            if hi > lo:
                out[t, q] = s / (hi - lo)
    return out


def quantile_returns(score: np.ndarray, fwd: np.ndarray, n_quantiles: int = 5) -> np.ndarray:
    return _quantile_means(np.ascontiguousarray(score, dtype=np.float64), np.ascontiguousarray(fwd, dtype=np.float64),
                           int(n_quantiles))


def factor_report(score: np.ndarray, close: np.ndarray, horizons=(1, 5, 21), n_quantiles: int = 5,
                  bars_per_year: float = 252.0) -> dict:
    out = {}
    c = np.ascontiguousarray(close, dtype=np.float64)
    for h in horizons:
        fwd = K.forward_return(c, int(h))
        ic = ic_series(score, fwd)
        icv = ic[np.isfinite(ic)]
        q = quantile_returns(score, fwd, n_quantiles)
        qm = np.nanmean(q, axis=0) if np.isfinite(q).any() else np.full(n_quantiles, np.nan)
        n = len(icv)
        mean = float(icv.mean()) if n else float("nan")
        sd = float(icv.std(ddof=1)) if n > 1 else float("nan")
        # overlapping horizons inflate naive t-stats; scale by sqrt(h) as a rough correction
        t = mean / sd * math.sqrt(n / h) if n > 1 and sd > 0 else float("nan")
        out[f"h{h}"] = {
            "ic_mean": mean, "ic_std": sd, "icir": mean / sd if sd and sd > 0 else float("nan"),
            "ic_t_stat": t, "ic_hit_rate": float((icv > 0).mean()) if n else float("nan"), "n": n,
            "quantile_mean_fwd": [float(x) for x in qm],
            "long_short_per_bar": float((qm[-1] - qm[0]) / h) if n else float("nan"),
        }
    return out
