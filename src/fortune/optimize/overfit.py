"""Overfitting diagnostics for parameter searches.

* Deflated Sharpe Ratio — Bailey & López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting and Non-Normality".
* Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation — Bailey,
  Borwein, López de Prado & Zhu (2015/2017), "The Probability of Backtest Overfitting".
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def sharpe_per_bar(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """E[max SR] of ``n_trials`` independent zero-skill strategies (per-bar SR units)."""
    if n_trials < 2 or sr_variance <= 0:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(sr_variance) * ((1 - g) * norm.ppf(1 - 1.0 / n_trials) + g * norm.ppf(1 - 1.0 / (n_trials * math.e)))


def probabilistic_sharpe(sr: float, sr_benchmark: float, n_obs: int, skew: float, kurt: float) -> float:
    """PSR: P(true SR > benchmark) given estimation error; ``kurt`` is non-excess kurtosis."""
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr * sr
    if n_obs < 2 or denom <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)))


def deflated_sharpe(best_returns: np.ndarray, trial_sharpes: np.ndarray, n_trials: int | None = None) -> dict:
    r = best_returns[np.isfinite(best_returns)]
    sr = sharpe_per_bar(r)
    srs = trial_sharpes[np.isfinite(trial_sharpes)]
    n = int(n_trials or len(srs))
    var = float(srs.var(ddof=1)) if len(srs) > 1 else 0.0
    sr0 = expected_max_sharpe(var, n)
    m, s = r.mean(), r.std()
    skew = float(np.mean((r - m) ** 3) / s**3) if s > 0 else 0.0
    kurt = float(np.mean((r - m) ** 4) / s**4) if s > 0 else 3.0
    return {"sharpe_per_bar": sr, "expected_max_sharpe_per_bar": sr0, "n_trials": n, "sr_variance": var,
            "skew": skew, "kurtosis": kurt, "dsr": probabilistic_sharpe(sr, sr0, len(r), skew, kurt),
            "psr_vs_zero": probabilistic_sharpe(sr, 0.0, len(r), skew, kurt)}


def pbo_cscv(returns: np.ndarray, n_splits: int = 16, max_combinations: int = 20000, seed: int = 0) -> dict:
    """``returns``: (T, n_trials) per-bar returns of every configuration evaluated on the same rows.

    Splits T into ``n_splits`` contiguous blocks; for each half/half combination picks the in-sample
    best (by Sharpe) and records its out-of-sample relative rank. PBO = P(logit of OOS rank <= 0).
    """
    M = np.nan_to_num(np.asarray(returns, dtype=np.float64))
    T, N = M.shape
    if N < 2 or T < n_splits * 2:
        return {"pbo": float("nan"), "n_combinations": 0}
    edges = np.linspace(0, T, n_splits + 1).astype(int)
    S1 = np.stack([M[edges[i]:edges[i + 1]].sum(0) for i in range(n_splits)])           # (S, N)
    S2 = np.stack([(M[edges[i]:edges[i + 1]] ** 2).sum(0) for i in range(n_splits)])
    cnt = np.diff(edges).astype(float)
    combos = list(itertools.combinations(range(n_splits), n_splits // 2))
    if len(combos) > max_combinations:
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in rng.choice(len(combos), max_combinations, replace=False)]
    lambdas = np.empty(len(combos))
    is_best = np.empty(len(combos))
    oos_of_best = np.empty(len(combos))
    full = set(range(n_splits))

    def sr(idx):
        idx = list(idx)
        n = cnt[idx].sum()
        s1 = S1[idx].sum(0)
        s2 = S2[idx].sum(0)
        mean = s1 / n
        var = np.maximum(s2 / n - mean**2, 0) * n / max(n - 1, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(var > 0, mean / np.sqrt(var), 0.0)

    for k, c in enumerate(combos):
        sr_is = sr(c)
        sr_oos = sr(sorted(full - set(c)))
        best = int(np.argmax(sr_is))
        rank = (sr_oos < sr_oos[best]).sum() + 0.5 * ((sr_oos == sr_oos[best]).sum() - 1) + 1  # 1..N
        w = rank / (N + 1)
        lambdas[k] = math.log(w / (1 - w))
        is_best[k] = sr_is[best]
        oos_of_best[k] = sr_oos[best]
    slope = float(np.polyfit(is_best, oos_of_best, 1)[0]) if len(combos) > 2 and np.ptp(is_best) > 0 else float("nan")
    return {"pbo": float((lambdas <= 0).mean()), "n_combinations": len(combos), "logit_mean": float(lambdas.mean()),
            "degradation_slope": slope, "prob_oos_loss": float((oos_of_best < 0).mean())}
