"""Performance metrics (all computed from per-bar simple returns)."""
from __future__ import annotations

import math

import numpy as np

METRIC_NAMES = [
    "total_return", "cagr", "ann_vol", "sharpe", "sortino", "max_drawdown", "max_dd_bars", "calmar",
    "skew", "kurtosis", "hit_rate", "best_bar", "worst_bar", "avg_gross", "avg_net", "ann_turnover",
    "ann_cost", "n_bars", "n_trades", "final_equity",
]


def drawdown(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity)
    with np.errstate(invalid="ignore", divide="ignore"):
        return equity / peak - 1.0


def _max_dd_duration(dd: np.ndarray) -> int:
    best = cur = 0
    for v in dd:
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def compute_metrics(returns: np.ndarray, bars_per_year: float, risk_free: float = 0.0,
                    gross: np.ndarray | None = None, net: np.ndarray | None = None,
                    turnover: np.ndarray | None = None, costs_frac: np.ndarray | None = None,
                    n_trades: int | None = None, init_equity: float = 1.0) -> dict[str, float]:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    out: dict[str, float] = {k: float("nan") for k in METRIC_NAMES}
    out["n_bars"] = float(n)
    if n < 2:
        return out
    eq = np.cumprod(1.0 + r)
    years = n / bars_per_year
    total = eq[-1] - 1.0
    out["total_return"] = total
    out["cagr"] = eq[-1] ** (1.0 / years) - 1.0 if eq[-1] > 0 and years > 0 else -1.0
    rf_bar = (1 + risk_free) ** (1 / bars_per_year) - 1
    ex = r - rf_bar
    sd = ex.std(ddof=1)
    out["ann_vol"] = r.std(ddof=1) * math.sqrt(bars_per_year)
    out["sharpe"] = ex.mean() / sd * math.sqrt(bars_per_year) if sd > 0 else 0.0
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    out["sortino"] = ex.mean() / downside * math.sqrt(bars_per_year) if downside > 0 else 0.0
    dd = drawdown(np.r_[1.0, eq])
    mdd = -float(np.nanmin(dd))
    out["max_drawdown"] = mdd
    out["max_dd_bars"] = float(_max_dd_duration(dd))
    out["calmar"] = out["cagr"] / mdd if mdd > 0 else 0.0
    m = r.mean()
    s = r.std()
    out["skew"] = float(np.mean((r - m) ** 3) / s**3) if s > 0 else 0.0
    out["kurtosis"] = float(np.mean((r - m) ** 4) / s**4) if s > 0 else 0.0  # non-excess
    nz = r[r != 0]
    out["hit_rate"] = float((nz > 0).mean()) if len(nz) else 0.0
    out["best_bar"] = float(r.max())
    out["worst_bar"] = float(r.min())
    if gross is not None:
        out["avg_gross"] = float(np.nanmean(gross))
    if net is not None:
        out["avg_net"] = float(np.nanmean(net))
    if turnover is not None:
        out["ann_turnover"] = float(np.nansum(turnover) / years)
    if costs_frac is not None:
        out["ann_cost"] = float(np.nansum(costs_frac) / years)
    if n_trades is not None:
        out["n_trades"] = float(n_trades)
    out["final_equity"] = float(init_equity * eq[-1])
    return out


def relative_metrics(returns: np.ndarray, bench: np.ndarray, bars_per_year: float) -> dict[str, float]:
    ok = np.isfinite(returns) & np.isfinite(bench)
    r, b = returns[ok], bench[ok]
    if len(r) < 3 or b.var() == 0:
        return {}
    beta = np.cov(r, b)[0, 1] / b.var(ddof=1)
    alpha = (r.mean() - beta * b.mean()) * bars_per_year
    act = r - b
    te = act.std(ddof=1) * math.sqrt(bars_per_year)
    return {"beta": float(beta), "alpha_ann": float(alpha), "tracking_error": float(te),
            "info_ratio": float(act.mean() * bars_per_year / te) if te > 0 else 0.0,
            "corr": float(np.corrcoef(r, b)[0, 1])}
