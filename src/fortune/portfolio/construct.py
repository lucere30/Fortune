"""Strategy output -> target weights + rebalance schedule."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..config.schema import PortfolioConfig
from ..data.calendar import panel_tz, period_end_mask
from ..data.panel import Panel, panel_bars_per_year
from ..features import kernels as K
from ..features.cache import cached
from ..features.library import realized_vol, returns


# ---------------------------------------------------------------------------- selection kernels
@njit(parallel=True, cache=True, nogil=True)
def _select_ranks(score, k_long, k_short, q, use_quantile):
    """+1 for selected longs, -1 for selected shorts, 0 otherwise (per row, ignoring NaN)."""
    T, N = score.shape
    out = np.zeros((T, N))
    for t in prange(T):
        m = 0
        for i in range(N):
            if score[t, i] == score[t, i]:
                m += 1
        if m == 0:
            continue
        idx = np.empty(m, dtype=np.int64)
        vals = np.empty(m)
        c = 0
        for i in range(N):
            if score[t, i] == score[t, i]:
                idx[c] = i
                vals[c] = score[t, i]
                c += 1
        order = np.argsort(vals, kind="mergesort")
        kl = k_long
        ks = k_short
        if use_quantile:
            kl = int(np.floor(q * m))
            ks = kl if k_short > 0 else 0
            if kl < 1:
                kl = 1
        if kl + ks > m:
            kl = min(kl, m // 2 if ks > 0 else m)
            ks = min(ks, m - kl)
        for r in range(kl):
            out[t, idx[order[m - 1 - r]]] = 1.0
        for r in range(ks):
            out[t, idx[order[r]]] = -1.0
    return out


def _normalize_sides(w: np.ndarray, long_gross: float, short_gross: float) -> np.ndarray:
    return K.normalize_sides(np.ascontiguousarray(w, dtype=np.float64), float(long_gross), float(short_gross))


def side_grosses(cfg: PortfolioConfig) -> tuple[float, float]:
    if cfg.long_only:
        return (cfg.long_gross if cfg.long_gross is not None else cfg.gross_leverage), 0.0
    lg = cfg.long_gross if cfg.long_gross is not None else cfg.gross_leverage * (1 + cfg.net_exposure) / 2
    sg = cfg.short_gross if cfg.short_gross is not None else cfg.gross_leverage * (1 - cfg.net_exposure) / 2
    return lg, sg


def scores_to_weights(score: np.ndarray, panel: Panel, universe: np.ndarray | None, cfg: PortfolioConfig) -> np.ndarray:
    s = np.ascontiguousarray(score, dtype=np.float64)
    if universe is not None:
        s = K.mask_to_nan(s, universe)
    lg, sg = side_grosses(cfg)
    short = 0 if cfg.long_only else 1
    if cfg.scheme in ("top_k", "quantile"):
        sel = _select_ranks(s, cfg.long_k, cfg.short_k if short else 0, cfg.quantile, cfg.scheme == "quantile")
        if cfg.scheme == "quantile" and not short:
            sel[sel < 0] = 0
        if cfg.weighting == "equal":
            raw = sel
        elif cfg.weighting == "score":
            z = np.nan_to_num(K.cs_zscore(s, 3.0))
            raw = sel * np.maximum(np.abs(z), 1e-6)
        else:  # inverse_vol
            raw = sel * _inverse_vol(panel.close, cfg.vol_lookback)
    elif cfg.scheme == "rank":
        r = K.cs_rank(s, True)
        raw = np.nan_to_num(r - 0.5) if short else np.nan_to_num(r)
    elif cfg.scheme == "zscore":
        z = np.nan_to_num(K.cs_zscore(s, 3.0))
        raw = z if short else np.maximum(z, 0.0)
    else:
        raise ValueError("strategy emits scores; choose portfolio.scheme top_k / quantile / rank / zscore")
    return _normalize_sides(raw, lg, sg)


@cached
def _inverse_vol(close: np.ndarray, lookback: int) -> np.ndarray:
    vol = realized_vol(close, lookback)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(np.where(vol > 0, 1.0 / vol, 0.0), posinf=0.0)


@njit(cache=True, nogil=True)
def _vol_scale(port_ret, lookback, target_per_bar, max_lev):
    T = port_ret.shape[0]
    out = np.ones(T)
    s = 0.0
    s2 = 0.0
    c = 0
    for t in range(T):
        v = port_ret[t]
        if v == v:
            s += v
            s2 += v * v
            c += 1
        if t >= lookback:
            o = port_ret[t - lookback]
            if o == o:
                s -= o
                s2 -= o * o
                c -= 1
        if c >= max(5, lookback // 2):
            var = (s2 - s * s / c) / (c - 1)
            if var > 0:
                sc = target_per_bar / np.sqrt(var)
                out[t] = sc if sc < max_lev else max_lev
    return out


def rebalance_mask(index: np.ndarray, rule: str, offset: int = 0, tz: str = "America/New_York") -> np.ndarray:
    T = len(index)
    r = str(rule).strip().upper()
    if r.isdigit():
        n = max(int(r), 1)
        m = np.zeros(T, dtype=bool)
        m[offset % n::n] = True
        return m
    m = period_end_mask(index, r, tz)
    if offset:
        ends = np.flatnonzero(m)
        m = np.zeros(T, dtype=bool)
        m[np.clip(ends - offset, 0, T - 1)] = True
    return m


def build_targets(raw: np.ndarray, output: str, panel: Panel, universe: np.ndarray | None,
                  cfg: PortfolioConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (target weights (T, N), rebalance mask (T,))."""
    if output == "score":
        w = scores_to_weights(raw, panel, universe, cfg)
    else:
        if cfg.scheme != "passthrough":
            w = scores_to_weights(raw, panel, universe, cfg)
        else:
            w = np.nan_to_num(np.asarray(raw, dtype=np.float64))
            if universe is not None:
                w = np.where(universe, w, 0.0)
            gross = np.abs(w).sum(1, keepdims=True)
            if cfg.normalize_passthrough:
                with np.errstate(invalid="ignore", divide="ignore"):
                    f = np.where(gross > cfg.gross_leverage, cfg.gross_leverage / gross, 1.0)
                w = w * f
    if cfg.max_weight < 1.0 or np.abs(w).max(initial=0) > cfg.max_weight:
        w = np.clip(w, -cfg.max_weight, cfg.max_weight)

    reb = rebalance_mask(panel.index, cfg.rebalance, cfg.rebalance_offset, panel_tz(panel))

    if cfg.smoothing_halflife > 0 or cfg.vol_target:
        # work on the rebalance-row subsequence so holding periods do not distort the EMA / vol estimate
        if cfg.smoothing_halflife > 0:
            alpha = 1 - 0.5 ** (1.0 / cfg.smoothing_halflife)
            rows = np.flatnonzero(reb)
            if len(rows):
                sm = K.ewm_mean(np.ascontiguousarray(w[rows]), alpha, 1)
                w = w.copy()
                w[rows] = np.nan_to_num(sm)
        if cfg.vol_target:
            r = np.nan_to_num(returns(panel.close, 1))
            held = _hold_rows(w, reb)
            port = np.r_[np.nan, (held[:-1] * r[1:]).sum(1)]
            target = cfg.vol_target / np.sqrt(panel_bars_per_year(panel))
            scale = _vol_scale(port, cfg.vol_target_lookback, target, cfg.vol_target_max_leverage)
            w = w * scale[:, None]
    return np.ascontiguousarray(w, dtype=np.float64), reb


def _hold_rows(w: np.ndarray, reb: np.ndarray) -> np.ndarray:
    """Forward-fill weights from rebalance rows (approximate held weights, ignoring drift)."""
    idx = np.where(reb, np.arange(len(reb)), -1)
    idx = np.maximum.accumulate(idx)
    out = np.zeros_like(w)
    ok = idx >= 0
    out[ok] = w[idx[ok]]
    return out
