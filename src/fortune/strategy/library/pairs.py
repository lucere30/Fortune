"""Pairs / statistical arbitrage on log-price spreads with rolling hedge ratios."""
from __future__ import annotations

import numpy as np
from numba import njit
from pydantic import Field, model_validator

from ...data.bundle import DataBundle
from ...features import kernels as K
from ...features.library import log_returns, sma
from ..base import Strategy, StrategyParams, register


@njit(cache=True, nogil=True)
def _pair_states(z, entry, exit_, stop, max_hold):
    """Spread position per bar: +1 long spread (z very negative), -1 short spread."""
    T = z.shape[0]
    out = np.zeros(T)
    pos = 0.0
    held = 0
    cooldown = False
    for t in range(T):
        v = z[t]
        if v != v:
            pos = 0.0
            held = 0
            out[t] = 0.0
            continue
        if cooldown and abs(v) < exit_:
            cooldown = False  # re-arm only after the spread has come back after a stop-out
        if pos != 0.0:
            held += 1
            if stop > 0 and abs(v) > stop:
                pos = 0.0
                cooldown = True
            elif (pos > 0 and v > -exit_) or (pos < 0 and v < exit_):
                pos = 0.0
            elif max_hold > 0 and held >= max_hold:
                pos = 0.0
                cooldown = True
        if pos == 0.0 and not cooldown:
            held = 0
            if v < -entry and (stop <= 0 or v > -stop):
                pos = 1.0
            elif v > entry and (stop <= 0 or v < stop):
                pos = -1.0
        out[t] = pos
    return out


class PairsParams(StrategyParams):
    pairs: list[tuple[str, str]] | None = Field(None, description="Explicit [y, x] pairs; None = auto-select")
    hedge_window: int = Field(60, ge=10, description="Rolling OLS window for log(y) ~ a + b log(x)")
    z_window: int = Field(40, ge=5)
    entry_z: float = Field(2.0, gt=0)
    exit_z: float = Field(0.5, ge=0)
    stop_z: float = Field(4.0, ge=0, description="0 = no stop")
    max_hold: int = Field(0, ge=0)
    gross_per_pair: float | None = Field(None, gt=0, description="Default: 1 / number of pairs")
    # auto selection
    formation_window: int = Field(252, ge=20)
    reselect_every: int = Field(63, ge=5)
    max_pairs: int = Field(10, ge=1)
    min_corr: float = Field(0.8, ge=-1, le=1)
    candidate_pool: int = Field(100, ge=2, description="Most liquid N assets considered for auto-selection")

    @model_validator(mode="after")
    def _z(self):
        if self.exit_z >= self.entry_z:
            raise ValueError("exit_z must be < entry_z")
        if self.stop_z and self.stop_z <= self.entry_z:
            raise ValueError("stop_z must be > entry_z (or 0)")
        return self


@register("pairs")
class Pairs(Strategy):
    Params = PairsParams
    output = "weights"
    description = "Spread z-score mean reversion; explicit pairs or rolling correlation-based selection."

    def warmup(self) -> int:
        base = self.p.hedge_window + self.p.z_window
        return base if self.p.pairs else base + self.p.formation_window

    # ------------------------------------------------------------------ helpers
    def _spread_z(self, ly: np.ndarray, lx: np.ndarray):
        p = self.p
        beta, alpha, _ = K.rolling_cov_beta(ly[:, None], lx[:, None], p.hedge_window, p.hedge_window)
        beta, alpha = beta[:, 0], alpha[:, 0]
        # hedge ratio known at t-1 applied to t: no fitting on the bar being traded
        b1 = np.r_[np.nan, beta[:-1]]
        a1 = np.r_[np.nan, alpha[:-1]]
        spread = ly - a1 - b1 * lx
        mu = sma(spread[:, None].copy(), p.z_window)[:, 0]
        sd = K.rolling_std(spread[:, None].copy(), p.z_window, p.z_window, 1)[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (spread - mu) / sd
        return z, b1

    def _add_pair(self, w, ly, lx, iy, ix, a, b, gross):
        z, beta = self._spread_z(ly, lx)
        st = _pair_states(np.ascontiguousarray(z[a:b]), self.p.entry_z, self.p.exit_z, self.p.stop_z, self.p.max_hold)
        bb = np.nan_to_num(beta[a:b])
        denom = 1.0 + np.abs(bb)
        w[a:b, iy] += st * gross / denom
        w[a:b, ix] -= st * gross * bb / denom

    def generate(self, data: DataBundle) -> np.ndarray:
        p, panel = self.p, data.primary
        with np.errstate(invalid="ignore", divide="ignore"):
            logp = np.log(np.asarray(panel.close, dtype=np.float64))
        T, N = panel.shape
        w = np.zeros((T, N))
        if p.pairs:
            cols = {s: i for i, s in enumerate(panel.symbols)}
            pairs = [(cols[y], cols[x]) for y, x in p.pairs if y in cols and x in cols]
            g = p.gross_per_pair or 1.0 / max(len(pairs), 1)
            for iy, ix in pairs:
                self._add_pair(w, logp[:, iy], logp[:, ix], iy, ix, 0, T, g)
        else:
            rets = log_returns(panel.close, 1)
            dv = np.asarray(panel.close, dtype=np.float64) * np.asarray(panel["volume"], dtype=np.float64)
            g = p.gross_per_pair or 1.0 / p.max_pairs
            for a in range(p.formation_window, T, p.reselect_every):
                b = min(a + p.reselect_every, T)
                for iy, ix in self._select(rets[a - p.formation_window:a], dv[a - 20:a],
                                           None if data.universe is None else data.universe[a - 1]):
                    lo = max(0, a - p.hedge_window - p.z_window - 1)
                    self._add_pair_window(w, logp, iy, ix, lo, a, b, g)
        if data.universe is not None:
            w[~data.universe] = 0.0
        return w

    def _add_pair_window(self, w, logp, iy, ix, lo, a, b, gross):
        z, beta = self._spread_z(logp[lo:b, iy], logp[lo:b, ix])
        st = _pair_states(np.ascontiguousarray(z[a - lo:]), self.p.entry_z, self.p.exit_z, self.p.stop_z, self.p.max_hold)
        # a pair that is not re-selected for the next block simply gets zero weight there (position closed)
        bb = np.nan_to_num(beta[a - lo:])
        denom = 1.0 + np.abs(bb)
        w[a:b, iy] += st * gross / denom
        w[a:b, ix] -= st * gross * bb / denom

    def _select(self, rets: np.ndarray, dv: np.ndarray, elig: np.ndarray | None) -> list[tuple[int, int]]:
        p = self.p
        full = np.isfinite(rets).all(0)
        if elig is not None:
            full &= elig
        with np.errstate(invalid="ignore"):
            cnt = np.isfinite(dv).sum(0)
            liq = np.where(cnt > 0, np.nansum(dv, axis=0) / np.maximum(cnt, 1), 0.0)
        cand = np.flatnonzero(full)
        if len(cand) < 2:
            return []
        cand = cand[np.argsort(-np.nan_to_num(liq[cand]))][: p.candidate_pool]
        x = rets[:, cand]
        x = (x - x.mean(0)) / (x.std(0) + 1e-12)
        corr = (x.T @ x) / x.shape[0]
        iu = np.triu_indices(len(cand), 1)
        vals = corr[iu]
        order = np.argsort(-vals)
        used: set[int] = set()
        out = []
        for k in order:
            if vals[k] < p.min_corr or len(out) >= p.max_pairs:
                break
            i, j = cand[iu[0][k]], cand[iu[1][k]]
            if i in used or j in used:
                continue
            used.update((i, j))
            out.append((int(i), int(j)))
        return out
