"""Synthetic US-equity-like market: factor structure, optional momentum, listings/delistings,
cointegrated pairs, and intraday paths consistent with the daily bars (Brownian bridge)."""
from __future__ import annotations

import numpy as np
import polars as pl

from ...config.schema import SyntheticConfig
from ..calendar import TZ
from ..panel import Panel, freq_minutes, is_intraday


def _business_days(start: str, n: int) -> np.ndarray:
    d0 = np.datetime64(start, "D")
    days = np.busday_offset(d0, np.arange(n), roll="forward")
    return days


def _session_close_ns(days: np.ndarray) -> np.ndarray:
    s = (pl.Series("d", days.astype("datetime64[ns]")).cast(pl.Datetime("ns"))
         .dt.offset_by("16h").dt.replace_time_zone(TZ).dt.convert_time_zone("UTC"))
    return s.dt.epoch("ns").to_numpy()


def _session_open_ns(days: np.ndarray) -> np.ndarray:
    s = (pl.Series("d", days.astype("datetime64[ns]")).cast(pl.Datetime("ns"))
         .dt.offset_by("9h30m").dt.replace_time_zone(TZ).dt.convert_time_zone("UTC"))
    return s.dt.epoch("ns").to_numpy()


def generate_daily(cfg: SyntheticConfig) -> Panel:
    rng = np.random.default_rng(cfg.seed)
    T, N = cfg.n_bars, cfg.n_assets
    dt = 1.0 / 252
    days = _business_days(cfg.start, T)

    vol = cfg.annual_vol * np.exp(rng.normal(0, 0.35, N))            # dispersion of idiosyncratic vol
    drift = cfg.annual_drift + rng.normal(0, 0.04, N)
    idio = rng.standard_normal((T, N)) * vol * np.sqrt(dt)
    if cfg.n_factors:
        f = rng.standard_normal((T, cfg.n_factors)) * cfg.factor_vol * np.sqrt(dt)
        loadings = rng.normal(1.0 / np.sqrt(cfg.n_factors), 0.3, (cfg.n_factors, N))
        common = f @ loadings
    else:
        common = 0.0
    r = drift * dt - 0.5 * vol**2 * dt + common + idio
    if cfg.momentum_strength:
        # persistent component: past 60-bar mean of idiosyncratic shocks feeds into drift
        k = 60
        cs = np.cumsum(idio, axis=0)
        past = np.zeros_like(idio)
        past[k:] = (cs[k - 1:-1] - np.vstack([np.zeros((1, N)), cs[:-k - 1]])[: T - k]) / k
        r = r + cfg.momentum_strength * past

    # cointegrated pairs: asset 2i+1 tracks asset 2i with an OU spread
    for p in range(min(cfg.cointegrated_pairs, N // 2)):
        a, b = 2 * p, 2 * p + 1
        beta = rng.uniform(0.6, 1.4)
        theta, sig = rng.uniform(0.03, 0.12), 0.012
        s = np.zeros(T)
        for t in range(1, T):
            s[t] = s[t - 1] * (1 - theta) + sig * rng.standard_normal()
        la = np.cumsum(r[:, a])
        lb = beta * la + s
        r[:, b] = np.diff(np.r_[0.0, lb])

    logp = np.log(rng.uniform(10, 300, N)) + np.cumsum(r, axis=0)
    close = np.exp(logp)

    # listings / delistings (delisting names drift down first -> survivorship bias is visible)
    alive = np.ones((T, N), dtype=bool)
    n_list = int(round(cfg.listing_prob * N))
    n_del = int(round(cfg.delisting_prob * N))
    order = rng.permutation(N)
    for j in order[:n_list]:
        alive[: rng.integers(T // 10, T // 2), j] = False
    for j in order[N - n_del:]:
        end = int(rng.integers(T // 2, T - 5))
        decay = np.linspace(0, rng.uniform(0.3, 1.2), min(60, end))
        close[end - len(decay): end, j] *= np.exp(-decay)
        alive[end:, j] = False

    gap = rng.standard_normal((T, N)) * vol * np.sqrt(dt) * 0.3
    open_ = np.empty_like(close)
    open_[0] = close[0] * np.exp(gap[0])
    open_[1:] = close[:-1] * np.exp(gap[1:])
    span = np.abs(rng.standard_normal((T, N))) * vol * np.sqrt(dt) * 0.6
    high = np.maximum(open_, close) * np.exp(span)
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.standard_normal((T, N))) * vol * np.sqrt(dt) * 0.6)
    adv = rng.lognormal(13, 1.2, N)
    volume = np.round(adv * np.exp(rng.normal(0, 0.4, (T, N)) + 2.0 * np.abs(r)))

    fields = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    for k in fields:
        fields[k] = np.where(alive, fields[k], np.nan)
    symbols = np.array([f"S{j:04d}" for j in range(N)])
    return Panel(_session_close_ns(days), symbols, fields, "1d", {"source": "synthetic"})


def generate_intraday(daily: Panel, freq: str, symbols=None, seed: int = 11) -> Panel:
    """Intraday bars whose open/close match the daily bars (Brownian bridge within each session)."""
    if not is_intraday(freq):
        raise ValueError("generate_intraday needs an intraday freq")
    rng = np.random.default_rng(seed)
    sub = daily.select(symbols) if symbols is not None else daily
    m = freq_minutes(freq)
    B = int(np.ceil(390 / m))
    D, N = sub.shape
    days = sub.index.astype("datetime64[ns]").astype("datetime64[D]")
    # ends within the session: open + (k+1)*m minutes, capped at the close
    opens = _session_open_ns(days)
    offs = np.minimum((np.arange(1, B + 1) * m), 390) * 60 * 1_000_000_000
    index = (opens[:, None] + offs[None, :].astype(np.int64)).ravel()

    o, c = np.log(sub["open"]), np.log(sub["close"])
    vol_d = np.abs(np.log(sub["high"] / sub["low"])) / 2 + 1e-4
    steps = rng.standard_normal((D, B, N)) * (vol_d[:, None, :] / np.sqrt(B))
    w = np.cumsum(steps, axis=1)
    frac = (np.arange(1, B + 1) / B)[None, :, None]
    path = o[:, None, :] + w - frac * w[:, -1:, :] + frac * (c - o)[:, None, :]    # bridge open -> close
    prev = np.concatenate([o[:, None, :], path[:, :-1, :]], axis=1)
    noise = np.abs(rng.standard_normal((D, B, N))) * vol_d[:, None, :] / np.sqrt(B) * 0.5
    hi = np.maximum(prev, path) + noise
    lo = np.minimum(prev, path) - noise
    shape = rng.dirichlet(np.ones(B) * 3, size=1)[0]
    vol_ = sub["volume"][:, None, :] * shape[None, :, None]

    def flat(a):
        return np.ascontiguousarray(a.reshape(D * B, N))

    fields = {"open": flat(np.exp(prev)), "high": flat(np.exp(hi)), "low": flat(np.exp(lo)),
              "close": flat(np.exp(path)), "volume": flat(np.round(vol_))}
    return Panel(index, sub.symbols, fields, freq, {"source": "synthetic"})
