"""Synthetic equity market (US or China A-share flavour): factor structure, optional momentum,
listings/delistings, cointegrated pairs, intraday paths consistent with the daily bars (Brownian
bridge). The A-share flavour adds exchange-style codes, 0.01 CNY ticks, board price limits, ST flags
and suspension days, so the A-share trading rules can be exercised offline."""
from __future__ import annotations

import numpy as np

from ...config.schema import SyntheticConfig
from ..calendar import local_day_time_ns, market_tz, session_bar_offsets, session_close_ns
from ..panel import Panel, freq_minutes, is_intraday


def _business_days(start: str, n: int) -> np.ndarray:
    d0 = np.datetime64(start, "D")
    days = np.busday_offset(d0, np.arange(n), roll="forward")
    return days


def _cn_symbols(n: int, rng) -> np.ndarray:
    """Board mix roughly like the A-share market: SH/SZ main, ChiNext, STAR, BSE."""
    pools = [("600", "SH", 0.30), ("000", "SZ", 0.25), ("002", "SZ", 0.12), ("300", "SZ", 0.15),
             ("688", "SH", 0.13), ("830", "BJ", 0.05)]
    probs = np.array([p for *_, p in pools])
    picks = rng.choice(len(pools), size=n, p=probs / probs.sum())
    counters = {k: 0 for k in range(len(pools))}
    out = []
    for k in picks:
        prefix, ex, _ = pools[k]
        counters[k] += 1
        out.append(f"{prefix}{counters[k]:03d}.{ex}")
    return np.array(out)


def _apply_cn_rules(fields: dict, symbols: np.ndarray, days: np.ndarray, cfg: SyntheticConfig, rng) -> dict:
    """Re-walk prices bar by bar with 0.01 ticks and board limits; add ST / suspension / raw fields."""
    from ...market.cn import _round_half_up_cents, board_of, limit_pcts

    o, h, l, c, v = (fields[k].copy() for k in ("open", "high", "low", "close", "volume"))
    T, N = c.shape
    boards = np.array([board_of(x) for x in symbols])
    is_st = np.zeros((T, N))
    for j in np.flatnonzero(rng.random(N) < cfg.st_prob):
        a = int(rng.integers(0, max(1, T - 60)))
        is_st[a:a + int(rng.integers(60, max(61, T // 3))), j] = 1.0
    status = np.where(rng.random((T, N)) < cfg.suspend_prob, 0.0, 1.0)
    dint = days.astype("datetime64[D]").astype(np.int64)
    k = np.full((T, N), -1)
    up, dn = limit_pcts(boards[None, :], is_st, dint, k, np.full((1, N), -1))
    out_o, out_h, out_l, out_c = (np.full((T, N), np.nan) for _ in range(4))
    pre = np.full((T, N), np.nan)
    prev = np.full(N, np.nan)
    for t in range(T):
        alive = np.isfinite(c[t])
        ref = np.where(np.isfinite(prev), prev, _round_half_up_cents(c[t]))
        upx = _round_half_up_cents(ref * (1 + up[t]))
        dpx = _round_half_up_cents(ref * (1 - dn[t]))
        ratio_c = c[t] / np.where(np.isfinite(prev), fields["close"][t - 1] if t else c[t], c[t])
        ratio_o = o[t] / np.where(np.isfinite(prev), fields["close"][t - 1] if t else o[t], o[t])
        cc = np.clip(_round_half_up_cents(ref * ratio_c), dpx, upx)
        oo = np.clip(_round_half_up_cents(ref * ratio_o), dpx, upx)
        hh = np.clip(np.maximum(_round_half_up_cents(ref * h[t] / np.where(np.isfinite(c[t]), c[t], 1) * ratio_c),
                                np.maximum(oo, cc)), None, upx)
        ll = np.clip(np.minimum(_round_half_up_cents(ref * l[t] / np.where(np.isfinite(c[t]), c[t], 1) * ratio_c),
                                np.minimum(oo, cc)), dpx, None)
        susp = (status[t] == 0) & np.isfinite(prev)
        cc, oo, hh, ll = (np.where(susp, ref, x) for x in (cc, oo, hh, ll))
        for arr, val in ((out_o, oo), (out_h, hh), (out_l, ll), (out_c, cc)):
            arr[t] = np.where(alive, val, np.nan)
        pre[t] = np.where(alive, prev, np.nan)
        prev = np.where(alive, out_c[t], prev)
    v = np.where(status == 0, 0.0, v)
    nanmask = ~np.isfinite(out_c)
    return {"open": out_o, "high": out_h, "low": out_l, "close": out_c, "volume": np.where(nanmask, np.nan, v),
            "open_raw": out_o.copy(), "close_raw": out_c.copy(), "preclose_raw": pre,
            "is_st": np.where(nanmask, np.nan, is_st), "tradestatus": np.where(nanmask, np.nan, status)}


def generate_daily(cfg: SyntheticConfig, market: str = "us") -> Panel:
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
    if market == "cn":
        symbols = _cn_symbols(N, rng)
        fields = _apply_cn_rules(fields, symbols, days, cfg, rng)
    else:
        symbols = np.array([f"S{j:04d}" for j in range(N)])
    index = session_close_ns(days.astype("datetime64[D]").astype(np.int64), market)
    return Panel(index, symbols, fields, "1d", {"source": "synthetic", "market": market})


def generate_intraday(daily: Panel, freq: str, symbols=None, seed: int = 11) -> Panel:
    """Intraday bars whose open/close match the daily bars (Brownian bridge within each session)."""
    if not is_intraday(freq):
        raise ValueError("generate_intraday needs an intraday freq")
    rng = np.random.default_rng(seed)
    sub = daily.select(symbols) if symbols is not None else daily
    m = freq_minutes(freq)
    market = sub.meta.get("market", "us")
    offsets = session_bar_offsets(m, market)            # bar-end clock times, lunch break respected
    B = len(offsets)
    D, N = sub.shape
    from ..calendar import session_dates
    days = session_dates(sub.index, market_tz(market))
    index = local_day_time_ns(days, offsets, market_tz(market)).ravel()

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
    if market == "cn":
        from ...market.cn import _round_half_up_cents
        for k in ("open", "high", "low", "close"):
            fields[k] = _round_half_up_cents(fields[k])
        for k in ("is_st", "tradestatus"):
            if k in sub.fields:
                fields[k] = flat(np.repeat(np.asarray(sub[k])[:, None, :], B, axis=1))
    return Panel(index, sub.symbols, fields, freq, {"source": "synthetic", "market": market})
