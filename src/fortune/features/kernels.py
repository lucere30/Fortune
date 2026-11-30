"""Numba-compiled kernels over (T, N) arrays.

* Time-series kernels parallelise over columns (assets); cross-sectional kernels over rows.
* NaN means "missing"; rolling windows count only finite values and require ``minp`` of them.
* All kernels are ``nogil`` so they can also be driven from threads.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

_JIT = dict(cache=True, nogil=True)


# ============================================================================ time-series (per column)
@njit(parallel=True, **_JIT)
def rolling_sum(x, window, minp):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        s = 0.0
        c = 0
        for t in range(T):
            v = x[t, j]
            if v == v:
                s += v
                c += 1
            if t >= window:
                o = x[t - window, j]
                if o == o:
                    s -= o
                    c -= 1
            if c >= minp and c > 0:
                out[t, j] = s
    return out


@njit(parallel=True, **_JIT)
def rolling_mean(x, window, minp):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        s = 0.0
        c = 0
        for t in range(T):
            v = x[t, j]
            if v == v:
                s += v
                c += 1
            if t >= window:
                o = x[t - window, j]
                if o == o:
                    s -= o
                    c -= 1
            if c >= minp and c > 0:
                out[t, j] = s / c
    return out


@njit(parallel=True, **_JIT)
def rolling_std(x, window, minp, ddof):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        # shift by first finite value to limit cancellation error
        ref = 0.0
        for t in range(T):
            if x[t, j] == x[t, j]:
                ref = x[t, j]
                break
        s = 0.0
        s2 = 0.0
        c = 0
        for t in range(T):
            v = x[t, j]
            if v == v:
                d = v - ref
                s += d
                s2 += d * d
                c += 1
            if t >= window:
                o = x[t - window, j]
                if o == o:
                    d = o - ref
                    s -= d
                    s2 -= d * d
                    c -= 1
            if c >= minp and c > ddof:
                var = (s2 - s * s / c) / (c - ddof)
                out[t, j] = np.sqrt(var) if var > 0 else 0.0
    return out


@njit(parallel=True, **_JIT)
def ewm_mean(x, alpha, minp):
    """Exponentially weighted mean (adjust=False); NaNs are skipped and leave the state unchanged."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        m = np.nan
        c = 0
        for t in range(T):
            v = x[t, j]
            if v == v:
                if c == 0:
                    m = v
                else:
                    m = alpha * v + (1.0 - alpha) * m
                c += 1
            if c >= minp and c > 0:
                out[t, j] = m
    return out


@njit(parallel=True, **_JIT)
def rolling_max(x, window, minp):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        dq = np.empty(T, dtype=np.int64)
        head = 0
        tail = 0
        c = 0
        for t in range(T):
            v = x[t, j]
            if t >= window and x[t - window, j] == x[t - window, j]:
                c -= 1
            while head < tail and dq[head] <= t - window:
                head += 1
            if v == v:
                c += 1
                while head < tail and x[dq[tail - 1], j] <= v:
                    tail -= 1
                dq[tail] = t
                tail += 1
            if c >= minp and c > 0 and head < tail:
                out[t, j] = x[dq[head], j]
    return out


@njit(parallel=True, **_JIT)
def rolling_min(x, window, minp):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        dq = np.empty(T, dtype=np.int64)
        head = 0
        tail = 0
        c = 0
        for t in range(T):
            v = x[t, j]
            if t >= window and x[t - window, j] == x[t - window, j]:
                c -= 1
            while head < tail and dq[head] <= t - window:
                head += 1
            if v == v:
                c += 1
                while head < tail and x[dq[tail - 1], j] >= v:
                    tail -= 1
                dq[tail] = t
                tail += 1
            if c >= minp and c > 0 and head < tail:
                out[t, j] = x[dq[head], j]
    return out


@njit(parallel=True, **_JIT)
def shift(x, n):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        if n >= 0:
            for t in range(n, T):
                out[t, j] = x[t - n, j]
        else:
            for t in range(0, T + n):
                out[t, j] = x[t - n, j]
    return out


@njit(parallel=True, **_JIT)
def pct_change(x, n):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        for t in range(n, T):
            a = x[t - n, j]
            b = x[t, j]
            if a == a and b == b and a != 0.0:
                out[t, j] = b / a - 1.0
    return out


@njit(parallel=True, **_JIT)
def log_return(x, n):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        for t in range(n, T):
            a = x[t - n, j]
            b = x[t, j]
            if a == a and b == b and a > 0.0 and b > 0.0:
                out[t, j] = np.log(b / a)
    return out


@njit(parallel=True, **_JIT)
def forward_return(x, h):
    """Return from close[t] to close[t+h] (label; uses the future by construction)."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        for t in range(0, T - h):
            a = x[t, j]
            b = x[t + h, j]
            if a == a and b == b and a != 0.0:
                out[t, j] = b / a - 1.0
    return out


@njit(parallel=True, **_JIT)
def ffill(x):
    T, N = x.shape
    out = x.copy()
    for j in prange(N):
        last = np.nan
        for t in range(T):
            v = out[t, j]
            if v == v:
                last = v
            else:
                out[t, j] = last
    return out


@njit(parallel=True, **_JIT)
def rsi(close, n):
    """Wilder RSI in [0, 100]."""
    T, N = close.shape
    out = np.full((T, N), np.nan)
    a = 1.0 / n
    for j in prange(N):
        up = 0.0
        dn = 0.0
        c = 0
        prev = np.nan
        for t in range(T):
            v = close[t, j]
            if v != v:
                continue
            if prev == prev:
                d = v - prev
                g = d if d > 0 else 0.0
                l = -d if d < 0 else 0.0
                if c < n:
                    up += g / n
                    dn += l / n
                else:
                    up = (1 - a) * up + a * g
                    dn = (1 - a) * dn + a * l
                c += 1
                if c >= n:
                    if dn == 0.0:
                        out[t, j] = 100.0 if up > 0 else 50.0
                    else:
                        out[t, j] = 100.0 - 100.0 / (1.0 + up / dn)
            prev = v
    return out


@njit(parallel=True, **_JIT)
def true_range(high, low, close):
    T, N = close.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        prev = np.nan
        for t in range(T):
            h = high[t, j]
            l = low[t, j]
            if h == h and l == l:
                tr = h - l
                if prev == prev:
                    tr = max(tr, abs(h - prev), abs(l - prev))
                out[t, j] = tr
            if close[t, j] == close[t, j]:
                prev = close[t, j]
    return out


@njit(parallel=True, **_JIT)
def rolling_cov_beta(y, x, window, minp):
    """Rolling OLS of y on x per column: returns (beta, alpha, corr)."""
    T, N = y.shape
    beta = np.full((T, N), np.nan)
    alpha = np.full((T, N), np.nan)
    corr = np.full((T, N), np.nan)
    for j in prange(N):
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        c = 0
        for t in range(T):
            a = x[t, j]
            b = y[t, j]
            if a == a and b == b:
                sx += a
                sy += b
                sxx += a * a
                syy += b * b
                sxy += a * b
                c += 1
            if t >= window:
                a0 = x[t - window, j]
                b0 = y[t - window, j]
                if a0 == a0 and b0 == b0:
                    sx -= a0
                    sy -= b0
                    sxx -= a0 * a0
                    syy -= b0 * b0
                    sxy -= a0 * b0
                    c -= 1
            if c >= minp and c > 2:
                mx = sx / c
                my = sy / c
                vx = sxx / c - mx * mx
                vy = syy / c - my * my
                cxy = sxy / c - mx * my
                if vx > 1e-18:
                    bt = cxy / vx
                    beta[t, j] = bt
                    alpha[t, j] = my - bt * mx
                    if vy > 1e-18:
                        corr[t, j] = cxy / np.sqrt(vx * vy)
    return beta, alpha, corr


# ============================================================================ cross-sectional (per row)
@njit(**_JIT)
def _rank_row(v, out):
    n = v.shape[0]
    idx = np.empty(n, dtype=np.int64)
    m = 0
    for i in range(n):
        if v[i] == v[i]:
            idx[m] = i
            m += 1
    if m == 0:
        return
    vals = np.empty(m)
    for k in range(m):
        vals[k] = v[idx[k]]
    order = np.argsort(vals, kind="mergesort")
    # average ranks for ties
    k = 0
    while k < m:
        k2 = k
        while k2 + 1 < m and vals[order[k2 + 1]] == vals[order[k]]:
            k2 += 1
        r = 0.5 * (k + k2) + 1.0
        for q in range(k, k2 + 1):
            out[idx[order[q]]] = r
        k = k2 + 1


@njit(parallel=True, **_JIT)
def cs_rank(x, pct):
    """Cross-sectional rank per row (1..m, ties averaged). ``pct`` maps to (0, 1]: rank / m."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in prange(T):
        _rank_row(x[t], out[t])
        if pct:
            m = 0
            for i in range(N):
                if out[t, i] == out[t, i]:
                    m += 1
            if m > 0:
                for i in range(N):
                    out[t, i] = out[t, i] / m
    return out


@njit(parallel=True, **_JIT)
def cs_zscore(x, clip):
    """Cross-sectional z-score per row; ``clip`` > 0 winsorises at +-clip sigma."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in prange(T):
        s = 0.0
        s2 = 0.0
        c = 0
        for i in range(N):
            v = x[t, i]
            if v == v:
                s += v
                s2 += v * v
                c += 1
        if c < 2:
            continue
        mu = s / c
        var = (s2 - s * s / c) / (c - 1)
        if var <= 0:
            for i in range(N):
                if x[t, i] == x[t, i]:
                    out[t, i] = 0.0
            continue
        sd = np.sqrt(var)
        for i in range(N):
            v = x[t, i]
            if v == v:
                z = (v - mu) / sd
                if clip > 0:
                    if z > clip:
                        z = clip
                    elif z < -clip:
                        z = -clip
                out[t, i] = z
    return out


@njit(parallel=True, **_JIT)
def cs_demean(x):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in prange(T):
        s = 0.0
        c = 0
        for i in range(N):
            if x[t, i] == x[t, i]:
                s += x[t, i]
                c += 1
        if c == 0:
            continue
        mu = s / c
        for i in range(N):
            if x[t, i] == x[t, i]:
                out[t, i] = x[t, i] - mu
    return out


@njit(parallel=True, **_JIT)
def row_corr(a, b, min_count):
    """Pearson correlation between rows of a and b (pairwise finite)."""
    T, N = a.shape
    out = np.full(T, np.nan)
    for t in prange(T):
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        c = 0
        for i in range(N):
            x = a[t, i]
            y = b[t, i]
            if x == x and y == y:
                sx += x
                sy += y
                sxx += x * x
                syy += y * y
                sxy += x * y
                c += 1
        if c >= min_count and c > 2:
            vx = sxx - sx * sx / c
            vy = syy - sy * sy / c
            if vx > 0 and vy > 0:
                out[t] = (sxy - sx * sy / c) / np.sqrt(vx * vy)
    return out


# ============================================================================ aggregation
@njit(parallel=True, **_JIT)
def group_ohlcv(x, starts, ends, how):
    """Aggregate row groups [starts[g], ends[g]) per column. how: 0 first,1 max,2 min,3 last,4 sum."""
    G = starts.shape[0]
    N = x.shape[1]
    out = np.full((G, N), np.nan)
    for j in prange(N):
        for g in range(G):
            acc = np.nan
            for t in range(starts[g], ends[g]):
                v = x[t, j]
                if v != v:
                    continue
                if acc != acc:
                    acc = v
                elif how == 0:
                    pass
                elif how == 1:
                    if v > acc:
                        acc = v
                elif how == 2:
                    if v < acc:
                        acc = v
                elif how == 3:
                    acc = v
                else:
                    acc += v
            out[g, j] = acc
    return out


# ============================================================================ fused helpers (avoid big temporaries)
@njit(parallel=True, **_JIT)
def cs_standardize_masked(x, mask, use_mask, mode, clip):
    """Cross-sectional transform of x restricted to mask (mode 0 = z-score w/ clip, 1 = pct rank - 0.5,
    2 = raw). Values outside the mask become NaN. One pass, no temporaries of the full array."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for t in prange(T):
        row = np.empty(N)
        for i in range(N):
            v = x[t, i]
            row[i] = v if (not use_mask or mask[t, i]) else np.nan
        if mode == 2:
            for i in range(N):
                out[t, i] = row[i]
            continue
        if mode == 1:
            _rank_row(row, out[t])
            m = 0
            for i in range(N):
                if out[t, i] == out[t, i]:
                    m += 1
            for i in range(N):
                if out[t, i] == out[t, i]:
                    out[t, i] = out[t, i] / m - 0.5
            continue
        s = 0.0
        s2 = 0.0
        c = 0
        for i in range(N):
            v = row[i]
            if v == v and np.isfinite(v):
                s += v
                s2 += v * v
                c += 1
        if c < 2:
            continue
        mu = s / c
        var = (s2 - s * s / c) / (c - 1)
        sd = np.sqrt(var) if var > 0 else 0.0
        for i in range(N):
            v = row[i]
            if v == v and np.isfinite(v):
                z = (v - mu) / sd if sd > 0 else 0.0
                if clip > 0:
                    if z > clip:
                        z = clip
                    elif z < -clip:
                        z = -clip
                out[t, i] = z
    return out


@njit(parallel=True, **_JIT)
def weighted_accumulate(acc, wsum, x, w):
    """acc += w * x and wsum += |w| where x is finite (in place)."""
    T, N = x.shape
    aw = abs(w)
    for t in prange(T):
        for i in range(N):
            v = x[t, i]
            if v == v:
                acc[t, i] += w * v
                wsum[t, i] += aw


@njit(parallel=True, **_JIT)
def safe_divide(a, b):
    T, N = a.shape
    out = np.full((T, N), np.nan)
    for t in prange(T):
        for i in range(N):
            if b[t, i] > 0:
                out[t, i] = a[t, i] / b[t, i]
    return out


@njit(parallel=True, **_JIT)
def normalize_sides(w, long_gross, short_gross):
    """Scale positive entries of each row to sum to long_gross and negatives to -short_gross."""
    T, N = w.shape
    out = np.zeros((T, N))
    for t in prange(T):
        ps = 0.0
        ns = 0.0
        for i in range(N):
            v = w[t, i]
            if v > 0:
                ps += v
            elif v < 0:
                ns -= v
        for i in range(N):
            v = w[t, i]
            if v > 0 and ps > 0:
                out[t, i] = v / ps * long_gross
            elif v < 0 and ns > 0:
                out[t, i] = v / ns * short_gross
    return out


@njit(parallel=True, **_JIT)
def mask_to_nan(x, mask):
    T, N = x.shape
    out = np.empty((T, N))
    for t in prange(T):
        for i in range(N):
            out[t, i] = x[t, i] if mask[t, i] else np.nan
    return out
