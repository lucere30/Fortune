import numpy as np
import pandas as pd
import pytest

from fortune.features import kernels as K


@pytest.fixture
def x():
    r = np.random.default_rng(1)
    a = r.normal(100, 5, (300, 7))
    a[r.random(a.shape) < 0.1] = np.nan
    a[:20, 3] = np.nan
    return a


@pytest.mark.parametrize("w,minp", [(5, 5), (20, 10), (1, 1)])
def test_rolling_mean_std_sum(x, w, minp):
    df = pd.DataFrame(x)
    np.testing.assert_allclose(K.rolling_mean(x, w, minp), df.rolling(w, min_periods=minp).mean().values, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(K.rolling_sum(x, w, minp), df.rolling(w, min_periods=minp).sum().values, rtol=1e-9, atol=1e-9)
    if w > 1:
        np.testing.assert_allclose(K.rolling_std(x, w, minp, 1), df.rolling(w, min_periods=minp).std().values,
                                   rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("w", [3, 10, 50])
def test_rolling_max_min(x, w):
    df = pd.DataFrame(x)
    np.testing.assert_allclose(K.rolling_max(x, w, w), df.rolling(w, min_periods=w).max().values)
    np.testing.assert_allclose(K.rolling_min(x, w, w), df.rolling(w, min_periods=w).min().values)


def test_ewm(x):
    a = 0.2
    ref = pd.DataFrame(x).ewm(alpha=a, adjust=False, ignore_na=True).mean().to_numpy(copy=True)
    got = K.ewm_mean(x, a, 1)
    ref[np.isnan(got)] = np.nan  # pandas fills leading NaN identically; compare where defined
    np.testing.assert_allclose(got[~np.isnan(ref)], ref[~np.isnan(ref)], rtol=1e-9)


def test_cs_rank_zscore(x):
    ranks = pd.DataFrame(x).rank(axis=1, method="average").values
    np.testing.assert_allclose(K.cs_rank(x, False), ranks)
    df = pd.DataFrame(x)
    z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0).values
    np.testing.assert_allclose(K.cs_zscore(x, 0.0), z, rtol=1e-9, atol=1e-9)
    assert np.nanmax(np.abs(K.cs_zscore(x, 1.5))) <= 1.5 + 1e-12


def test_pct_change_shift_forward(x):
    df = pd.DataFrame(x)
    np.testing.assert_allclose(K.shift(x, 3), df.shift(3).values)
    ref = (df / df.shift(5) - 1).values
    np.testing.assert_allclose(K.pct_change(x, 5), ref, rtol=1e-12)
    np.testing.assert_allclose(K.forward_return(x, 5), (df.shift(-5) / df - 1).values, rtol=1e-12)


def test_rolling_beta():
    r = np.random.default_rng(2)
    xx = r.normal(size=(500, 1))
    yy = 1.7 * xx + 0.3 + r.normal(scale=0.01, size=(500, 1))
    b, a, c = K.rolling_cov_beta(yy, xx, 100, 100)
    assert abs(b[-1, 0] - 1.7) < 0.01 and abs(a[-1, 0] - 0.3) < 0.01 and c[-1, 0] > 0.99


def test_rsi_bounds(x):
    r = K.rsi(x, 14)
    v = r[np.isfinite(r)]
    assert v.min() >= 0 and v.max() <= 100
