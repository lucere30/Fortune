import numpy as np
import polars as pl

from fortune.config import load_config
from fortune.config.schema import SyntheticConfig, UniverseConfig
from fortune.data import (PanelCache, ParquetStore, long_to_panel, panel_to_long, period_end_mask, resample_to_daily)
from fortune.data.bundle import load_bundle
from fortune.data.sources.synthetic import generate_daily, generate_intraday
from fortune.data.universe import build_universe


def test_store_roundtrip_daily_and_intraday(tmp_path):
    d = generate_daily(SyntheticConfig(n_assets=8, n_bars=300, seed=2, listing_prob=0.3, delisting_prob=0.3))
    full = [s for j, s in enumerate(d.symbols) if np.isfinite(d.close[:5, j]).all()][:2]
    store = ParquetStore(tmp_path)
    store.write(panel_to_long(d), "1d")
    store.write(panel_to_long(d.islice(250, 300)), "1d")      # idempotent upsert
    back = long_to_panel(store.read(None, "1d"), "1d", ["open", "high", "low", "close", "volume"], list(d.symbols))
    np.testing.assert_array_equal(back.index, d.index[np.isfinite(d.close).any(1)])
    np.testing.assert_allclose(back.close, d.close[np.isfinite(d.close).any(1)], equal_nan=True)
    i = generate_intraday(d.select(full).islice(0, 5), "5m")
    store.write(panel_to_long(i), "5m")
    assert store.symbols("5m") == sorted(full)
    bi = long_to_panel(store.read(None, "5m"), "5m", ["close"])
    assert bi.T == i.T


def test_cache_mmap(tmp_path):
    d = generate_daily(SyntheticConfig(n_assets=5, n_bars=50))
    c = PanelCache(tmp_path)
    c.save("k", d)
    m = c.load("k")
    assert isinstance(m.close, np.memmap)
    np.testing.assert_allclose(m.close, d.close, equal_nan=True)


def test_intraday_consistent_with_daily():
    d = generate_daily(SyntheticConfig(n_assets=4, n_bars=20, seed=4, listing_prob=0, delisting_prob=0))
    i = generate_intraday(d, "15m")
    r = resample_to_daily(i)
    np.testing.assert_allclose(r.close, d.close, rtol=1e-12)
    np.testing.assert_allclose(r["open"], d["open"], rtol=1e-12)
    np.testing.assert_array_equal(r.index, d.index)   # last 15m bar ends at the 16:00 session close


def test_period_end_mask_month():
    d = generate_daily(SyntheticConfig(n_assets=1, n_bars=70, start="2024-01-02"))
    m = period_end_mask(d.index, "M")
    days = d.dates()[m].astype("datetime64[D]").astype(str)
    assert days[0] == "2024-01-31" and days[1] == "2024-02-29"


def test_membership_file(tmp_path):
    d = generate_daily(SyntheticConfig(n_assets=3, n_bars=40, start="2024-01-02", listing_prob=0, delisting_prob=0))
    f = tmp_path / "m.csv"
    f.write_text("symbol,start,end\nS0000,2024-01-10,\nS0001,,2024-01-05\n")
    u = build_universe(d, UniverseConfig(membership_file=str(f)), "x")
    dates = d.dates().astype("datetime64[D]")
    assert not u[dates < np.datetime64("2024-01-10"), 0].any() and u[dates >= np.datetime64("2024-01-10"), 0].all()
    assert u[dates <= np.datetime64("2024-01-05"), 1].all() and not u[dates > np.datetime64("2024-01-05"), 1].any()
    assert not u[:, 2].any()


def test_csv_source(tmp_path):
    d = generate_daily(SyntheticConfig(n_assets=3, n_bars=30, listing_prob=0, delisting_prob=0))
    df = panel_to_long(d).with_columns(pl.from_epoch(pl.col("ts"), time_unit="ns").dt.date().alias("date")).drop("ts")
    path = tmp_path / "bars.csv"
    df.write_csv(path)
    cfg = load_config(tree={"data": {"source": "csv", "csv_path": str(path), "use_cache": False},
                            "universe": {"warn_survivorship": False}, "strategy": {"name": "ma_cross"}})
    b = load_bundle(cfg)
    np.testing.assert_allclose(b.primary.close, d.close)
    np.testing.assert_array_equal(b.primary.index, d.index)


def test_mixed_bundle_loads(tmp_path):
    cfg = load_config("configs/mixed_intraday.yaml", ["data.use_cache=false", "data.synthetic.n_bars=30"])
    b = load_bundle(cfg)
    assert b.primary.freq == "5m" and "1d" in b.extras
    assert b.primary.T == 30 * 78


def test_calendar_matches_zoneinfo_across_dst():
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo

    from fortune.data.calendar import regular_session_mask, session_dates
    # 5-minute bar ends around the 2024 US DST switches (Mar 10, Nov 3) and a normal day
    starts = [np.datetime64(d) for d in ("2024-03-08T13:00", "2024-03-11T12:00", "2024-11-01T12:00", "2024-11-04T13:00")]
    idx = np.concatenate([np.arange(s, s + np.timedelta64(10, "h"), np.timedelta64(5, "m")) for s in starts])
    ns = idx.astype("datetime64[ns]").astype(np.int64)
    ny = ZoneInfo("America/New_York")
    loc = [datetime.fromtimestamp(x / 1e9, tz=timezone.utc).astimezone(ny) for x in ns]
    exp_days = np.array([(datetime(l.year, l.month, l.day) - datetime(1970, 1, 1)).days for l in loc])
    np.testing.assert_array_equal(session_dates(ns), exp_days)
    mins = np.array([l.hour * 60 + l.minute for l in loc])
    exp = (mins > 570) & (mins <= 960) & (mins - 5 >= 570)
    np.testing.assert_array_equal(regular_session_mask(ns, 5), exp)
    assert exp.sum() == 4 * 78


def test_drop_incomplete_bars():
    from fortune.data.sources.remote import drop_incomplete
    df = pl.DataFrame({"symbol": ["A", "A"], "ts": [100, 200], "close": [1.0, 2.0]})
    assert drop_incomplete(df, now_ns=150)["ts"].to_list() == [100]
