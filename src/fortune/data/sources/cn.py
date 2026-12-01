"""China A-share data adapters (akshare, baostock) -> long format with raw + adjusted prices.

Stored columns: back-adjusted (raw x cumulative factor) open/high/low/close and volume (shares), plus ``open_raw``,
``high_raw``, ``low_raw``, ``close_raw`` (unadjusted), ``preclose_raw`` (ex-right reference previous close,
used for price limits), and when the source has them ``is_st`` / ``tradestatus``.
Back-adjustment is used because they do not change when new dividends happen, so incremental
updates of the local store stay consistent.

Verification status (see README):
  * akshare ``stock_zh_a_hist_tx`` (Tencent) daily: exercised from the development environment.
  * akshare ``stock_zh_a_hist_min_em`` (Eastmoney) minute bars: not exercised (rate-limited there);
    bar labels are ASSUMED to be bar end times.
  * Adjustment: Tencent's adjust='hfq' prices are not a pure multiplicative adjustment (verified:
    they behave like k*raw + c), so adjusted prices are built here as raw x factor, with factors from
    Sina (hfq-factor), else rebuilt from dividend / bonus history.
  * baostock: not reachable from the development environment (non-HTTP protocol); field names follow
    its documentation (query_history_k_data_plus, query_adjust_factor).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Sequence

import numpy as np
import polars as pl

from ...market.cn import normalize_symbol, to_baostock, to_tencent
from ..calendar import local_day_time_ns
from ..panel import freq_minutes, is_intraday
from ..store import normalize_long
from .remote import drop_incomplete

log = logging.getLogger(__name__)
TZ = "Asia/Shanghai"
CLOSE_MIN = 15 * 60


def _daily_ts(dates: pl.Series) -> np.ndarray:
    days = dates.cast(pl.Date).cast(pl.Int64).to_numpy()
    return local_day_time_ns(days, float(CLOSE_MIN), TZ)


def _to_date(col: pl.Series) -> pl.Series:
    """Date / Datetime / string column -> pl.Date (sources disagree on the type)."""
    if col.dtype == pl.Date:
        return col
    if isinstance(col.dtype, pl.Datetime):
        return col.dt.date()
    return col.cast(pl.Utf8).str.slice(0, 10).str.to_date(strict=False)


def _retry(fn: Callable, tries: int = 4, base: float = 2.0):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # network resets / rate limits are common with free sources
            if k == tries - 1:
                raise
            wait = base * 2 ** k
            log.warning("request failed (%s), retrying in %.0fs", str(e)[:120], wait)
            time.sleep(wait)


def _round_cents(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100 + 0.5 + 1e-7) / 100


def apply_factors(raw: pl.DataFrame, factor: np.ndarray, symbol: str) -> pl.DataFrame:
    """raw: date, open, high, low, close, volume (unadjusted). ``factor``: multiplicative back-adjustment
    factor per row (step function that jumps on ex-dates). Returns the stored long format."""
    raw = raw.sort("date")
    f = np.asarray(factor, dtype=np.float64)
    cr = raw["close"].to_numpy().astype(np.float64)
    pre = np.full(len(raw), np.nan)
    if len(raw) > 1:
        same = np.isclose(f[1:], f[:-1], rtol=1e-12, atol=0)
        # ex-right reference price on ex-dates; the exact previous close otherwise
        pre[1:] = np.where(same, cr[:-1], _round_cents(cr[:-1] * f[:-1] / f[1:]))
    out = raw.select(
        "date", "volume",
        *[(pl.col(c) * pl.Series(f)).alias(c) for c in ("open", "high", "low", "close")],
        *[pl.col(c).alias(f"{c}_raw") for c in ("open", "high", "low", "close")])
    return out.with_columns(pl.Series("preclose_raw", pre), pl.lit(1.0).alias("tradestatus"),
                            pl.lit(symbol).alias("symbol"), pl.Series("ts", _daily_ts(out["date"])))


def factor_asof(dates: pl.Series, fac_dates: np.ndarray, fac_values: np.ndarray) -> np.ndarray:
    """Step-function lookup: factor of the latest ex-date <= each date (1.0 before the first one)."""
    d = dates.cast(pl.Date).cast(pl.Int64).to_numpy()
    order = np.argsort(fac_dates)
    fd, fv = fac_dates[order], fac_values[order]
    pos = np.searchsorted(fd, d, side="right") - 1
    return np.where(pos >= 0, fv[np.clip(pos, 0, None)], 1.0)


# ============================================================================ akshare
def _ak_frame(df) -> pl.DataFrame:
    out = pl.from_pandas(df)
    rename = {"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low", "成交量": "volume"}
    out = out.rename({k: v for k, v in rename.items() if k in out.columns})
    return out.with_columns(_to_date(out["date"]).alias("date"))


def _ak_factors(sym: str, raw: pl.DataFrame) -> np.ndarray:
    """Back-adjustment factors: Sina's published hfq factors, else rebuilt from dividend / bonus-share
    history (cash per 10 shares, bonus + transfer shares per 10), else 1.0 with a warning."""
    import akshare as ak
    from ...market.cn import is_index
    if is_index(sym):
        return np.ones(len(raw))          # price index: no corporate-action adjustment
    tx = to_tencent(sym)
    try:
        f = pl.from_pandas(_retry(lambda: ak.stock_zh_a_hist_sina(symbol=tx, adjust="hfq-factor"), tries=2))
        dates = _to_date(f["date"]).cast(pl.Int64).fill_null(-10**9).to_numpy()
        vals = f["hfq_factor"].cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
        ok = np.isfinite(vals) & (vals > 0) & (dates > -10**9)
        if ok.any():
            return factor_asof(raw["date"], dates[ok], vals[ok])
    except Exception as e:
        log.warning("%s: Sina factors unavailable (%s); trying dividend history", sym, str(e)[:100])
    try:
        code = normalize_symbol(sym).split(".")[0]
        d = pl.from_pandas(_retry(lambda: ak.stock_history_dividend_detail(symbol=code, indicator="分红"), tries=2))
        d = d.with_columns(_to_date(d["除权除息日"]).alias("ex")).filter(pl.col("进度").cast(pl.Utf8) == "实施").select(
            "ex",
            (pl.col("派息").cast(pl.Float64).fill_null(0) / 10).alias("cash"),
            ((pl.col("送股").cast(pl.Float64).fill_null(0) + pl.col("转增").cast(pl.Float64).fill_null(0)) / 10).alias("bonus"),
        ).drop_nulls("ex").sort("ex")
        r = raw.sort("date")
        rd = r["date"].cast(pl.Int64).to_numpy()
        rc = r["close"].to_numpy().astype(np.float64)
        f = np.ones(len(r))
        cum = 1.0
        for ex, cash, bonus in d.select(pl.col("ex").cast(pl.Int64), "cash", "bonus").iter_rows():
            k = int(np.searchsorted(rd, ex, side="left"))
            if k <= 0 or k >= len(r):
                continue
            ref = (rc[k - 1] - cash) / (1 + bonus)
            if ref > 0:
                cum *= rc[k - 1] / ref
                f[k:] = cum
        return f
    except Exception as e:
        log.warning("%s: no adjustment data (%s); using UNADJUSTED prices (returns wrong on ex-dates)", sym, str(e)[:100])
        return np.ones(len(raw))


def _ak_daily_one(sym: str, start: str, end: str) -> pl.DataFrame | None:
    """Unadjusted bars from Tencent + proper multiplicative back-adjustment factors.

    (Tencent's own adjust='hfq' series is NOT a pure multiplicative adjustment -- it behaves like
    k * raw + c, which damps daily returns -- so it is not used.)"""
    import akshare as ak
    tx = to_tencent(sym)
    s, e = start.replace("-", ""), end.replace("-", "")
    raw = _retry(lambda: ak.stock_zh_a_hist_tx(symbol=tx, start_date=s, end_date=e, adjust=""))
    if raw is None or len(raw) == 0:
        return None
    raw = _ak_frame(raw)
    return apply_factors(raw, _ak_factors(sym, raw), sym)


def _ak_minute_one(sym: str, freq: str, start: str, end: str) -> pl.DataFrame | None:
    import akshare as ak
    code = normalize_symbol(sym).split(".")[0]
    period = str(int(freq_minutes(freq)))
    df = _retry(lambda: ak.stock_zh_a_hist_min_em(symbol=code, period=period, adjust="",
                                                   start_date=f"{start} 09:00:00", end_date=f"{end} 15:30:00"))
    if df is None or len(df) == 0:
        return None
    out = pl.from_pandas(df).rename({"时间": "time", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
                                     "成交量": "volume"})
    t = out["time"].cast(pl.Utf8).str.to_datetime(strict=False)
    days = t.dt.date().cast(pl.Int64).to_numpy()
    mins = (t.dt.hour().cast(pl.Int64) * 60 + t.dt.minute().cast(pl.Int64)).to_numpy()
    ts = np.array([local_day_time_ns(np.array([d]), float(m), TZ)[0] for d, m in zip(days, mins)])
    out = out.with_columns(pl.Series("ts", ts), pl.lit(sym).alias("symbol"),
                           (pl.col("volume").cast(pl.Float64) * 100).alias("volume"))  # Eastmoney volume is in lots
    for c in ("open", "high", "low", "close"):
        out = out.with_columns(pl.col(c).alias(f"{c}_raw"))
    return out


# ============================================================================ baostock
_BS_DAILY = "date,open,high,low,close,preclose,volume,tradestatus,isST"


def _bs_query(code: str, fields: str, start: str, end: str, freq: str, adjustflag: str) -> pl.DataFrame:
    import baostock as bs
    rs = bs.query_history_k_data_plus(code, fields, start_date=start, end_date=end, frequency=freq,
                                      adjustflag=adjustflag)
    if rs.error_code != "0":
        raise RuntimeError(f"baostock {code}: {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    return pl.DataFrame(rows, schema=rs.fields, orient="row") if rows else pl.DataFrame(schema=rs.fields)


def _bs_num(df: pl.DataFrame, cols) -> pl.DataFrame:
    return df.with_columns([pl.col(c).cast(pl.Utf8).str.strip_chars().replace("", None).cast(pl.Float64)
                            for c in cols if c in df.columns])


def _bs_daily_one(sym: str, start: str, end: str) -> pl.DataFrame | None:
    code = to_baostock(sym)
    raw = _bs_query(code, _BS_DAILY, start, end, "d", "3")
    if raw.height == 0:
        return None
    raw = _bs_num(raw, ["open", "high", "low", "close", "preclose", "volume", "tradestatus", "isST"])
    raw = raw.with_columns(pl.col("date").str.to_date()).sort("date")
    # baostock's adjustment factors (query_adjust_factor: backAdjustFactor per ex-date)
    import baostock as bs
    rs = bs.query_adjust_factor(code=code, start_date="1990-01-01", end_date=end)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if rows:
        fac = pl.DataFrame(rows, schema=rs.fields, orient="row")
        fd = fac["dividOperateDate"].str.to_date(strict=False).cast(pl.Int64).to_numpy()
        fv = fac["backAdjustFactor"].cast(pl.Float64).to_numpy()
        f = factor_asof(raw["date"], fd, fv)
    else:
        log.warning("%s: no baostock adjustment factors; using unadjusted prices", sym)
        f = np.ones(raw.height)
    out = apply_factors(raw.select("date", "open", "high", "low", "close", "volume"), f, sym)
    # baostock reports the exchange's own previous close, ST flag and trading status: prefer them
    return out.drop("preclose_raw", "tradestatus").with_columns(
        raw["preclose"].alias("preclose_raw"), raw["isST"].alias("is_st"), raw["tradestatus"].alias("tradestatus"))


def _bs_minute_one(sym: str, freq: str, start: str, end: str) -> pl.DataFrame | None:
    code = to_baostock(sym)
    m = str(int(freq_minutes(freq)))
    df = _bs_query(code, "date,time,open,high,low,close,volume", start, end, m, "3")
    if df.height == 0:
        return None
    df = _bs_num(df, ["open", "high", "low", "close", "volume"])
    t = df["time"].str.slice(0, 12).str.to_datetime("%Y%m%d%H%M")      # ASSUMED: label = bar end
    days = t.dt.date().cast(pl.Int64).to_numpy()
    mins = (t.dt.hour().cast(pl.Int64) * 60 + t.dt.minute().cast(pl.Int64)).to_numpy()
    ts = np.array([local_day_time_ns(np.array([d]), float(x), TZ)[0] for d, x in zip(days, mins)])
    out = df.with_columns(pl.Series("ts", ts), pl.lit(sym).alias("symbol"))
    for c in ("open", "high", "low", "close"):
        out = out.with_columns(pl.col(c).alias(f"{c}_raw"))
    return out


# ============================================================================ entry point
def fetch_cn(source: str, symbols: Sequence[str], freq: str, start: str | None, end: str | None,
             workers: int = 2, progress: Callable[[int, int, str], None] | None = None) -> pl.DataFrame:
    """Download A-share bars for ``symbols`` ('600000.SH' style or 'sh600000'/'600000')."""
    start = start or "2005-01-01"
    end = end or str(np.datetime64("today"))
    syms = [normalize_symbol(s) for s in symbols]
    intraday = is_intraday(freq)
    if source == "akshare":
        one = (lambda s: _ak_minute_one(s, freq, start, end)) if intraday else (lambda s: _ak_daily_one(s, start, end))
    elif source == "baostock":
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock login failed: {lg.error_msg}")
        workers = 1   # the baostock client keeps one socket: no threads
        one = (lambda s: _bs_minute_one(s, freq, start, end)) if intraday else (lambda s: _bs_daily_one(s, start, end))
    else:
        raise ValueError(f"unknown A-share source '{source}'")
    frames, failed = [], []
    try:
        if workers <= 1:
            for k, s in enumerate(syms):
                try:
                    f = one(s)
                    if f is not None:
                        frames.append(normalize_long(f))
                except Exception as e:
                    failed.append(s)
                    log.warning("%s failed: %s", s, str(e)[:160])
                if progress:
                    progress(k + 1, len(syms), s)
        else:
            with ThreadPoolExecutor(workers) as pool:
                futs = {pool.submit(one, s): s for s in syms}
                for k, fut in enumerate(as_completed(futs)):
                    s = futs[fut]
                    try:
                        f = fut.result()
                        if f is not None:
                            frames.append(normalize_long(f))
                    except Exception as e:
                        failed.append(s)
                        log.warning("%s failed: %s", s, str(e)[:160])
                    if progress:
                        progress(k + 1, len(syms), s)
    finally:
        if source == "baostock":
            import baostock as bs
            bs.logout()
    if failed:
        log.warning("%d symbols failed: %s%s", len(failed), failed[:10], " ..." if len(failed) > 10 else "")
    if not frames:
        return normalize_long(pl.DataFrame(schema={"symbol": pl.Utf8, "ts": pl.Int64}))
    return drop_incomplete(pl.concat(frames, how="diagonal_relaxed"))


def cn_symbol_table(include_delisted: bool = True) -> pl.DataFrame:
    """All A-share symbols (akshare): symbol, name, list_date, delist_date. Current listings have no
    listing date in this source (null); delisted ones come with both dates from the exchanges' lists."""
    import akshare as ak
    cur = pl.from_pandas(_retry(ak.stock_info_a_code_name))
    out = cur.select(pl.col("code").cast(pl.Utf8).map_elements(normalize_symbol, return_dtype=pl.Utf8).alias("symbol"),
                     pl.col("name").cast(pl.Utf8),
                     pl.lit(None, dtype=pl.Utf8).alias("list_date"), pl.lit(None, dtype=pl.Utf8).alias("delist_date"))
    if include_delisted:
        frames = []
        for fn, kw, cols in ((ak.stock_info_sh_delist, {}, ("公司代码", "公司简称", "上市日期", "暂停上市日期")),
                             (ak.stock_info_sz_delist, {"symbol": "终止上市公司"}, ("证券代码", "证券简称", "上市日期", "终止上市日期"))):
            try:
                d = pl.from_pandas(_retry(lambda: fn(**kw)))
                frames.append(d.select(
                    pl.col(cols[0]).cast(pl.Utf8).map_elements(normalize_symbol, return_dtype=pl.Utf8).alias("symbol"),
                    pl.col(cols[1]).cast(pl.Utf8).alias("name"), pl.col(cols[2]).cast(pl.Utf8).alias("list_date"),
                    pl.col(cols[3]).cast(pl.Utf8).alias("delist_date")))
            except Exception as e:
                log.warning("delisting list failed: %s", e)
        if frames:
            dl = pl.concat(frames)
            out = pl.concat([out.filter(~pl.col("symbol").is_in(dl["symbol"])), dl])
    return out.unique("symbol", keep="last").sort("symbol")


def membership_from_symbols(tbl: pl.DataFrame) -> pl.DataFrame:
    """symbol,start,end CSV content for universe.membership_file (blank = open-ended)."""
    return tbl.select("symbol", pl.col("list_date").fill_null("").alias("start"),
                      pl.col("delist_date").fill_null("").alias("end"))
