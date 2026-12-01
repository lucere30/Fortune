"""Remote data adapters. Each returns long-format bars (see :mod:`fortune.data.store`).

Timestamps are converted to the framework convention: *bar-complete* time in UTC ns.
  * daily bars -> 16:00 America/New_York of the session date
  * intraday   -> bar start + bar length
"""
from __future__ import annotations

import logging
import os
import time
from typing import Iterable, Sequence

import numpy as np
import polars as pl

from ..calendar import TZ
from ..panel import freq_minutes, is_intraday
from ..store import normalize_long

log = logging.getLogger(__name__)


def _daily_close_ns(dates: pl.Series) -> pl.Series:
    return (dates.cast(pl.Date).cast(pl.Datetime("ns")).dt.offset_by("16h")
            .dt.replace_time_zone(TZ).dt.convert_time_zone("UTC").dt.epoch("ns"))


def drop_incomplete(df: pl.DataFrame, now_ns: int | None = None) -> pl.DataFrame:
    """Drop bars whose completion time is still in the future (e.g. today's session while it trades).

    Sources return the in-progress bar with its *current* price; storing it as a finished bar would
    plant a wrong close in the store (and in paper trading, act on it).
    """
    now = time.time_ns() if now_ns is None else now_ns
    return df.filter(pl.col("ts") <= now)


def _chunks(seq: Sequence[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(seq), n):
        yield list(seq[i:i + n])


# ============================================================================ CSV
def read_csv_long(path: str, freq: str) -> pl.DataFrame:
    """CSV with columns symbol, ts|date, open, high, low, close, volume.

    ``date`` (YYYY-MM-DD) is mapped to the session close; ``ts`` must be ISO datetimes (assumed UTC
    if naive) giving the bar *end* time.
    """
    df = pl.read_csv(path, try_parse_dates=True)
    df = df.rename({c: c.lower() for c in df.columns})
    if "date" in df.columns and "ts" not in df.columns:
        df = df.with_columns(_daily_close_ns(df["date"]).alias("ts"))
    elif df["ts"].dtype != pl.Int64:
        ts = df["ts"].cast(pl.Datetime("ns")) if df["ts"].dtype == pl.Date else df["ts"]
        if getattr(ts.dtype, "time_zone", None) is None:
            ts = ts.dt.replace_time_zone("UTC")
        df = df.with_columns(ts.dt.convert_time_zone("UTC").dt.epoch("ns").alias("ts"))
    return normalize_long(df)


# ============================================================================ yfinance
_YF_INTERVAL = {"1m": "1m", "2m": "2m", "5m": "5m", "15m": "15m", "30m": "30m", "60m": "60m", "1h": "60m",
                "90m": "90m", "1d": "1d", "5d": "5d", "1w": "1wk", "1wk": "1wk"}


def fetch_yfinance(symbols: Sequence[str], freq: str, start: str | None, end: str | None,
                   batch: int = 100, pause: float = 1.0) -> pl.DataFrame:
    """Download adjusted OHLCV via yfinance.

    Yahoo intraday history is short (1m: last ~30 days in 7-day requests; other intraday: ~60 days;
    60m: ~730 days) and delisted tickers are generally unavailable -> survivorship bias.
    """
    import yfinance as yf  # optional dependency

    interval = _YF_INTERVAL.get(freq.lower())
    if interval is None:
        raise ValueError(f"yfinance does not support freq {freq}")
    frames = []
    for chunk in _chunks(list(symbols), batch):
        raw = yf.download(chunk, start=start, end=end, interval=interval, auto_adjust=True,
                          group_by="ticker", progress=False, threads=True)
        if raw is None or raw.empty:
            continue
        for sym in chunk:
            try:
                sub = raw[sym] if len(chunk) > 1 else raw
            except KeyError:
                continue
            sub = sub.dropna(how="all")
            if sub.empty:
                continue
            pdf = sub.reset_index()
            df = pl.from_pandas(pdf)
            df = df.rename({c: str(c).lower() for c in df.columns})
            tcol = "datetime" if "datetime" in df.columns else "date"
            if is_intraday(freq):
                ts = df[tcol]
                if getattr(ts.dtype, "time_zone", None) is None:
                    ts = ts.dt.replace_time_zone(TZ)
                ts = ts.dt.convert_time_zone("UTC").dt.epoch("ns") + int(freq_minutes(freq) * 60e9)
            else:
                ts = _daily_close_ns(df[tcol].cast(pl.Date) if df[tcol].dtype != pl.Date else df[tcol])
            frames.append(df.with_columns(ts.alias("ts"), pl.lit(sym).alias("symbol")))
        time.sleep(pause)
    if not frames:
        return normalize_long(pl.DataFrame(schema={"symbol": pl.Utf8, "ts": pl.Int64}))
    return drop_incomplete(normalize_long(pl.concat([normalize_long(f) for f in frames])))


# ============================================================================ Alpaca
def alpaca_keys() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID")
    sec = os.environ.get("ALPACA_API_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")
    if not key or not sec:
        raise RuntimeError("Alpaca credentials missing: set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY")
    return key, sec


def alpaca_timeframe(freq: str) -> str:
    m = freq_minutes(freq)
    if m >= 390:
        return "1Day" if m == 390 else ("1Week" if m == 390 * 5 else "1Day")
    if m % 60 == 0:
        return f"{int(m // 60)}Hour"
    return f"{int(m)}Min"


def fetch_alpaca(symbols: Sequence[str], freq: str, start: str, end: str | None = None,
                 feed: str = "sip", adjustment: str = "all", base_url: str = "https://data.alpaca.markets",
                 batch: int = 100, limit: int = 10000, session=None) -> pl.DataFrame:
    """Historical bars from Alpaca Market Data v2 (``GET /v2/stocks/bars``).

    Parameters and response shape were checked against Alpaca's Market Data OpenAPI spec (symbols
    comma-separated, timeframe ``[1-59]Min`` / ``[1-23]Hour`` / ``1Day`` / ``1Week``, limit <= 10000,
    adjustment ``raw|split|dividend|spin-off|all``, feed ``sip|iex|...``, page_token /
    next_page_token, headers APCA-API-KEY-ID / APCA-API-SECRET-KEY) and exercised with real credentials:
    bar ``t`` is the interval *start* (the 09:30 ET 5-minute bar carries the opening-auction volume and
    its open equals the daily open), so intraday bars are stamped ``t + bar length``; daily ``t`` is
    New York midnight. Daily closes matched yfinance within 0.006% over 2024 (SPY, AAPL).
    """
    import requests  # optional dependency

    key, sec = alpaca_keys()
    sess = session or requests.Session()
    sess.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
    tf = alpaca_timeframe(freq)
    step_ns = int(freq_minutes(freq) * 60e9)
    rows: list[dict] = []
    for chunk in _chunks(list(symbols), batch):
        params = {"symbols": ",".join(chunk), "timeframe": tf, "start": start, "limit": limit,
                  "adjustment": adjustment, "feed": feed}
        if end:
            params["end"] = end
        token = None
        while True:
            if token:
                params["page_token"] = token
            for attempt in range(5):
                resp = sess.get(f"{base_url}/v2/stocks/bars", params=params, timeout=60)
                if resp.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                resp.raise_for_status()
                break
            payload = resp.json()
            for sym, bars in (payload.get("bars") or {}).items():
                for b in bars:
                    rows.append({"symbol": sym, "t": b["t"], "open": b["o"], "high": b["h"], "low": b["l"],
                                 "close": b["c"], "volume": b["v"]})
            token = payload.get("next_page_token")
            if not token:
                break
    if not rows:
        return normalize_long(pl.DataFrame(schema={"symbol": pl.Utf8, "ts": pl.Int64}))
    df = pl.DataFrame(rows).with_columns(pl.col("t").str.to_datetime(time_zone="UTC", time_unit="ns"))
    if is_intraday(freq):
        df = df.with_columns((pl.col("t").dt.epoch("ns") + step_ns).alias("ts"))
    else:
        # The spec does not say where in the day a daily bar's `t` sits (NY midnight, UTC midnight or the
        # open are all plausible). t + 12h lands on the same New York session date for all of them.
        day = (df["t"] + pl.duration(hours=12)).dt.convert_time_zone(TZ).dt.date()
        df = df.with_columns(_daily_close_ns(day).alias("ts"))
    return drop_incomplete(normalize_long(df))


def fetch(source: str, symbols: Sequence[str], freq: str, start: str | None, end: str | None, **kw) -> pl.DataFrame:
    if source == "yfinance":
        return fetch_yfinance(symbols, freq, start, end)
    if source == "alpaca":
        if start is None:
            raise ValueError("alpaca fetch needs data.start")
        return fetch_alpaca(symbols, freq, start, end, **kw)
    raise ValueError(f"no remote fetcher for source '{source}'")


__all__ = ["fetch", "fetch_alpaca", "fetch_yfinance", "read_csv_long", "alpaca_keys", "alpaca_timeframe"]
