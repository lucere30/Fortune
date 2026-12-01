"""China A-share trading rules (SSE / SZSE / BSE).

Sources checked when writing this module (see README for links):
  * Stamp duty: seller-only; 0.1% -> 0.05% from 2023-08-28.
  * Transfer fee (过户费): two-sided; SH/SZ 0.002% -> 0.001% of turnover from 2022-04-29.
  * Daily price limits: main board 10%; ChiNext 20% from 2020-08-24 (10% before); STAR 20%; BSE 30%.
    Main-board ST: 5%, changed to 10% from 2026-07-06. ChiNext / STAR ST follow 20%, BSE 30%.
  * New listings: no limit for the first 5 sessions on STAR, on ChiNext from 2020-08-24 and on the
    main board from 2023-04-10 (before that: first day +44% / -36%); BSE: first session unlimited.
Simplifications (documented, configurable where it matters): older fee history before the dates above
is collapsed to the earlier rate; ChiNext ST before 2020-08-24 is taken as 5%; limit prices are
rounded half-up to 0.01 CNY.
"""
from __future__ import annotations

import re

import numpy as np

from ..data.calendar import session_dates
from ..data.panel import Panel

TZ = "Asia/Shanghai"


def _day(s: str) -> int:
    return int(np.datetime64(s, "D").astype(np.int64))


STAMP_DUTY_CUT = _day("2023-08-28")
TRANSFER_FEE_CUT = _day("2022-04-29")
CHINEXT_20PCT = _day("2020-08-24")
MAIN_REGISTRATION = _day("2023-04-10")
MAIN_ST_10PCT = _day("2026-07-06")

BOARDS = ("main", "chinext", "star", "bse", "other")
_CODE = re.compile(r"(\d{6})")


# ---------------------------------------------------------------------------- symbols
def normalize_symbol(sym: str) -> str:
    """'sh600000' / 'sh.600000' / '600000.SH' / '600000' -> '600000.SH'."""
    s = sym.strip()
    m = _CODE.search(s)
    if not m:
        return s
    code = m.group(1)
    low = s.lower()
    if low.startswith(("sh", "sz", "bj")):
        ex = low[:2].upper()
    elif low.endswith((".sh", ".sz", ".bj")):
        ex = low[-2:].upper()
    else:
        ex = exchange_of(code)
    return f"{code}.{ex}"


def exchange_of(code: str) -> str:
    if code.startswith(("6", "9")) and not code.startswith("92"):
        return "SH"
    if code.startswith(("4", "8", "92")):
        return "BJ"
    return "SZ"


# common benchmark indices (usable as backtest.benchmark; never part of the tradable universe)
INDEXES = {"000001.SH", "000016.SH", "000300.SH", "000688.SH", "000852.SH", "000905.SH", "000906.SH",
           "399001.SZ", "399005.SZ", "399006.SZ", "399300.SZ", "899050.BJ"}


def is_index(symbol: str) -> bool:
    return normalize_symbol(symbol) in INDEXES


def board_of(symbol: str) -> str:
    sym = normalize_symbol(symbol)
    if sym in INDEXES:
        return "index"
    code, _, ex = sym.partition(".")
    if ex == "BJ":
        return "bse"
    if code.startswith(("688", "689")):
        return "star"
    if code.startswith(("300", "301")):
        return "chinext"
    if code.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        return "main"
    return "other"


def to_tencent(sym: str) -> str:
    code, _, ex = normalize_symbol(sym).partition(".")
    return f"{ex.lower()}{code}"


def to_baostock(sym: str) -> str:
    code, _, ex = normalize_symbol(sym).partition(".")
    return f"{ex.lower()}.{code}"


# ---------------------------------------------------------------------------- fees
def sell_tax_rate(days: np.ndarray, override_bps: float | None = None) -> np.ndarray:
    """Stamp duty as a fraction of sell notional for each session date (int days since epoch)."""
    days = np.asarray(days)
    if override_bps is not None:
        return np.full(days.shape, override_bps * 1e-4)
    return np.where(days >= STAMP_DUTY_CUT, 5e-4, 1e-3)


def transfer_fee_rate(days: np.ndarray, override_bps: float | None = None) -> np.ndarray:
    days = np.asarray(days)
    if override_bps is not None:
        return np.full(days.shape, override_bps * 1e-4)
    return np.where(days >= TRANSFER_FEE_CUT, 1e-5, 2e-5)


# ---------------------------------------------------------------------------- price limits
def limit_pcts(boards: np.ndarray, is_st: np.ndarray, days: np.ndarray, sessions_since_listing: np.ndarray,
               listing_day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Up / down limit fractions (T, N); ``inf`` = no limit. Inputs broadcast to (T, N)."""
    b = np.broadcast_to(boards, is_st.shape)
    d = np.broadcast_to(days[:, None], is_st.shape)
    st = is_st > 0
    up = np.full(is_st.shape, 0.10)
    up = np.where((b == "main") & st & (d < MAIN_ST_10PCT), 0.05, up)
    up = np.where(b == "chinext", np.where(d >= CHINEXT_20PCT, 0.20, np.where(st, 0.05, 0.10)), up)
    up = np.where(b == "star", 0.20, up)
    up = np.where(b == "bse", 0.30, up)
    up = np.where((b == "other") | (b == "index"), np.inf, up)
    dn = up.copy()
    # new listings
    k = sessions_since_listing
    ld = np.broadcast_to(listing_day, is_st.shape)
    known = k >= 0
    free5 = known & (k < 5) & ((b == "star") | ((b == "chinext") & (ld >= CHINEXT_20PCT))
                               | ((b == "main") & (ld >= MAIN_REGISTRATION)))
    free1 = known & (k == 0) & (b == "bse")
    first_day_old = known & (k == 0) & (((b == "main") & (ld < MAIN_REGISTRATION))
                                        | ((b == "chinext") & (ld < CHINEXT_20PCT)))
    up = np.where(free5 | free1, np.inf, np.where(first_day_old, 0.44, up))
    dn = np.where(free5 | free1, np.inf, np.where(first_day_old, 0.36, dn))
    return up, dn


def _round_half_up_cents(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", over="ignore"):
        return np.floor(x * 100.0 + 0.5 + 1e-7) / 100.0


def _prev_session_close(close: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Per bar: last finite close of the *previous* session (works for daily and intraday panels)."""
    T, N = close.shape
    starts = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
    ends = np.r_[starts[1:], T]
    out = np.full((T, N), np.nan)
    last = np.full(N, np.nan)
    for a, b in zip(starts, ends):
        out[a:b] = last
        blk = close[a:b]
        fin = np.isfinite(blk)
        has = fin.any(0)
        idx = b - a - 1 - np.argmax(fin[::-1], axis=0)
        last = np.where(has, blk[idx, np.arange(N)], last)
    return out


def listing_info(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """(sessions since listing (T, N), listing day (N,)). A symbol counts as *newly listed* only if its
    first bar appears after the panel start; names trading from row 0 get -1 (listing unknown/old)."""
    close = np.asarray(panel.close, dtype=np.float64)
    days = session_dates(panel.index, TZ)
    fin = np.isfinite(close)
    first = np.where(fin.any(0), np.argmax(fin, axis=0), -1)
    day_change = np.r_[0, np.cumsum(days[1:] != days[:-1])]           # session ordinal per row
    ses_first = np.where(first >= 0, day_change[np.clip(first, 0, None)], -1)
    k = day_change[:, None] - ses_first[None, :]
    new = first > 0
    k = np.where(new[None, :], k, -1)
    listing_day = np.where(new, days[np.clip(first, 0, None)], -1)
    return k, listing_day


def trade_constraints(panel: Panel, exec_field: str = "open") -> tuple[np.ndarray, np.ndarray]:
    """(no_buy, no_sell) boolean (T, N) at the price an order would fill at in each bar.

    Uses unadjusted prices when present (``<field>_raw``, ``preclose_raw``) because limit prices are
    defined on raw prices; falls back to the adjusted series otherwise (exact when there are no
    corporate actions, e.g. synthetic data).
    """
    f = panel.fields
    T, N = panel.shape
    days = session_dates(panel.index, TZ)
    px = np.asarray(f.get(f"{exec_field}_raw", f[exec_field]), dtype=np.float64)
    if "preclose_raw" in f:
        ref = np.asarray(f["preclose_raw"], dtype=np.float64)
    else:
        ref = _prev_session_close(np.asarray(f.get("close_raw", f["close"]), dtype=np.float64), days)
    is_st = np.nan_to_num(np.asarray(f["is_st"], dtype=np.float64)) if "is_st" in f else np.zeros((T, N))
    boards = np.array([board_of(s) for s in panel.symbols])
    k, lday = listing_info(panel)
    up, dn = limit_pcts(boards[None, :], is_st, days, k, lday[None, :])
    with np.errstate(invalid="ignore"):
        up_px = _round_half_up_cents(ref * (1 + up))
        dn_px = _round_half_up_cents(ref * (1 - np.minimum(dn, 1.0)))
        no_buy = np.isfinite(up_px) & (px >= up_px - 1e-6)
        no_sell = np.isfinite(dn_px) & np.isfinite(dn) & (px <= dn_px + 1e-6)
    suspended = np.zeros((T, N), dtype=bool)
    if "tradestatus" in f:
        ts_ = np.asarray(f["tradestatus"], dtype=np.float64)
        suspended |= np.isfinite(ts_) & (ts_ == 0)
    if "volume" in f:
        v = np.asarray(f["volume"], dtype=np.float64)
        suspended |= np.isfinite(v) & (v <= 0)
    return no_buy | suspended, no_sell | suspended
