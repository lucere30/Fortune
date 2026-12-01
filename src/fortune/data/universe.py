"""Point-in-time tradable universe mask."""
from __future__ import annotations

import logging

import numpy as np
import polars as pl

from ..config.schema import UniverseConfig
from ..features import kernels as K
from .panel import Panel, to_ns

log = logging.getLogger(__name__)

SURVIVORSHIP_WARNING = (
    "No point-in-time membership file configured (universe.membership_file). The universe is whatever "
    "symbols the data source returned, which for free sources usually excludes delisted names: "
    "backtest results are likely biased upward (survivorship bias)."
)


_MEMBERSHIP: dict[tuple, np.ndarray] = {}


def membership_mask(panel: Panel, path: str) -> np.ndarray:
    """CSV/Parquet with columns symbol,start,end (end empty = still a member). Multiple rows per symbol allowed.

    Cached per (file, panel) so optimisation workers (forked) never re-read the file with polars.
    """
    key = (path, id(panel), panel.shape)
    if key not in _MEMBERSHIP:
        _MEMBERSHIP[key] = _read_membership(panel, path)
    return _MEMBERSHIP[key]


def _read_membership(panel: Panel, path: str) -> np.ndarray:
    df = pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path, try_parse_dates=False)
    df = df.rename({c: c.lower() for c in df.columns})
    mask = np.zeros(panel.shape, dtype=bool)
    col = {s: i for i, s in enumerate(panel.symbols)}
    for sym, start, end in df.select(["symbol", "start", "end"]).iter_rows():
        j = col.get(sym)
        if j is None:
            continue
        a = 0 if start in (None, "") else int(np.searchsorted(panel.index, to_ns(str(start)), side="left"))
        b = panel.T if end in (None, "") else int(np.searchsorted(panel.index, to_ns(str(end), end_of_day=True), side="right"))
        mask[a:b, j] = True
    return mask


def build_universe(panel: Panel, cfg: UniverseConfig, source: str = "", warn: bool = True) -> np.ndarray:
    close = np.asarray(panel.close, dtype=np.float64)
    mask = np.isfinite(close) & (close > 0)
    if cfg.membership_file:
        mask &= membership_mask(panel, cfg.membership_file)
    elif warn and cfg.warn_survivorship and source not in ("synthetic",):
        log.warning(SURVIVORSHIP_WARNING)
    if panel.meta.get("market") == "cn":
        from ..market.cn import is_index
        idx_cols = np.array([is_index(s) for s in panel.symbols])
        if idx_cols.any():
            mask &= ~idx_cols[None, :]          # benchmark indices are loaded but never traded
    if cfg.exclude_st and "is_st" in panel:
        mask &= ~(np.nan_to_num(np.asarray(panel["is_st"], dtype=np.float64)) > 0)
    if cfg.min_price > 0:
        mask &= close >= cfg.min_price
    if cfg.max_price is not None:
        mask &= close <= cfg.max_price
    if (cfg.min_dollar_volume > 0 or cfg.top_n_liquid) and "volume" in panel:
        dv = K.rolling_mean(close * np.asarray(panel["volume"], dtype=np.float64), cfg.dollar_volume_window,
                            max(1, cfg.dollar_volume_window // 2))
        if cfg.min_dollar_volume > 0:
            mask &= np.nan_to_num(dv, nan=0.0) >= cfg.min_dollar_volume
        if cfg.top_n_liquid:
            score = np.where(mask, dv, np.nan)
            rank_desc = K.cs_rank(-score, False)
            mask &= np.nan_to_num(rank_desc, nan=np.inf) <= cfg.top_n_liquid
    if cfg.min_history > 0:
        seen = np.cumsum(np.isfinite(close), axis=0)
        mask &= seen > cfg.min_history
    return mask
