"""Download bars from a remote source into the local Parquet store (shared by the CLI and the UI)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import polars as pl

from ..config.schema import Config
from .bundle import _store_root, _symbols
from .store import ParquetStore

REMOTE_SOURCES = ("yfinance", "alpaca", "akshare", "baostock")


def fetch_to_store(cfg: Config, progress: Callable[[str], None] = print,
                   should_stop: Callable[[], bool] | None = None) -> dict[str, int]:
    d = cfg.data
    if d.source not in REMOTE_SOURCES:
        raise ValueError(f"data.source must be one of {REMOTE_SOURCES} to download (got {d.source})")
    syms = _symbols(d)
    if not syms:
        raise ValueError("set data.symbols or data.symbols_file")
    store = ParquetStore(_store_root(d))
    out: dict[str, int] = {}
    for f in [d.freq, *d.extra_freqs]:
        fsyms = d.extra_symbols if (f != d.freq and d.extra_symbols) else syms
        if d.source in ("akshare", "baostock"):
            from .sources.cn import fetch_cn
            # download in chunks so progress is visible and partial results are kept
            n_rows = 0
            chunk = 50
            for i in range(0, len(fsyms), chunk):
                if should_stop and should_stop():
                    break
                part = fsyms[i:i + chunk]
                df = fetch_cn(d.source, part, f, d.start, d.end)
                n_rows += store.write(df, f) if df.height else 0
                progress(f"{f}: {min(i + chunk, len(fsyms))}/{len(fsyms)} symbols")
            out[f] = n_rows
        else:
            from .sources.remote import fetch
            kw = {"feed": d.alpaca_feed, "adjustment": d.adjustment} if d.source == "alpaca" else {}
            df = fetch(d.source, fsyms, f, d.start, d.end, **kw)
            out[f] = store.write(df, f)
            progress(f"{f}: {df.height} rows fetched ({len(set(df['symbol'].to_list()))} symbols)")
    return out


def write_cn_symbols(out_dir: str | Path, include_delisted: bool = True) -> tuple[Path, Path]:
    """symbols.csv (all A-shares incl. delisted) + membership.csv (symbol,start,end) for the universe."""
    from .sources.cn import cn_symbol_table, membership_from_symbols
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tbl = cn_symbol_table(include_delisted)
    sym_path, mem_path = out / "symbols.csv", out / "membership.csv"
    tbl.write_csv(sym_path)
    membership_from_symbols(tbl).write_csv(mem_path)
    return sym_path, mem_path


__all__ = ["fetch_to_store", "write_cn_symbols", "REMOTE_SOURCES", "pl"]
