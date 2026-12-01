"""Local Parquet bar store + memory-mapped dense panel cache.

Layout::

    <root>/<freq>/<SYMBOL>.parquet              # daily and slower: one file per symbol
    <root>/<freq>/<SYMBOL>/<YEAR>.parquet       # intraday: one file per symbol-year

Long format columns: ``symbol: str, ts: i64 (ns UTC, bar-complete time), open, high, low, close, volume``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import polars as pl

from .panel import Panel, is_intraday

BAR_COLUMNS = ["open", "high", "low", "close", "volume"]
# optional columns (A-shares): unadjusted prices for price-limit checks, ST flag, trading status
EXTRA_COLUMNS = ["open_raw", "high_raw", "low_raw", "close_raw", "preclose_raw", "is_st", "tradestatus"]
LONG_SCHEMA = {"symbol": pl.Utf8, "ts": pl.Int64, **{c: pl.Float64 for c in BAR_COLUMNS}}
EXTRA_SCHEMA = {c: pl.Float64 for c in EXTRA_COLUMNS}


def _safe(sym: str) -> str:
    return sym.replace("/", "_").replace("\\", "_")


def normalize_long(df: pl.DataFrame) -> pl.DataFrame:
    schema = {**LONG_SCHEMA, **EXTRA_SCHEMA}
    cols = [c for c in schema if c in df.columns]
    df = df.select([pl.col(c).cast(schema[c]) for c in cols])
    for c in BAR_COLUMNS:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return df.select(list(LONG_SCHEMA) + [c for c in EXTRA_COLUMNS if c in df.columns])


class ParquetStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _files(self, freq: str, symbol: str) -> list[Path]:
        base = self.root / freq
        if is_intraday(freq):
            d = base / _safe(symbol)
            return sorted(d.glob("*.parquet")) if d.exists() else []
        f = base / f"{_safe(symbol)}.parquet"
        return [f] if f.exists() else []

    def symbols(self, freq: str) -> list[str]:
        base = self.root / freq
        if not base.exists():
            return []
        if is_intraday(freq):
            return sorted(p.name for p in base.iterdir() if p.is_dir())
        return sorted(p.stem for p in base.glob("*.parquet"))

    def write(self, df: pl.DataFrame, freq: str) -> int:
        """Upsert long-format bars (dedup on ts, newest wins). Returns rows written."""
        df = normalize_long(df).drop_nulls("ts")
        n = 0
        for (sym,), part in df.group_by(["symbol"], maintain_order=True):
            if is_intraday(freq):
                years = pl.Series(part["ts"]).cast(pl.Datetime("ns", "UTC")).dt.year()
                part = part.with_columns(years.alias("_y"))
                for (yr,), sub in part.group_by(["_y"]):
                    path = self.root / freq / _safe(sym) / f"{yr}.parquet"
                    n += self._upsert(path, sub.drop("_y"))
            else:
                n += self._upsert(self.root / freq / f"{_safe(sym)}.parquet", part)
        return n

    @staticmethod
    def _upsert(path: Path, part: pl.DataFrame) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            part = pl.concat([pl.read_parquet(path), part], how="diagonal_relaxed")
        part = part.unique(subset=["ts"], keep="last").sort("ts")
        tmp = path.with_suffix(".tmp")
        part.write_parquet(tmp, compression="zstd", statistics=True)
        os.replace(tmp, path)
        return part.height

    def read(self, symbols: Sequence[str] | None, freq: str, start_ns: int | None = None, end_ns: int | None = None,
             fields: Iterable[str] = tuple(BAR_COLUMNS)) -> pl.DataFrame:
        syms = list(symbols) if symbols else self.symbols(freq)
        files = [str(f) for s in syms for f in self._files(freq, s)]
        if not files:
            return pl.DataFrame(schema=LONG_SCHEMA)
        lf = pl.concat([pl.scan_parquet(f) for f in files], how="diagonal_relaxed")
        if start_ns is not None:
            lf = lf.filter(pl.col("ts") >= start_ns)
        if end_ns is not None:
            lf = lf.filter(pl.col("ts") <= end_ns)
        have = set(lf.collect_schema().names())
        return lf.select(["symbol", "ts", *[f for f in fields if f in have]]).collect()


def long_to_panel(df: pl.DataFrame, freq: str, fields: Sequence[str], symbols: Sequence[str] | None = None,
                  dtype=np.float64) -> Panel:
    """Scatter long-format bars into dense (T, N) arrays (no pivot, O(rows))."""
    if symbols is None:
        symbols = sorted(df["symbol"].unique().to_list())
    symbols = list(symbols)
    ts = df["ts"].to_numpy()
    index = np.unique(ts)
    ti = np.searchsorted(index, ts)
    code = {s: i for i, s in enumerate(symbols)}
    si = df["symbol"].replace_strict(code, default=-1, return_dtype=pl.Int64).to_numpy()
    keep = si >= 0
    ti, si = ti[keep], si[keep]
    out = {}
    for f in [f for f in fields if f in df.columns]:
        arr = np.full((len(index), len(symbols)), np.nan, dtype=dtype)
        vals = df[f].to_numpy()[keep]
        arr[ti, si] = vals
        out[f] = arr
    return Panel(index, np.array(symbols), out, freq)


def panel_to_long(panel: Panel) -> pl.DataFrame:
    T, N = panel.shape
    data = {"symbol": np.repeat(panel.symbols, T), "ts": np.tile(panel.index, N)}
    for f in BAR_COLUMNS + EXTRA_COLUMNS:
        if f in panel.fields:
            data[f] = np.asarray(panel.fields[f], dtype=np.float64).T.ravel()
    df = pl.DataFrame(data)
    return df.filter(pl.col("close").is_not_nan() & pl.col("close").is_not_null())


# ---------------------------------------------------------------------------- dense cache
class PanelCache:
    """Persist dense panels as .npy files and load them memory-mapped (zero-copy, shared across forks)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @staticmethod
    def key(**parts) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str).encode()
        return hashlib.sha1(blob).hexdigest()[:16]

    def load(self, key: str) -> Panel | None:
        d = self.root / key
        meta_f = d / "meta.json"
        if not meta_f.exists():
            return None
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        fields = {f: np.load(d / f"{f}.npy", mmap_mode="r") for f in meta["fields"]}
        return Panel(np.load(d / "index.npy"), np.array(meta["symbols"]), fields, meta["freq"], meta.get("meta", {}))

    def save(self, key: str, panel: Panel) -> None:
        d = self.root / key
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "index.npy", panel.index)
        for f, arr in panel.fields.items():
            np.save(d / f"{f}.npy", np.ascontiguousarray(arr))
        (d / "meta.json").write_text(json.dumps({
            "fields": list(panel.fields), "symbols": panel.symbols.tolist(), "freq": panel.freq,
            "meta": {k: v for k, v in panel.meta.items() if isinstance(v, (str, int, float, bool, list))},
        }), encoding="utf-8")
