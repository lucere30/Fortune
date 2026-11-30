"""Multi-frequency data bundle handed to strategies, and the config-driven loader."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config.schema import Config, DataConfig
from .calendar import regular_session_mask, resample_to_daily
from .panel import Panel, align_index, freq_minutes, is_intraday, to_ns
from .store import PanelCache, ParquetStore, long_to_panel
from .universe import build_universe

log = logging.getLogger(__name__)


@dataclass
class DataBundle:
    primary: Panel
    extras: dict[str, Panel] = field(default_factory=dict)
    universe: np.ndarray | None = None          # (T, N) bool on the primary panel
    source: str = ""

    @property
    def freq(self) -> str:
        return self.primary.freq

    def panel(self, freq: str | None = None) -> Panel:
        if freq is None or freq == self.primary.freq:
            return self.primary
        if freq not in self.extras:
            raise KeyError(f"frequency {freq} not loaded; add it to data.extra_freqs")
        return self.extras[freq]

    def align(self, values: np.ndarray, from_freq: str, lag: int = 0) -> np.ndarray:
        """Map an array computed on ``from_freq`` onto the primary (T, N) grid without look-ahead.

        Rows: latest *completed* source bar at each primary bar end (+``lag`` source bars).
        Columns: matched by symbol; symbols missing in the source become NaN.
        """
        src = self.panel(from_freq)
        pos = align_index(src.index, self.primary.index, lag)
        out = np.full(self.primary.shape, np.nan)
        cols = {s: i for i, s in enumerate(src.symbols)}
        dst_cols = np.array([cols.get(s, -1) for s in self.primary.symbols])
        ok_c = dst_cols >= 0
        ok_r = pos >= 0
        out[np.ix_(ok_r, ok_c)] = np.asarray(values)[np.ix_(pos[ok_r], dst_cols[ok_c])]
        return out

    def islice(self, a: int, b: int) -> "DataBundle":
        p = self.primary.islice(a, b)
        extras = {}
        if p.T:
            hi = p.index[-1]
            for f, e in self.extras.items():
                # keep all *earlier* extra history (warm-up on that freq), drop anything after the slice end
                extras[f] = e.islice(0, int(np.searchsorted(e.index, hi, side="right")))
        uni = None if self.universe is None else self.universe[a:b]
        return DataBundle(p, extras, uni, self.source)


# ============================================================================ loading
def _symbols(cfg: DataConfig) -> list[str] | None:
    syms = list(cfg.symbols) if cfg.symbols else None
    if cfg.symbols_file:
        lines = Path(cfg.symbols_file).read_text().splitlines()
        file_syms = [ln.split(",")[0].strip() for ln in lines if ln.strip() and not ln.startswith("#")]
        if file_syms and file_syms[0].lower() in ("symbol", "ticker"):
            file_syms = file_syms[1:]
        syms = (syms or []) + file_syms
    return syms


def _store_root(cfg: DataConfig) -> Path:
    root = Path(cfg.root)
    return root / cfg.source if cfg.source in ("yfinance", "alpaca") else root


def _load_one(cfg: DataConfig, freq: str, symbols: list[str] | None) -> Panel:
    dtype = np.float32 if cfg.dtype == "float32" else np.float64
    if cfg.source == "synthetic":
        from .sources.synthetic import generate_daily, generate_intraday
        daily = generate_daily(cfg.synthetic)
        if symbols:
            daily = daily.select([s for s in symbols if s in set(daily.symbols)])
        if is_intraday(freq):
            p = generate_intraday(daily, freq, None, seed=cfg.synthetic.seed + 1)
        else:
            p = daily
    elif cfg.source == "csv":
        from .sources.remote import read_csv_long
        if not cfg.csv_path:
            raise ValueError("data.csv_path required for source=csv")
        df = read_csv_long(cfg.csv_path, freq)
        p = long_to_panel(df, freq, cfg.fields, symbols if symbols else None, dtype)
    else:
        store = ParquetStore(_store_root(cfg))
        s = None if cfg.start is None else to_ns(cfg.start)
        e = None if cfg.end is None else to_ns(cfg.end, end_of_day=True)
        df = store.read(symbols, freq, s, e, cfg.fields)
        if df.height == 0:
            raise FileNotFoundError(
                f"no {freq} bars in {_store_root(cfg)} for the requested symbols. Run `fortune data fetch` first.")
        avail = set(df["symbol"].unique().to_list())
        syms = [x for x in symbols if x in avail] if symbols else None
        p = long_to_panel(df, freq, cfg.fields, syms, dtype)
    if is_intraday(freq) and cfg.session == "regular":
        keep = regular_session_mask(p.index, freq_minutes(freq))
        if not keep.all():
            p = Panel(p.index[keep], p.symbols, {k: v[keep] for k, v in p.fields.items()}, p.freq, p.meta)
    if cfg.start or cfg.end:
        p = p.time_slice(cfg.start, cfg.end)
    p.meta["source"] = cfg.source
    return p.astype(dtype)


def load_panel(cfg: DataConfig, freq: str, symbols: list[str] | None = None) -> Panel:
    cache = PanelCache(cfg.cache_dir)
    key = PanelCache.key(source=cfg.source, root=str(_store_root(cfg)), freq=freq, symbols=symbols,
                         start=cfg.start, end=cfg.end, fields=cfg.fields, dtype=cfg.dtype, session=cfg.session,
                         csv=cfg.csv_path, adj=cfg.adjustment,
                         synth=cfg.synthetic.model_dump() if cfg.source == "synthetic" else None, v=1)
    if cfg.use_cache:
        hit = cache.load(key)
        if hit is not None:
            log.info("panel cache hit %s (%s)", key, freq)
            return hit
    p = _load_one(cfg, freq, symbols)
    if cfg.use_cache:
        cache.save(key, p)
        return cache.load(key) or p
    return p


def load_bundle(cfg: Config) -> DataBundle:
    d = cfg.data
    syms = _symbols(d)
    primary = load_panel(d, d.freq, syms)
    extras: dict[str, Panel] = {}
    for f in d.extra_freqs:
        if f == d.freq:
            continue
        sub = d.extra_symbols or (list(primary.symbols) if syms is None else syms)
        if d.source == "synthetic" and is_intraday(f) and not is_intraday(d.freq):
            # keep synthetic intraday paths consistent with the primary daily bars
            from .sources.synthetic import generate_intraday
            extras[f] = generate_intraday(primary, f, [s for s in sub if s in set(primary.symbols)],
                                          seed=d.synthetic.seed + 1)
        elif not is_intraday(f) and is_intraday(d.freq) and d.source == "synthetic":
            extras[f] = resample_to_daily(primary)
        else:
            extras[f] = load_panel(d, f, sub)
    bundle = DataBundle(primary, extras, None, d.source)
    bundle.universe = build_universe(primary, cfg.universe, d.source)
    return bundle
