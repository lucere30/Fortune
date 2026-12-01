"""Command-line interface.

    fortune backtest    -c configs/ma_cross.yaml strategy.params.fast=10 execution.slippage_bps=3
    fortune optimize    -c configs/ma_cross.yaml optimize.n_jobs=8
    fortune walkforward -c configs/ma_cross.yaml
    fortune factor      -c configs/multi_factor.yaml
    fortune paper       -c configs/ma_cross.yaml paper.broker=sim paper.feed=replay
    fortune data fetch  -c configs/ma_cross.yaml
    fortune strategies [name]
    fortune config      -c configs/ma_cross.yaml   # fully resolved config with all defaults

Any ``path.to.key=value`` after the options overrides the YAML (values parsed as YAML).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import numpy as np


def _cfg(args):
    from .config import load_config
    return load_config(args.config, args.overrides)


def cmd_backtest(args) -> int:
    from .analytics.report import save_backtest
    from .engine import Backtester
    cfg = _cfg(args)
    t0 = time.perf_counter()
    bt = Backtester(cfg)
    t1 = time.perf_counter()
    res = bt.run()
    t2 = time.perf_counter()
    print(f"data {t1 - t0:.2f}s  backtest {t2 - t1:.2f}s  ({bt.data.primary.T} bars x {bt.data.primary.N} symbols)")
    print(res.summary())
    for w in res.warnings:
        print("WARNING:", w)
    if not args.no_save:
        print("saved ->", save_backtest(res, cfg))
    return 0


def cmd_optimize(args) -> int:
    from .analytics.report import save_optimization
    from .engine import Backtester
    from .optimize import optimize
    cfg = _cfg(args)
    bt = Backtester(cfg)
    last = [0.0]

    def prog(i, n, t):
        now = time.perf_counter()
        if now - last[0] > 2 or i == n:
            last[0] = now
            sr = t.metrics.get("sharpe", float("nan")) if t.ok else float("nan")
            print(f"\r  {i}/{n} trials  last sharpe={sr:.3f}", end="", flush=True)

    opt = optimize(cfg, bt, progress=prog)
    print(f"\n{opt.table.height} trials in {opt.elapsed:.1f}s")
    print("best params:", json.dumps(opt.best_params))
    print("best metrics:", {k: round(v, 4) for k, v in opt.best_metrics.items()
                            if k in ("sharpe", "cagr", "max_drawdown", "ann_turnover")})
    if opt.overfit:
        d, p = opt.overfit.get("deflated_sharpe", {}), opt.overfit.get("pbo", {})
        print(f"deflated sharpe prob={d.get('dsr', float('nan')):.3f}  PBO={p.get('pbo', float('nan')):.3f}")
    print(opt.top(10))
    if not args.no_save:
        print("saved ->", save_optimization(opt, cfg))
    return 0


def cmd_walkforward(args) -> int:
    from .analytics.report import save_walkforward
    from .optimize import walk_forward
    cfg = _cfg(args)

    def prog(k, n, f):
        print(f"  fold {k}/{n}: IS sharpe {f.is_metrics.get('sharpe', np.nan):.2f} -> "
              f"OOS sharpe {f.oos_metrics.get('sharpe', np.nan):.2f}  {f.best_params}")

    wf = walk_forward(cfg, progress=prog)
    print("OOS:", {k: round(v, 4) for k, v in wf.oos_metrics.items() if k in ("sharpe", "cagr", "max_drawdown")})
    print("summary:", json.dumps(wf.summary, default=float))
    if not args.no_save:
        print("saved ->", save_walkforward(wf, cfg))
    return 0


def cmd_factor(args) -> int:
    from .analytics.factor import factor_report
    from .data.panel import bars_per_year
    from .engine import Backtester
    cfg = _cfg(args)
    bt = Backtester(cfg)
    from .strategy import make_strategy
    strat = make_strategy(cfg.strategy.name, cfg.strategy.params)
    raw = strat.generate(bt.data)
    hz = tuple(int(x) for x in args.horizons.split(","))
    rep = factor_report(raw, bt.data.primary.close, hz, args.quantiles, bars_per_year(bt.data.freq, cfg.data.market))
    print(json.dumps(rep, indent=2, default=float))
    return 0


def cmd_paper(args) -> int:
    from .live import make_runner
    cfg = _cfg(args)
    runner = make_runner(cfg)
    try:
        eq = runner.run(args.max_bars)
    finally:
        runner.close()
    if eq:
        print(f"bars processed: {len(eq)}  final equity: {eq[-1][1]:,.2f}  log: {cfg.paper.state_dir}/events.jsonl")
    return 0


def cmd_data(args) -> int:
    from .data.bundle import _store_root
    from .data.fetch import fetch_to_store, write_cn_symbols
    from .data.store import ParquetStore
    if args.action == "cn-symbols":
        sp, mp = write_cn_symbols(args.out, include_delisted=not args.no_delisted)
        print(f"wrote {sp} and {mp}")
        print("use: data.symbols_file=" + str(sp).replace("\\", "/") + " universe.membership_file=" + str(mp).replace("\\", "/"))
        return 0
    if args.config is None:
        print("-c/--config is required for data fetch / info")
        return 2
    cfg = _cfg(args)
    d = cfg.data
    if args.action == "fetch":
        try:
            fetch_to_store(cfg)
        except ValueError as e:
            print(e)
            return 2
    else:
        store = ParquetStore(_store_root(d))
        for f in [d.freq, *d.extra_freqs]:
            print(f, len(store.symbols(f)), "symbols in", _store_root(d) / f)
    return 0


def cmd_strategies(args) -> int:
    from .strategy.base import REGISTRY, get_strategy_class
    get_strategy_class("ma_cross")  # populate registry
    names = [args.name] if args.name else sorted(REGISTRY)
    for n in names:
        cls = get_strategy_class(n)
        print(f"\n{n}  [{cls.output}]  {cls.description}")
        for fname, f in cls.Params.model_fields.items():
            default = f.default if f.default_factory is None else f.default_factory()
            if hasattr(default, "model_dump"):
                default = default.model_dump()
            if isinstance(default, list):
                default = [d.model_dump() if hasattr(d, "model_dump") else d for d in default]
            desc = f"  # {f.description}" if f.description else ""
            print(f"    {fname}: {json.dumps(default, default=str)}{desc}")
    return 0


def cmd_config(args) -> int:
    from .config import dump_config
    print(dump_config(_cfg(args)))
    return 0


def cmd_ui(args) -> int:
    from .ui import serve
    serve(args.workdir, port=args.port, open_browser=not args.no_browser)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fortune", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_cfg(p):
        p.add_argument("-c", "--config", required=True)
        p.add_argument("overrides", nargs="*", help="path.to.key=value")
        p.add_argument("--no-save", action="store_true")
        return p

    with_cfg(sub.add_parser("backtest")).set_defaults(fn=cmd_backtest)
    with_cfg(sub.add_parser("optimize")).set_defaults(fn=cmd_optimize)
    with_cfg(sub.add_parser("walkforward")).set_defaults(fn=cmd_walkforward)
    p = with_cfg(sub.add_parser("factor"))
    p.add_argument("--horizons", default="1,5,21")
    p.add_argument("--quantiles", type=int, default=5)
    p.set_defaults(fn=cmd_factor)
    p = with_cfg(sub.add_parser("paper"))
    p.add_argument("--max-bars", type=int, default=None)
    p.set_defaults(fn=cmd_paper)
    p = sub.add_parser("data", help="fetch | info | cn-symbols")
    p.add_argument("action", choices=["fetch", "info", "cn-symbols"])
    p.add_argument("-c", "--config", default=None)
    p.add_argument("overrides", nargs="*")
    p.add_argument("--out", default="data/cn", help="cn-symbols: output folder")
    p.add_argument("--no-delisted", action="store_true", help="cn-symbols: skip delisted stocks")
    p.set_defaults(fn=cmd_data)
    p = sub.add_parser("ui", help="open the Chinese web interface in the browser")
    p.add_argument("--workdir", default=".", help="folder holding configs/, data/, cache/, runs/")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_ui)
    p = sub.add_parser("strategies")
    p.add_argument("name", nargs="?")
    p.set_defaults(fn=cmd_strategies)
    p = sub.add_parser("config")
    p.add_argument("-c", "--config", required=True)
    p.add_argument("overrides", nargs="*")
    p.set_defaults(fn=cmd_config)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
