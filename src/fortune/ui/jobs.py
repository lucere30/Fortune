"""Background jobs for the web UI: backtest / optimise / walk-forward / factor / data download / paper.

Compute jobs run one at a time behind ``COMPUTE`` (numba's fork-safe 'workqueue' threading layer used
on Linux does not allow concurrent parallel kernels from several threads). A paper-trading session
runs in its own thread and takes the lock only while it processes a bar.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config.schema import Config

log = logging.getLogger(__name__)
COMPUTE = threading.Lock()

KIND_LABELS = {"backtest": "回测", "optimize": "参数优化", "walkforward": "滚动验证", "factor": "因子分析",
               "fetch": "数据下载", "paper": "模拟盘"}


def _clean(x: Any) -> Any:
    """JSON-safe: NaN/inf -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _series(index_ns: np.ndarray, cols: dict[str, np.ndarray], max_points: int = 1500) -> dict:
    n = len(index_ns)
    step = max(1, int(np.ceil(n / max_points)))
    sel = np.r_[np.arange(0, n, step), n - 1] if n else np.array([], dtype=int)
    sel = np.unique(sel)
    out = {"t": (np.asarray(index_ns)[sel] // 1_000_000).astype(np.int64).tolist()}
    for k, v in cols.items():
        out[k] = _clean(np.asarray(v, dtype=np.float64)[sel])
    return out


class Job:
    def __init__(self, kind: str, cfg: Config, tree: dict) -> None:
        self.id = uuid.uuid4().hex[:10]
        self.kind = kind
        self.cfg = cfg
        self.tree = tree
        self.state = "queued"
        self.created = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.progress = 0.0
        self.message = "排队中"
        self.log: deque[str] = deque(maxlen=300)
        self.result: dict | None = None
        self.error: str | None = None
        self.stop_event = threading.Event()
        self.runner = None

    def note(self, msg: str, progress: float | None = None) -> None:
        self.message = msg
        if progress is not None:
            self.progress = max(0.0, min(1.0, progress))
        self.log.append(time.strftime("%H:%M:%S ") + msg)

    def summary(self) -> dict:
        return {"id": self.id, "kind": self.kind, "kind_label": KIND_LABELS.get(self.kind, self.kind),
                "state": self.state, "progress": self.progress, "message": self.message,
                "strategy": self.cfg.strategy.name, "market": self.cfg.data.market,
                "created": self.created, "started": self.started, "finished": self.finished, "error": self.error}

    def detail(self) -> dict:
        d = self.summary()
        d["log"] = list(self.log)
        d["config"] = self.tree
        if self.kind == "paper" and self.runner is not None:
            d["result"] = _clean(self.runner.status())
        else:
            d["result"] = self.result
        return d


class JobManager:
    def __init__(self, max_jobs: int = 50, workdir: Path | None = None) -> None:
        self.workdir = Path(workdir) if workdir is not None else Path.cwd()
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.max_jobs = max_jobs
        self._bt_cache: OrderedDict[str, Any] = OrderedDict()
        self.lock = threading.Lock()

    # ------------------------------------------------------------------ API
    def submit(self, kind: str, cfg: Config, tree: dict) -> Job:
        if kind not in HANDLERS:
            raise ValueError(f"unknown job kind {kind}")
        job = Job(kind, cfg, tree)
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > self.max_jobs:
                old_id, old = next(iter(self.jobs.items()))
                if old.state in ("running", "queued"):
                    break
                self.jobs.pop(old_id)
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"job-{job.id}").start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        return [j.summary() for j in reversed(self.jobs.values())]

    def stop(self, job_id: str) -> bool:
        j = self.jobs.get(job_id)
        if j is None:
            return False
        j.stop_event.set()
        if j.state == "queued":
            j.state = "stopped"
        return True

    # ------------------------------------------------------------------ execution
    def backtester(self, cfg: Config):
        from ..engine import Backtester
        key = json.dumps(cfg.data.model_dump(), sort_keys=True, default=str) + json.dumps(
            cfg.universe.model_dump(), sort_keys=True, default=str)
        bt = self._bt_cache.get(key)
        if bt is None:
            bt = Backtester(cfg)
            self._bt_cache[key] = bt
            while len(self._bt_cache) > 2:
                self._bt_cache.popitem(last=False)
        else:
            self._bt_cache.move_to_end(key)
        return bt

    def _run(self, job: Job) -> None:
        handler = HANDLERS[job.kind]
        try:
            if job.kind == "paper":
                job.state, job.started = "running", time.time()
                handler(self, job)
            else:
                job.note("等待其他计算任务完成…")
                with COMPUTE:
                    if job.stop_event.is_set():
                        job.state = "stopped"
                        return
                    job.state, job.started = "running", time.time()
                    handler(self, job)
            if job.state == "running":
                job.state = "stopped" if job.stop_event.is_set() else "done"
                job.progress = 1.0 if job.state == "done" else job.progress
                job.note("完成" if job.state == "done" else "已停止")
        except Exception as e:  # report to the UI instead of killing the thread
            from ..optimize.search import Cancelled
            if isinstance(e, Cancelled):
                job.state = "stopped"
                job.note("已停止")
            else:
                job.state = "error"
                job.error = f"{type(e).__name__}: {e}"
                job.note("出错：" + job.error)
                log.error("job %s failed\n%s", job.id, traceback.format_exc())
        finally:
            job.finished = time.time()


# ============================================================================ handlers
def _backtest(mgr: JobManager, job: Job) -> None:
    from ..analytics.metrics import drawdown
    from ..analytics.report import save_backtest
    cfg = job.cfg
    job.note("加载数据", 0.1)
    bt = mgr.backtester(cfg)
    job.note(f"计算信号与回测（{bt.data.primary.T} 根K线 × {bt.data.primary.N} 个标的）", 0.3)
    t0 = time.perf_counter()
    res = bt.run(cfg)
    secs = time.perf_counter() - t0
    job.note(f"回测完成，用时 {secs:.2f} 秒；保存报告", 0.9)
    out = save_backtest(res, cfg)
    eq = res.equity / res.equity[0] if len(res.equity) else res.equity
    cols = {"equity": eq, "drawdown": drawdown(res.equity), "gross": res.gross, "net": res.net}
    bench = res.meta.get("benchmark_returns")
    if bench is not None:
        cols["benchmark"] = np.cumprod(1 + np.nan_to_num(bench))
    positions = []
    if res.positions is not None and len(res.positions):
        last = res.positions[-1]
        px = np.asarray(bt.data.primary.close[res.meta["rows"][1] - 1], dtype=np.float64)
        val = last * np.nan_to_num(px)
        nz = np.flatnonzero(last)
        order = nz[np.argsort(-np.abs(val[nz]))][:40]
        positions = [{"symbol": str(res.symbols[i]), "qty": float(last[i]), "price": float(px[i]),
                      "weight": float(val[i] / res.equity[-1])} for i in order]
    trades = []
    if res.trades is not None and res.trades.height:
        tail = res.trades.tail(60).reverse()
        trades = [{"ts": str(r["ts"])[:19], "symbol": r["symbol"], "qty": r["qty"], "price": r["price"],
                   "commission": r["commission"]} for r in tail.iter_rows(named=True)]
    job.result = _clean({"metrics": res.metrics, "warnings": res.warnings, "series": _series(res.index, cols),
                         "positions": positions, "trades": trades, "seconds": secs,
                         "bars": int(len(res.index)), "symbols": int(len(res.symbols)),
                         "report": _rel_report(out, mgr.workdir)})


def _optimize(mgr: JobManager, job: Job) -> None:
    from ..analytics.report import save_optimization
    from ..optimize import optimize
    cfg = job.cfg
    job.note("加载数据并预编译", 0.02)
    bt = mgr.backtester(cfg)
    best = {"v": None}

    def prog(i, n, t):
        sr = t.metrics.get("sharpe") if t.ok else None
        if sr is not None and np.isfinite(sr) and (best["v"] is None or sr > best["v"]):
            best["v"] = sr
        b = f"{best['v']:.3f}" if best["v"] is not None else "—"
        job.note(f"已完成 {i}/{n} 组参数，当前最佳夏普 {b}", i / max(n, 1))

    opt = optimize(cfg, bt, progress=prog, should_stop=job.stop_event.is_set)
    job.note("保存报告", 0.98)
    out = save_optimization(opt, cfg)
    keys = list(cfg.optimize.space)
    top = opt.top(30)
    show = [c for c in ["trial", *keys, "sharpe", "cagr", "max_drawdown", "calmar", "ann_turnover", "score",
                        "robust_score"] if c in top.columns]
    heat = None
    num = [k for k in keys if opt.table[k].dtype.is_numeric() and opt.table[k].n_unique() > 1]
    if len(num) >= 2:
        import polars as pl
        obj = opt.objective[0]
        t = opt.table.filter(pl.col("feasible")).group_by([num[0], num[1]]).agg(pl.col(obj).mean())
        xs = sorted(t[num[0]].unique().to_list())
        ys = sorted(t[num[1]].unique().to_list())
        if len(xs) * len(ys) <= 3000:
            grid = {(r[num[0]], r[num[1]]): r[obj] for r in t.iter_rows(named=True)}
            heat = {"x": num[0], "y": num[1], "z": obj, "xs": xs, "ys": ys,
                    "values": [[grid.get((x, y)) for x in xs] for y in ys]}
    job.result = _clean({"best_params": opt.best_params, "best_metrics": opt.best_metrics, "overfit": opt.overfit,
                         "columns": show, "top": [list(r) for r in top.select(show).iter_rows()],
                         "n_trials": opt.table.height, "elapsed": opt.elapsed, "heatmap": heat,
                         "n_failed": int((~opt.table["ok"]).sum()), "report": _rel_report(out, mgr.workdir)})


def _walkforward(mgr: JobManager, job: Job) -> None:
    from ..analytics.report import save_walkforward
    from ..optimize import walk_forward
    cfg = job.cfg
    job.note("加载数据", 0.02)
    bt = mgr.backtester(cfg)

    def prog(k, n, f):
        job.note(f"第 {k}/{n} 折：样本内夏普 {f.is_metrics.get('sharpe', float('nan')):.2f} → "
                 f"样本外夏普 {f.oos_metrics.get('sharpe', float('nan')):.2f}", k / max(n, 1))

    wf = walk_forward(cfg, bt, progress=prog, should_stop=job.stop_event.is_set)
    out = save_walkforward(wf, cfg)
    eq = np.cumprod(1 + np.nan_to_num(wf.oos_returns))
    from ..analytics.metrics import drawdown
    tbl = wf.table()
    job.result = _clean({"oos_metrics": wf.oos_metrics, "summary": wf.summary,
                         "series": _series(wf.oos_index, {"equity": eq, "drawdown": drawdown(eq)}),
                         "columns": tbl.columns, "folds": [list(r) for r in tbl.iter_rows()],
                         "report": _rel_report(out, mgr.workdir)})


def _factor(mgr: JobManager, job: Job) -> None:
    from ..analytics.factor import factor_report
    from ..data.panel import panel_bars_per_year
    from ..strategy import make_strategy
    cfg = job.cfg
    job.note("加载数据", 0.1)
    bt = mgr.backtester(cfg)
    strat = make_strategy(cfg.strategy.name, cfg.strategy.params)
    job.note("计算信号", 0.4)
    from ..data.bundle import DataBundle
    uni = bt._universe(cfg)
    raw = strat.generate(DataBundle(bt.data.primary, bt.data.extras, uni, bt.data.source))
    job.note("计算 IC 与分层收益", 0.7)
    hz = tuple(job.tree.get("_horizons", (1, 5, 21)))
    rep = factor_report(raw, bt.data.primary.close, hz, int(job.tree.get("_quantiles", 5)),
                        panel_bars_per_year(bt.data.primary))
    job.result = _clean({"report": rep, "output": strat.output})


def _fetch(mgr: JobManager, job: Job) -> None:
    from ..data.fetch import fetch_to_store
    job.note("开始下载", 0.01)
    counter = {"n": 0}

    def prog(msg: str) -> None:
        counter["n"] += 1
        frac = None
        try:
            a, b = msg.split(":")[1].split()[0].split("/")
            frac = int(a) / max(int(b), 1)
        except Exception:
            pass
        job.note(msg, frac)

    rows = fetch_to_store(job.cfg, progress=prog, should_stop=job.stop_event.is_set)
    mgr._bt_cache.clear()  # stored data changed
    job.result = _clean({"rows": rows})


def _paper(mgr: JobManager, job: Job) -> None:
    from ..live import make_runner
    cfg = job.cfg
    job.note("准备模拟盘（加载历史数据）")
    with COMPUTE:
        runner = make_runner(cfg, stop=job.stop_event)
    step = runner.step

    def locked_step(ev):
        with COMPUTE:
            step(ev)
    runner.step = locked_step
    job.runner = runner
    job.note("运行中" + ("（回放）" if cfg.paper.feed == "replay" else f"（实时轮询 {cfg.paper.feed}）"))
    try:
        with COMPUTE:
            hist, _ = runner.feed.history()
        runner.feed.history = lambda: (hist, 0)
        runner.run()
    finally:
        runner.close()
    job.note(f"模拟盘结束：处理 {runner.bars} 根K线", 1.0)


def _rel_report(out: Path, workdir: Path) -> str:
    out = Path(out).resolve()
    try:
        return "/files/" + out.relative_to(Path(workdir).resolve()).as_posix() + "/report.html"
    except ValueError:
        return ""


HANDLERS: dict[str, Callable[[JobManager, Job], None]] = {
    "backtest": _backtest, "optimize": _optimize, "walkforward": _walkforward, "factor": _factor,
    "fetch": _fetch, "paper": _paper,
}
