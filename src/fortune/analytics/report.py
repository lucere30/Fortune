"""Persist results: JSON / CSV / Parquet + a dependency-free HTML report with inline SVG charts."""
from __future__ import annotations

import html
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..config.loader import dump_config
from ..config.schema import Config
from .metrics import drawdown

CSS = """
:root{--bg:#fff;--fg:#1d2330;--muted:#6b7280;--line:#2563eb;--neg:#dc2626;--grid:#e5e7eb;--card:#f8fafc}
@media (prefers-color-scheme:dark){:root{--bg:#0f1115;--fg:#e5e7eb;--muted:#9ca3af;--line:#60a5fa;--neg:#f87171;--grid:#262b36;--card:#161a22}}
body{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;padding:24px;max-width:1100px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 8px}.muted{color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.kpi{background:var(--card);border-radius:8px;padding:10px 12px}.kpi b{display:block;font-size:17px;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:4px 8px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}svg{width:100%;height:auto;display:block}
.warn{background:#fef3c7;color:#78350f;padding:8px 12px;border-radius:8px;margin:12px 0}
"""

PCT = {"total_return", "cagr", "ann_vol", "max_drawdown", "hit_rate", "best_bar", "worst_bar", "ann_cost",
       "alpha_ann", "tracking_error"}


def _fmt(k: str, v: Any) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if not math.isfinite(v):
            return "—"
        if k in PCT:
            return f"{v * 100:.2f}%"
        if isinstance(v, int) or (float(v).is_integer() and abs(v) >= 1 and k not in ("sharpe", "sortino", "calmar")):
            return f"{int(v):,}"
        if abs(v) >= 1e5:
            return f"{v:,.0f}"
        return f"{v:.3f}"
    return html.escape(str(v))


def _line_svg(x: np.ndarray, series: list[tuple[np.ndarray, str]], height: int = 220, fill_neg: bool = False) -> str:
    W, H, pad = 1000, height, 36
    ys = np.concatenate([s[np.isfinite(s)] for s, _ in series]) if series else np.array([0.0])
    if ys.size == 0:
        return ""
    lo, hi = float(ys.min()), float(ys.max())
    if hi == lo:
        hi = lo + 1
    n = len(x)
    step = max(1, n // 1500)

    def pts(s):
        out = []
        for i in range(0, n, step):
            if np.isfinite(s[i]):
                px = pad + (W - 2 * pad) * i / max(n - 1, 1)
                py = H - pad - (H - 2 * pad) * (s[i] - lo) / (hi - lo)
                out.append(f"{px:.1f},{py:.1f}")
        return " ".join(out)

    grid = ""
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        py = H - pad - (H - 2 * pad) * k / 4
        grid += (f'<line x1="{pad}" x2="{W - pad}" y1="{py:.1f}" y2="{py:.1f}" stroke="var(--grid)"/>'
                 f'<text x="4" y="{py + 4:.1f}" font-size="11" fill="var(--muted)">{v:,.3g}</text>')
    dates = x.astype("datetime64[D]").astype(str)
    for k in range(5):
        i = int((n - 1) * k / 4)
        px = pad + (W - 2 * pad) * i / max(n - 1, 1)
        grid += f'<text x="{px:.1f}" y="{H - 10}" font-size="11" fill="var(--muted)" text-anchor="middle">{dates[i]}</text>'
    lines = "".join(f'<polyline fill="none" stroke="{c}" stroke-width="1.6" points="{pts(s)}"/>' for s, c in series)
    return f'<svg viewBox="0 0 {W} {H}" role="img">{grid}{lines}</svg>'


def _table(df: pl.DataFrame, max_rows: int = 50) -> str:
    cols = df.columns
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = ""
    for row in df.head(max_rows).iter_rows(named=True):
        body += "<tr>" + "".join(f"<td>{_fmt(c, row[c])}</td>" for c in cols) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>")


def run_dir(cfg: Config, kind: str) -> Path:
    name = cfg.report.name or f"{cfg.strategy.name}_{kind}_{time.strftime('%Y%m%d-%H%M%S')}"
    d = Path(cfg.report.out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _json(path: Path, obj: Any) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    path.write_text(json.dumps(obj, indent=2, default=default, allow_nan=True, ensure_ascii=False), encoding="utf-8")


def save_backtest(res, cfg: Config, out: Path | None = None) -> Path:
    out = out or run_dir(cfg, "backtest")
    (out / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
    _json(out / "metrics.json", {"metrics": res.metrics, "warnings": res.warnings, "meta": {
        k: v for k, v in res.meta.items() if k != "benchmark_returns"}})
    res.equity_frame().write_csv(out / "equity.csv")
    if cfg.report.save_trades and res.trades is not None:
        res.trades.write_parquet(out / "trades.parquet")
    if cfg.report.save_positions and res.positions is not None:
        np.save(out / "positions.npy", res.positions)
    if cfg.report.html:
        kpis = "".join(f'<div class="kpi"><span class="muted">{k}</span><b>{_fmt(k, res.metrics.get(k))}</b></div>'
                       for k in ["total_return", "cagr", "sharpe", "sortino", "max_drawdown", "calmar", "ann_vol",
                                 "avg_gross", "ann_turnover", "ann_cost", "n_trades"] if k in res.metrics)
        eq = res.equity / res.equity[0] if len(res.equity) else res.equity
        series = [(eq, "var(--line)")]
        bench = res.meta.get("benchmark_returns")
        if bench is not None:
            series.append((np.cumprod(1 + np.nan_to_num(bench)), "var(--muted)"))
        warn = "".join(f'<div class="warn">{html.escape(w)}</div>' for w in res.warnings)
        body = (f"<h1>{html.escape(cfg.strategy.name)} — backtest</h1>"
                f"<div class='muted'>{res.meta.get('freq')} · {len(res.index)} bars · {len(res.symbols)} symbols</div>{warn}"
                f"<h2>Key metrics</h2><div class='grid'>{kpis}</div>"
                f"<h2>Equity (normalised)</h2>{_line_svg(res.index.astype('datetime64[ns]'), series)}"
                f"<h2>Drawdown</h2>{_line_svg(res.index.astype('datetime64[ns]'), [(drawdown(res.equity), 'var(--neg)')], 160)}"
                f"<h2>Gross / net exposure</h2>{_line_svg(res.index.astype('datetime64[ns]'), [(res.gross, 'var(--line)'), (res.net, 'var(--muted)')], 160)}"
                f"<h2>All metrics</h2>{_table(pl.DataFrame({'metric': list(res.metrics), 'value': [float(v) for v in res.metrics.values()]}), 100)}"
                f"<h2>Parameters</h2><pre>{html.escape(dump_config(cfg))}</pre>")
        (out / "report.html").write_text(_page(f"{cfg.strategy.name} backtest", body), encoding="utf-8")
    return out


def _heatmap_svg(df: pl.DataFrame, x: str, y: str, z: str) -> str:
    piv = df.group_by([x, y]).agg(pl.col(z).mean()).sort([y, x])
    xs = sorted(piv[x].unique().to_list())
    ys = sorted(piv[y].unique().to_list())
    if len(xs) < 2 or len(ys) < 2 or len(xs) * len(ys) > 4000:
        return ""
    vals = {(r[x], r[y]): r[z] for r in piv.iter_rows(named=True)}
    finite = [v for v in vals.values() if v is not None and math.isfinite(v)]
    if not finite:
        return ""
    lo, hi = min(finite), max(finite)
    W, H, pad = 1000, 420, 60
    cw, ch = (W - pad - 10) / len(xs), (H - pad - 10) / len(ys)
    cells = ""
    for i, xv in enumerate(xs):
        for j, yv in enumerate(ys):
            v = vals.get((xv, yv))
            if v is None or not math.isfinite(v):
                continue
            t = (v - lo) / (hi - lo) if hi > lo else 0.5
            color = f"hsl({int(10 + 200 * t)},70%,{int(35 + 20 * t)}%)"
            cells += (f'<rect x="{pad + i * cw:.1f}" y="{10 + (len(ys) - 1 - j) * ch:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
                      f'fill="{color}"><title>{x}={xv}, {y}={yv}: {v:.3f}</title></rect>')
    labels = ""
    for i, xv in enumerate(xs):
        if len(xs) <= 25 or i % max(1, len(xs) // 12) == 0:
            labels += f'<text x="{pad + (i + .5) * cw:.1f}" y="{H - 30}" font-size="11" fill="var(--muted)" text-anchor="middle">{xv}</text>'
    for j, yv in enumerate(ys):
        if len(ys) <= 20 or j % max(1, len(ys) // 10) == 0:
            labels += f'<text x="{pad - 6}" y="{10 + (len(ys) - j - .4) * ch:.1f}" font-size="11" fill="var(--muted)" text-anchor="end">{yv}</text>'
    labels += f'<text x="{W / 2}" y="{H - 8}" font-size="12" fill="var(--fg)" text-anchor="middle">{html.escape(x)}</text>'
    labels += f'<text x="12" y="{H / 2}" font-size="12" fill="var(--fg)" transform="rotate(-90 12 {H / 2})" text-anchor="middle">{html.escape(y)}</text>'
    return (f'<svg viewBox="0 0 {W} {H}" role="img">{cells}{labels}</svg>'
            f"<div class='muted'>{html.escape(z)}: {lo:.3f} (red) → {hi:.3f} (blue)</div>")


def save_optimization(opt, cfg: Config, out: Path | None = None) -> Path:
    out = out or run_dir(cfg, "optimize")
    (out / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
    opt.table.write_csv(out / "trials.csv")
    _json(out / "best.json", {"best_params": opt.best_params, "best_metrics": opt.best_metrics,
                              "objective": opt.objective, "overfit": opt.overfit, "elapsed_s": opt.elapsed})
    if cfg.report.html:
        keys = list(cfg.optimize.space)
        top = opt.top(cfg.optimize.top_n_report)
        show = [c for c in ["trial", *keys, "sharpe", "cagr", "max_drawdown", "ann_turnover", "score", "robust_score"]
                if c in top.columns]
        heat = ""
        num = [k for k in keys if opt.table[k].dtype.is_numeric()]
        if len(num) >= 2:
            heat = "<h2>Parameter stability</h2>" + _heatmap_svg(opt.table.filter(pl.col("feasible")), num[0], num[1],
                                                                  opt.objective[0])
        of = opt.overfit
        ofh = ""
        if of:
            d = of.get("deflated_sharpe", {})
            p = of.get("pbo", {})
            ofh = (f"<h2>Overfitting diagnostics</h2><div class='grid'>"
                   f"<div class='kpi'><span class='muted'>Deflated Sharpe (prob.)</span><b>{_fmt('', d.get('dsr'))}</b></div>"
                   f"<div class='kpi'><span class='muted'>PSR vs 0</span><b>{_fmt('', d.get('psr_vs_zero'))}</b></div>"
                   f"<div class='kpi'><span class='muted'>PBO (CSCV)</span><b>{_fmt('', p.get('pbo'))}</b></div>"
                   f"<div class='kpi'><span class='muted'>OOS degradation slope</span><b>{_fmt('', p.get('degradation_slope'))}</b></div>"
                   f"<div class='kpi'><span class='muted'>trials</span><b>{d.get('n_trials', '—')}</b></div></div>"
                   "<p class='muted'>DSR close to 1 and PBO well below 0.5 suggest the best configuration is not just "
                   "the luckiest of many trials.</p>")
        body = (f"<h1>{html.escape(cfg.strategy.name)} — optimisation ({cfg.optimize.method})</h1>"
                f"<div class='muted'>{opt.table.height} trials · {opt.elapsed:.1f}s · objective {', '.join(opt.objective)}</div>"
                f"<h2>Best parameters</h2><pre>{html.escape(json.dumps(opt.best_params, indent=2))}</pre>"
                f"{ofh}{heat}<h2>Top trials</h2>{_table(top.select(show))}")
        (out / "report.html").write_text(_page("optimisation", body), encoding="utf-8")
    return out


def save_walkforward(wf, cfg: Config, out: Path | None = None) -> Path:
    out = out or run_dir(cfg, "walkforward")
    (out / "config.yaml").write_text(dump_config(cfg), encoding="utf-8")
    wf.table().write_csv(out / "folds.csv")
    pl.DataFrame({"ts": wf.oos_index.astype("datetime64[ns]"), "returns": wf.oos_returns}).write_csv(out / "oos_returns.csv")
    _json(out / "summary.json", {"oos_metrics": wf.oos_metrics, "summary": wf.summary})
    if cfg.report.html:
        eq = np.cumprod(1 + np.nan_to_num(wf.oos_returns))
        kpis = "".join(f'<div class="kpi"><span class="muted">{k}</span><b>{_fmt(k, v)}</b></div>'
                       for k, v in {**{k: wf.oos_metrics.get(k) for k in ("total_return", "cagr", "sharpe", "max_drawdown")},
                                    **{k: v for k, v in wf.summary.items() if not isinstance(v, dict)}}.items())
        body = (f"<h1>{html.escape(cfg.strategy.name)} — walk-forward</h1>"
                f"<h2>Out-of-sample summary</h2><div class='grid'>{kpis}</div>"
                f"<h2>Stitched OOS equity</h2>{_line_svg(wf.oos_index.astype('datetime64[ns]'), [(eq, 'var(--line)')])}"
                f"<h2>Folds</h2>{_table(wf.table())}")
        (out / "report.html").write_text(_page("walk-forward", body), encoding="utf-8")
    return out
