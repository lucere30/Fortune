"""Entry point of the packaged desktop app (Fortune.exe).

Double-click: starts the local web UI and opens the browser. Configs, downloaded data, caches and
reports live in the folder that contains the program, so the app is fully portable.

    Fortune.exe                 start the UI
    Fortune.exe --no-browser    start without opening a browser
    Fortune.exe --port 9000     use another port
    Fortune.exe --selftest      run a quick end-to-end check and exit (used by CI)
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path


def app_dir() -> Path:
    return Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()


def selftest(base: Path) -> int:
    import json
    import tempfile
    import threading
    import urllib.request

    from fortune.config import config_with, load_config
    from fortune.engine import Backtester
    from fortune.optimize import optimize

    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix="fortune_selftest_"))
    os.chdir(work)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'OK ' if cond else 'FAIL'}] {name} {extra}", flush=True)

    for market in ("us", "cn"):
        cfg = load_config(tree={"data": {"market": market, "cache_dir": str(work / "cache"),
                                         "synthetic": {"n_assets": 40, "n_bars": 400}},
                                "strategy": {"name": "multi_factor", "params": {"factors": [
                                    {"name": "momentum", "params": {"lookback": 60, "skip": 5}}]}},
                                "portfolio": {"scheme": "top_k", "long_k": 5, "rebalance": "W"},
                                "report": {"out_dir": str(work / "runs")}})
        bt = Backtester(cfg)
        r = bt.run(cfg)
        check(f"backtest {market}", r.metrics["n_bars"] > 300 and r.trades.height > 0,
              f"sharpe={r.metrics['sharpe']:.3f} trades={r.trades.height}")
        oc = config_with(cfg, {"optimize": {"method": "grid", "n_jobs": 2, "pbo_splits": 4, "space": {
            "portfolio.long_k": {"type": "int", "low": 3, "high": 9, "step": 3}}}})
        opt = optimize(oc, bt)
        check(f"parallel optimisation {market}", opt.table.height == 3 and opt.table["ok"].all(),
              f"best={opt.best_params}")

    from fortune.ui.server import App, ThreadingHTTPServer, ensure_workdir, make_handler
    ensure_workdir(work)
    app = App(work)
    app.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=app.httpd.serve_forever, daemon=True).start()
    port = app.httpd.server_address[1]
    html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
    check("ui page", "Fortune" in html and app.token in html)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/presets", headers={"X-Fortune-Token": app.token})
    presets = json.loads(urllib.request.urlopen(req).read())
    check("ui presets", len(presets) > 0, f"{len(presets)} presets")
    app.httpd.shutdown()
    print(f"SELFTEST {'PASSED' if ok else 'FAILED'} in {time.time() - t0:.1f}s", flush=True)
    return 0 if ok else 1


def main() -> int:
    multiprocessing.freeze_support()
    base = app_dir()
    # numba's compiled-kernel cache must live somewhere writable and persistent
    os.environ.setdefault("NUMBA_CACHE_DIR", str(base / ".numba_cache"))
    args = sys.argv[1:]
    if "--selftest" in args:
        return selftest(base)
    port = 8765
    if "--port" in args:
        port = int(args[args.index("--port") + 1])
    from fortune.ui import serve
    try:
        serve(base, port=port, open_browser="--no-browser" not in args)
    except Exception:
        traceback.print_exc()
        input("出错了，按回车键退出…")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
