"""Local web UI server (standard library only).

* Binds to 127.0.0.1. Every API call must carry the per-session token that is embedded in the page
  (``X-Fortune-Token``), and the Host header must be localhost: other websites open in the same
  browser can therefore not drive the API (no CSRF / DNS-rebinding).
* Relative paths in configs (data/, cache/, runs/, configs/) resolve against the work directory.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml
from pydantic import ValidationError

from ..config.loader import _load_yaml_tree, dump_config
from ..config.schema import Config
from .jobs import JobManager, _clean

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"

PRESET_LABELS = {
    "ma_cross": "美股 · 均线趋势（合成数据）",
    "donchian": "美股 · 通道突破（合成数据）",
    "multi_factor": "美股 · 多因子选股（合成数据）",
    "pairs": "美股 · 配对套利（合成数据）",
    "ml_signal": "美股 · 机器学习信号（合成数据）",
    "mixed_intraday": "美股 · 日线选股 + 5分钟择时（合成数据）",
    "us_daily_yfinance": "美股 · 多因子（yfinance 真实日线）",
    "alpaca_paper": "美股 · Alpaca 模拟盘",
    "cn_multi_factor": "A股 · 多因子选股（合成数据）",
    "cn_akshare_daily": "A股 · 多因子（akshare 真实日线）",
}


# ---------------------------------------------------------------------------- helpers
def preset_dirs(workdir: Path) -> list[Path]:
    return [workdir / "configs", workdir / "configs" / "user"]


def list_presets(workdir: Path) -> list[dict]:
    out = []
    for d in preset_dirs(workdir):
        if not d.exists():
            continue
        for f in sorted(d.glob("*.yaml")):
            if f.stem == "base":
                continue
            rel = f.relative_to(workdir / "configs").as_posix()
            out.append({"id": rel, "label": PRESET_LABELS.get(f.stem, ("我的配置 · " if "user/" in rel else "") + f.stem)})
    return out


def meta() -> dict:
    from ..strategy.base import REGISTRY, get_strategy_class
    get_strategy_class("ma_cross")
    strategies = {}
    for name in sorted(REGISTRY):
        if name.startswith("_"):
            continue
        cls = REGISTRY[name]
        strategies[name] = {"description": cls.description, "output": cls.output,
                            "schema": cls.Params.model_json_schema(),
                            "defaults": json.loads(cls.Params().model_dump_json())}
    defaults = json.loads(Config(strategy={"name": "ma_cross"}).model_dump_json())
    from ..features.library import FEATURES
    return {"version": _version(), "schema": Config.model_json_schema(), "defaults": defaults,
            "strategies": strategies, "features": sorted(FEATURES),
            "platform": sys.platform, "cpus": os.cpu_count(),
            "alpaca_keys": bool((os.environ.get("ALPACA_API_KEY_ID") or os.environ.get("APCA_API_KEY_ID"))
                                and (os.environ.get("ALPACA_API_SECRET_KEY") or os.environ.get("APCA_API_SECRET_KEY")))}


def _version() -> str:
    from .. import __version__
    return __version__


def validate(tree: dict) -> tuple[Config | None, list[dict]]:
    try:
        return Config.model_validate(tree), []
    except ValidationError as e:
        return None, [{"loc": ".".join(str(x) for x in err["loc"]), "msg": err["msg"]} for err in e.errors()]


# ---------------------------------------------------------------------------- HTTP
class App:
    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.token = secrets.token_urlsafe(24)
        self.jobs = JobManager(workdir=workdir)
        self.httpd: ThreadingHTTPServer | None = None


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Fortune"

        def log_message(self, fmt, *args):  # quiet default logging
            log.debug("%s - %s", self.address_string(), fmt % args)

        # ---------------------------------------------------------- plumbing
        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(_clean(obj), ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def _authorized(self) -> bool:
            return self._host_ok() and secrets.compare_digest(self.headers.get("X-Fortune-Token", ""), app.token)

        # ---------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._send(403, b"forbidden host", "text/plain")
            url = urlparse(self.path)
            path = url.path
            if path in ("/", "/index.html"):
                html = (STATIC / "index.html").read_text(encoding="utf-8").replace("__FORTUNE_TOKEN__", app.token)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8",
                                  {"Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                                              "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                                              "frame-src 'self'"})
            if path.startswith("/files/"):
                return self._file(path[len("/files/"):])
            if not path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            if not self._authorized():
                return self._json({"error": "unauthorized"}, 401)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if path == "/api/meta":
                    return self._json(meta())
                if path == "/api/presets":
                    return self._json(list_presets(app.workdir))
                if path == "/api/preset":
                    return self._json(self._preset(q.get("id", "")))
                if path == "/api/jobs":
                    return self._json(app.jobs.list())
                m = re.fullmatch(r"/api/jobs/([0-9a-f]+)", path)
                if m:
                    j = app.jobs.get(m.group(1))
                    return self._json(j.detail()) if j else self._json({"error": "no such job"}, 404)
                if path == "/api/store":
                    return self._json(self._store_info())
            except Exception as e:
                log.exception("GET %s", path)
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            return self._json({"error": "not found"}, 404)

        def _preset(self, pid: str) -> dict:
            base = (app.workdir / "configs").resolve()
            f = (base / pid).resolve()
            if base not in f.parents or f.suffix != ".yaml" or not f.exists():
                raise FileNotFoundError(pid)
            tree = _load_yaml_tree(f)
            cfg, errs = validate(tree)
            if cfg is None:
                return {"config": tree, "errors": errs}
            return {"config": json.loads(cfg.model_dump_json()), "errors": []}

        def _store_info(self) -> dict:
            from ..data.store import ParquetStore
            out = {}
            root = app.workdir / "data"
            for src in ("yfinance", "alpaca", "akshare", "baostock"):
                d = root / src
                if d.exists():
                    st = ParquetStore(d)
                    out[src] = {p.name: len(st.symbols(p.name)) for p in d.iterdir() if p.is_dir()}
            return out

        def _file(self, rel: str) -> None:
            base = app.workdir.resolve()
            f = (base / rel).resolve()
            allowed = [(base / "runs").resolve()]
            if not any(a == f or a in f.parents for a in allowed) or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if ctype.startswith("text/"):
                ctype += "; charset=utf-8"
            self._send(200, f.read_bytes(), ctype)

        # ---------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return self._json({"error": "unauthorized"}, 401)
            path = urlparse(self.path).path
            try:
                body = self._body()
                if path == "/api/validate":
                    cfg, errs = validate(body.get("config", {}))
                    return self._json({"ok": cfg is not None, "errors": errs,
                                       "yaml": dump_config(cfg) if cfg is not None else None})
                if path == "/api/jobs":
                    kind = body.get("kind")
                    tree = body.get("config", {})
                    cfg, errs = validate(tree)
                    if cfg is None:
                        return self._json({"ok": False, "errors": errs}, 400)
                    if kind == "paper":
                        running = [j for j in app.jobs.jobs.values() if j.kind == "paper" and j.state == "running"]
                        if running:
                            return self._json({"ok": False, "errors": [{"loc": "paper",
                                                                        "msg": "已有模拟盘在运行，请先停止"}]}, 409)
                    extra = {k: v for k, v in body.items() if k.startswith("_")}
                    job = app.jobs.submit(kind, cfg, {**tree, **extra})
                    return self._json({"ok": True, "id": job.id})
                m = re.fullmatch(r"/api/jobs/([0-9a-f]+)/stop", path)
                if m:
                    return self._json({"ok": app.jobs.stop(m.group(1))})
                if path == "/api/save":
                    name = re.sub(r"[^\w\-]+", "_", str(body.get("name", "")).strip())[:60]
                    if not name:
                        return self._json({"ok": False, "errors": [{"loc": "name", "msg": "请输入名称"}]}, 400)
                    cfg, errs = validate(body.get("config", {}))
                    if cfg is None:
                        return self._json({"ok": False, "errors": errs}, 400)
                    d = app.workdir / "configs" / "user"
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{name}.yaml").write_text(dump_config(cfg), encoding="utf-8")
                    return self._json({"ok": True, "id": f"user/{name}.yaml"})
                if path == "/api/import":
                    tree = yaml.safe_load(body.get("yaml", "")) or {}
                    tree.pop("base", None)
                    cfg, errs = validate(tree)
                    return self._json({"ok": cfg is not None, "errors": errs,
                                       "config": json.loads(cfg.model_dump_json()) if cfg else tree})
                if path == "/api/secrets":
                    # kept in this process only (never written to disk, never returned)
                    kid, sec = body.get("alpaca_key_id", "").strip(), body.get("alpaca_secret_key", "").strip()
                    if kid and sec:
                        os.environ["ALPACA_API_KEY_ID"], os.environ["ALPACA_API_SECRET_KEY"] = kid, sec
                    return self._json({"ok": bool(kid and sec)})
                if path == "/api/shutdown":
                    for j in app.jobs.jobs.values():
                        j.stop_event.set()
                    threading.Thread(target=app.httpd.shutdown, daemon=True).start()
                    return self._json({"ok": True})
            except Exception as e:
                log.exception("POST %s", path)
                return self._json({"ok": False, "errors": [{"loc": "", "msg": f"{type(e).__name__}: {e}"}]}, 500)
            return self._json({"error": "not found"}, 404)

    return Handler


def ensure_workdir(workdir: Path) -> None:
    """First run of a packaged app: copy the bundled example configs next to the program."""
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / "configs"
    if target.exists():
        return
    for cand in (Path(getattr(sys, "_MEIPASS", "")) / "configs", Path(__file__).resolve().parents[3] / "configs"):
        if cand.exists() and cand.resolve() != target.resolve():
            shutil.copytree(cand, target)
            return


def serve(workdir: str | Path = ".", host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    wd = Path(workdir).resolve()
    ensure_workdir(wd)
    os.chdir(wd)
    app = App(wd)
    for p in [port, *range(port + 1, port + 20)]:
        try:
            app.httpd = ThreadingHTTPServer((host, p), make_handler(app))
            break
        except OSError:
            continue
    if app.httpd is None:
        raise OSError(f"no free port in {port}..{port + 19}")
    url = f"http://127.0.0.1:{app.httpd.server_address[1]}/"
    print(f"Fortune 量化平台已启动：{url}")
    print(f"工作目录：{wd}")
    print("关闭此窗口或在网页中点击「退出」即可结束程序。")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        app.httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.httpd.server_close()
