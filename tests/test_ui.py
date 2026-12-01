"""Web UI server: access control, presets, job round trip, config save."""
import json
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from fortune.ui.server import App, ThreadingHTTPServer, make_handler

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    wd = tmp_path_factory.mktemp("wd")
    shutil.copytree(ROOT / "configs", wd / "configs")
    app = App(wd)
    app.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=app.httpd.serve_forever, daemon=True).start()
    yield app, f"http://127.0.0.1:{app.httpd.server_address[1]}"
    app.httpd.shutdown()


def call(base, path, token=None, body=None, host=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Fortune-Token"] = token
    if host:
        headers["Host"] = host
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_access_control(server):
    app, base = server
    assert call(base, "/")[0] == 200
    assert call(base, "/api/meta")[0] == 401                          # no token
    assert call(base, "/api/meta", token="wrong")[0] == 401
    assert call(base, "/", host="evil.example")[0] == 403              # DNS-rebinding guard
    status, html = call(base, "/")
    assert app.token.encode() in html


def test_meta_and_presets(server):
    app, base = server
    _, m = call(base, "/api/meta", app.token)
    meta = json.loads(m)
    assert "multi_factor" in meta["strategies"] and "momentum" in meta["features"]
    _, p = call(base, "/api/presets", app.token)
    ids = [x["id"] for x in json.loads(p)]
    assert "cn_multi_factor.yaml" in ids and "base.yaml" not in ids
    _, c = call(base, "/api/preset?id=cn_multi_factor.yaml", app.token)
    assert json.loads(c)["config"]["data"]["market"] == "cn"
    assert call(base, "/api/preset?id=../pyproject.toml", app.token)[0] == 500   # no path escape


def test_backtest_job_round_trip(server, tmp_path):
    app, base = server
    _, c = call(base, "/api/preset?id=cn_multi_factor.yaml", app.token)
    cfg = json.loads(c)["config"]
    cfg["data"]["synthetic"].update({"n_assets": 30, "n_bars": 300})
    cfg["data"]["cache_dir"] = str(tmp_path / "cache")
    cfg["report"]["out_dir"] = str(app.workdir / "runs")
    bad = json.loads(json.dumps(cfg))
    bad["execution"]["slippage_bps"] = -1
    status, r = call(base, "/api/jobs", app.token, {"kind": "backtest", "config": bad})
    assert status == 400 and json.loads(r)["errors"]
    status, r = call(base, "/api/jobs", app.token, {"kind": "backtest", "config": cfg})
    job_id = json.loads(r)["id"]
    for _ in range(300):
        _, d = call(base, f"/api/jobs/{job_id}", app.token)
        d = json.loads(d)
        if d["state"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert d["state"] == "done", d.get("error")
    res = d["result"]
    assert res["metrics"]["n_bars"] == 300 and len(res["series"]["t"]) > 10
    assert res["report"].startswith("/files/runs/")
    assert call(base, res["report"])[0] == 200                       # report is served
    assert call(base, "/files/../pyproject.toml")[0] == 404           # but nothing outside runs/


def test_save_config_sanitises_name(server):
    app, base = server
    _, c = call(base, "/api/preset?id=ma_cross.yaml", app.token)
    cfg = json.loads(c)["config"]
    status, r = call(base, "/api/save", app.token, {"name": "../../我的 策略!", "config": cfg})
    rid = json.loads(r)["id"]
    assert status == 200 and rid.startswith("user/") and ".." not in rid
    assert (app.workdir / "configs" / rid).exists()
