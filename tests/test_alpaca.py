"""Alpaca adapters against a fake HTTP session (request shapes / parsing / safety rules)."""
import numpy as np
import pytest

from fortune.config.schema import ExecutionConfig, PaperConfig


class Resp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.text = payload, status, str(payload)

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, pages=None, account=None, positions=None):
        self.headers, self.calls, self.pages = {}, [], list(pages or [])
        self.account, self.positions, self.posted = account, positions or [], []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if url.endswith("/v2/stocks/bars"):
            return Resp(self.pages.pop(0))
        if url.endswith("/v2/account"):
            return Resp(self.account)
        if url.endswith("/v2/positions"):
            return Resp(self.positions)
        raise AssertionError(url)

    def post(self, url, json=None, timeout=None):
        self.posted.append(json)
        return Resp({"id": f"oid{len(self.posted)}"})

    def delete(self, url, timeout=None):
        self.calls.append(("DELETE", url))
        return Resp({})


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    monkeypatch.delenv("FORTUNE_ALLOW_LIVE", raising=False)


def test_fetch_bars_pagination_and_timestamps():
    from fortune.data.sources.remote import fetch_alpaca
    bar = lambda t, c: {"t": t, "o": c, "h": c, "l": c, "c": c, "v": 100, "n": 1, "vw": c}
    pages = [{"bars": {"AAA": [bar("2024-07-10T13:30:00Z", 10.0)]}, "next_page_token": "tok"},
             {"bars": {"AAA": [bar("2024-07-10T13:35:00Z", 11.0)], "BBB": [bar("2024-07-10T13:30:00Z", 5.0)]},
              "next_page_token": None}]
    sess = FakeSession(pages)
    df = fetch_alpaca(["AAA", "BBB"], "5m", "2024-07-10", "2024-07-11", session=sess)
    (u1, p1), (u2, p2) = sess.calls
    assert u1 == "https://data.alpaca.markets/v2/stocks/bars"
    assert p1["symbols"] == "AAA,BBB" and p1["timeframe"] == "5Min" and p1["limit"] == 10000
    assert p1["adjustment"] == "all" and p1["feed"] == "sip" and "page_token" not in p1
    assert p2["page_token"] == "tok"
    assert sess.headers["APCA-API-KEY-ID"] == "k" and sess.headers["APCA-API-SECRET-KEY"] == "s"
    assert df.height == 3
    # 13:30Z start + 5 minutes = bar end 13:35Z (09:35 New York)
    first = df.filter(df["symbol"] == "AAA").sort("ts")["ts"][0]
    assert first == np.datetime64("2024-07-10T13:35:00", "ns").astype(np.int64)


@pytest.mark.parametrize("t", ["2024-01-10T05:00:00Z", "2024-01-10T00:00:00Z", "2024-01-10T14:30:00Z"])
def test_daily_bar_stamped_at_session_close(t):
    from fortune.data.sources.remote import fetch_alpaca
    sess = FakeSession([{"bars": {"AAA": [{"t": t, "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]},
                         "next_page_token": None}])
    df = fetch_alpaca(["AAA"], "1d", "2024-01-01", session=sess)
    assert sess.calls[0][1]["timeframe"] == "1Day"
    assert df["ts"][0] == np.datetime64("2024-01-10T21:00:00", "ns").astype(np.int64)  # 16:00 EST


def test_broker_short_side_and_order_shapes(monkeypatch):
    from fortune.execution import alpaca as A
    sess = FakeSession(account={"equity": "100000", "cash": "50000"},
                       positions=[{"symbol": "AAA", "qty": "10", "side": "long"},
                                  {"symbol": "BBB", "qty": "5", "side": "short"}])
    import requests
    monkeypatch.setattr(requests, "Session", lambda: sess)
    b = A.AlpacaBroker(PaperConfig(broker="alpaca", order_type="limit", time_in_force="day", limit_offset_bps=10))
    assert b.base == "https://paper-api.alpaca.markets"
    acct = b.account()
    assert acct.positions == {"AAA": 10.0, "BBB": -5.0}
    ex = ExecutionConfig(fractional=True, allow_short=True)
    # AAA long 10 -> short (crosses zero: must be split), BBB short -> flat, CCC new long
    orders = b.submit_targets({"AAA": -0.01, "CCC": 0.02}, {"AAA": 100.0, "BBB": 50.0, "CCC": 33.0}, ex)
    posted = sess.posted
    aaa = [o for o in posted if o["symbol"] == "AAA"]
    assert [o["side"] for o in aaa] == ["sell", "sell"] and aaa[0]["qty"] == "10" and aaa[1]["qty"] == "10"
    assert all(o["type"] == "limit" and o["time_in_force"] == "day" for o in posted)
    assert [o for o in posted if o["symbol"] == "BBB"][0]["side"] == "buy"
    ccc = [o for o in posted if o["symbol"] == "CCC"][0]
    assert ccc["qty"] == "60"                       # 2000/33 = 60.6 -> truncated: no fractional limit orders
    assert float(ccc["limit_price"]) == pytest.approx(33.03, abs=0.01)
    assert all(isinstance(o["qty"], str) and len(o["client_order_id"]) <= 128 for o in posted)


def test_live_endpoint_needs_double_opt_in(monkeypatch):
    from fortune.execution import alpaca as A
    import requests
    monkeypatch.setattr(requests, "Session", lambda: FakeSession())
    assert A.AlpacaBroker(PaperConfig(allow_live=True)).base == "https://paper-api.alpaca.markets"
    monkeypatch.setenv("FORTUNE_ALLOW_LIVE", "1")
    assert A.AlpacaBroker(PaperConfig(allow_live=True)).base == "https://api.alpaca.markets"


def test_dry_run_sends_nothing(monkeypatch):
    from fortune.execution import alpaca as A
    from fortune.execution.broker import Order
    import requests
    sess = FakeSession()
    monkeypatch.setattr(requests, "Session", lambda: sess)
    ids = A.AlpacaBroker(PaperConfig(dry_run=True)).submit([Order("AAA", 3)])
    assert ids and sess.posted == []
