"""The real Alpaca adapter and the real alpaca-py library, run offline against a stand-in for Alpaca's web service."""

import http.server
import threading
import uuid

import pandas as pd
import pytest
import requests

from autotrader import net
from autotrader.declarations import load_declarations
from autotrader.live import alpaca_broker
from autotrader.live.alerts import Heartbeat
from autotrader.live.alpaca_broker import AlpacaBroker
from autotrader.live.broker import DuplicateClientOrderId, OrderRefused, OrderRequest, OrderUnanswered
from autotrader.live.executor import run_send
from autotrader.live.planner import Plan
from autotrader.live.secrets import Keys
from autotrader.live.state import StateStore
from tests.alpaca_stub import Resp, Stub, refusal

NY = "America/New_York"
HOLIDAYS = ("2026-12-25", "2027-01-01")
SESSIONS = pd.DatetimeIndex([d for d in pd.bdate_range("2026-12-01", "2027-01-31") if str(d.date()) not in HOLIDAYS])
NAMES = [f"N{i:02d}" for i in range(25)]
PRICES = {n: 50.0 + i for i, n in enumerate(NAMES)}


class Monitor(Heartbeat):
    def __init__(self):
        super().__init__("https://monitor.example/x")
        self.pings = []

    def _get(self, url, body=""):
        self.pings.append(("fail" if url.endswith("/fail") else "ok", body))


@pytest.fixture
def decl():
    return load_declarations()


@pytest.fixture
def world(tmp_path, monkeypatch, decl):
    monkeypatch.setattr(alpaca_broker.time, "sleep", lambda s: None)

    class World:
        def start(self, **kw):
            kw.setdefault("cash", 5000.0)
            self.stub = Stub("2026-12-24 10:00", dict(PRICES), sessions=SESSIONS, early=["2026-12-24"], **kw).install(monkeypatch)
            self.broker = AlpacaBroker(Keys("PKTESTONLY", "not-a-real-secret"), decl.live.paper_base_url)
            self.store = StateStore(tmp_path / "s.sqlite")
            self.phone = Monitor()
            return self

        def morning(self, day, targets, ref=None):
            self.stub.now = pd.Timestamp(f"{day} 10:00", tz=NY)
            prev = SESSIONS[SESSIONS < day][-1]
            self.store.save_plan(Plan(pd.Timestamp(day), "2", targets, True, "", prev, ref or dict(PRICES), ready=True))

            def wait(s):
                self.stub.now = self.stub.now + pd.Timedelta(seconds=s)
            return run_send(self.broker, self.store, decl, tmp_path / "STOP", self.phone, "paper-run", dry_run=False, sleep=wait)
    return World()


# ---------------------------------------------------------------- whole mornings

def test_first_two_weeks_through_the_real_adapter(world, tmp_path):
    w = world.start(fill_after=3)  # accepted first, filled a little later, as Alpaca does
    assert w.morning("2026-12-24", []).outcome == "sent"
    assert w.morning("2026-12-28", NAMES).outcome == "sent" and len(w.stub.pos) == 15  # the 60% daily limit
    assert w.morning("2026-12-29", NAMES).reasons == [] and set(w.stub.pos) == set(NAMES)
    assert w.morning("2026-12-30", NAMES[5:]).outcome == "sent" and set(w.stub.pos) == set(NAMES[5:])
    orders = list(w.stub.orders.values())
    buys = [o for o in orders if o["side"] == "buy"]
    assert len(buys) == 25 and len(orders) == 30 and {o["tif"] for o in orders} == {"day"}
    assert all(19 < float(o["notional"]) <= 201 and o["qty"] is None for o in buys)
    assert buys[0]["cid"] == "paper-run-r2-20261228-N00-buy-1"
    assert w.store.last_positions()[1] == pytest.approx(w.stub.pos)
    assert set(w.store.orders()["status"]) == {"filled"} and (w.store.orders()["filled_qty"] > 0).all()
    assert [k for k, _ in w.phone.pings] == ["ok"] * 4
    assert not (tmp_path / "send.lock").exists()


def test_one_refused_order_does_not_stop_the_others(world):
    w = world.start(refuse={"N03": refusal(403, "insufficient buying power")})
    rep = w.morning("2026-12-28", NAMES[:10])
    assert len(w.stub.pos) == 9 and "N03" not in w.stub.pos
    assert any(s == "N03" and "insufficient buying power" in why for s, why in rep.skipped)
    assert w.phone.pings[-1][0] == "fail" and "N03" in w.phone.pings[-1][1]


def test_a_name_alpaca_does_not_know_is_skipped(world):
    w = world.start(unknown=["N03"])
    rep = w.morning("2026-12-28", NAMES[:10])
    assert len(w.stub.pos) == 9 and any(s == "N03" for s, _ in rep.skipped)


def test_an_order_rejected_after_acceptance_is_reported(world):
    w = world.start(reject_later=["N03"])
    w.morning("2026-12-28", NAMES[:10])
    assert w.phone.pings[-1][0] == "fail" and "N03" in w.phone.pings[-1][1]


def test_yesterdays_open_order_is_cancelled_first(world):
    w = world.start(fill_after=10**9)
    w.broker.submit(OrderRequest("N00", "buy", "left-over", notional=100.0))
    w.stub.fill_after = 1
    left = w.stub.by_cid["left-over"]
    w.stub.orders[left]["age"] = -10**9
    w.morning("2026-12-28", ["N01"])
    assert w.stub.orders[left]["status"] == "canceled" and set(w.stub.pos) == {"N01"}


def test_the_intent_is_on_disk_before_the_order_leaves(world):
    w = world.start()
    seen, real = [], w.broker.submit

    def submit(req):
        seen.append(len(w.store.intents_for("2026-12-28")))
        return real(req)

    w.broker.submit = submit
    w.morning("2026-12-28", NAMES[:3])
    assert seen == [1, 2, 3]


@pytest.mark.parametrize("change", [{"max_margin_multiplier": "2"}, {"no_shorting": False}, {"suspend_trade": True}])
def test_account_settings_are_read_from_alpaca(world, change):
    w = world.start()
    w.stub.config.update(change)
    assert w.morning("2026-12-28", ["N00"]).outcome == "refused" and not w.stub.orders
    assert w.phone.pings[-1][0] == "fail"


# ---------------------------------------------------------------- single questions

def test_lookups_and_duplicates(world):
    b = world.start().broker
    assert b.order_by_client_id("never-sent") is None
    b.submit(OrderRequest("N00", "buy", "c1", notional=100.0))
    with pytest.raises(DuplicateClientOrderId):
        b.submit(OrderRequest("N00", "buy", "c1", notional=100.0))
    world.stub.route = lambda *a: Resp(500, {"code": 50010000, "message": "internal server error"})
    with pytest.raises(Exception, match="internal server error"):  # "could not ask" is never read as "was never sent"
        b.order_by_client_id("c1")


def test_a_refusal_carries_alpacas_own_words(world):
    b = world.start(refuse={"N03": refusal(422, "asset N03 is not fractionable")}).broker
    with pytest.raises(OrderRefused, match="^asset N03 is not fractionable$"):
        b.submit(OrderRequest("N03", "buy", "c1", notional=100.0))


@pytest.mark.parametrize("code", [400, 403, 404, 422, 429])
def test_any_kind_of_no_concerns_one_order_only(world, code):
    b = world.start(refuse={"N03": refusal(code, "no")}).broker
    with pytest.raises(OrderRefused, match="^no$"):   # anything else would stop the orders after it
        b.submit(OrderRequest("N03", "buy", "c1", notional=100.0))


def test_an_order_whose_answer_was_lost_is_found_again_not_sent_twice(world):
    b = world.start(lost=["N03"]).broker
    o = b.submit(OrderRequest("N03", "buy", "c1", notional=100.0))
    assert o.client_order_id == "c1" and len(world.stub.orders) == 1
    assert [p for m, p, _ in world.stub.log if m == "POST"] == ["/v2/orders"]


def test_an_order_that_never_arrived_is_reported_not_resent(world):
    b = world.start(down=["N03"]).broker
    with pytest.raises(OrderUnanswered):
        b.submit(OrderRequest("N03", "buy", "c1", notional=100.0))
    assert [p for m, p, _ in world.stub.log if m == "POST"] == ["/v2/orders"]


def test_a_company_that_stopped_trading(world):
    b = world.start(positions={"N00": 2.0, "N01": 3.0}, dead=["N00"], unknown=["N05"]).broker
    assert [(p.symbol, p.qty, p.market_value) for p in b.positions()] == [("N00", 2.0, 0.0), ("N01", 3.0, 153.0)]
    assert not b.asset("N00").tradable and b.asset("N01").tradable
    assert not b.asset("N05").tradable  # 404: a name Alpaca does not know
    assert b.last_trade("N05") is None


def test_the_last_trade_comes_with_its_time(world):
    b = world.start(trade_age={"N01": "18h"}).broker
    assert b.last_trade("N00").price == 50.0 and b.last_trade("N00").at == world.stub.now
    assert b.last_trade("N01").at == world.stub.now - pd.Timedelta(hours=18)


@pytest.mark.parametrize("code", [400, 404, 422])
def test_a_name_without_prices_is_no_reason_to_stop(world, code):
    b = world.start().broker
    world.stub.route = lambda *a: Resp(code, {"message": "invalid symbol"})
    assert b.last_trade("N05") is None


def test_account_reports_what_can_be_spent(world):
    assert world.start().broker.account().buying_power == 5000.0


def test_calendar_and_splits(world):
    w = world.start()
    day = w.broker.calendar("2026-12-24", "2026-12-25")
    assert len(day) == 1 and day[0].close == pd.Timestamp("2026-12-24 13:00", tz=NY)
    w.stub.actions = {"forward_splits": [{"id": str(uuid.uuid4()), "symbol": "N00", "cusip": "1", "new_rate": 4, "old_rate": 1,
                                          "process_date": "2026-12-28", "ex_date": "2026-12-28"}]}
    assert w.broker.splits_between(["N00"], "2026-12-24", "2026-12-28") == {"N00": 4.0}
    assert w.broker.splits_between(["N00"], "2026-12-27", "2026-12-28") == {"N00": 4.0}   # yesterday's record, today


def test_no_split_question_for_an_empty_stretch_of_days(world):
    w = world.start()
    w.stub.log.clear()
    assert w.broker.splits_between(["N00"], "2026-12-28", "2026-12-28") == {}
    assert w.stub.log == []  # Alpaca answers a backwards date range with an error


# ---------------------------------------------------------------- waiting and asking again

def test_every_alpaca_connection_is_patient(world):
    b = world.start().broker
    for client in (b._t, b._d):
        assert isinstance(client._session.get_adapter("https://paper-api.alpaca.markets/v2/orders"), net.Patient)
    assert 504 not in b._t._retry_codes  # the library would send an order again after "gateway timeout"


class _Flaky(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def _answer(self):
        self.seen.append(self.command)
        good = self.seen.count(self.command) >= 3
        self.send_response(200 if good else 503)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = _answer

    def log_message(self, *a):
        pass


def test_questions_are_repeated_and_orders_are_not(monkeypatch):
    try:
        server = http.server.HTTPServer(("127.0.0.1", 0), _Flaky)
    except PermissionError:
        pytest.skip("this sandbox may not open a local port")
    _Flaky.seen = []
    monkeypatch.setattr("urllib3.util.retry.time.sleep", lambda s: None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        session = requests.Session()
        session.trust_env = False
        session.mount("http://", net.Patient())
        url = f"http://127.0.0.1:{server.server_port}/"
        assert session.post(url, json={}).status_code == 503 and _Flaky.seen == ["POST"]
        assert session.get(url).status_code == 200 and _Flaky.seen == ["POST", "GET", "GET", "GET"]
    finally:
        server.shutdown()
        server.server_close()


def test_nothing_waits_for_ever(monkeypatch):
    seen = {}

    def send(self, request, **kw):
        seen[request.method] = kw["timeout"]
        return requests.Response()

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    for method in ("GET", "POST"):
        net.Patient().send(requests.Request(method, "https://example.com/").prepare(), timeout=None)
    assert seen == {"GET": net.TIMEOUT, "POST": net.TIMEOUT}
    net.Patient().send(requests.Request("GET", "https://example.com/").prepare(), timeout=3)
    assert seen["GET"] == 3
