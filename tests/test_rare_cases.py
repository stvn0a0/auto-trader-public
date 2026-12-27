"""Rare moments of the two jobs: a second send on the same day, a power cut, an order that fills while it is
being asked about, a company whose history vanishes, a broker in trouble."""

from collections import Counter
from dataclasses import replace

import pandas as pd
import pytest

from autotrader import cli, config
from autotrader.declarations import load_declarations
from autotrader.live import guards
from autotrader.live.alerts import Heartbeat
from autotrader.live.broker import DuplicateClientOrderId, OrderUnanswered
from autotrader.live.executor import run_send
from autotrader.live.fake_broker import FakeBroker
from autotrader.live.jobs import drill
from autotrader.live.planner import Plan
from autotrader.live.reconcile import ReconcileResult
from autotrader.live.state import StateStore
from autotrader.panel import Panel
from tests.alpaca_stub import Resp
from tests.test_alpaca_adapter import world  # noqa: F401  (a fixture)
from tests.test_cli_live import _morning, home  # noqa: F401  (a fixture)
from tests.test_jobs import Evenings

MONDAY = pd.Timestamp("2026-12-28")
NAMES = [f"N{i:02d}" for i in range(25)]
SESSIONS = pd.bdate_range("2026-01-01", "2027-12-31").drop(pd.Timestamp("2026-12-25"))


@pytest.fixture
def decl():
    return load_declarations()


class Phone(Heartbeat):
    def __init__(self):
        super().__init__(None)
        self.calls = []

    def ok(self, job, message=""):
        self.calls.append(("ok", message))

    def fail(self, job, message):
        self.calls.append(("fail", message))


class Desk:
    """One account and one record book. Every send gets a number of its own."""

    def __init__(self, folder, decl):
        self.folder, self.decl, self.phone, self.runs = folder, decl, Phone(), 0
        self.store = StateStore(folder / "state.sqlite")

    def plan(self, targets, day=MONDAY, through="2026-12-24"):
        self.store.save_plan(Plan(day, "2", list(targets), True, "", pd.Timestamp(through), {s: 10.0 for s in [*NAMES, "OLD"]}, ready=True))

    def send(self, broker, sleep=None, **kw):
        self.runs += 1
        return run_send(broker, self.store, kw.pop("decl", self.decl), self.folder / "STOP", self.phone, "paper-run",
                        run_id=f"send-{self.runs}", sleep=sleep or (lambda s: broker.advance(s)), **{"dry_run": False, **kw})


@pytest.fixture
def desk(tmp_path, decl):
    return Desk(tmp_path, decl)


def _broker(kind=FakeBroker, cash=5000.0, positions=None, now="2026-12-28 10:00", **kw):
    return kind(prices={s: 10.0 for s in [*NAMES, "OLD"]}, cash=cash, positions=positions, now=now, sessions=SESSIONS, **kw)


# ---------------------------------------------------------------- sending twice on one day

def test_a_second_send_keeps_to_the_days_dollar_limit(desk):
    """60% of $5,000 is 15 buys of $200. The other ten are for tomorrow, however often the job runs today."""
    desk.plan(NAMES)
    b = _broker()
    assert len(desk.send(b).orders) == 15
    second = desk.send(b)
    assert second.orders == [] and len(b.qty) == 15
    assert second.outcome == "sent" and "10 waiting for tomorrow" in second.summary


def test_the_order_limit_holds_within_one_run(desk, decl):
    desk.plan(NAMES[:3])
    rep = desk.send(_broker(), decl=replace(decl, live=replace(decl.live, max_orders_per_day=2)))
    assert len(rep.orders) == 2 and [why for _, why in rep.skipped] == ["more than 2 orders today"]


def test_an_order_cancelled_today_is_sent_again_under_a_new_number(desk):
    desk.plan(["N00"])
    b = _broker(delay_fills=True)
    assert desk.send(b, sleep=lambda s: None).outcome == "incomplete"   # ten minutes pass and nothing fills
    assert desk.send(b).outcome == "sent"
    assert [(o.client_order_id[-1], o.status) for o in b.orders.values()] == [("1", "canceled"), ("2", "filled")]
    assert b.qty == {"N00": 20.0}


def test_an_order_that_never_left_keeps_its_number(desk):
    class PowerCut(FakeBroker):
        on = True

        def submit(self, req):
            if self.on:
                self.on = False
                raise RuntimeError("the lights went out")
            return super().submit(req)

    desk.plan(["N00"])
    b = _broker(PowerCut)
    with pytest.raises(RuntimeError):
        desk.send(b)
    assert desk.send(b).outcome == "sent"
    assert [o.client_order_id[-1] for o in b.orders.values()] == ["1"] and b.qty == {"N00": 20.0}


def test_a_sale_that_fills_while_it_is_cancelled_is_not_repeated(desk):
    class TooLate(FakeBroker):
        def cancel(self, order_id):
            self.advance(0)   # it filled a moment before the cancel arrived

    desk.plan([])
    b = _broker(TooLate, positions={"OLD": 20.0}, delay_fills=True)
    assert desk.send(b, sleep=lambda s: None).outcome == "incomplete"
    rep = desk.send(b)
    assert len(b.orders) == 1 and b.qty == {} and b.cash == 5200.0
    assert rep.outcome == "sent" and "already sold" in rep.summary


# ---------------------------------------------------------------- the broker in trouble

def test_money_that_may_be_spent_counts_as_spent(desk):
    class Silent(FakeBroker):
        def submit(self, req):
            if req.symbol == "N00":
                raise OrderUnanswered("no answer from Alpaca (ReadTimeout)")
            return super().submit(req)

    desk.plan(NAMES)
    rep = desk.send(_broker(Silent))
    assert rep.outcome == "incomplete" and len(rep.orders) == 14   # with the silent one that makes fifteen


def test_an_order_that_exists_but_cannot_be_shown_counts_as_spent(desk):
    class Forgetful(FakeBroker):
        def submit(self, req):
            if req.symbol == "N00":
                raise DuplicateClientOrderId(req.client_order_id)   # and asking for it finds nothing
            return super().submit(req)

    desk.plan(NAMES)
    rep = desk.send(_broker(Forgetful))
    assert rep.outcome == "incomplete" and len(rep.orders) == 14
    assert "cannot show it" in dict(rep.skipped)["N00"]


def test_a_stock_there_is_no_money_for_is_written_down(desk):
    desk.plan(["OLD", "N00", "N01"])
    rep = desk.send(_broker(cash=200.0, positions={"OLD": 480.0}))
    assert [o.symbol for o in rep.orders] == ["N00"] and rep.outcome == "sent" and "1 waiting for cash" in rep.summary
    assert [(s["symbol"], s["reason"]) for s in desk.store.skips_for(MONDAY)] == [
        ("N01", "not enough settled cash after the sells")]


def test_a_fill_between_two_questions_is_not_a_difference(desk):
    class FillsMeanwhile(FakeBroker):
        armed = False

        def positions(self):
            if self.armed:
                self.armed = False
                self.advance(0)
            return super().positions()

    desk.plan(["N00"])
    b = _broker(FillsMeanwhile, delay_fills=True)
    desk.send(b, sleep=lambda s: None)
    b.now, b.armed = pd.Timestamp("2026-12-29 10:00", tz="America/New_York"), True
    desk.plan(["N00"], day=pd.Timestamp("2026-12-29"), through="2026-12-28")
    rep = desk.send(b)
    assert rep.outcome == "sent" and rep.reasons == [] and b.qty == {"N00": 20.0}


def test_trouble_at_alpaca_is_not_mistaken_for_an_answer(world, monkeypatch):  # noqa: F811
    """'Not found' means something. 'Something went wrong here' must stop the run instead."""
    from alpaca.common.exceptions import APIError

    from autotrader.live.broker import OrderRequest

    w = world.start()
    b = w.broker
    monkeypatch.setattr(w.stub, "route", lambda *a: Resp(500, {"code": 50010000, "message": "internal server error"}))
    for ask in (lambda: b.asset("N01"), lambda: b.last_trade("N01"), lambda: b.order_by_client_id("x"), b.positions, b.clock):
        with pytest.raises(APIError):
            ask()
    monkeypatch.setattr(w.stub, "route", lambda *a: Resp(401, {"code": 40110000, "message": "request is not authorized"}))
    with pytest.raises(APIError):
        b.submit(OrderRequest("N01", "buy", "x-1", notional=100.0))


def test_an_order_is_looked_for_until_alpaca_answers(world, monkeypatch):  # noqa: F811
    w = world.start(lost=["N00"])
    asked, route = [], w.stub.route

    def busy_at_first(method, path, q, j):
        if path == "/v2/orders:by_client_order_id":
            asked.append(path)
            if len(asked) == 1:
                return Resp(500, {"code": 50010000, "message": "internal server error"})
        return route(method, path, q, j)
    monkeypatch.setattr(w.stub, "route", busy_at_first)
    rep = w.morning("2026-12-24", ["N00"])
    assert rep.outcome == "sent" and len(asked) >= 2 and len(w.stub.orders) == 1


# ---------------------------------------------------------------- dry runs and records

def test_a_dry_run_leaves_a_running_send_alone(desk):
    lock = desk.folder / "send.lock"
    lock.write_text("another run", encoding="utf-8")
    desk.plan(["N00"])
    assert desk.send(_broker(), dry_run=True).outcome == "dry_run"
    assert lock.read_text(encoding="utf-8") == "another run"


def test_a_dry_run_that_crashes_does_not_ring(desk):
    class Broken(FakeBroker):
        def account(self):
            raise RuntimeError("no")

    desk.plan(["N00"])
    with pytest.raises(RuntimeError):
        desk.send(_broker(Broken), dry_run=True)
    assert desk.phone.calls == [] and desk.store.runs().iloc[0]["outcome"] == "crashed"


def test_every_check_of_a_send_is_on_record(desk):
    desk.plan(["N00"])
    b = _broker(positions={"OLD": 20.0}, cash=4800.0)
    desk.send(b)
    names = Counter(name for name, ok, _ in desk.store.checks("send-1") if ok)
    assert set(names) == {"account settings", "kill switch", "plan ready", "sending window", "data fresh", "price OLD",
                          "price N00", "held OLD", "size N00"}
    assert names["kill switch"] == 3   # once at the start and before every order
    desk.send(b)
    assert "holdings match records" in {name for name, _, _ in desk.store.checks("send-2")}


def test_old_backups_make_room(tmp_path):
    st = StateStore(tmp_path / "state.sqlite")
    for day in ("20261228", "20261229", "20261230"):
        st.backup(tmp_path / "backups", day, keep=2)
    assert sorted(p.name for p in (tmp_path / "backups").iterdir()) == ["state-20261229.sqlite", "state-20261230.sqlite"]


# ---------------------------------------------------------------- the evening

def _without(p: Panel, symbol: str) -> Panel:
    return Panel(**{f: getattr(p, f).drop(columns=symbol) for f in ("open", "high", "low", "close", "volume", "split", "dividend")})


def test_a_history_that_vanishes_is_treated_like_a_missing_price(tmp_path, decl):
    """Yahoo drops a company's whole history soon after a takeover. The last plan still knows when it last had a price."""
    ev = Evenings(tmp_path, decl)
    T, U, V = ev.week_ends[-3:]
    gone = ev.run(T).targets[0]
    plans = {d: ev.run(d, _without(ev.p.as_of(d), gone)) for d in ev.cal.between(ev.cal.next(T), V)}
    assert all(gone in plans[d].targets for d in plans if d <= U)   # five sessions without a price at U
    assert gone not in plans[V].targets
    assert sum(gone in text for kind, text in ev.phone.calls if kind == "fail") == 1   # told once


def test_a_ranking_day_the_download_does_not_have_stops_the_plan(tmp_path, decl):
    """There was trading on the last day of the week, says the broker. The ranking cannot do without that day."""
    ev = Evenings(tmp_path, decl)
    friday = ev.week_ends[-1]
    monday = ev.cal.next(friday)
    ev.run(ev.week_ends[-2])
    gap = Panel(**{f: getattr(ev.p, f).drop(index=friday) for f in ("open", "high", "low", "close", "volume", "split", "dividend")})
    assert ev.run(monday, gap.as_of(monday)) is None
    kind, text = ev.phone.calls[-1]
    assert kind == "fail" and f"no prices for the session of {friday.date()}" in text


def test_a_company_the_broker_no_longer_trades_leaves_with_the_bench(tmp_path, decl):
    """Yahoo has no price and the broker says it is gone: then there is nothing to wait for."""
    from autotrader.bench.simulator import BenchData, simulate
    from tests.test_jobs import _ctx

    ev = Evenings(tmp_path, decl)
    T, U = ev.week_ends[-2:]
    before = ev.run(T)
    dead = before.targets[0]
    close = ev.p.close.copy()
    close.loc[close.index > ev.cal.next(T), dead] = float("nan")   # last price on the first day of the week
    ghost = replace(ev.p, close=close)
    ev.phone.calls.clear()
    plans = {d: ev.run(d, ghost.as_of(d), dead={dead}) for d in ev.cal.between(ev.cal.next(T), U)}
    assert dead in plans[ev.cal.previous(U)].targets and dead not in plans[U].targets
    ctx = _ctx(ghost, decl)
    weeks = pd.DatetimeIndex([T, U])
    bench = simulate(BenchData.from_context(ctx), ctx.score_frame("2", weeks), weeks, decl, cost_bps=5).targets
    assert set(before.targets) == set(bench[T]) and plans[U].targets == bench[U]
    alarms = [text for kind, text in ev.phone.calls if kind == "fail"]
    assert len(alarms) == 1 and f"{dead} no longer trades" in alarms[0]


def test_two_quiet_targets_are_still_only_two_companies(tmp_path, decl):
    from tests.test_jobs import _drop_last_bar

    ev = Evenings(tmp_path, decl)
    T = ev.week_ends[-1]
    U, first = ev.cal.next(T), ev.run(T)
    assert ev.run(U, _drop_last_bar(ev.p.as_of(U), first.targets[:2])).targets == first.targets


# ---------------------------------------------------------------- the drill and the emergency stop

PASS = guards.GuardResult(True, "")


@pytest.mark.parametrize("name, broken", [
    ("kill switch", ("autotrader.live.guards.kill_switch", lambda path: PASS)),
    ("stale data", ("autotrader.live.guards.data_fresh", lambda a, b: PASS)),
    ("price check", ("autotrader.live.guards.price_check", lambda *a: PASS)),
    ("holdings mismatch", ("autotrader.live.executor.reconcile", lambda *a: ReconcileResult(True))),
    ("pause", ("autotrader.live.state.StateStore.pause_state", lambda self: (False, ""))),
    ("account settings", ("autotrader.live.guards.account_settings", lambda config: guards.GuardResult(False, "short selling"))),
])
def test_the_drill_notices_a_guard_that_does_not_work(tmp_path, decl, monkeypatch, name, broken):
    monkeypatch.setattr(*broken)
    b = FakeBroker(prices={s: 10.0 for s in "ABCD"}, cash=5000, now="2026-12-14 10:30")
    results = drill(b, StateStore(tmp_path / "s.sqlite"), decl, tmp_path, probe=tuple("ABCD"))
    assert not results[name][0]


def test_the_stop_command_reaches_the_account(home, capsys):  # noqa: F811
    from autotrader.live.broker import OrderRequest

    b = _morning(home, delay_fills=True)
    b.submit(OrderRequest("S001", "buy", "c1", notional=100.0))
    assert cli.main(["live", "stop", "--reason", "looks odd"]) == 0
    assert config.kill_switch_path().exists() and b.config.suspend_trade and b.open_orders() == []
    assert cli.main(["live", "unstop"]) == 0
    assert not config.kill_switch_path().exists() and not b.config.suspend_trade


@pytest.mark.parametrize("trouble", ["set_account_config", "cancel_all"])
def test_half_a_stop_is_still_done(home, monkeypatch, capsys, trouble):  # noqa: F811
    from autotrader.live.broker import OrderRequest

    b = _morning(home, delay_fills=True)
    b.submit(OrderRequest("S001", "buy", "c1", notional=100.0))

    def down(**kw):
        raise RuntimeError("Alpaca answered 500")
    monkeypatch.setattr(b, trouble, down)
    cli.main(["live", "stop", "--reason", "looks odd"])
    out = capsys.readouterr().out
    assert "Alpaca answered 500" in out
    assert (b.config.suspend_trade, b.open_orders() == []) == ((False, True) if trouble == "set_account_config" else (True, False))


def test_the_stop_works_through_the_real_adapter(world):  # noqa: F811
    from autotrader.live.broker import OrderRequest

    w = world.start(fill_after=99)
    w.stub.now = pd.Timestamp("2026-12-24 10:00", tz="America/New_York")
    w.broker.submit(OrderRequest("N01", "buy", "c1", notional=100.0))
    assert w.broker.set_account_config(suspend_trade=True).suspend_trade and w.stub.config["suspend_trade"] is True
    w.broker.cancel_all()
    assert [o["status"] for o in w.stub.orders.values()] == ["canceled"]
    w.broker.set_account_config(suspend_trade=False, max_margin_multiplier=1, no_shorting=True)
    assert w.stub.config["suspend_trade"] is False and w.stub.config["max_margin_multiplier"] == "1"
