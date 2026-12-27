import contextlib
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from autotrader.declarations import load_declarations
from autotrader.live import guards
from autotrader.live.alerts import Heartbeat
from autotrader.live.broker import AccountConfig, OrderRequest, Position, Trade
from autotrader.live.executor import run_send
from autotrader.live.fake_broker import FakeBroker
from autotrader.live.orders import client_order_id
from autotrader.live.planner import Plan
from autotrader.live.state import StateStore

TODAY = pd.Timestamp("2026-12-14")  # a Monday
PREV = pd.Timestamp("2026-12-11")


@pytest.fixture
def decl():
    return load_declarations()


@pytest.fixture
def env(tmp_path):
    class Env:
        store = StateStore(tmp_path / "state.sqlite")
        kill = tmp_path / "STOP"
    return Env


def _plan(targets, ref=None, data_through=PREV, ready=True):
    ref = ref or {s: 10.0 for s in ["OLD", "KEEP", "A", "B", "C", "D"]}
    return Plan(TODAY, "2", targets, True, "", data_through, ref, ready=ready)


def _broker(**kw):
    defaults = dict(prices={s: 10.0 for s in ["OLD", "KEEP", "A", "B", "C", "D"]}, cash=4800.0, positions={"OLD": 20.0},
                    now="2026-12-14 10:00")
    defaults.update(kw)
    return FakeBroker(**defaults)


def _send(broker, env, decl, plan, dry_run=False, sleep=None):
    env.store.save_plan(plan)
    return run_send(broker, env.store, decl, env.kill, Heartbeat(None), label="paper-run", dry_run=dry_run,
                    sleep=sleep or (lambda s: broker.advance(s)), run_id="test")


def test_sells_fill_before_buys_sized_from_cash(env, decl):
    # $5,000 fully invested: no cash until OLD sells, then the buy is sized from that cash (less the 1% buffer)
    b = _broker(cash=0.0, positions={"OLD": 20.0, "KEEP": 480.0}, delay_fills=True)
    rep = _send(b, env, decl, _plan(["KEEP", "A"]))
    sides = [r.side for r in b.submitted]
    assert sides == ["sell", "buy"]
    assert b.submitted[1].notional == pytest.approx(198.0)
    assert rep.outcome == "sent" and b.qty.get("A", 0) > 0 and "OLD" not in b.qty


def test_nothing_sent_outside_window(env, decl):
    b = _broker(now="2026-12-14 09:35")
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "refused" and b.submitted == []
    assert any("window" in r for r in rep.reasons)


def test_a_market_holiday_is_not_an_alarm(env, decl):
    calls = []

    class Recorder(Heartbeat):
        def ok(self, job, message=""):
            calls.append(("ok", message))

        def fail(self, job, message):
            calls.append(("fail", message))

    b = _broker(now="2026-12-12 10:00")  # a Saturday: no session, as on Christmas Day
    rep = run_send(b, env.store, decl, env.kill, Recorder(None), label="paper-run", dry_run=False, run_id="holiday")
    assert rep.outcome == "no_session" and b.submitted == []
    assert [c[0] for c in calls] == ["ok"]


def test_a_dry_run_never_touches_the_monitor(env, decl):
    class Loud(Heartbeat):
        def ok(self, job, message=""):
            pytest.fail("a dry run is not the morning job")

        fail = ok

    run_send(_broker(), env.store, decl, env.kill, Loud(None), label="paper-run", dry_run=True, run_id="no-plan")
    env.store.save_plan(_plan(["A"]))
    rep = run_send(_broker(), env.store, decl, env.kill, Loud(None), label="paper-run", dry_run=True, run_id="plan")
    assert rep.outcome == "dry_run"


def test_early_close_window(env, decl):
    b = _broker(now="2026-12-14 12:45", early_close={TODAY})
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "refused" and b.submitted == []


@pytest.mark.parametrize("early, start", [(set(), "15:29"), ({TODAY}, "12:29")], ids=["normal day", "early close"])
def test_no_order_goes_out_after_the_window_closes(env, decl, early, start):
    b = _broker(now=f"2026-12-14 {start}", early_close=early, positions={})
    asked, last_trade = [], b.last_trade

    def slow_answer(symbol):
        asked.append(symbol)
        if len(asked) == 4:  # A and B are checked, A is sent, and the last question about B takes three minutes
            b.advance(180)
        return last_trade(symbol)

    b.last_trade = slow_answer
    rep = _send(b, env, decl, _plan(["A", "B"]))
    assert [r.symbol for r in b.submitted] == ["A"]
    assert rep.outcome == "halted" and any("outside the sending window" in r for r in rep.reasons)
    assert [it["symbol"] for it in env.store.intents_for(TODAY)] == ["A"]  # B was never sent, so it counts for nothing


def test_no_buys_when_the_sells_take_until_the_window_closes(env, decl):
    b = _broker(now="2026-12-14 15:29", cash=0.0, positions={"OLD": 20.0, "KEEP": 480.0}, delay_fills=True)
    rep = _send(b, env, decl, _plan(["KEEP", "A"]), sleep=lambda s: b.advance(120))
    assert [r.side for r in b.submitted] == ["sell"] and rep.outcome == "halted"


def test_nothing_sent_without_todays_ready_plan(env, decl):
    b = _broker()
    rep = _send(b, env, decl, _plan(["A"], ready=False))
    assert rep.outcome == "refused" and b.submitted == []


def test_stale_data_halts(env, decl):
    b = _broker()
    rep = _send(b, env, decl, _plan(["A"], data_through=pd.Timestamp("2026-12-09")))
    assert rep.outcome == "refused" and any("stale" in r for r in rep.reasons)


def test_refuses_when_shorting_enabled(env, decl):
    b = _broker(config=AccountConfig(max_margin_multiplier=1, no_shorting=False, suspend_trade=False))
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "refused" and b.submitted == []
    b2 = _broker(config=AccountConfig(max_margin_multiplier=2, no_shorting=True, suspend_trade=False))
    assert _send(b2, env, decl, _plan(["A"])).outcome == "refused"


def test_kill_switch_stops_mid_run(env, decl):
    b = _broker(cash=0.0, positions={"OLD": 20.0, "KEEP": 480.0}, delay_fills=True)

    def sleep(s):
        b.advance(s)
        env.kill.write_text("stop", encoding="utf-8")

    rep = _send(b, env, decl, _plan(["KEEP", "A"]), sleep=sleep)
    assert [r.side for r in b.submitted] == ["sell"]
    assert rep.outcome == "halted" and any("kill switch" in r for r in rep.reasons)


def test_one_price_skip_skips_only_that_stock(env, decl):
    b = _broker(cash=4800.0, positions={})
    b.prices["B"] = 12.0  # 20% above yesterday's close
    rep = _send(b, env, decl, _plan(["A", "B"]))
    assert [r.symbol for r in b.submitted] == ["A"]
    assert rep.outcome == "incomplete" and any(s == "B" for s, _ in rep.skipped)
    assert rep.reasons == ["buy B: price 12.00 is +20% from yesterday's close 10.00"]


def test_three_price_skips_halt(env, decl):
    b = _broker(cash=4800.0, positions={})
    for s in ["A", "B", "C"]:
        b.prices[s] = 13.0
    rep = _send(b, env, decl, _plan(["A", "B", "C", "D"]))
    assert rep.outcome == "halted" and b.submitted == []


def test_three_stocks_without_a_trade_today_stop_the_run(env, decl):
    b = _broker(positions={})
    for s in ["A", "B", "C"]:
        b.trade_times[s] = pd.Timestamp("2026-12-11 15:59", tz="America/New_York")
    rep = _send(b, env, decl, _plan(["A", "B", "C", "D"]))
    assert rep.outcome == "halted" and b.submitted == []


def test_old_and_far_off_prices_count_together(env, decl):
    b = _broker(positions={})
    b.trade_times["A"] = pd.Timestamp("2026-12-11 15:59", tz="America/New_York")
    b.prices["B"] = b.prices["C"] = 13.0
    rep = _send(b, env, decl, _plan(["A", "B", "C", "D"]))
    assert rep.outcome == "halted" and rep.reasons[0].startswith("3 orders failed the price check")


def test_paused_sends_sells_not_buys(env, decl):
    env.store.set_pause(True, "behind the index")
    b = _broker()
    rep = _send(b, env, decl, _plan(["A"]))
    assert [r.side for r in b.submitted] == ["sell"]
    assert rep.outcome == "sent"


def test_resume_after_crash_looks_up_client_id(env, decl):
    b = _broker()
    cid = client_order_id("paper-run", "2", TODAY, "OLD", "sell", 1)
    env.store.record_intent(OrderRequest("OLD", "sell", cid, qty=20.0), TODAY, 1)
    b.submit(OrderRequest("OLD", "sell", cid, qty=20.0))  # it reached the broker before the crash
    b.submitted.clear()
    rep = _send(b, env, decl, _plan(["A"]))
    assert [r.side for r in b.submitted] == ["buy"]
    assert rep.outcome == "sent"


def test_dry_run_sends_nothing(env, decl):
    b = _broker()
    rep = _send(b, env, decl, _plan(["A"]), dry_run=True)
    assert rep.outcome == "dry_run" and b.submitted == []
    assert {o.side for o in rep.orders} == {"sell", "buy"}


def test_unexplained_holdings_difference_halts(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"OLD": 5.0})
    b = _broker()  # broker says 20 shares
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "refused" and any("OLD" in r for r in rep.reasons)


def test_never_sells_unheld():
    assert not guards.held("X", [Position("A", 1.0, 10.0)]).ok
    assert guards.held("A", [Position("A", 1.0, 10.0)]).ok


def test_daily_limit_blocks_buys_but_never_exits(env, decl):
    b = _broker(cash=0.0, positions={"OLD": 500.0}, delay_fills=True)  # selling 100% of equity in one day
    rep = _send(b, env, decl, _plan(["A"]))
    assert [r.side for r in b.submitted] == ["sell"]  # the exit always goes out
    assert any("60%" in why for _, why in rep.skipped)  # the buy waits for tomorrow


# ---------------------------------------------------------------- review fixes: reconcile, splits, daily limits

from dataclasses import replace

from autotrader.live.executor import accept_holdings

TOMORROW = pd.Timestamp("2026-12-15")


def _next_day(b, env, targets, ref=None):
    b.now = pd.Timestamp("2026-12-15 10:00", tz="America/New_York")
    plan = Plan(TOMORROW, "2", targets, True, "", TODAY, ref or {s: 10.0 for s in b.prices}, ready=True)
    env.store.save_plan(plan)
    return plan


def test_two_days_in_a_row_reconcile_cleanly(env, decl):
    b = _broker()
    assert _send(b, env, decl, _plan(["A"])).outcome == "sent"
    plan = _next_day(b, env, ["A"])
    rep = run_send(b, env.store, decl, env.kill, Heartbeat(None), "paper-run", dry_run=False,
                   sleep=lambda s: b.advance(s), run_id="day2")
    assert rep.outcome == "sent", rep.reasons


def test_fill_after_timeout_is_counted_next_day(env, decl):
    b = _broker(delay_fills=True)
    rep = _send(b, env, decl, _plan(["A"]), sleep=lambda s: None)  # nothing fills before the timeout
    assert rep.outcome == "incomplete" and any("sell OLD" in r and "new" in r for r in rep.reasons)
    b.advance()  # the orders fill later that day
    _next_day(b, env, ["A"])
    rep2 = run_send(b, env.store, decl, env.kill, Heartbeat(None), "paper-run", dry_run=False,
                    sleep=lambda s: b.advance(s), run_id="day2")
    assert rep2.outcome == "sent", rep2.reasons


def test_crash_after_submit_is_counted(env, decl):
    b = _broker()
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"OLD": 20.0}, {})
    cid = client_order_id("paper-run", "2", TODAY, "OLD", "sell", 1)
    env.store.record_intent(OrderRequest("OLD", "sell", cid, qty=20.0), TODAY, 1)
    b.submit(OrderRequest("OLD", "sell", cid, qty=20.0))  # reached the broker; the run died before recording it
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "sent", rep.reasons


def test_accept_holdings_rebaselines(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"OLD": 5.0}, {})
    b = _broker()
    assert _send(b, env, decl, _plan(["A"])).outcome == "refused"
    accept_holdings(b, env.store, "cash merger, checked by hand")
    noted = env.store.runs(1).iloc[0]   # the page looks for this to know that the matter is settled
    assert (noted["kind"], noted["outcome"], noted["message"]) == ("accept_holdings", "accepted", "cash merger, checked by hand")
    assert _send(b, env, decl, _plan(["A"])).outcome == "sent"


def test_split_day_is_explained_and_price_adjusted(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"A": 20.0}, {})
    b = _broker(prices={"A": 2.5, "B": 10.0}, cash=4800.0, positions={"A": 80.0}, splits={"A": [(TODAY, 4.0)]})
    rep = _send(b, env, decl, _plan(["B"], ref={"A": 10.0, "B": 10.0}))
    assert rep.outcome == "sent", rep.reasons
    assert [r.symbol for r in b.submitted if r.side == "sell"] == ["A"]


def test_second_send_same_day_counts_earlier_orders(env, decl):
    tight = replace(decl, live=replace(decl.live, max_orders_per_day=2))
    b = _broker()
    assert _send(b, env, tight, _plan(["A"])).outcome == "sent"  # sell OLD + buy A = 2 orders
    rep = _send(b, env, tight, _plan(["A", "B"]))
    assert "B" not in [r.symbol for r in b.submitted]
    assert any("orders today" in why for _, why in rep.skipped)


def test_overlapping_send_refused(env, decl):
    (env.kill.parent / "send.lock").write_text("another run", encoding="utf-8")
    b = _broker()
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "refused" and b.submitted == []
    assert any("another send" in r for r in rep.reasons)


@pytest.mark.parametrize("leftover, look", [(False, "exists"), (True, "stat")], ids=["no lock", "a lock from hours ago"])
def test_of_two_sends_at_the_same_moment_only_one_trades(env, decl, monkeypatch, leftover, look):
    lock = env.kill.parent / "send.lock"
    if leftover:
        lock.write_text("a run that a power cut ended", encoding="utf-8")
        os.utime(lock, (time.time() - 7200, time.time() - 7200))
    both_looked, real = threading.Barrier(2), getattr(Path, look)

    def looks(path, **kw):
        found = real(path, **kw)
        if path == lock:  # the worst moment: each has looked before either has written
            with contextlib.suppress(threading.BrokenBarrierError):
                both_looked.wait(timeout=1)
        return found

    monkeypatch.setattr(Path, look, looks)
    trading, lock_after, one_is_done = set(), {}, threading.Event()

    def send(name):
        b = _broker()
        clock = b.clock

        def slow_clock():  # the first question of a send that got past the lock
            trading.add(name)
            one_is_done.wait(timeout=30)
            return clock()

        b.clock = slow_clock
        rep = run_send(b, StateStore(env.store.path), decl, env.kill, Heartbeat(None), "paper-run", dry_run=False,
                       sleep=lambda s: b.advance(s), run_id=name)
        lock_after[name] = lock.read_text(encoding="utf-8") if os.path.exists(lock) else None
        one_is_done.set()
        return rep.outcome, len(b.submitted)

    env.store.save_plan(_plan(["A"]))
    with ThreadPoolExecutor(2) as pool:
        done = dict(zip(("one", "two"), pool.map(send, ("one", "two"))))
    assert len(trading) == 1
    winner, = trading
    loser, = {"one", "two"} - trading
    assert done == {winner: ("sent", 2), loser: ("refused", 0)}
    assert lock_after[loser].startswith(winner) and lock_after[winner] is None  # each removes only its own lock


def test_a_send_leaves_a_lock_alone_that_another_has_taken_over(env, decl):
    lock = env.kill.parent / "send.lock"
    b = _broker(delay_fills=True)

    def sleep(s):  # this send hung for so long that a later one took the lock over
        b.advance(s)
        lock.write_text("a later run", encoding="utf-8")

    assert _send(b, env, decl, _plan(["A"]), sleep=sleep).outcome == "sent"
    assert lock.read_text(encoding="utf-8") == "a later run"


# ---------------------------------------------------------------- what cannot be rebuilt later is kept

class Phone(Heartbeat):
    def __init__(self):
        super().__init__(None)
        self.calls = []

    def ok(self, job, message=""):
        self.calls.append(("ok", message))

    def fail(self, job, message):
        self.calls.append(("fail", message))


def _real(b, env, decl, phone=None, run_id="test"):
    return run_send(b, env.store, decl, env.kill, phone or Heartbeat(None), "paper-run", dry_run=False,
                    sleep=lambda s: b.advance(s), run_id=run_id)


def test_the_price_at_the_moment_of_sending_is_kept(env, decl):
    b = _broker(prices={"OLD": 10.0, "A": 10.4})
    _send(b, env, decl, _plan(["A"], ref={"OLD": 10.0, "A": 10.0}))
    q = env.store.quotes()
    buy = q.loc[client_order_id("paper-run", "2", TODAY, "A", "buy", 1)]
    assert len(q) == 2 and buy["price"] == 10.4 and buy["ref"] == 10.0
    assert pd.Timestamp(buy["traded_at"]) == b.now


def test_reasons_for_not_trading_are_kept_and_a_dry_run_leaves_none(env, decl):
    b = _broker(positions={}, not_fractionable={"B"})
    _send(b, env, decl, _plan(["A", "B"]), dry_run=True)
    assert env.store.skips_for(TODAY) == []
    _send(b, env, decl, _plan(["A", "B"]))
    assert [(s["symbol"], s["side"]) for s in env.store.skips_for(TODAY)] == [("B", "buy")]
    assert "fractions" in env.store.skips_for(TODAY)[0]["reason"]


def test_a_crash_is_recorded_and_reported_without_its_private_text(env, decl):
    b = _broker()
    b.submit = lambda req: (_ for _ in ()).throw(RuntimeError("key PKSECRET was rejected"))
    env.store.save_plan(_plan(["A"]))
    phone = Phone()
    with pytest.raises(RuntimeError):
        _real(b, env, decl, phone)
    run = env.store.runs().iloc[0]
    assert run["outcome"] == "crashed" and "RuntimeError" in run["message"]
    assert [k for k, _ in phone.calls] == ["fail"] and "RuntimeError" in phone.calls[0][1]
    assert "PKSECRET" not in phone.calls[0][1] + run["message"]
    assert not (env.kill.parent / "send.lock").exists()


def test_a_blocked_run_does_not_stay_running(env, decl):
    (env.kill.parent / "send.lock").write_text("another run", encoding="utf-8")
    run_send(_broker(), env.store, decl, env.kill, Heartbeat(None), label="paper-run", dry_run=False)
    assert list(env.store.runs()["outcome"]) == ["refused"]


# ---------------------------------------------------------------- one stock's trouble stays that stock's trouble

def test_a_refused_order_leaves_the_others_and_costs_no_dollars(env, decl):
    tight = replace(decl, live=replace(decl.live, max_daily_fraction=0.08))  # room for two buys of $200
    b = _broker(cash=5000.0, positions={}, refuse={"A": "insufficient buying power"})
    phone = Phone()
    env.store.save_plan(_plan(["A", "B", "C", "D"]))
    rep = _real(b, env, tight, phone)
    assert set(b.qty) == {"B", "C"} and rep.outcome == "incomplete"
    assert phone.calls[-1][0] == "fail" and "insufficient buying power" in phone.calls[-1][1]
    b.refuse = {}
    _send(b, env, replace(decl, live=replace(decl.live, max_orders_per_day=3)), _plan(["A", "B", "C", "D"]))
    assert set(b.qty) == {"B", "C"}  # the refused order still counts towards the number of orders


def test_a_lasting_problem_is_an_alarm_once(env, decl):
    b = _broker(positions={}, not_fractionable={"B"})
    phone = Phone()
    env.store.save_plan(_plan(["A", "B"]))
    assert _real(b, env, decl, phone).outcome == "incomplete"
    _next_day(b, env, ["A", "B"])
    rep = _real(b, env, decl, phone, "day2")
    assert rep.outcome == "sent" and any(s == "B" for s, _ in rep.skipped)
    assert [k for k, _ in phone.calls] == ["fail", "ok"]  # a monitor stuck on "down" would hide the next problem


def test_an_order_without_an_answer_is_reported_and_three_stop_the_run(env, decl):
    from autotrader.live.broker import OrderUnanswered

    b = _broker(cash=5000.0, positions={})
    tried, real = [], b.submit

    def submit(req):
        tried.append(req.symbol)
        if req.symbol == "D":
            return real(req)
        raise OrderUnanswered("no answer from Alpaca (ReadTimeout)")

    b.submit = submit
    rep = _send(b, env, decl, _plan(["A", "D"]))
    assert rep.outcome == "incomplete" and set(b.qty) == {"D"}
    rep = _send(b, env, decl, _plan(["A", "B", "C", "KEEP", "D"]))
    assert rep.outcome == "halted" and tried[2:] == ["A", "B", "C"]


def test_yesterdays_last_trade_is_not_todays_price(env, decl):
    b = _broker(positions={})
    b.trade_times["A"] = pd.Timestamp("2026-12-11 15:59", tz="America/New_York")
    rep = _send(b, env, decl, _plan(["A", "B"]))
    assert set(b.qty) == {"B"} and any(s == "A" and "today" in why for s, why in rep.skipped)


def _no_answer():
    raise ConnectionError("no answer")


FRIDAY = pd.Timestamp("2026-12-11 15:59", tz="America/New_York")


@pytest.mark.parametrize("answer, why", [
    (lambda: Trade(15.0, FRIDAY + pd.Timedelta(days=3)), "+50% from yesterday's close"),
    (lambda: Trade(10.0, FRIDAY), "no trade seen today yet"),
    (lambda: None, "no fresh price"),
    (_no_answer, "no fresh price"),
], ids=["it moved", "it is old", "there is none", "no answer"])
def test_the_last_price_before_an_order_has_to_make_sense_too(env, decl, answer, why):
    b = _broker(positions={})
    asked, last_trade = [], b.last_trade

    def second_time(symbol):
        asked.append(symbol)
        return answer() if asked.count("A") == 2 and symbol == "A" else last_trade(symbol)

    b.last_trade = second_time
    rep = _send(b, env, decl, _plan(["A", "B"]))
    assert [r.symbol for r in b.submitted] == ["B"] and rep.outcome == "incomplete"
    skip, = env.store.skips_for(TODAY)
    assert skip["symbol"] == "A" and why in skip["reason"] and why in rep.reasons[0]
    assert [(ok, why in reason) for name, ok, reason in env.store.checks("test") if name == "price A"] == [
        (True, False), (False, True)]
    assert [it["symbol"] for it in env.store.intents_for(TODAY)] == ["B"]  # A was never sent


def test_buys_never_exceed_what_can_be_spent(env, decl):
    b = _broker(cash=5000.0, positions={})
    real = b.account

    def account():
        a = real()
        a.buying_power = 100.0  # the rest is reserved
        return a

    b.account = account
    _send(b, env, decl, _plan(["A", "B"]))
    assert [r.notional for r in b.submitted] == [99.0]


def test_the_message_says_what_is_held_and_what_waits(env, decl):
    names = [f"S{i:02d}" for i in range(25)]
    b = _broker(prices={s: 10.0 for s in names}, cash=5000.0, positions={})
    phone = Phone()
    env.store.save_plan(_plan(names, ref={s: 10.0 for s in names}))
    rep = _real(b, env, decl, phone)
    assert rep.outcome == "sent" and len(b.qty) == 15
    assert phone.calls == [("ok", "sent: holding 15 of 25 chosen stocks; bought 15; 10 waiting for tomorrow (daily limit)")]


# ---------------------------------------------------------------- companies that change

def test_a_holding_that_no_longer_trades_is_left_alone(env, decl):
    b = _broker(prices={s: 10.0 for s in ["A", "X", "Y", "Z"]}, positions={"X": 5.0, "Y": 5.0, "Z": 5.0},
                dead={"X", "Y", "Z"})
    rep = _send(b, env, decl, _plan(["A"]))
    assert rep.outcome == "sent" and [r.symbol for r in b.submitted] == ["A"]  # three dead names are not "bad data"
    assert {s for s, _ in rep.skipped} == {"X", "Y", "Z"}


def test_a_split_the_practice_account_ignored_is_accepted(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"A": 20.0}, {})
    b = _broker(prices={"A": 2.5, "B": 10.0}, positions={"A": 20.0}, splits={"A": [(TODAY, 4.0)]})
    rep = _send(b, env, decl, _plan(["A", "B"], ref={"A": 10.0, "B": 10.0}))
    assert rep.outcome == "sent", rep.reasons


def test_a_renamed_holding_is_recognised_by_its_exact_share_count(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"KEEP": 3.817264519, "OLD": 2.5}, {})
    b = _broker(prices={"NEWCO": 10.0, "OLD": 10.0, "A": 10.0}, positions={"NEWCO": 3.817264519, "OLD": 2.5})
    rep = _send(b, env, decl, _plan(["KEEP", "OLD", "A"]))
    assert rep.outcome == "sent", rep.reasons
    assert [r.symbol for r in b.submitted] == ["A"]  # NEWCO is KEEP under its new name: neither sold nor bought again
    assert env.store.latest_targets() == ["NEWCO", "OLD", "A"]


def test_two_differences_that_do_not_match_still_stop_the_run(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"KEEP": 3.8}, {})
    b = _broker(prices={"NEWCO": 10.0, "A": 10.0}, positions={"NEWCO": 3.9})
    rep = _send(b, env, decl, _plan(["KEEP", "A"]))
    assert rep.outcome == "refused" and b.submitted == []
    assert any("accept-holdings" in r for r in rep.reasons)  # and it says what to do


def test_a_vanished_holding_without_a_value_still_stops_the_run(env, decl):
    env.store.save_positions("2026-12-11T16:30:00-05:00", {"X": 5.0}, {})
    b = _broker(prices={"X": 10.0, "A": 10.0}, positions={"X": 4.0}, dead={"X"})
    assert _send(b, env, decl, _plan(["X", "A"])).outcome == "refused"


# ---------------------------------------------------------------- the end of a run

def test_holdings_that_lag_behind_the_fills_are_read_again(env, decl):
    b = _broker(cash=5000.0, positions={})
    real, stale = b.positions, []

    def positions():
        if b.qty and len(stale) < 3:  # the order has filled, but the list of holdings does not show it yet
            stale.append(1)
            return []
        return real()

    b.positions = positions
    assert _send(b, env, decl, _plan(["A"])).outcome == "sent"
    assert len(stale) == 3 and env.store.last_positions()[1] == {"A": 20.0}


def test_holdings_that_never_match_are_reported_and_stop_the_next_run(env, decl):
    b = _broker(positions={"KEEP": 5.5})
    real = b.submit

    def submit(req):
        o = real(req)
        b.qty.pop("KEEP", None)  # the practice account loses a holding
        return o

    b.submit = submit
    rep = _send(b, env, decl, _plan(["KEEP", "A"]))
    assert rep.outcome == "incomplete" and any("KEEP" in r and "do not match" in r for r in rep.reasons)
    _next_day(b, env, ["KEEP", "A"])
    rep = _real(b, env, decl, run_id="day2")
    assert rep.outcome == "refused" and len(b.submitted) == 1


def test_a_partly_filled_order_is_reported(env, decl):
    b = _broker(positions={}, partial_fill_symbols={"A"})
    rep = _send(b, env, decl, _plan(["A", "B"]))
    assert rep.outcome == "incomplete" and any(r.startswith("buy A: only part of it filled") for r in rep.reasons)


def test_an_unanswered_order_that_did_arrive_is_counted(env, decl):
    from autotrader.live.broker import OrderUnanswered

    b = _broker(positions={})
    real = b.submit

    def submit(req):
        real(req)
        raise OrderUnanswered("no answer from Alpaca (ReadTimeout)")

    b.submit = submit
    assert _send(b, env, decl, _plan(["A"])).outcome == "incomplete"
    b.submit = real
    _next_day(b, env, ["A"])
    rep = _real(b, env, decl, run_id="day2")
    assert rep.outcome == "sent" and len(b.submitted) == 1  # the fill is in the records, so nothing is bought twice


def test_an_order_still_open_from_an_earlier_run_counts_in_full(env, decl):
    tight = replace(decl, live=replace(decl.live, max_daily_fraction=0.08))  # room for two buys of $200
    b = _broker(cash=5000.0, positions={}, delay_fills=True)
    cid = client_order_id("paper-run", "2", TODAY, "A", "buy", 1)
    env.store.record_intent(OrderRequest("A", "buy", cid, notional=200.0), TODAY, 1)
    b.submit(OrderRequest("A", "buy", cid, notional=200.0))
    b.cancel = lambda oid: None  # it fills before the cancellation arrives
    b.submitted.clear()
    _send(b, env, tight, _plan(["A", "B", "C"]))
    assert [r.symbol for r in b.submitted] == ["B"]


def test_the_first_run_starts_the_records_and_a_dry_run_does_not(env, decl):
    b = _broker()
    _send(b, env, decl, _plan(["A"]), dry_run=True)
    assert env.store.last_positions()[0] is None
    seen, real = [], b.submit
    b.submit = lambda req: seen.append(env.store.last_positions()[1]) or real(req)
    _send(b, env, decl, _plan(["A"]))
    assert seen[0] == {"OLD": 20.0}
