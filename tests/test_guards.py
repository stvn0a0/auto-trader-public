"""Each safety check on its own, just inside and just outside its limit."""

import pandas as pd
import pytest

from autotrader.declarations import load_declarations
from autotrader.live import guards
from autotrader.live.broker import Account, AccountConfig, Asset, CalendarDay, Clock, Position, Trade
from autotrader.live.orders import build_orders
from autotrader.live.pause import should_pause
from autotrader.live.planner import Plan, make_plan
from autotrader.live.reconcile import reconcile
from autotrader.signals.registry import FeatureContext
from tests.test_live_core import _ctx
from tests.conftest import synthetic_panel

NY = "America/New_York"
TODAY = pd.Timestamp("2026-12-28")
LIVE = load_declarations().live


def _day(close="16:00"):
    return CalendarDay(TODAY, pd.Timestamp("2026-12-28 09:30", tz=NY), pd.Timestamp(f"2026-12-28 {close}", tz=NY))


def _clock(at, is_open=True):
    t = pd.Timestamp(f"2026-12-28 {at}", tz=NY)
    return Clock(t, is_open, t, t)


@pytest.mark.parametrize("config, words", [
    (AccountConfig(1, True, False), None),
    (AccountConfig(1, True, True), "suspended"),
    (AccountConfig(2, True, False), "borrowing"),
    (AccountConfig(4, True, False), "borrowing"),
    (AccountConfig(1, False, False), "short selling"),
])
def test_only_a_plain_cash_account_may_trade(config, words):
    res = guards.account_settings(config)
    assert res.ok == (words is None)
    assert words is None or words in res.reason


def test_the_kill_switch_is_a_file(tmp_path):
    assert guards.kill_switch(tmp_path / "STOP").ok
    (tmp_path / "STOP").write_text("", encoding="utf-8")
    assert not guards.kill_switch(tmp_path / "STOP").ok


def test_only_todays_finished_plan_may_be_sent():
    def plan(day, ready):
        return Plan(pd.Timestamp(day), "2", ["A"], True, "", pd.Timestamp("2026-12-24"), {}, ready=ready)
    assert guards.plan_ready(plan("2026-12-28", True), TODAY).ok
    assert "did not pass" in guards.plan_ready(plan("2026-12-28", False), TODAY).reason
    assert "not 2026-12-28" in guards.plan_ready(plan("2026-12-29", True), TODAY).reason
    assert "no plan" in guards.plan_ready(None, TODAY).reason
    assert not any(guards.plan_ready(p, TODAY).ok for p in (plan("2026-12-28", False), plan("2026-12-29", True), None))


@pytest.mark.parametrize("at, close, ok", [
    ("09:44:59", "16:00", False), ("09:45:00", "16:00", True), ("15:30:00", "16:00", True), ("15:30:01", "16:00", False),
    ("12:30:00", "13:00", True), ("12:30:01", "13:00", False),   # the day before a holiday closes early
])
def test_orders_leave_only_inside_the_sending_window(at, close, ok):
    assert guards.market_window(_clock(at), _day(close), LIVE).ok == ok


def test_a_closed_market_is_outside_the_window_at_any_hour():
    assert not guards.market_window(_clock("11:00", is_open=False), _day(), LIVE).ok
    assert not guards.market_window(_clock("11:00"), None, LIVE).ok


@pytest.mark.parametrize("last, ref, ok", [
    (114.0, 100.0, True), (116.0, 100.0, False), (86.0, 100.0, True), (84.0, 100.0, False),
    (None, 100.0, False), (100.0, None, False), (100.0, 0.0, False),
])
def test_a_price_must_be_known_and_near_yesterdays(last, ref, ok):
    assert guards.price_check("A", last, ref, 0.15).ok == ok


def test_yesterdays_trade_says_nothing_about_today():
    trade = lambda day: Trade(10.0, pd.Timestamp(f"{day} 15:59", tz=NY))  # noqa: E731
    assert guards.traded_today("A", trade("2026-12-28"), TODAY).ok
    assert not guards.traded_today("A", trade("2026-12-24"), TODAY).ok


def test_only_what_is_held_may_be_sold():
    positions = [Position("A", 0.5, 10.0), Position("B", 0.0, 0.0), Position("C", -1.0, -10.0)]
    assert [guards.held(s, positions).ok for s in "ABCD"] == [True, False, False, False]


def test_size_limits_on_a_5000_dollar_account():
    """8% an order is $400, 60% a day is $3,000, and 60 orders a day."""
    def check(notional, traded=0.0, orders=0):
        return guards.size_limits(notional, 5000.0, traded, orders, LIVE)
    assert check(400.0).ok
    assert not check(400.01).ok and not check(400.01).waits        # too big is a fault
    assert check(200.0, traded=2800.0).ok
    assert not check(200.0, traded=2800.01).ok and check(200.0, traded=2800.01).waits   # used up for today, so it waits
    assert check(200.0, orders=59).ok
    assert not check(200.0, orders=60).ok and check(200.0, orders=60).waits


def test_a_stock_the_broker_will_not_trade_is_left_out():
    decl = load_declarations()
    plan = Plan(TODAY, "2", ["OK", "HALTED"], True, "", pd.Timestamp("2026-12-24"), {}, ready=True)
    _, buys, skipped = build_orders(plan, [], Account(5000.0, 5000.0), lambda s: Asset(s, s != "HALTED", True), decl, "paper-run", 1)
    assert [b.symbol for b in buys] == ["OK"] and skipped == [("HALTED", "not tradable at the broker")]


def test_twenty_dollars_is_enough_for_a_buy():
    decl = load_declarations()
    plan = Plan(TODAY, "2", ["A"], True, "", pd.Timestamp("2026-12-24"), {}, ready=True)
    amounts = [[b.notional for b in build_orders(plan, [], Account(e, e), lambda s: Asset(s, True, True), decl, "x", 1)[1]]
               for e in (500.0, 499.0)]
    assert amounts == [[20.0], []]


def test_the_pause_needs_a_full_window_and_a_real_shortfall():
    days = pd.bdate_range("2026-12-28", periods=64)
    flat = pd.Series(100.0, index=days)
    def account(last):
        return pd.Series([100.0] * 63 + [last], index=days)
    assert should_pause(account(89.0), flat, -0.10, 63)[0]
    assert not should_pause(account(91.0), flat, -0.10, 63)[0]
    assert not should_pause(account(89.0).iloc[1:], flat, -0.10, 63)[0]   # 63 closes are only 62 sessions apart


def test_small_differences_are_a_dollar_or_less():
    def ok(extra):
        return reconcile({"A": 10.0 + extra}, {"A": 10.0}, [], {}, {"A": 100.0}, tolerance=1.0).ok
    assert ok(0.009) and ok(-0.009) and not ok(0.011) and not ok(-0.011)
    assert not reconcile({"A": 10.001}, {"A": 10.0}, [], {}, {}, tolerance=1.0).ok   # no price: its value is unknown


def test_two_changes_of_name_at_once_and_two_alike():
    price = {"N1": 5.0, "N2": 5.0}
    both = reconcile({"N1": 1.25, "N2": 2.75}, {"O1": 1.25, "O2": 2.75}, [], {}, price, 1.0)
    assert both.ok and both.renamed == {"O1": "N1", "O2": "N2"} and "O1 is now called N1" in both.explained
    alike = reconcile({"N1": 1.25}, {"O1": 1.25, "O2": 1.25}, [], {}, price, 1.0)
    assert not alike.ok and alike.renamed == {}
    grown = reconcile({"A": 1.25}, {"A": 0.5, "O1": 1.25}, [], {}, {"A": 5.0}, 1.0)   # A was held before, so it is no new name
    assert not grown.ok and grown.renamed == {}


def test_a_day_without_splits_mentions_none():
    res = reconcile({"A": 3.0}, {"A": 2.0}, [("A", "buy", 1.0)], {}, {"A": 5.0}, 1.0)
    assert res.ok and res.explained == ["A: recorded buy fill of 1"]


def test_the_plan_says_what_changes_and_why():
    decl = load_declarations()
    p = synthetic_panel(n_days=420, n_stocks=60, seed=21)
    ctx, last = _ctx(p, decl), p.sessions[-1]
    first = make_plan(ctx, "2", [], last + pd.Timedelta(days=1), decl, decide_on=[last])
    assert not first.ready   # only the evening job may call it ready, after its checks
    assert first.changed and first.targets and all(f"buy {s}: ranked" in first.summary for s in first.targets)
    again = make_plan(ctx, "2", first.targets, last + pd.Timedelta(days=1), decl, decide_on=[last])
    assert not again.changed and again.summary.endswith("  no changes") and "buy" not in again.summary and "sell" not in again.summary
    ranks = ctx.score_frame("2", [last]).iloc[0]
    worst = ranks.idxmin()
    out = make_plan(ctx, "2", [worst, "GONE"], last + pd.Timedelta(days=1), decl, decide_on=[last])
    assert f"sell {worst}: fell to {ranks[worst]:.0%}, below the top third" in out.summary
    assert "sell GONE: no longer eligible" in out.summary and "no changes" not in out.summary
    left = first.targets[0]   # it leaves the index: its scores go blank, whatever its price does
    members = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    members.loc[members["symbol"] == left, "end"] = p.sessions[-3]
    after = make_plan(FeatureContext(p, members, decl, market=p.symbols[0], min_dollar_volume=0.0), "2", first.targets,
                      last + pd.Timedelta(days=1), decl, decide_on=[last])
    assert left not in after.targets and f"sell {left}: no longer eligible" in after.summary
    kept = make_plan(ctx, "2", first.targets, last + pd.Timedelta(days=1), decl, decide_on=[last], quiet=first.targets[:1])
    assert f"no price for now, so kept: {first.targets[0]}" in kept.summary and "no price" not in again.summary
