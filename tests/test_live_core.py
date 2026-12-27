import pandas as pd
import pytest

from autotrader.bench.simulator import BenchData, simulate
from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.live.broker import Account, Asset, Position
from autotrader.live.orders import build_orders, client_order_id
from autotrader.live.planner import Plan, is_week_end, make_plan
from autotrader.live.reconcile import reconcile
from autotrader.live.state import StateStore
from autotrader.signals.registry import FeatureContext
from tests.conftest import synthetic_panel


@pytest.fixture(scope="module")
def decl():
    return load_declarations()


def _ctx(p, decl):
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    return FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)


def test_live_targets_equal_bench_targets(decl):
    p = synthetic_panel(n_days=420, n_stocks=60, seed=21)
    ctx = _ctx(p, decl)
    cal = TradingCalendar(p.sessions)
    decisions = cal.week_end_sessions(p.sessions[300], p.sessions[330])
    scores = ctx.score_frame("2", decisions)
    sim = simulate(BenchData.from_context(ctx), scores, decisions, decl, cost_bps=5)
    prev = []
    for d in decisions:
        live_ctx = _ctx(p.as_of(d), decl)
        plan = make_plan(live_ctx, "2", prev, cal.next(d), decl, decide_on=[d])
        assert plan.targets == sim.targets[d], d
        prev = plan.targets


def test_plan_carries_targets_off_rebalance_day(decl):
    p = synthetic_panel(n_days=300, n_stocks=30, seed=22)
    ctx = _ctx(p, decl)
    plan = make_plan(ctx, "2", ["S005", "S006"], p.sessions[-1] + pd.Timedelta(days=1), decl, decide_on=[])
    assert plan.targets == ["S005", "S006"] and not plan.changed
    assert plan.data_through == p.sessions[-1]
    assert "S005" in plan.ref_prices


def test_is_week_end_uses_the_calendar():
    cal = TradingCalendar(pd.bdate_range("2024-03-18", "2024-04-05").drop(pd.Timestamp("2024-03-29")))
    assert is_week_end(pd.Timestamp("2024-03-28"), cal)
    assert not is_week_end(pd.Timestamp("2024-03-27"), cal)


def test_state_store_round_trips(tmp_path):
    st = StateStore(tmp_path / "state.sqlite")
    plan = Plan(pd.Timestamp("2026-12-14"), "2", ["A", "B"], True, "summary", pd.Timestamp("2026-12-11"),
                {"A": 10.0}, ready=True)
    st.save_plan(plan)
    assert st.plan_for("2026-12-14").targets == ["A", "B"]
    assert st.latest_targets() == ["A", "B"]
    st.set_pause(True, "behind the index")
    assert st.pause_state() == (True, "behind the index")
    st.save_positions("2026-12-14T16:00", {"A": 1.5})
    assert st.last_positions()[1] == {"A": 1.5}


def test_a_plan_can_make_up_for_missed_weeks(decl):
    """Two rankings at once, each from its own closes, give what two evenings would have given."""
    p = synthetic_panel(n_days=420, n_stocks=60, seed=21)
    cal = TradingCalendar(p.sessions)
    first, second = cal.week_end_sessions(p.sessions[300], p.sessions[315])[:2]
    after_first = make_plan(_ctx(p.as_of(first), decl), "2", [], cal.next(first), decl, decide_on=[first])
    after_second = make_plan(_ctx(p.as_of(second), decl), "2", after_first.targets, cal.next(second), decl, decide_on=[second])
    late = make_plan(_ctx(p.as_of(cal.next(second)), decl), "2", [], cal.offset(second, 2), decl, decide_on=[first, second])
    assert late.targets == after_second.targets
    assert str(second.date()) in late.summary  # the plan says which closes decided


def test_split_explained_not_halted():
    res = reconcile({"A": 20.0}, {"A": 10.0}, fills=[], splits={"A": 2.0}, prices={"A": 5.0}, tolerance=1.0)
    assert res.ok and any("split" in e for e in res.explained)


def test_fills_explained_and_unexplained_difference_halts():
    ok = reconcile({"A": 12.0, "B": 1.0}, {"A": 10.0}, fills=[("A", "buy", 2.0), ("B", "buy", 1.0)],
                   splits={}, prices={"A": 5.0, "B": 7.0}, tolerance=1.0)
    assert ok.ok
    bad = reconcile({"A": 15.0}, {"A": 10.0}, fills=[], splits={}, prices={"A": 5.0}, tolerance=1.0)
    assert not bad.ok and "A" in bad.unexplained[0]


def test_a_split_the_account_did_not_apply_is_explained():
    res = reconcile({"A": 10.0}, {"A": 10.0}, fills=[], splits={"A": 2.0}, prices={"A": 5.0}, tolerance=1.0)
    assert res.ok and any("did not apply" in e for e in res.explained)
    assert not reconcile({"A": 14.0}, {"A": 10.0}, [], {"A": 2.0}, {"A": 5.0}, 1.0).ok


def test_a_new_name_needs_the_exact_and_only_match():
    price = {"NEW": 5.0, "OTHER": 5.0}
    assert reconcile({"NEW": 1.234567891}, {"OLD": 1.234567891}, [], {}, price, 1.0).renamed == {"OLD": "NEW"}
    assert not reconcile({"NEW": 1.234567}, {"OLD": 1.234567891}, [], {}, {"NEW": 5000000.0}, 1.0).ok
    assert not reconcile({"NEW": 7.0}, {"OLD": 7.0}, [], {}, price, 1.0).ok  # whole numbers can agree by chance
    two = reconcile({"NEW": 1.5, "OTHER": 1.5}, {"OLD": 1.5}, [], {}, price, 1.0)
    assert not two.ok and two.renamed == {}


def _plan(targets):
    return Plan(pd.Timestamp("2026-12-14"), "2", targets, True, "", pd.Timestamp("2026-12-11"), {}, ready=True)


def test_sell_uses_broker_qty_and_buy_sizes(decl):
    positions = [Position("OLD", 3.3333, 100.0), Position("KEEP", 1.0, 200.0)]
    sells, buys, skipped = build_orders(_plan(["KEEP", "NEW"]), positions, Account(5000.0, 4700.0),
                                        lambda s: Asset(s, True, True), decl, "paper-run", attempt=1)
    assert [(o.symbol, o.qty) for o in sells] == [("OLD", 3.3333)]
    assert [(o.symbol, o.notional) for o in buys] == [("NEW", 200.0)]
    assert buys[0].client_order_id == client_order_id("paper-run", "2", pd.Timestamp("2026-12-14"), "NEW", "buy", 1)
    assert skipped == []


def test_buy_skips_small_and_unfractionable(decl):
    sells, buys, skipped = build_orders(_plan(["NF", "SMALL"]), [], Account(400.0, 400.0),
                                        lambda s: Asset(s, True, s != "NF"), decl, "paper-run", attempt=1)
    assert buys == [] and {s for s, _ in skipped} == {"NF", "SMALL"}
