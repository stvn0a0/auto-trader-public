"""Synthetic-only tests for the offline comparison. No network, keys, or holdout data."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autotrader.bench.simulator import simulate
from autotrader.data import alpaca_history as history
from autotrader.declarations import load_declarations
from autotrader.panel import build_panel
from autotrader.research import alpaca_slots, slot_comparison
from autotrader.signals.registry import FeatureContext


# This small real-session slice spans a holiday: Friday's decision fills Tuesday.
DAYS = history.expected_sessions()
DAYS = DAYS[(DAYS >= "2017-01-06") & (DAYS <= "2017-01-18")]
EX = DAYS[-2]
FEE = 0.0005


def fixture(close, *, opening=99.0, dividend=1.0, prior_split=False, missing=False):
    rows = []
    for s in ("X", "Y", "SPY"):
        for d in DAYS:
            if missing and s == "X" and d == EX:
                continue
            o = c = 100.0
            if s == "X" and d >= EX:
                o, c = (opening if d == EX else close), close
            if s == "X" and prior_split and d >= DAYS[3]:
                o, c = o / 2, c / 2
            rows.append([d, s, o, max(o, c), min(o, c), c, 1_000_000])
    actions = [[EX, "X", "dividend", dividend / (2 if prior_split else 1)]] if dividend else []
    if prior_split:
        actions.append([DAYS[3], "X", "split", 2.0])
    return {"bars": pd.DataFrame(rows, columns=history.BAR_COLS),
            "actions": history.to_frame(actions, history.ACT_COLS),
            "membership": pd.DataFrame({"symbol": ["X", "Y"], "start": DAYS[0], "end": DAYS[-1]}),
            "review_actions": pd.DataFrame(columns=history.REVIEW_COLS)}


def compare(monkeypatch, frames, picks):
    """Exercise the actual runner, replacing only the verified input and the rank signal."""
    seen = {}

    def scores(self, rung, dates):
        assert rung == "2" and list(dates) == [DAYS[0], DAYS[-3]]
        return pd.DataFrame([{s: float(s in target) for s in self.raw.symbols}
                             for target in picks], index=dates)

    def trace(data, scores, decisions, settings, cost, **kwargs):
        run = simulate(data, scores, decisions, settings, cost, **kwargs)
        seen[settings.portfolio.slots] = run
        return run

    monkeypatch.setattr(alpaca_slots, "load_snapshot", lambda _: (
        frames, DAYS, {"quality": {}, "snapshot_sha256": {}}))
    monkeypatch.setattr(FeatureContext, "score_frame", scores)
    monkeypatch.setattr(slot_comparison, "simulate", trace)
    out = alpaca_slots.compare(None)
    assert out["holdout_accessed"] is False and out["weekly_decisions"] == 2
    assert set(seen) == {25, 50}
    return seen, out


@pytest.mark.parametrize("prior_split", [False, True])
def test_ex_date_sale_and_replacement_order_do_not_see_close(monkeypatch, prior_split):
    for close in (90., 110.):
        runs, _ = compare(monkeypatch, fixture(close, prior_split=prior_split), ["X", "Y"])
        for cap, run in runs.items():
            allocation = 5000 / cap
            shares = allocation / (1 + FEE) / 100
            # Cash dividend belongs to the seller. It is not part of the traded notional.
            sale = shares * 99
            after_exit = 5000 - allocation + sale * (1 - FEE) + shares * 1
            assert list(run.trades.side) == ["buy", "sell", "buy"]
            assert list(run.trades.date) == [DAYS[1], EX, EX]
            assert run.trades.value.iloc[1] == pytest.approx(sale)
            assert run.trades.value.iloc[2] == pytest.approx(after_exit / cap)
            assert run.equity.at[EX] == pytest.approx(after_exit - after_exit / cap * FEE / (1 + FEE))


def test_gap_decision_never_uses_ex_date_close(monkeypatch):
    # Old open*(1+D/close) = 85.05 or 84.84: one passes the 15% gap rule, one fails.
    # The tradable opening print is 84 in both and must be rejected in both.
    for close in (80., 100.):
        runs, _ = compare(monkeypatch, fixture(close, opening=84.), ["Y", "YX"])
        for run in runs.values():
            assert run.skipped == 1
            assert "X" not in run.holdings[EX]
            assert run.trades.iloc[-1].date == DAYS[-1]


def test_held_receives_one_dividend_at_close_new_buyer_gets_none(monkeypatch):
    for close in (90., 110.):
        held, _ = compare(monkeypatch, fixture(close), ["X", "XY"])
        bought, _ = compare(monkeypatch, fixture(close), ["Y", "XY"])
        for cap, run in held.items():
            shares = 5000 / cap / (1 + FEE) / 100
            assert run.trades.iloc[-1].value == pytest.approx((5000 - 5000 / cap + shares * 100) / cap)
            assert run.position_values.at[EX, "X"] == pytest.approx(shares * (close + 1))
            assert run.position_values.at[DAYS[-1], "X"] == pytest.approx(shares * (close + 1))
            entry = bought[cap]
            assert entry.position_values.at[EX, "X"] == pytest.approx(
                entry.trades.iloc[-1].value / (1 + FEE) * close / 99)


def test_spy_no_entitlement_on_first_buy_and_reinvest_later():
    frames = fixture(100.)
    frames["actions"] = history.to_frame([[DAYS[1], "SPY", "dividend", 4.],
                                          [EX, "SPY", "dividend", 2.]], history.ACT_COLS)
    panel = build_panel(frames["bars"], frames["actions"], DAYS)
    ctx = FeatureContext(panel, frames["membership"], load_declarations())
    ctx.tr_open = None  # the legacy close-scaled series must not be a fill price
    marks = alpaca_slots.spy_benchmark(ctx, DAYS, 5000, 5)
    assert marks.iloc[0] == 5000
    assert marks.iloc[1] == pytest.approx(5000 / 1.0005)
    assert marks.iloc[-1] == pytest.approx(5000 * 1.02 / 1.0005)


def test_unpriced_action_stops_instead_of_reinvesting_at_a_stale_close(monkeypatch):
    with pytest.raises(history.DataError, match="X.*2017-01-17"):
        compare(monkeypatch, fixture(110., missing=True), ["X", "XY"])


def test_legacy_unmodeled_exposure_gate_kept(monkeypatch):
    f = fixture(100.)
    f["review_actions"] = pd.DataFrame([[EX, "X", "spin_offs", "ex_or_effective_date"]],
                                       columns=history.REVIEW_COLS)
    _, out = compare(monkeypatch, f, ["X", "Y"])
    assert out["status"] == "review_required_action_or_delisting_exposure"
    for row in out["portfolios_by_maximum_slots"].values():
        assert row["unmodeled_actions_while_held"][0]["symbol"] == "X"


def test_sale_credit_is_not_spendable_at_the_same_open():
    """If cash is exhausted, even a known entitlement cannot pay for a replacement."""
    f = fixture(110.)
    panel = build_panel(f["bars"], f["actions"], DAYS)
    data = alpaca_slots.opening_data(panel)
    d = load_declarations()
    d = replace(d, portfolio=replace(d.portfolio, slots=1, new_holding_fraction=1.0))
    scores = pd.DataFrame({"X": [1., 0.], "Y": [0., 1.]}, index=[DAYS[0], DAYS[-3]])
    run = simulate(data, scores, scores.index, d, 0)
    assert list(run.trades.value) == pytest.approx([5000, 4950, 4950])
    assert run.dividend_to_cash == pytest.approx(50)
    assert run.dividend_reinvested == 0
    assert run.position_values.at[EX, "Y"] == pytest.approx(4950)
    assert run.equity.at[EX] == pytest.approx(5000)


def test_split_only_and_legacy_agree_when_no_dividends():
    d = load_declarations()
    ctx = slot_comparison.synthetic_context(d)
    before, _ = slot_comparison.paired_runs(ctx, d)
    after, _ = slot_comparison.paired_runs(ctx, d, execution_data=alpaca_slots.opening_data(ctx.raw))
    for cap in (25, 50):
        assert before[cap].targets == after[cap].targets
        assert before[cap].holdings == after[cap].holdings
        pd.testing.assert_series_equal(before[cap].equity, after[cap].equity, rtol=1e-11)
        pd.testing.assert_frame_equal(before[cap].trades, after[cap].trades, rtol=1e-11)
        assert before[cap].costs_paid == pytest.approx(after[cap].costs_paid)
        assert after[cap].dividend_reinvested == 0 and after[cap].dividend_to_cash == 0


def test_closed_days_and_holdout_gate_remain_intact():
    from autotrader.calendar import TradingCalendar

    sessions = history.expected_sessions()
    cal = TradingCalendar(sessions)
    decisions = cal.week_end_sessions(history.EVAL, history.END)
    decisions = decisions[decisions < history.END]
    assert len(sessions) == 2264 and len(decisions) == 417
    assert decisions[0] == pd.Timestamp("2017-01-06")
    assert cal.next(decisions[0]) == pd.Timestamp("2017-01-09")
    assert cal.next(decisions[-1]) == pd.Timestamp("2024-12-30")
    assert sessions[-1] == history.END < load_declarations().lock.start
    assert len(sessions[sessions >= decisions[0]]) == 2009


@pytest.mark.parametrize("field,value", [("dividend", -1), ("split", 2), ("open", np.inf), ("close", 0)])
def test_bad_action_or_price_cannot_reach_execution(field, value):
    f = fixture(110.)
    panel = build_panel(f["bars"], f["actions"], DAYS)
    getattr(panel, field).loc[EX, "X"] = value
    with pytest.raises(history.DataError):
        alpaca_slots.opening_data(panel)


def test_skipped_sale_retains_entitlement_then_disposes_of_reinvested_shares(monkeypatch):
    runs, _ = compare(monkeypatch, fixture(90., opening=80.), ["X", "Y"])
    for cap, result in runs.items():
        initial = 5000 / cap / (1 + FEE) / 100
        assert result.skipped == 1
        assert "X" in result.holdings[EX] and "X" not in result.holdings[DAYS[-1]]
        assert result.dividend_reinvested == pytest.approx(initial)
        assert result.dividend_to_cash == 0
        sale = result.trades[result.trades.side.eq("sell")].iloc[0]
        assert sale.date == DAYS[-1] and sale.value == pytest.approx(initial * 91)


def test_unheld_action_still_flags_potential_rank_impact(monkeypatch):
    f = fixture(100.)
    f["review_actions"] = pd.DataFrame([[EX, "Y", "spin_offs", "ex_or_effective_date"]],
                                       columns=history.REVIEW_COLS)
    _, out = compare(monkeypatch, f, ["X", "X"])
    assert out["status"] == "review_required_unmodeled_ranking_or_price_gaps"
    assert out["unmodeled_review_rows_including_aliases"] == 1
    for row in out["portfolios_by_maximum_slots"].values():
        assert not row["unmodeled_actions_while_held"]
