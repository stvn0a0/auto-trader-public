import json
from dataclasses import replace

import pandas as pd
import pytest

from autotrader.bench.simulator import BenchData, simulate
from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.research import slot_comparison as compare


def test_same_dates_scores_and_costs_and_25_matches_declared_baseline(monkeypatch):
    decl = load_declarations()
    ctx = compare.synthetic_context(decl)
    calls = []

    def spy(data, scores, decisions, settings, cost_bps, **kwargs):
        calls.append((data, scores, decisions, settings, cost_bps, kwargs))
        return simulate(data, scores, decisions, settings, cost_bps, **kwargs)

    monkeypatch.setattr(compare, "simulate", spy)
    runs, baseline_yardstick = compare.paired_runs(ctx, decl)
    a, b = calls
    assert a[0] is b[0] and a[1] is b[1] and a[2] is b[2]
    assert a[3] is decl and a[4:] == b[4:]
    assert b[3] == replace(decl, portfolio=replace(decl.portfolio, slots=50, new_holding_fraction=0.02))
    assert set(runs) == {25, 50}
    for slots, result in runs.items():
        assert result.equity.index.equals(baseline_yardstick.equity.index)
        assert max(map(len, result.targets.values())) == slots
        assert result.equity.iloc[0] == decl.live.paper_equity
        assert result.equity.index.max() < decl.lock.start
        # The first fill tests both the declared 4% and alternative 2% new-name sizing.
        assert result.trades.iloc[0].value == decl.live.paper_equity / slots
    cal = TradingCalendar(ctx.sessions)
    end = cal.previous(decl.lock.start)
    decisions = cal.week_end_sessions(decl.data.first_decision, end)
    decisions = decisions[decisions < end]
    stock = simulate(BenchData.from_context(ctx), ctx.score_frame("2", decisions), decisions,
                     decl, decl.costs.one_way_bps, end=end)
    pd.testing.assert_series_equal(runs[25].equity, stock.equity)
    pd.testing.assert_frame_equal(runs[25].trades, stock.trades)
    pd.testing.assert_series_equal(runs[25].monthly_turnover, stock.monthly_turnover)


def test_holdout_rejected_before_scores_or_simulation(monkeypatch):
    decl = load_declarations()
    ctx = compare.synthetic_context(decl)
    monkeypatch.setattr(type(ctx), "sessions", property(lambda self: pd.DatetimeIndex([decl.lock.start])))
    monkeypatch.setattr(ctx, "score_frame", lambda *args: pytest.fail("must not compute holdout scores"))
    with pytest.raises(ValueError, match="locked"):
        compare.paired_runs(ctx, decl)


def test_main_outputs_comparable_synthetic_metrics_only(capsys):
    assert compare.main([]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dataset"].startswith("synthetic only")
    assert out["holdout"] == "not accessed"
    assert out["spy"].startswith("not compared")
    for row in [*out["portfolios_by_slot_cap"].values(), out["equal_weight_synthetic"]]:
        assert {"net_return", "annualized_net_return", "max_drawdown", "mean_monthly_sell_turnover"} <= row.keys()

def test_50_slots_does_not_expand_the_entry_cutoff():
    decl = load_declarations()
    ctx = compare.synthetic_context(decl)
    symbols = ctx.raw.symbols[:250]
    intervals = pd.DataFrame({"symbol": symbols, "start": ctx.sessions[0], "end": pd.NaT})
    narrower = compare.FeatureContext(ctx.raw.select(symbols), intervals, decl)
    runs, _ = compare.paired_runs(narrower, decl)
    first = min(runs[50].targets)
    # Ranks 0.90 through 1.00 inclusive admit 26 names, not 50.
    assert len(runs[25].targets[first]) == 25
    assert len(runs[50].targets[first]) == 26
    assert set(runs[25].targets[first]) < set(runs[50].targets[first])


def test_the_pause_level_is_measured_like_the_paper_account():
    """Practice accounts pay no dividends, so the account and SPY are both followed on price changes alone.
    The stocks picked stay the same: rankings use dividends, in the backtest and live."""
    from autotrader.research import alpaca_slots

    decl = load_declarations()
    ctx = compare.synthetic_context(decl)
    ctx.raw.dividend.iloc[::60] = 0.4
    members = pd.DataFrame({"symbol": ctx.raw.symbols, "start": ctx.sessions[0], "end": pd.NaT})
    ctx = compare.FeatureContext(ctx.raw, members, decl, market="SIM000")
    paid, _ = alpaca_slots.paired_runs(ctx, decl, execution_data=alpaca_slots.opening_data(ctx.raw))
    account, spy = alpaca_slots.price_only_curves(ctx, decl, None)
    assert account.iloc[-1] < paid[25].equity.iloc[-1]
    assert account.index.equals(paid[25].equity.index)
    last, first = ctx.raw.close["SIM000"].loc[account.index[-1]], ctx.raw.close["SIM000"].loc[account.index[0]]
    assert spy.iloc[-1] / spy.iloc[0] == pytest.approx(last / first)
