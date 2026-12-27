import numpy as np
import pandas as pd
import pytest

from autotrader.bench.portfolio import select_targets, select_targets_idx
from autotrader.bench.simulator import BenchData, simulate
from autotrader.declarations import load_declarations


@pytest.fixture(scope="module")
def decl():
    return load_declarations()


def _scores(n, symbols=None):
    symbols = symbols or [f"S{i:03d}" for i in range(n)]
    return pd.Series(np.arange(1, n + 1) / n, index=symbols)


def test_slots_fill_from_top_tenth_only(decl):
    s = _scores(300)
    picked = select_targets(s, [], decl.portfolio)
    assert len(picked) == 25
    assert all(s[p] >= 0.9 for p in picked)
    assert picked[0] == "S299"  # highest score first
    small = select_targets(_scores(100), [], decl.portfolio)
    assert len(small) == 11  # only 11 names are in the top tenth of 100; the rest stays cash


def test_holding_kept_inside_top_third(decl):
    s = _scores(300)
    keep, drop = "S209", "S179"  # ranks 0.70 and 0.60
    picked = select_targets(s, [keep, drop], decl.portfolio)
    assert keep in picked and drop not in picked
    assert picked[0] == keep and len(picked) == 25


def test_cash_when_nothing_qualifies(decl):
    s = pd.Series([np.nan, np.nan], index=["A", "B"])
    assert select_targets(s, ["A"], decl.portfolio) == []


def _data(opens: dict, closes: dict | None = None, start="2024-01-01"):
    o = pd.DataFrame(opens, index=pd.bdate_range(start, periods=len(next(iter(opens.values())))), dtype=float)
    c = o.copy() if closes is None else pd.DataFrame(closes, index=o.index, dtype=float)
    return BenchData.from_frames(tr_open=o, tri=c.ffill())


def _flat_scores(data, decision_dates, ranks: dict):
    return pd.DataFrame([ranks] * len(decision_dates), index=decision_dates)


def test_new_holding_is_one_twentyfifth(decl):
    data = _data({"A": [10.0] * 10, "B": [20.0] * 10})
    d0 = data.sessions[0]
    scores = _flat_scores(data, [d0], {"A": 1.0, "B": 0.5})
    res = simulate(data, scores, [d0], decl, cost_bps=5)
    t1 = data.sessions[1]
    held = res.holdings[t1]
    assert held == ["A"]
    expected_value = 5000 * 0.04 / (1 + 0.0005)
    assert res.position_values.loc[t1, "A"] == pytest.approx(expected_value)
    assert res.equity.loc[t1] == pytest.approx(5000 - 200 + expected_value)


def test_costs_reduce_equity_exactly(decl):
    data = _data({"A": [10.0, 10.0, 11.0, 11.0, 11.0, 11.0]})
    d0, d2 = data.sessions[0], data.sessions[2]
    scores = pd.DataFrame({"A": [1.0, np.nan]}, index=[d0, d2])
    res = simulate(data, scores, [d0, d2], decl, cost_bps=5)
    units = 200 / (10 * 1.0005)
    cash = 4800 + units * 11 * (1 - 0.0005)  # sold at the next open after the second decision
    assert res.equity.iloc[-1] == pytest.approx(cash)
    assert len(res.trades) == 2


def test_gap_skip_then_retry(decl):
    # B opens 20% above the previous close on the trade day, so the buy waits a day
    opens = {"A": [10.0] * 6, "B": [10.0, 12.0, 12.0, 12.0, 12.0, 12.0]}
    closes = {"A": [10.0] * 6, "B": [10.0, 12.0, 12.0, 12.0, 12.0, 12.0]}
    data = _data(opens, closes)
    d0 = data.sessions[0]
    scores = _flat_scores(data, [d0], {"A": 0.95, "B": 1.0})
    res = simulate(data, scores, [d0], decl, cost_bps=0)
    assert res.holdings[data.sessions[1]] == ["A"]
    assert set(res.holdings[data.sessions[2]]) == {"A", "B"}
    assert res.skipped == 1


def test_halt_carries_price_but_permanent_stop_applies_rule(decl):
    n = 12
    a = [10.0] * n
    halted = [10.0, 10.0, 10.0, np.nan, np.nan, 10.0] + [10.0] * (n - 6)
    stops = [10.0] * 5 + [np.nan] * (n - 5)
    data = _data({"A": a, "H": halted, "Z": stops})
    d0 = data.sessions[0]
    scores = _flat_scores(data, [d0], {"A": 1.0, "H": 0.99, "Z": 0.98})
    res = simulate(data, scores, [d0], decl, cost_bps=0)
    events = res.delisting_events
    assert list(events["symbol"]) == ["Z"]
    assert events["loss"].iloc[0] == 1.0
    assert res.position_values.loc[data.sessions[4], "H"] == pytest.approx(200.0)  # halted: carried at last price
    assert res.equity.iloc[-1] == pytest.approx(5000 - 200)

    record = pd.DataFrame({"symbol": ["Z"], "last_date": [data.sessions[4]], "reason": ["cash_takeover"],
                           "source": ["test"]})
    res2 = simulate(data, scores, [d0], decl, cost_bps=0, delistings=record)
    assert res2.delisting_events["loss"].iloc[0] == 0.0
    assert res2.equity.iloc[-1] == pytest.approx(5000)


def test_monthly_turnover_counts_sells(decl):
    data = _data({"A": [10.0] * 30, "B": [10.0] * 30}, start="2024-01-01")
    dates = [data.sessions[0], data.sessions[10]]
    scores = pd.DataFrame([{"A": 1.0, "B": 0.1}, {"A": 0.1, "B": 1.0}], index=dates)
    res = simulate(data, scores, dates, decl, cost_bps=0)
    assert res.monthly_turnover.iloc[0] == pytest.approx(200 / 5000, rel=0.05)


from hypothesis import given, settings
from hypothesis import strategies as st


@settings(max_examples=200, deadline=None)
@given(st.lists(st.one_of(st.none(), st.floats(0.0, 1.0)), min_size=1, max_size=80),
       st.lists(st.integers(0, 79), max_size=30, unique=True))
def test_live_and_bench_slot_rules_agree(values, prev_idx):
    decl = load_declarations()
    symbols = [f"S{i:03d}" for i in range(len(values))]
    row = np.array([np.nan if v is None else v for v in values])
    prev_idx = [i for i in prev_idx if i < len(values)]
    a = select_targets(pd.Series(row, index=symbols), [symbols[i] for i in prev_idx], decl.portfolio)
    b = select_targets_idx(row, prev_idx, decl.portfolio)
    assert a == [symbols[i] for i in b]
