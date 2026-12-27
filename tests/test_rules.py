import numpy as np
import pandas as pd
import pytest

from autotrader.declarations import load_declarations
from autotrader.research import rules


@pytest.fixture(scope="module")
def r():
    return load_declarations().rules


def _series(mean, sd, n, seed=0):
    x = np.random.default_rng(seed).standard_normal(n)
    x = (x - x.mean()) / x.std(ddof=1)
    return pd.Series(mean + sd * x, index=pd.bdate_range("2016-01-01", periods=n))


def test_rule1_pass(r):
    res = rules.rule1(_series(0.04, 0.10, 120), r)
    assert res.outcome == "pass" and res.numbers["t"] == pytest.approx(0.04 / (0.10 / np.sqrt(120)))


def test_rule1_fail(r):
    res = rules.rule1(_series(0.0, 0.10, 400), r)
    assert res.outcome == "fail" and res.numbers["ci_hi"] < 0.02


def test_rule1_cannot_tell(r):
    res = rules.rule1(_series(0.03, 0.12, 60), r)
    assert res.outcome == "cannot_tell"
    assert res.numbers["smallest_detectable"] == pytest.approx(2.80 * 0.12 / np.sqrt(60))


def _curve(cagr, start="2016-01-01", end="2024-12-31"):
    idx = pd.bdate_range(start, end)
    yrs = (idx - idx[0]).days / 365.25
    return pd.Series(5000 * (1 + cagr) ** yrs, index=idx)


def test_rule2_needs_overall_subperiods_and_random_rank(r):
    sim, eq = _curve(0.12), _curve(0.10)
    randoms = pd.Series(np.linspace(0.05, 0.11, 100))
    assert rules.rule2(sim, eq, randoms, r).outcome == "met"
    assert rules.rule2(_curve(0.09), eq, randoms, r).outcome == "not_met"
    assert rules.rule2(sim, eq, pd.Series(np.linspace(0.10, 0.20, 100)), r).outcome == "not_met"
    assert rules.rule2(sim, eq, None, r).outcome == "not_run"


def test_rule3_rule4(r):
    assert rules.rule3(_curve(0.11), _curve(0.10)).outcome == "met"
    assert rules.rule3(_curve(0.09), _curve(0.10)).outcome == "not_met"
    assert rules.rule4(pd.Series([0.2, 0.25, 0.3]), r).outcome == "met"
    assert rules.rule4(pd.Series([0.2, 0.5]), r).outcome == "not_met"


def test_rule5_only_after_lock(r):
    ic = _series(0.01, 0.1, 24)
    assert rules.rule5(ic, _curve(0.05, "2025-01-01", "2026-11-30"), _curve(0.08, "2025-01-01", "2026-11-30"),
                       lock_open=False, r=r).outcome == "not_run"
    assert rules.rule5(ic, _curve(0.05, "2025-01-01", "2026-11-30"), _curve(0.08, "2025-01-01", "2026-11-30"),
                       lock_open=True, r=r).outcome == "met"
    assert rules.rule5(ic, _curve(0.01, "2025-01-01", "2026-11-30"), _curve(0.08, "2025-01-01", "2026-11-30"),
                       lock_open=True, r=r).outcome == "not_met"


def _rr(o):
    return rules.RuleResult("x", o, {}, "")


@pytest.mark.parametrize("r1,r2,r3,r4,r5,lock_open,expected", [
    ("pass", "met", "met", "met", "not_run", False, "pass"),
    ("pass", "met", "met", "met", "met", True, "pass"),
    ("pass", "met", "met", "met", "not_met", True, "fail"),
    ("fail", "met", "met", "met", "not_run", False, "fail"),
    ("pass", "met", "not_met", "met", "not_run", False, "fail"),
    ("pass", "met", "met", "not_met", "not_run", False, "fail"),
    ("pass", "not_met", "met", "met", "not_run", False, "cannot_tell"),
    ("cannot_tell", "met", "met", "met", "not_run", False, "cannot_tell"),
    ("pass", "not_run", "met", "met", "not_run", False, "cannot_tell"),
])
def test_combine_mapping(r1, r2, r3, r4, r5, lock_open, expected):
    v = rules.combine({"1": _rr(r1), "2": _rr(r2), "3": _rr(r3), "4": _rr(r4), "5": _rr(r5)}, lock_open)
    assert v.outcome == expected
    assert v.provisional == (not lock_open)


def test_ladder_needs_t2_and_no_lower_return(r):
    old = _series(0.02, 0.10, 72, seed=1)
    better = old + 0.03 + _series(0.0, 0.02, 72, seed=2)
    assert rules.ladder(better, old, _curve(0.12), _curve(0.10), r).outcome == "replaces"
    assert rules.ladder(better, old, _curve(0.09), _curve(0.10), r).outcome == "no_detectable_improvement"
    noisy = old + _series(0.003, 0.10, 72, seed=3)
    assert rules.ladder(noisy, old, _curve(0.12), _curve(0.10), r).outcome == "no_detectable_improvement"
