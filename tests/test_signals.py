import numpy as np
import pandas as pd
import pytest

from autotrader.declarations import load_declarations
from autotrader.panel import Panel, split_adjusted, total_return_index
from autotrader.signals import evidence, legacy
from autotrader.signals.registry import FeatureContext
from autotrader.universe import eligible
from tests.conftest import synthetic_panel
from tests.oracle import old_tool

PARAMS20 = {"sma_short": 10, "sma_long": 20, "bb_window": 20, "rsi_window": 14,
            "macd_fast": 12, "macd_slow": 26, "macd_signal": 9}


def _intervals(symbols):
    return pd.DataFrame({"symbol": symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})


@pytest.fixture(scope="module")
def decl():
    return load_declarations()


@pytest.mark.parametrize("sym,date", [("SPLT", "2020-09-15"), ("SPLT", "2021-02-10"), ("PAYS", "2020-11-30")])
def test_legacy_score_matches_old_tool(sample_panel, yahoo_sample, sym, date):
    t = pd.Timestamp(date)
    window = yahoo_sample[sym].loc[t - pd.Timedelta(days=legacy.WINDOW_DAYS): t]
    df = window.rename(columns=str)[["Open", "High", "Low", "Close", "Volume"]]
    expected = old_tool.compute_score(old_tool.calculate_indicators(df, **PARAMS20), {}, 20)
    assert 0 < expected < 100   # the score is cut off at both ends, where any two formulas would agree
    ours = legacy.components_at(split_adjusted(sample_panel), t)
    assert ours.loc[sym, "score_20"] == pytest.approx(expected, abs=1e-9)


def test_ingredients_add_up_to_the_score(sample_panel):
    t = pd.Timestamp("2020-10-15")
    c = legacy.components_at(split_adjusted(sample_panel), t).loc["SPLT"]
    assert 0 < c.score_20 < 100
    rebuilt = (15 * c.ind_rsi + 20 * c.ind_macd + 10 * c.ind_boll + 5 * c.ind_sma + 5 * c.ind_atr
               + 5 * c.ind_adx + 5 * c.ind_obv)
    assert np.clip(rebuilt, 0, 100) == pytest.approx(c.score_20, abs=1e-9)


def test_mom_skips_last_month():
    idx = pd.bdate_range("2020-01-01", periods=300)
    tri = pd.DataFrame({"X": np.linspace(1, 2, 300)}, index=idx)
    m = evidence.momentum(tri, 252, 21)["X"]
    t = idx[-1]
    assert m.loc[t] == pytest.approx(tri["X"].iloc[-22] / tri["X"].iloc[-253] - 1)
    assert m.iloc[:252].isna().all()


def test_beta_of_market_is_one_and_vol_positive():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", periods=400)
    r = rng.normal(0, 0.01, 400)
    tri = pd.DataFrame({"SPY": np.cumprod(1 + r), "TWICE": np.cumprod(1 + 2 * r)}, index=idx)
    b = evidence.beta(tri, "SPY", 252)
    assert b["SPY"].iloc[-1] == pytest.approx(1.0) and b["TWICE"].iloc[-1] == pytest.approx(2.0)
    assert (evidence.volatility(tri, 60).iloc[-1] > 0).all()


def test_high_52w_at_new_high_is_one():
    idx = pd.bdate_range("2020-01-01", periods=300)
    close = pd.DataFrame({"X": np.linspace(10, 20, 300)}, index=idx)
    assert evidence.high_52w(close)["X"].iloc[-1] == pytest.approx(1.0)


def test_eligibility_filters(decl):
    p = synthetic_panel(n_days=120, n_stocks=4, with_actions=False)
    close = p.close.copy()
    close.iloc[:, 0] = 3.0  # too cheap
    p = Panel(open=p.open, high=p.high, low=p.low, close=close, volume=p.volume, split=p.split, dividend=p.dividend)
    mask = pd.DataFrame(True, index=p.sessions, columns=p.symbols)
    mask.iloc[:, 3] = False  # not a member
    e = eligible(p, mask, decl.universe)
    last = e.iloc[-1]
    assert not last.iloc[0] and not last.iloc[3]
    assert e.iloc[:59].to_numpy().sum() == 0  # needs 60 sessions of dollar volume


def _ctx(panel, decl):
    syms = [s for s in panel.symbols]
    return FeatureContext(panel, _intervals(syms), decl, market=syms[0], min_dollar_volume=0.0)


def test_rank_direction_and_eligibility(decl):
    p = synthetic_panel(n_days=400, n_stocks=30, seed=5)
    ctx = _ctx(p, decl)
    t = p.sessions[-1]
    rk = ctx.rank("vol_60").loc[t]
    raw = ctx.signal("vol_60").loc[t][rk.notna()]
    lo, hi = raw.idxmin(), raw.idxmax()
    assert rk[lo] > rk[hi]  # lower volatility ranks higher
    assert rk.dropna().between(0, 1).all()
    assert np.isnan(rk[p.symbols[2]])  # stopped trading 150 sessions before the end


def test_short_history_gets_nan_not_error(decl):
    p = synthetic_panel(n_days=400, n_stocks=10, seed=6)
    ctx = _ctx(p, decl)
    late = p.symbols[1]  # first bar at session 120
    assert ctx.rank("mom_12_1")[late].iloc[:120 + 252].isna().all()
    assert ctx.score_frame("2").shape[1] == 10


@pytest.mark.parametrize("seed", [11, 12])
def test_every_signal_and_rung_is_causal(decl, seed):
    p = synthetic_panel(n_days=420, n_stocks=12, seed=seed)
    full = _ctx(p, decl)
    rng = np.random.default_rng(seed)
    for T in rng.choice(p.sessions[300:], size=2, replace=False):
        T = pd.Timestamp(T)
        part = _ctx(p.as_of(T), decl)
        dates = p.sessions[(p.sessions > T - pd.Timedelta(days=30)) & (p.sessions <= T)]
        for s in decl.signals:
            a = full.signal(s.name, dates)
            b = part.signal(s.name, dates)
            pd.testing.assert_frame_equal(a, b, check_freq=False, obj=s.name)
        for rung in ("1", "1b", "2"):
            pd.testing.assert_frame_equal(full.score_frame(rung, dates), part.score_frame(rung, dates),
                                          check_freq=False, obj=f"rung {rung}")
