import numpy as np
import pandas as pd
import pytest

from autotrader.bench.simulator import BenchData
from autotrader.bench.splits import walk_forward_years
from autotrader.bench.yardsticks import equal_holding, random_portfolios, random_scores
from autotrader.declarations import load_declarations
from autotrader.panel import total_return_index


@pytest.fixture(scope="module")
def decl():
    return load_declarations()


def test_market_curve_matches_adjusted_close_cagr(sample_panel, yahoo_sample):
    tri = total_return_index(sample_panel)["MKT"]
    adj = yahoo_sample[("MKT", "Adj Close")]
    years = (tri.index[-1] - tri.index[0]).days / 365.25
    ours = (tri.iloc[-1] / tri.iloc[0]) ** (1 / years) - 1
    theirs = (adj.iloc[-1] / adj.iloc[0]) ** (1 / years) - 1
    assert abs(ours - theirs) < 0.001


def _flat(n_days=30, n=10):
    idx = pd.bdate_range("2024-01-01", periods=n_days)
    o = pd.DataFrame(10.0, index=idx, columns=[f"S{i}" for i in range(n)])
    return BenchData.from_frames(o, o)


def test_equal_holding_spreads_evenly_and_pays_costs(decl):
    data = _flat()
    d0 = data.sessions[0]
    elig = pd.DataFrame(True, index=[d0], columns=data.symbols)
    res = equal_holding(data, elig, [d0], decl, cost_bps=5)
    assert res.equity.iloc[-1] == pytest.approx(5000 / 1.0005, rel=1e-6)


def test_random_is_reproducible(decl):
    idx = pd.bdate_range("2024-01-05", periods=20, freq="W-FRI")
    elig = pd.DataFrame(True, index=idx, columns=[f"S{i:02d}" for i in range(60)])
    a = random_scores(elig, seed=7, persistence=0.95)
    b = random_scores(elig, seed=7, persistence=0.95)
    c = random_scores(elig, seed=8, persistence=0.95)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)
    assert a.iloc[0].between(0, 1).all()
    # persistence: consecutive rankings are strongly related
    assert a.iloc[1].corr(a.iloc[0]) > 0.8


def test_random_portfolios_summary(decl):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=300)
    syms = [f"S{i:02d}" for i in range(60)]
    px = pd.DataFrame(np.cumprod(1 + rng.normal(0, 0.01, (300, 60)), axis=0) * 20, index=idx, columns=syms)
    data = BenchData.from_frames(px, px)
    dec = pd.DatetimeIndex([d for d in idx[:-1] if d.day_of_week == 4])
    elig = pd.DataFrame(True, index=dec, columns=syms)
    out = random_portfolios(data, elig, dec, decl, cost_bps=5, n=5, base_seed=1)
    assert list(out.columns) == ["seed", "annual_return", "mean_monthly_turnover"]
    assert len(out) == 5 and out["seed"].tolist() == [1, 2, 3, 4, 5]


def test_walk_forward_gap_and_years():
    folds = walk_forward_years(pd.Timestamp("2016-01-04"), pd.Timestamp("2024-11-29"), min_train_years=3)
    assert [f.test_year for f in folds] == [2019, 2020, 2021, 2022, 2023, 2024]
    assert folds[0].train_start == pd.Timestamp("2016-01-04") and folds[0].train_end == pd.Timestamp("2018-12-31")
    assert folds[-1].test_end == pd.Timestamp("2024-11-29")
