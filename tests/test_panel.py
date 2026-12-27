import numpy as np
import pandas as pd

from autotrader.panel import (
    Panel, build_panel, split_adjusted, split_factor, total_return_index, tr_open,
)
from tests.made_up_prices import SPLIT_DAY


def _tiny(close, split=None, div=None):
    idx = pd.bdate_range("2024-01-01", periods=len(close))
    c = pd.DataFrame({"X": close}, index=idx, dtype=float)
    return Panel(
        open=c.copy(), high=c.copy(), low=c.copy(), close=c, volume=c * 0 + 1000.0,
        split=pd.DataFrame({"X": split or [1.0] * len(close)}, index=idx),
        dividend=pd.DataFrame({"X": div or [0.0] * len(close)}, index=idx),
    )


def test_tri_continuous_across_split():
    p = _tiny([100.0, 50.0, 51.0], split=[1.0, 2.0, 1.0])
    tri = total_return_index(p)["X"]
    assert np.allclose(tri.to_numpy(), [1.0, 1.0, 1.02])


def test_tri_includes_dividend():
    p = _tiny([100.0, 99.0, 99.0], div=[0.0, 1.0, 0.0])
    tri = total_return_index(p)["X"]
    assert np.allclose(tri.to_numpy(), [1.0, 1.0, 1.0])


def test_tri_carries_through_halt():
    p = _tiny([100.0, np.nan, 110.0])
    tri = total_return_index(p)["X"]
    assert np.allclose(tri.to_numpy(), [1.0, 1.0, 1.1])


def test_tri_matches_returns_adjusted_the_way_yahoo_does_it(sample_panel, yahoo_sample):
    tri = total_return_index(sample_panel)
    for sym in ["SPLT", "PAYS", "MKT"]:
        ours = tri[sym].pct_change().iloc[1:]
        adj = yahoo_sample[(sym, "Adj Close")]
        theirs = adj.pct_change().iloc[1:]
        diff = (ours.to_numpy() - theirs.to_numpy())
        assert np.nanmax(np.abs(diff)) < 1e-4, sym


def test_undoing_the_split_gives_back_what_was_traded(sample_panel, traded_sample, yahoo_sample):
    before = SPLIT_DAY - pd.offsets.BDay(1)
    assert np.isclose(yahoo_sample.loc[before, ("SPLT", "Close")], traded_sample["SPLT"].close[before] / 4)
    for sym, traded in traded_sample.items():
        for field in ("open", "high", "low", "close", "volume", "dividend", "split"):
            assert np.allclose(getattr(sample_panel, field)[sym], traded[field], rtol=1e-6), (sym, field)


def test_split_adjusted_prices_and_volume(sample_panel, yahoo_sample):
    adj = split_adjusted(sample_panel)
    f = split_factor(sample_panel)["SPLT"]
    assert (f[:SPLIT_DAY - pd.offsets.BDay(1)] == 1.0).all() and (f[SPLIT_DAY:] == 4.0).all()
    # forward adjustment: post-split prices are scaled up, so the series is continuous, as Yahoo's backward one is
    theirs = yahoo_sample[("SPLT", "Close")]
    assert np.allclose(adj.close["SPLT"] / adj.close["SPLT"].iloc[0], theirs / theirs.iloc[0])
    assert np.isclose(adj.volume.loc[SPLIT_DAY, "SPLT"], sample_panel.volume.loc[SPLIT_DAY, "SPLT"] / 4)


def test_tr_open_consistent_with_tri(synth):
    tri, op = total_return_index(synth), tr_open(synth)
    ratio = (op / tri) / (synth.open / synth.close)
    assert np.allclose(ratio.stack().dropna().to_numpy(), 1.0)


def test_adjustments_are_causal(synth):
    rng = np.random.default_rng(1)
    for T in rng.choice(synth.sessions[100:], size=3, replace=False):
        cut = synth.as_of(T)
        for fn in (total_return_index, tr_open, split_factor):
            full, part = fn(synth).loc[:T], fn(cut)
            pd.testing.assert_frame_equal(full, part, check_freq=False)
        pd.testing.assert_frame_equal(split_adjusted(synth).close.loc[:T], split_adjusted(cut).close, check_freq=False)


def test_build_panel_shapes():
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03"]),
        "symbol": ["A", "A", "B"], "open": [1.0, 2, 3], "high": [1.0, 2, 3], "low": [1.0, 2, 3],
        "close": [1.0, 2, 3], "volume": [10.0, 20, 30],
    })
    actions = pd.DataFrame({"date": pd.to_datetime(["2024-01-03"]), "symbol": ["A"], "kind": ["split"], "value": [2.0]})
    p = build_panel(bars, actions, pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert p.close.shape == (2, 2) and np.isnan(p.close.loc["2024-01-02", "B"])
    assert p.split.loc["2024-01-03", "A"] == 2.0 and p.dividend.to_numpy().sum() == 0
    assert p.as_of("2024-01-02").close.shape == (1, 2)
