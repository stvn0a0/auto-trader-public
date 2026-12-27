import pandas as pd
import pytest

from autotrader.data import quality, update
from autotrader.data.store import SnapshotStore
from autotrader.declarations import load_declarations
from autotrader.panel import build_panel


def _bars(symbols, dates, close=10.0):
    rows = [(pd.Timestamp(d), s, close, close, close, close, 1e6) for d in dates for s in symbols]
    return pd.DataFrame(rows, columns=["date", "symbol", "open", "high", "low", "close", "volume"])


NO_ACTIONS = pd.DataFrame(columns=["date", "symbol", "kind", "value"])


def _intervals(symbols, start="2010-01-01"):
    return pd.DataFrame({"symbol": symbols, "start": pd.Timestamp(start), "end": pd.NaT})


def test_quality_flags_bad_member_count():
    dates = pd.bdate_range("2020-01-02", periods=5)
    p = build_panel(_bars(["SPY", "A", "B"], dates), NO_ACTIONS, dates)
    rep = quality.quality_report(p, _intervals(["A", "B"]), dates, market="SPY")
    assert not rep.ok
    assert any("member count" in e for e in rep.errors)


def test_quality_passes_with_relaxed_range_and_counts_missing():
    dates = pd.bdate_range("2020-01-02", periods=5)
    p = build_panel(_bars(["SPY", "A"], dates), NO_ACTIONS, dates)
    rep = quality.quality_report(p, _intervals(["A", "B"]), dates, market="SPY", member_range=(1, 5))
    assert rep.ok, rep.errors
    assert rep.missing_symbols == ["B"]
    assert rep.coverage.loc[2020, "members_with_prices_share"] == 0.5
    assert "B" in rep.to_markdown()


def test_quality_flags_nonpositive_price_and_big_move():
    dates = pd.bdate_range("2020-01-02", periods=3)
    b = _bars(["SPY", "A"], dates)
    b.loc[(b.symbol == "A") & (b.date == dates[1]), "close"] = 30.0
    b.loc[(b.symbol == "A") & (b.date == dates[2]), "close"] = -1.0
    p = build_panel(b, NO_ACTIONS, dates)
    rep = quality.quality_report(p, _intervals(["A"]), dates, market="SPY", member_range=(1, 5))
    assert any("non-positive" in e for e in rep.errors)
    assert len(rep.big_moves) == 1 and rep.big_moves["symbol"].iloc[0] == "A"


def test_clean_bars_drops_nonpositive_rows():
    dates = pd.bdate_range("2020-01-02", periods=3)
    b = _bars(["A"], dates)
    b.loc[b.index[1], "open"] = 0.0
    clean, dropped = quality.clean_bars(b)
    assert len(clean) == 2 and len(dropped) == 1
    assert dropped["date"].iloc[0] == dates[1]


def test_update_writes_snapshots(tmp_path):
    decl = load_declarations()
    dates = pd.bdate_range("2020-01-02", periods=5)
    csv = "ticker,start_date,end_date\nA,2010-01-01,\nB,2010-01-01,2012-01-01\n"

    def fake_prices(symbols, start, end):
        assert "A" in symbols and "SPY" in symbols and "SPMO" in symbols and "B" not in symbols
        return _bars(["A", "SPY", "SPMO"], dates), NO_ACTIONS

    store = SnapshotStore(tmp_path / "data")
    summary = update.update(store, decl, "20261213T180000", tmp_path / "results",
                            fetch_membership=lambda: csv, fetch_prices=fake_prices, end="2020-01-09")
    for ds in ("membership", "bars", "actions", "calendar"):
        assert store.stamps(ds) == ["20261213T180000"]
    assert summary.symbols_with_prices == 3
    assert (tmp_path / "results" / "data" / "quality.md").exists()
    panel, intervals, cal = update.load(store)
    assert set(panel.symbols) == {"A", "SPY", "SPMO"} and len(cal) == 5


def test_update_applies_declared_renames(tmp_path):
    decl = load_declarations()
    dates = pd.bdate_range("2020-01-02", periods=5)
    csv = ("ticker,start_date,end_date\nOLD,2010-01-01,2020-01-06\nNEW,2020-01-06,\n"
           "GONE,2010-01-01,2015-06-01\n")
    seen = {}

    def fake_prices(symbols, start, end):
        seen["symbols"] = list(symbols)
        reused = _bars(["OLD"], dates, close=99.0)  # the old ticker now belongs to another company
        return pd.concat([_bars(["NEW", "SPY", "SPMO"], dates), reused], ignore_index=True), NO_ACTIONS

    m = pd.DataFrame([("OLD", "NEW", "Old Co renamed itself"), ("GONE", "LATER", "renamed after leaving")],
                     columns=["old_symbol", "price_symbol", "note"])
    store = SnapshotStore(tmp_path / "data")
    update.update(store, decl, "s1", tmp_path / "results", fetch_membership=lambda: csv,
                  fetch_prices=fake_prices, end="2020-01-09", renames=m)
    assert "LATER" in seen["symbols"]  # downloaded even though it was never a member under that ticker
    bars = store.read_latest("bars")
    assert bars.loc[bars.symbol == "OLD", "close"].tolist() == [10.0] * 5
    assert store.read_latest("membership").set_index("symbol").loc["OLD", "end"] == pd.Timestamp("2020-01-05")


def _member_csv(names):
    return "ticker,company,start_date,end_date\n" + "".join(f"{n},Some Co,2010-01-01,\n" for n in names)


def _run_update(tmp_path, stamp, fetch):
    dates = pd.bdate_range("2020-01-02", periods=5)
    store = SnapshotStore(tmp_path / "data")
    out = update.update(store, load_declarations(), stamp, tmp_path / "results", fetch_membership=fetch,
                        fetch_prices=lambda s, a, b: (_bars(["A", "SPY", "SPMO"], dates), NO_ACTIONS), end="2020-01-09")
    return store, out


def _gone():
    raise OSError("404 Not Found")


def test_a_lost_member_list_falls_back_to_the_last_good_one(tmp_path):
    _run_update(tmp_path, "20261201T180000", lambda: _member_csv(["A"]))
    store, out = _run_update(tmp_path, "20261210T180000", _gone)
    assert out.symbols_with_prices == 3
    # Not saved again under today's stamp: that would make an old list look fresh for ever.
    assert store.stamps("membership") == ["20261201T180000"] and len(store.stamps("bars")) == 2
    text = (tmp_path / "results" / "data" / "quality.md").read_text(encoding="utf-8")
    assert "member list" in text and "2026-12-01" in text


def test_an_old_member_list_is_not_used_for_ever(tmp_path):
    _run_update(tmp_path, "20261201T180000", lambda: _member_csv(["A"]))
    with pytest.raises(RuntimeError, match="S&P 500 member list"):
        _run_update(tmp_path, "20261216T180000", _gone)


def test_without_any_saved_list_the_update_stops(tmp_path):
    with pytest.raises(RuntimeError, match="S&P 500 member list"):
        _run_update(tmp_path, "20261201T180000", _gone)


def test_a_member_list_that_changed_beyond_belief_is_not_used(tmp_path):
    _run_update(tmp_path, "20261201T180000", lambda: _member_csv(["A"]))
    store, _ = _run_update(tmp_path, "20261202T180000", lambda: _member_csv([f"X{i}" for i in range(100)]))
    assert store.stamps("membership") == ["20261201T180000"]


def test_update_drops_bad_rows_and_says_so(tmp_path):
    decl = load_declarations()
    dates = pd.bdate_range("2020-01-02", periods=5)
    csv = "ticker,start_date,end_date\nA,2010-01-01,\n"

    def fake_prices(symbols, start, end):
        b = _bars(["A", "SPY", "SPMO"], dates)
        b.loc[(b.symbol == "A") & (b.date == dates[2]), "open"] = 0.0
        return b, NO_ACTIONS

    store = SnapshotStore(tmp_path / "data")
    summary = update.update(store, decl, "s1", tmp_path / "results",
                            fetch_membership=lambda: csv, fetch_prices=fake_prices, end="2020-01-09")
    text = (tmp_path / "results" / "data" / "quality.md").read_text(encoding="utf-8")
    assert "removed 1 row" in text
    panel, _, _ = update.load(store)
    assert panel.open["A"].isna().sum() == 1
