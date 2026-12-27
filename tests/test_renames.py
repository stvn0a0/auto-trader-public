import pandas as pd

from autotrader.data import renames

NO_ACTIONS = pd.DataFrame(columns=["date", "symbol", "kind", "value"])


def _bars(symbol, dates, close):
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "symbol": symbol, "open": close, "high": close,
                         "low": close, "close": close, "volume": 1e6})


def _map(*rows):
    return pd.DataFrame(list(rows), columns=["old_symbol", "price_symbol", "note"])


def test_old_ticker_gets_the_renamed_companys_prices_and_actions():
    dates = pd.bdate_range("2020-01-02", periods=4)
    actions = pd.DataFrame([(dates[1], "ELV", "dividend", 1.07)], columns=["date", "symbol", "kind", "value"])
    b, a = renames.apply_to_prices(_bars("ELV", dates, 300.0), actions,
                                   _map(("ANTM", "ELV", "Anthem -> Elevance Health (2022)")))
    antm = b[b.symbol == "ANTM"].drop(columns="symbol").reset_index(drop=True)
    elv = b[b.symbol == "ELV"].drop(columns="symbol").reset_index(drop=True)
    assert len(antm) == 4 and antm.equals(elv)
    assert a.loc[a.symbol == "ANTM", "value"].tolist() == [1.07] and len(a) == 2


def test_a_reused_old_ticker_is_replaced_not_mixed():
    dates = pd.bdate_range("2016-01-04", periods=3)
    bars = pd.concat([_bars("BBT", dates, 28.0), _bars("TFC", dates, 37.0)], ignore_index=True)
    b, _ = renames.apply_to_prices(bars, NO_ACTIONS, _map(("BBT", "TFC", "BB&T -> Truist (2019)")))
    assert b.loc[b.symbol == "BBT", "close"].tolist() == [37.0, 37.0, 37.0]


def test_chained_renames_point_at_the_ticker_that_holds_the_prices():
    dates = pd.bdate_range("2019-01-02", periods=2)
    m = _map(("SYMC", "GEN", "Symantec -> NortonLifeLock -> Gen Digital"), ("NLOK", "GEN", "NortonLifeLock -> Gen"))
    b, _ = renames.apply_to_prices(_bars("GEN", dates, 20.0), NO_ACTIONS, m)
    assert sorted(b.symbol.unique()) == ["GEN", "NLOK", "SYMC"] and len(b) == 6


def test_no_price_ticker_means_no_prices_rather_than_wrong_ones():
    dates = pd.bdate_range("2016-01-04", periods=2)
    b, _ = renames.apply_to_prices(_bars("BBT", dates, 28.0), NO_ACTIONS, _map(("BBT", "TFC", "BB&T -> Truist")))
    assert b.empty


def test_same_company_is_not_a_member_twice_on_the_rename_day():
    iv = pd.DataFrame({"symbol": ["ANTM", "ELV"], "start": pd.to_datetime(["2002-07-25", "2022-06-28"]),
                       "end": pd.to_datetime(["2022-06-28", None])})
    out = renames.trim_overlaps(iv, _map(("ANTM", "ELV", ""))).set_index("symbol")["end"]
    assert out["ANTM"] == pd.Timestamp("2022-06-27") and pd.isna(out["ELV"])


def test_trim_follows_chains_and_leaves_unrelated_changes_alone():
    iv = pd.DataFrame({"symbol": ["SYMC", "NLOK", "GEN", "XYZ", "NEWCO"],
                       "start": pd.to_datetime(["2003-03-31", "2019-11-05", "2022-11-08", "2010-01-04", "2019-11-05"]),
                       "end": pd.to_datetime(["2019-11-05", "2022-11-08", None, "2019-11-05", None])})
    out = renames.trim_overlaps(iv, _map(("SYMC", "GEN", ""), ("NLOK", "GEN", ""))).set_index("symbol")["end"]
    assert out["SYMC"] == pd.Timestamp("2019-11-04") and out["NLOK"] == pd.Timestamp("2022-11-07")
    assert out["XYZ"] == pd.Timestamp("2019-11-05")


def test_trim_handles_a_ticker_that_changes_and_changes_back():
    # Fiserv: FISV -> FI (2023) -> FISV (2025), and Yahoo files all of it under FISV
    iv = pd.DataFrame({"symbol": ["FISV", "FI", "FISV"],
                       "start": pd.to_datetime(["2001-04-02", "2023-06-07", "2025-11-11"]),
                       "end": pd.to_datetime(["2023-06-07", "2025-11-11", None])})
    out = renames.trim_overlaps(iv, _map(("FI", "FISV", "")))
    assert out["end"].tolist()[:2] == [pd.Timestamp("2023-06-06"), pd.Timestamp("2025-11-10")]
    assert pd.isna(out["end"].iloc[2])


def test_load_reads_the_declared_csv_with_comments(tmp_path):
    p = tmp_path / "renames.csv"
    p.write_text("# why this file exists\nold_symbol,price_symbol,note\nFB,META,Facebook -> Meta Platforms (2022)\n", encoding="utf-8")
    assert renames.load_renames(p).to_dict("records") == [
        {"old_symbol": "FB", "price_symbol": "META", "note": "Facebook -> Meta Platforms (2022)"}]
    assert renames.load_renames(tmp_path / "missing.csv").empty


def test_the_repo_rename_list_is_consistent():
    m = renames.load_renames()
    assert len(m) >= 20 and m.old_symbol.is_unique
    assert not (m.old_symbol == m.price_symbol).any()
    assert not set(m.price_symbol) & set(m.old_symbol), "chains must point at the final ticker"
    assert (m.note.str.len() > 0).all()
    assert renames.price_symbols(m) == set(m.price_symbol)
