import numpy as np
import pandas as pd

from autotrader.data import alpaca_data, membership, yahoo

START_END = """ticker,start_date,end_date
AAA,2010-01-04,
BBB,2010-01-04,2016-06-30
BRK.B,2010-02-16,
BBB,2018-01-02,
"""


def test_parse_intervals_and_mask():
    iv = membership.parse_intervals(START_END)
    assert list(iv.columns) == ["symbol", "start", "end"]
    assert iv["end"].isna().sum() == 3
    sessions = pd.to_datetime(["2016-06-30", "2016-07-01", "2018-01-02"])
    mask = membership.membership_mask(iv, sessions, ["AAA", "BBB", "BRK.B", "ZZZ"])
    assert mask.loc["2016-06-30", "BBB"] and not mask.loc["2016-07-01", "BBB"]
    assert mask.loc["2018-01-02", "BBB"]
    assert not mask["ZZZ"].any()
    assert membership.members_on(iv, "2016-07-01") == {"AAA", "BRK.B"}


def test_dot_symbols_round_trip():
    assert yahoo.to_yahoo("BRK.B") == "BRK-B"
    assert yahoo.from_yahoo("BRK-B") == "BRK.B"
    assert yahoo.to_yahoo("AAPL") == "AAPL"


def _long(rows):
    return pd.DataFrame(rows, columns=["date", "symbol", "open", "high", "low", "close", "volume"]).assign(
        date=lambda d: pd.to_datetime(d["date"])
    )


def test_unsplit_aapl_2020():
    bars = _long([
        ("2020-08-28", "AAPL", 126.0125, 126.0, 124.0, 124.807503, 187_630_000.0),
        ("2020-08-31", "AAPL", 127.580002, 131.0, 126.0, 129.039993, 225_702_700.0),
    ])
    splits = pd.DataFrame({"date": pd.to_datetime(["2020-08-31"]), "symbol": ["AAPL"], "ratio": [4.0]})
    raw = yahoo.unsplit(bars, splits).set_index("date")
    assert abs(raw.loc["2020-08-28", "close"] - 499.230012) < 1e-4
    assert abs(raw.loc["2020-08-28", "volume"] - 187_630_000 / 4) < 1e-6
    assert abs(raw.loc["2020-08-31", "close"] - 129.039993) < 1e-9


def test_unsplit_two_splits_compound():
    bars = _long([
        ("2021-07-16", "NVDA", 1, 1, 1, 18.0, 400.0),
        ("2021-07-20", "NVDA", 1, 1, 1, 18.5, 400.0),
        ("2024-06-07", "NVDA", 1, 1, 1, 120.0, 400.0),
        ("2024-06-10", "NVDA", 1, 1, 1, 121.0, 400.0),
    ])
    splits = pd.DataFrame({
        "date": pd.to_datetime(["2021-07-20", "2024-06-10"]),
        "symbol": ["NVDA", "NVDA"],
        "ratio": [4.0, 10.0],
    })
    raw = yahoo.unsplit(bars, splits).set_index("date")["close"]
    assert np.isclose(raw.loc["2021-07-16"], 18.0 * 40)
    assert np.isclose(raw.loc["2021-07-20"], 18.5 * 10)
    assert np.isclose(raw.loc["2024-06-07"], 120.0 * 10)
    assert np.isclose(raw.loc["2024-06-10"], 121.0)


def test_unsplit_dividends():
    divs = pd.DataFrame({"date": pd.to_datetime(["2020-08-07"]), "symbol": ["AAPL"], "amount": [0.205]})
    splits = pd.DataFrame({"date": pd.to_datetime(["2020-08-31"]), "symbol": ["AAPL"], "ratio": [4.0]})
    out = yahoo.unsplit_dividends(divs, splits)
    assert np.isclose(out["amount"].iloc[0], 0.82)


def test_yahoo_frame_to_long_and_actions():
    idx = pd.to_datetime(["2020-08-28", "2020-08-31"])
    cols = pd.MultiIndex.from_product(
        [["AAPL", "BRK-B"], ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]]
    )
    data = np.ones((2, len(cols)))
    df = pd.DataFrame(data, index=idx, columns=cols)
    df[("AAPL", "Stock Splits")] = [0.0, 4.0]
    df[("AAPL", "Dividends")] = [0.0, 0.0]
    df[("BRK-B", "Close")] = [np.nan, np.nan]
    bars, actions = yahoo.frame_to_long(df)
    assert set(bars["symbol"]) == {"AAPL"}  # BRK-B had no prices
    assert list(actions["kind"]) == ["split"] and actions["value"].iloc[0] == 4.0


def test_alpaca_bars_to_long():
    idx = pd.MultiIndex.from_tuples(
        [("AAPL", pd.Timestamp("2024-01-02 05:00", tz="UTC")), ("BRK.B", pd.Timestamp("2024-01-02 05:00", tz="UTC"))],
        names=["symbol", "timestamp"],
    )
    df = pd.DataFrame(
        {"open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0], "close": [1.5, 2.5], "volume": [10.0, 20.0],
         "trade_count": [1, 1], "vwap": [1.0, 2.0]},
        index=idx,
    )
    long = alpaca_data.bars_to_long(df)
    assert list(long.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert long["date"].iloc[0] == pd.Timestamp("2024-01-02")
    assert set(long["symbol"]) == {"AAPL", "BRK.B"}


def test_fetch_retries_a_failed_batch():
    calls = []

    def flaky(tickers, **kw):
        calls.append(list(tickers))
        if len(calls) == 1:
            raise RuntimeError("rate limited")
        idx = pd.to_datetime(["2020-01-02"])
        cols = pd.MultiIndex.from_product([tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume",
                                                     "Dividends", "Stock Splits"]])
        return pd.DataFrame(1.0, index=idx, columns=cols)

    bars, _ = yahoo.fetch(["AAA", "BBB"], "2020-01-01", "2020-01-03", download=flaky, pause=0)
    assert len(calls) == 2 and set(bars["symbol"]) == {"AAA", "BBB"}
