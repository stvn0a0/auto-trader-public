"""Made-up prices in the shape Yahoo returns them, for the tests that need a whole download.

The as-traded prices are drawn first. The Yahoo version is then worked out from them the way Yahoo does it, backwards
from the last day, while the package adjusts forwards from the first. So the tests compare two separate calculations
of the same thing. No real company or fund is behind these tickers."""

import numpy as np
import pandas as pd

SPLIT_DAY = pd.Timestamp("2020-08-31")
DAYS = pd.bdate_range("2020-06-01", "2021-02-26")
# ticker: first price, daily drift, daily swing, {ex-date: dividend as paid that day}, {ex-date: split ratio}
COMPANIES = {
    "MKT": (310.0, 0.0010, 0.011, {"2020-06-19": 1.10, "2020-09-18": 1.05, "2020-12-18": 1.25}, {}),   # a market fund
    "SPLT": (420.0, 0.0015, 0.021, {"2020-08-07": 1.00, "2020-11-06": 0.25, "2021-02-05": 0.25}, {SPLIT_DAY: 4.0}),
    "PAYS": (180.0, 0.0008, 0.018, {"2020-08-19": 0.55, "2020-11-18": 0.60, "2021-02-17": 0.60}, {}),
}


def as_traded(seed: int = 29) -> dict[str, pd.DataFrame]:
    """What people saw on the day: prices in cents, whole shares, and a price that falls to a quarter on the split."""
    rng = np.random.default_rng(seed)
    out = {}
    for ticker, (first, drift, swing, dividends, splits) in COMPANIES.items():
        def on_day(events, otherwise):
            return pd.Series({pd.Timestamp(d): v for d, v in events.items()}, dtype=float).reindex(DAYS).fillna(otherwise)

        split, dividend = on_day(splits, 1.0), on_day(dividends, 0.0)
        shares_since_start = split.cumprod()
        close = first * np.exp(np.cumsum(rng.normal(drift, swing, len(DAYS)))) / shares_since_start
        opened = close * np.exp(rng.normal(0, swing / 3, len(DAYS)))
        spread = 1 + np.abs(rng.normal(0, swing / 2, (2, len(DAYS))))
        out[ticker] = pd.DataFrame({
            "open": opened.round(2), "high": (np.maximum(opened, close) * spread[0]).round(2),
            "low": (np.minimum(opened, close) / spread[1]).round(2), "close": close.round(2),
            "volume": (rng.uniform(2e7, 6e7, len(DAYS)) * shares_since_start).round(),
            "dividend": dividend, "split": split,
        }, index=DAYS)
    return out


def as_yahoo(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The same days as a yfinance download: everything per share of the last day, so an earlier price is divided by
    every later split. "Adj Close" also takes each dividend off all earlier prices, as a share of the close before it."""
    parts = {}
    for ticker, r in raw.items():
        later_splits = r["split"][::-1].cumprod()[::-1] / r["split"]
        before = (r["close"] / later_splits).shift(1)
        dividend = r["dividend"] / later_splits
        kept = (1 - dividend / before).fillna(1.0)
        later_dividends = kept[::-1].cumprod()[::-1] / kept
        parts[ticker] = pd.DataFrame({
            **{name: r[name.lower()] / later_splits for name in ("Open", "High", "Low", "Close")},
            "Adj Close": r["close"] / later_splits * later_dividends,
            "Volume": (r["volume"] * later_splits).astype("int64"),
            "Dividends": dividend, "Stock Splits": r["split"].where(r["split"] != 1.0, 0.0),
        })
    parts["MKT"]["Capital Gains"] = 0.0   # yfinance adds this column for funds
    out = pd.concat(parts, axis=1)
    out.index.name = "Date"
    return out
