"""Alpaca market data: daily bars, corporate actions and news.

Needs the practice-account keys, kept in the OS keychain (see live/secrets.py).
Whether the free plan's daily history covers the whole market, how far back it goes, and how
many dead companies it returns are checked by `autotrader data alpaca-check` once keys exist.
"""

from __future__ import annotations

import pandas as pd

from autotrader.net import patient


def bars_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """alpaca-py BarSet.df (index symbol, timestamp) -> long [date, symbol, open, high, low, close, volume]."""
    flat = df.reset_index()
    ts = pd.to_datetime(flat["timestamp"], utc=True).dt.tz_convert("America/New_York")
    out = pd.DataFrame({
        "date": ts.dt.tz_localize(None).dt.normalize(),
        "symbol": flat["symbol"].astype(str),
        "open": flat["open"].astype(float),
        "high": flat["high"].astype(float),
        "low": flat["low"].astype(float),
        "close": flat["close"].astype(float),
        "volume": flat["volume"].astype(float),
    })
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


def data_client(key_id: str, secret: str):
    from alpaca.data.historical import StockHistoricalDataClient

    return patient(StockHistoricalDataClient(key_id, secret))


def fetch_bars(client, symbols, start, end, feed: str = "sip") -> pd.DataFrame:
    """Raw (unadjusted) daily bars. On the free plan, the end must be at least 15 minutes old."""
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    req = StockBarsRequest(
        symbol_or_symbols=list(symbols), timeframe=TimeFrame.Day,
        start=pd.Timestamp(start).to_pydatetime(), end=pd.Timestamp(end).to_pydatetime(),
        adjustment=Adjustment.RAW, feed=DataFeed(feed),
    )
    bars = client.get_stock_bars(req)
    if bars.df is None or bars.df.empty:
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])
    return bars_to_long(bars.df)


def fetch_actions(key_id: str, secret: str, symbols, start, end) -> pd.DataFrame:
    """Splits and cash dividends as long [date, symbol, kind, value]."""
    from alpaca.data.historical.corporate_actions import CorporateActionsClient
    from alpaca.data.requests import CorporateActionsRequest

    client = patient(CorporateActionsClient(key_id, secret))
    req = CorporateActionsRequest(
        symbols=list(symbols), start=pd.Timestamp(start).date(), end=pd.Timestamp(end).date()
    )
    result = client.get_corporate_actions(req)
    rows = []
    data = getattr(result, "data", {}) or {}
    for kind, items in data.items():
        for it in items:
            sym = getattr(it, "symbol", None)
            ex = getattr(it, "ex_date", None)
            if kind in ("forward_splits", "reverse_splits"):
                ratio = float(it.new_rate) / float(it.old_rate)
                rows.append((pd.Timestamp(ex), sym, "split", ratio))
            elif kind == "cash_dividends":
                rows.append((pd.Timestamp(ex), sym, "dividend", float(it.rate)))
    return pd.DataFrame(rows, columns=["date", "symbol", "kind", "value"])
