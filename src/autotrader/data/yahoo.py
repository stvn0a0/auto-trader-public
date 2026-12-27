"""Free-data stage price source: yfinance.

Yahoo serves prices already adjusted for every split up to today, which would leak future
splits into the past. This module rebuilds the as-traded (raw) prices by undoing each split
that happened after a row's date, and keeps the splits and dividends as dated actions.
Yahoo returns nothing for most companies that no longer trade, so results built on it are
provisional and the quality report counts what is missing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]


def to_yahoo(symbol: str) -> str:
    return symbol.replace(".", "-")


def from_yahoo(symbol: str) -> str:
    return symbol.replace("-", ".")


def _future_split_factor(dates: pd.Series, split_dates: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    """For each date, the product of split ratios with ex-date strictly after it."""
    if len(split_dates) == 0:
        return np.ones(len(dates))
    order = np.argsort(split_dates)
    sd, r = split_dates[order], ratios[order]
    # suffix products: prod of r[k:] for each k
    suffix = np.append(np.cumprod(r[::-1])[::-1], 1.0)
    pos = np.searchsorted(sd, dates.to_numpy(), side="right")
    return suffix[pos]


def unsplit(bars: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """bars: long [date, symbol, open, high, low, close, volume] in Yahoo (split-adjusted) terms.
    splits: long [date, symbol, ratio]. Returns raw, as-traded prices and volumes."""
    out = []
    for sym, g in bars.groupby("symbol", sort=False):
        s = splits[splits["symbol"] == sym]
        f = _future_split_factor(g["date"], s["date"].to_numpy(), s["ratio"].to_numpy(dtype=float))
        g = g.copy()
        for c in PRICE_COLS:
            g[c] = g[c].to_numpy(dtype=float) * f
        g["volume"] = g["volume"].to_numpy(dtype=float) / f
        out.append(g)
    if not out:
        return bars.copy()
    return pd.concat(out, ignore_index=True)


def unsplit_dividends(divs: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """divs: long [date, symbol, amount] in Yahoo terms. Returns cash per share as paid."""
    out = []
    for sym, g in divs.groupby("symbol", sort=False):
        s = splits[splits["symbol"] == sym]
        f = _future_split_factor(g["date"], s["date"].to_numpy(), s["ratio"].to_numpy(dtype=float))
        g = g.copy()
        g["amount"] = g["amount"].to_numpy(dtype=float) * f
        out.append(g)
    if not out:
        return divs.copy()
    return pd.concat(out, ignore_index=True)


def frame_to_long(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn yfinance's (ticker, field) wide frame into long bars and actions, still in Yahoo terms."""
    if not isinstance(df.columns, pd.MultiIndex):
        raise ValueError("expected yfinance output grouped by ticker")
    bars, actions = [], []
    for ticker in df.columns.get_level_values(0).unique():
        sub = df[ticker]
        sub = sub[sub["Close"].notna()]
        if sub.empty:
            continue
        sym = from_yahoo(ticker)
        dates = pd.DatetimeIndex(sub.index).tz_localize(None).normalize()
        bars.append(pd.DataFrame({
            "date": dates,
            "symbol": sym,
            "open": sub["Open"].to_numpy(dtype=float),
            "high": sub["High"].to_numpy(dtype=float),
            "low": sub["Low"].to_numpy(dtype=float),
            "close": sub["Close"].to_numpy(dtype=float),
            "volume": sub["Volume"].to_numpy(dtype=float),
        }))
        if "Stock Splits" in sub:
            sp = sub["Stock Splits"].fillna(0.0)
            hit = (sp > 0) & (sp != 1.0)
            for d, v in zip(dates[hit.to_numpy()], sp[hit].to_numpy()):
                actions.append((d, sym, "split", float(v)))
        if "Dividends" in sub:
            dv = sub["Dividends"].fillna(0.0)
            hit = dv > 0
            for d, v in zip(dates[hit.to_numpy()], dv[hit].to_numpy()):
                actions.append((d, sym, "dividend", float(v)))
    bars_df = pd.concat(bars, ignore_index=True) if bars else pd.DataFrame(
        columns=["date", "symbol", "open", "high", "low", "close", "volume"])
    act_df = pd.DataFrame(actions, columns=["date", "symbol", "kind", "value"])
    return bars_df, act_df


def to_raw(bars: pd.DataFrame, actions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert Yahoo-terms bars and actions into raw bars and raw actions."""
    splits = actions[actions["kind"] == "split"].rename(columns={"value": "ratio"})[["date", "symbol", "ratio"]]
    divs = actions[actions["kind"] == "dividend"].rename(columns={"value": "amount"})[["date", "symbol", "amount"]]
    raw_bars = unsplit(bars, splits)
    raw_divs = unsplit_dividends(divs, splits).rename(columns={"amount": "value"}).assign(kind="dividend")
    raw_actions = pd.concat(
        [splits.rename(columns={"ratio": "value"}).assign(kind="split"), raw_divs], ignore_index=True
    )[["date", "symbol", "kind", "value"]]
    return raw_bars, raw_actions.sort_values(["symbol", "date", "kind"]).reset_index(drop=True)


def fetch(symbols, start, end, batch: int = 100, download=None, pause: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download daily bars and actions for symbols and return them in raw terms. A batch that fails or
    comes back empty is retried once; anything still missing is counted by the quality report."""
    import time

    if download is None:
        import yfinance as yf

        download = yf.download
    all_bars, all_actions = [], []
    symbols = list(symbols)
    for i in range(0, len(symbols), batch):
        chunk = [to_yahoo(s) for s in symbols[i:i + batch]]
        df = None
        for attempt in range(2):
            try:
                df = download(chunk, start=str(pd.Timestamp(start).date()), end=str(pd.Timestamp(end).date()),
                              actions=True, auto_adjust=False, group_by="ticker", progress=False, threads=True)
            except Exception:
                df = None
            if df is not None and not df.empty:
                break
            time.sleep(pause)
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([chunk, df.columns])
        b, a = frame_to_long(df)
        all_bars.append(b)
        all_actions.append(a)
    bars = pd.concat(all_bars, ignore_index=True) if all_bars else frame_to_long(
        pd.DataFrame(columns=pd.MultiIndex.from_tuples([("X", "Close")])))[0]
    actions = pd.concat(all_actions, ignore_index=True) if all_actions else pd.DataFrame(
        columns=["date", "symbol", "kind", "value"])
    return to_raw(bars, actions)
