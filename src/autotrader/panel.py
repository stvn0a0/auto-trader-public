"""Prices as date x symbol tables, and the adjustments that make them comparable over time.

Everything here is causal: the value on a date uses only rows dated on or before it. Raw prices
are as-traded. Adjustments are built forward from the start, so a split or dividend changes the
series only from its own date on, and a later event never rewrites the past.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

PRICE_FIELDS = ("open", "high", "low", "close")


@dataclass(frozen=True)
class Panel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    split: pd.DataFrame      # new shares per old share on the ex-date, else 1.0
    dividend: pd.DataFrame   # cash per share on the ex-date (as paid), else 0.0

    @property
    def sessions(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    def as_of(self, d) -> "Panel":
        """The panel as it was known at the close of session d."""
        d = pd.Timestamp(d)
        return Panel(**{k: getattr(self, k).loc[:d] for k in _FIELDS})

    def select(self, symbols) -> "Panel":
        symbols = list(symbols)
        return Panel(**{k: getattr(self, k)[symbols] for k in _FIELDS})


_FIELDS = ("open", "high", "low", "close", "volume", "split", "dividend")


def build_panel(bars: pd.DataFrame, actions: pd.DataFrame, sessions) -> Panel:
    """bars: long [date, symbol, open, high, low, close, volume] (raw); actions: long [date, symbol, kind, value]."""
    sessions = pd.DatetimeIndex(sessions)
    symbols = sorted(bars["symbol"].unique())
    wide = {}
    for f in ("open", "high", "low", "close", "volume"):
        t = bars.pivot_table(index="date", columns="symbol", values=f, aggfunc="last")
        wide[f] = t.reindex(index=sessions, columns=symbols).astype(float)
    split = pd.DataFrame(1.0, index=sessions, columns=symbols)
    div = pd.DataFrame(0.0, index=sessions, columns=symbols)
    if len(actions):
        a = actions[actions["symbol"].isin(symbols)].copy()
        # an action dated on a non-session applies on the next session
        pos = sessions.searchsorted(pd.DatetimeIndex(a["date"]), side="left")
        a = a[pos < len(sessions)]
        a["session"] = sessions[pos[pos < len(sessions)]]
        for row in a.itertuples(index=False):
            if row.kind == "split":
                split.loc[row.session, row.symbol] *= float(row.value)
            elif row.kind == "dividend":
                div.loc[row.session, row.symbol] += float(row.value)
    return Panel(split=split, dividend=div, **wide)


def split_factor(p: Panel) -> pd.DataFrame:
    """Running product of split ratios up to and including each date."""
    return p.split.cumprod()


def split_adjusted(p: Panel) -> Panel:
    """Prices scaled forward by the splits so far (continuous across splits); volume scaled down."""
    f = split_factor(p)
    return Panel(
        open=p.open * f, high=p.high * f, low=p.low * f, close=p.close * f, volume=p.volume / f,
        split=p.split * 0 + 1.0, dividend=p.dividend * 0.0,
    )


def _alive_from_first_bar(close: pd.DataFrame) -> pd.DataFrame:
    return close.notna().cummax()


def total_return_index(p: Panel) -> pd.DataFrame:
    """Value of one dollar invested at each stock's first bar, dividends reinvested.

    Daily return r_t = split_t * (close_t + dividend_t) / close_{t-1} - 1. Halts carry the last
    close; after the last bar the index stays flat (the simulator handles stocks that stop).
    """
    close_ff = p.close.ffill()
    prev = close_ff.shift(1)
    r = p.split * (close_ff + p.dividend) / prev - 1.0
    started = _alive_from_first_bar(p.close)
    r = r.where(started & prev.notna(), 0.0)
    tri = (1.0 + r).cumprod()
    return tri.where(started)


def tr_open(p: Panel) -> pd.DataFrame:
    """Open prices on the same total-return scale as the index (NaN when there is no bar).

    On an ex-dividend date the scale uses that day's close, so a fill at this open carries a little
    same-day information. The Alpaca study fills at split-only opens (research/alpaca_slots.py)."""
    tri = total_return_index(p)
    return p.open * (tri / p.close)


def daily_returns(tri: pd.DataFrame) -> pd.DataFrame:
    return tri.pct_change(fill_method=None)


def last_bar_dates(p: Panel) -> pd.Series:
    """The last date each symbol traded (uses the whole panel; only for valuing stocks that stopped)."""
    has = p.close.notna()
    idx = p.sessions
    out = {}
    for sym in p.symbols:
        col = has[sym].to_numpy()
        out[sym] = idx[np.flatnonzero(col)[-1]] if col.any() else pd.NaT
    return pd.Series(out)


def with_frames(p: Panel, **kw) -> Panel:
    return replace(p, **kw)
