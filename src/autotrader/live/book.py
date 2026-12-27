"""What the paper account is worth at each close, and what it holds at the last one, worked out from our own
log of fills.

The broker's own number is taken a few minutes after the open, which cannot be compared with SPY's
close, and practice accounts ignore splits, takeovers and new names. This is the record a real owner
would have: a split multiplies the shares, and a company that stopped trading keeps its last price.
Dividends are left out, as they are for the index it is compared with.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class _Stock:
    units: float = 0.0
    paid: float = 0.0                     # for the shares still held
    price: float = 0.0                    # the last close seen, or what was paid until there is one
    priced: pd.Timestamp | None = None    # the session of that close


def _walk(fills: pd.DataFrame, start_cash: float, close: pd.DataFrame, split: pd.DataFrame):
    """Keep the books through every session from the last close before the first buy. Yields the session, the
    cash and the stocks as they are at its close (the same dictionary each time)."""
    buys = fills[fills["side"] == "buy"]
    if buys.empty or not len(close.index):
        return
    sessions = close.index
    start = max(int(sessions.searchsorted(buys["date"].min())) - 1, 0)
    by_day = {d: list(f.itertuples(index=False)) for d, f in fills.groupby("date")}
    cash, stocks = float(start_cash), {}
    for d in sessions[start:]:
        for s, held in stocks.items():
            ratio = split.at[d, s] if s in split.columns else 1.0
            if pd.notna(ratio) and ratio != 1.0:
                held.units *= ratio
                held.price /= ratio
        for f in by_day.get(d, ()):
            held = stocks.setdefault(f.symbol, _Stock())
            if f.side == "buy":
                cash -= f.qty * f.price
                held.units += f.qty
                held.paid += f.qty * f.price
                held.price = held.price or f.price
            else:  # the broker's share count can be wrong after a split, so a sale is a part of the holding
                cash += held.units * f.part * f.price
                held.units *= 1 - f.part
                held.paid *= 1 - f.part
        for s, held in stocks.items():
            price = close.at[d, s] if s in close.columns else None
            if pd.notna(price):
                held.price, held.priced = float(price), d
        yield d, cash, stocks


def closing_values(fills: pd.DataFrame, start_cash: float, close: pd.DataFrame, split: pd.DataFrame) -> pd.Series:
    """fills: StateStore.fills(). close, split: raw closes and split ratios by session and symbol.
    One value per session, from the last close before the first buy. Empty until something is bought."""
    return pd.Series({d: cash + sum(h.units * h.price for h in stocks.values())
                      for d, cash, stocks in _walk(fills, start_cash, close, split)}, dtype=float)


def holdings(fills: pd.DataFrame, start_cash: float, close: pd.DataFrame,
             split: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """What is held at the last close, and the cash beside it; together they are the last of closing_values.
    One row per stock: worth; change (against the average price paid); priced (the session its price is from:
    an older one when the company stopped trading, none when it never had a price)."""
    cash, stocks = float(start_cash), {}
    for _, cash, stocks in _walk(fills, start_cash, close, split):
        pass  # only the last close counts here
    rows = {s: (h.units * h.price, h.units * h.price / h.paid - 1, h.priced)
            for s, h in sorted(stocks.items()) if h.units > 1e-9}  # share counts are kept to nine decimals
    return pd.DataFrame.from_dict(rows, orient="index", columns=["worth", "change", "priced"]), cash
