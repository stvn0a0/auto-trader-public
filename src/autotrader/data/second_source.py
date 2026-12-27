"""Settle the Alpaca download's doubtful records with a second source. No network calls.

Alpaca's bars are the price source. Its corporate actions have gaps: spin-offs that are missing or
filed as splits, a few issuers whose dividends are listed after foreign withholding tax, the same
payment filed under an old and a new CUSIP, and tickers that belonged to another company earlier.
The Yahoo snapshot covers companies that still trade and is used here only as a referee, together
with Alpaca's own opening prices. The same rules apply to every stock, every
decision is written to the audit, and whatever the rules can't settle stays blocked unless
dividend_reviews.csv records an amount.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.config import REPO_ROOT

OWNER_COLS = ["symbol", "starts", "old_symbol", "price_symbol", "note"]
WITHHELD = (0.25, 0.15)  # Irish and Dutch dividend withholding tax
NET_AMOUNTS_SINCE = pd.Timestamp("2023-01-01")  # the first withheld amount in the download is April 2023
PRICE_TOLERANCE = 0.12   # log distance between a filed ratio and the one the opening price implies
SMALLEST_MOVE = 0.03


def load_owners(path: Path | None = None) -> pd.DataFrame:
    """ticker_owners.csv: tickers that passed from one company to another during the study."""
    df = pd.read_csv(path or REPO_ROOT / "ticker_owners.csv", comment="#", dtype=str, keep_default_na=False)
    return df.assign(starts=pd.to_datetime(df.starts))[OWNER_COLS]


def load_reviews(path: Path | None = None) -> dict:
    """dividend_reviews.csv: amounts per share entered one by one because the rules can't settle them."""
    df = pd.read_csv(path or REPO_ROOT / "dividend_reviews.csv", comment="#", parse_dates=["date"])
    return {(r.symbol, r.date): float(r.amount) for r in df.itertuples()}


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.0006, 0.002 * b)


def settle_cash(rows: list[dict], second: float | None, reviewed: float | None, day) -> tuple[float | None, str]:
    """One day's cash per share for one stock, and the reason. None means it stays blocked."""
    rates = [float(r["rate"]) for r in rows]
    total, foreign = sum(rates), any(r.get("foreign") is True for r in rows)
    if reviewed is not None:
        return reviewed, "reviewed"
    if second is not None:
        for r in rates:
            if _same(r, second):
                return r, "confirmed" if len(rates) == 1 else "one_payment"
        if len(rates) > 1 and _same(total, second):
            return total, "separate_payments"
        for r in rates:
            if any(_same(r / (1 - w), second) for w in WITHHELD):
                return second, "restored_before_withholding"
        if len(rates) == 1 and not foreign:
            return rates[0], "kept_primary"
        return None, "foreign_amount_conflicts" if foreign else "amounts_conflict"
    if foreign and pd.Timestamp(day) >= NET_AMOUNTS_SINCE:
        return None, "foreign_amount_unconfirmed"
    if len(rates) == 1:
        return rates[0], "single_source"
    if all(_same(r, rates[0]) for r in rates):
        return rates[0], "one_payment"
    return None, "different_amounts_need_review"


def settle_splits(first: dict, second: dict, bars: pd.DataFrame) -> tuple[dict, list[dict]]:
    """{(symbol, day): ratio} from both sources, each checked against the opening price.

    A spin-off is stored as a ratio too: it removes the opening drop as if the new shares were sold
    at once and the money put back into the parent, which is how both sources file most of them.
    """
    b = bars.sort_values(["symbol", "date"])
    prev = b.groupby("symbol").close.shift()
    implied = dict(zip(zip(b.symbol, b.date), prev / b.open))
    out, audit = {}, []

    def note(key, ratio, basis):
        if ratio is not None:
            out[key] = float(ratio)
        audit.append({"symbol": key[0], "date": str(key[1].date()), "basis": basis, "alpaca": first.get(key),
                      "second": second.get(key), "price_implied": implied.get(key), "used": ratio})

    def fits(ratio, key):
        x = implied.get(key, np.nan)
        return bool(np.isfinite(x)) and abs(np.log(x / ratio)) <= PRICE_TOLERANCE

    for key, ratio in first.items():
        other, x = second.get(key), implied.get(key, np.nan)
        agreed = other is not None and abs(ratio / other - 1) <= 0.01
        # Alone, a filed ratio must explain the open better than "nothing happened" does.
        explains = fits(ratio, key) and abs(np.log(x / ratio)) < abs(np.log(x))
        if agreed or explains or not np.isfinite(x):
            out[key] = float(ratio)
        elif other is not None and fits(other, key):
            note(key, other, "second_source_fits_price")
        elif abs(np.log(x)) > SMALLEST_MOVE:
            note(key, x, "price_implied")
        else:
            note(key, None, "dropped_no_price_move")
    for key, ratio in second.items():
        if key in first or key not in implied or not np.isfinite(implied[key]):
            continue
        ok = fits(ratio, key)
        note(key, ratio if ok else None, "second_source_only_fits_price" if ok else "second_source_rejected")
    return out, audit


def separate_owners(bars, iv, events, owners):
    """Give the earlier company its own name, membership and records.

    With a price_symbol, the earlier company was renamed, so it takes that ticker's whole history
    (as renames.csv does). Returns bars, membership, events and {old name: price ticker}.
    """
    aliases = {}
    for o in owners.itertuples(index=False):
        mine, before = bars.symbol.eq(o.symbol), bars.date.lt(o.starts)
        if o.price_symbol:
            aliases[o.old_symbol] = o.price_symbol
            old = bars[bars.symbol.eq(o.price_symbol)].assign(symbol=o.old_symbol)
            bars = pd.concat([bars[~(mine & before)], old], ignore_index=True)
        else:
            bars = bars.assign(symbol=bars.symbol.mask(mine & before, o.old_symbol))
        early = iv[iv.symbol.eq(o.symbol) & iv.start.lt(o.starts)]
        late = iv[iv.symbol.eq(o.symbol) & iv.end.ge(o.starts)]
        last = o.starts - pd.Timedelta(days=1)
        iv = pd.concat([iv[iv.symbol.ne(o.symbol)],
                        early.assign(symbol=o.old_symbol, end=early.end.clip(upper=last)),
                        late.assign(start=late.start.clip(lower=o.starts))], ignore_index=True)
        target = o.price_symbol or o.old_symbol
        events = [e if e["terms"].get("symbol") != o.symbol or pd.Timestamp(e["date"]) >= o.starts
                  else {**e, "terms": {**e["terms"], "symbol": target}} for e in events]
    return bars, iv.sort_values(["symbol", "start"]).reset_index(drop=True), events, aliases


def drop_previous_owner_records(events, iv, pairs):
    """A renamed company's new ticker may have belonged to someone else before the rename."""
    taken: dict[str, pd.Timestamp] = {}
    for old, new in pairs.items():
        end = iv.loc[iv.symbol.eq(old), "end"].max()
        taken[new] = max(taken.get(new, end), end)
    kept, dropped = [], set()
    for e in events:
        symbol, d = e["terms"].get("symbol"), pd.Timestamp(e["date"])
        if symbol in taken and d <= taken[symbol]:
            dropped.add((symbol, d))
        else:
            kept.append(e)
    return kept, dropped


def missing_dividends(second: dict, booked: set, previous_owner: set, bars, near_days: int = 20) -> dict:
    """Dividends only the second source has: records filed under a ticker the company no longer uses,
    and late-2024 dividends processed in 2025. Skipped when the download has a payment close by (the
    same one, dated differently), when it belonged to the ticker's previous owner, or without a price."""
    priced = set(zip(bars.symbol, bars.date))
    days: dict[str, list] = {}
    for s, d in booked:
        days.setdefault(s, []).append(d)
    return {(s, d): v for (s, d), v in second.items()
            if (s, d) in priced and (s, d) not in previous_owner
            and not any(abs((d - x).days) <= near_days for x in days.get(s, ()))}


def drop_later_owners(bars, iv, gap_days: int = 20):
    """Prices that start again, or start at all, after a company left the index belong to someone else."""
    ends = iv.groupby("symbol").end.max()
    b = bars.sort_values(["symbol", "date"])
    previous = b.groupby("symbol").date.shift()
    new_run = previous.isna() | (b.date - previous).dt.days.gt(gap_days)
    foreign = (new_run & b.date.gt(b.symbol.map(ends))).astype(int).groupby(b.symbol).cummax().astype(bool)
    return b[~foreign].reset_index(drop=True), {k: int(v) for k, v in foreign.groupby(b.symbol).sum().items() if v}
