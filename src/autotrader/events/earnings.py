"""Rung 4a: skip new buys of a stock whose next earnings report is expected within 5 sessions.

The next date is estimated only from the company's earlier report dates (last date plus the
median of the last four gaps), the same guess the live loop has to make, so the time machine is
respected. Holdings are never sold because of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from autotrader.calendar import TradingCalendar

OVERDUE_DAYS = 45


def estimate_next(past_dates: list[pd.Timestamp], d: pd.Timestamp) -> pd.Timestamp | None:
    known = sorted(x for x in past_dates if x <= d)
    if len(known) < 2:
        return None
    gaps = np.diff([x.value for x in known[-5:]]) / 86_400e9
    return (known[-1] + pd.Timedelta(days=float(np.median(gaps)))).normalize()


def about_to_report(dates_by_symbol: dict[str, list[pd.Timestamp]], d: pd.Timestamp, cal: TradingCalendar,
                    window: int) -> set[str]:
    d = pd.Timestamp(d)
    try:
        horizon_end = cal.offset(cal.latest_on_or_before(d), window)
    except KeyError:
        horizon_end = d + pd.Timedelta(days=window * 7 / 5)
    out = set()
    for sym, dates in dates_by_symbol.items():
        nxt = estimate_next(dates, d)
        if nxt is not None and d - pd.Timedelta(days=OVERDUE_DAYS) <= nxt <= horizon_end:
            out.add(sym)
    return out


def blocked_by_date(dates_by_symbol, decisions, cal: TradingCalendar, window: int) -> dict:
    return {pd.Timestamp(d): about_to_report(dates_by_symbol, d, cal, window) for d in decisions}
