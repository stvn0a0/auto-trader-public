"""S&P 500 membership by date, from the open fja05680/sp500 dataset (MIT licence).

The dataset is built from Wikipedia's change table and has known gaps: some changes are
missing, and renamed tickers appear as a removal plus an addition. Results that use it are
provisional, and the quality report counts members without prices.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.config import REPO_ROOT

FAR_FUTURE = pd.Timestamp("2200-01-01")
CHANGE_COLUMNS = ["date", "symbol", "action", "note"]
SAME_CHANGE = pd.Timedelta(days=14)  # the source may date a change a few days away from the announcement
# A quarterly change can be dated days away from its Monday, and some quarters have none at all. Of the 47 quarters
# from March 2015 to September 2026, 13 show no change within 3 days of the Monday, 7 none within 7 days, and only
# 2 (June 2021 and June 2025) none within 14. So two weeks to either side count, and nothing is said before they
# are over. After 45 days it is old news.
REBALANCE_NEAR = pd.Timedelta(days=14)
REBALANCE_LATEST = pd.Timedelta(days=45)

# Renamed upstream on 2026-12-21 (it was sp500_ticker_start_end.csv). Since then the years before 2019
# use the tickers of their time (PCLN, not BKNG); from 2019 on nothing changed.
SOURCE_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv"


def parse_intervals(csv_text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(csv_text))
    out = pd.DataFrame({
        "symbol": df["ticker"].astype(str).str.strip(),
        "start": pd.to_datetime(df["start_date"]),
        "end": pd.to_datetime(df["end_date"]),
    })
    return out.sort_values(["symbol", "start"]).reset_index(drop=True)


def load_changes(path: Path | None = None) -> pd.DataFrame:
    """Index changes entered by hand because the source is late with them (membership_changes.csv)."""
    path = Path(path) if path else REPO_ROOT / "membership_changes.csv"
    if not path.exists():
        return pd.DataFrame(columns=CHANGE_COLUMNS)
    df = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False)
    for col in ("symbol", "action"):
        df[col] = df[col].str.strip()
    df["date"] = pd.to_datetime(df["date"])
    return df[CHANGE_COLUMNS]


def apply_changes(intervals: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """The member list with the changes entered by hand. A change that the source has too, on that day or a
    nearby one, is left as the source has it, so an old row never does harm."""
    out = intervals.copy()
    for row in changes.sort_values("date").itertuples(index=False):
        mine = out[out["symbol"] == row.symbol]
        end = mine["end"].fillna(FAR_FUTURE)
        member = (mine["start"] <= row.date) & (end >= row.date)
        if row.action == "add" and not (member | mine["start"].between(row.date, row.date + SAME_CHANGE)).any():
            new = pd.DataFrame({"symbol": [row.symbol], "start": [row.date], "end": [pd.NaT]})
            out = pd.concat([out, new], ignore_index=True)
        elif row.action == "remove":
            out.loc[mine.index[member & (end > row.date + SAME_CHANGE)], "end"] = row.date
    return out.sort_values(["symbol", "start"]).reset_index(drop=True)


def overdue_rebalance(intervals: pd.DataFrame, today) -> pd.Timestamp | None:
    """The S&P 500 is rebalanced on the Monday after the third Friday of March, June, September and December.
    Returns the last such Monday if the list shows no change around it, a sign that nobody updates the list."""
    today = pd.Timestamp(today).normalize()
    changes = pd.concat([intervals["start"], intervals["end"]])
    for day in pd.date_range(today - REBALANCE_LATEST, today - REBALANCE_NEAR):
        rebalance = day.month % 3 == 0 and day.weekday() == 0 and 18 <= day.day <= 24  # its Friday: the 15th to 21st
        if rebalance and not ((changes - day).abs() <= REBALANCE_NEAR).any():
            return day
    return None


def membership_mask(intervals: pd.DataFrame, sessions, symbols) -> pd.DataFrame:
    """True where the symbol was a member on that session (start and end inclusive)."""
    sessions = pd.DatetimeIndex(sessions)
    symbols = list(symbols)
    mask = pd.DataFrame(False, index=sessions, columns=symbols)
    wanted = set(symbols)
    values = mask.to_numpy(copy=True)
    col = {s: i for i, s in enumerate(symbols)}
    for row in intervals.itertuples(index=False):
        if row.symbol not in wanted:
            continue
        end = row.end if not pd.isna(row.end) else FAR_FUTURE
        hit = (sessions >= row.start) & (sessions <= end)
        values[hit, col[row.symbol]] = True
    return pd.DataFrame(values, index=sessions, columns=symbols)


def members_on(intervals: pd.DataFrame, d) -> set[str]:
    d = pd.Timestamp(d)
    end = intervals["end"].fillna(FAR_FUTURE)
    hit = (intervals["start"] <= d) & (end >= d)
    return set(intervals.loc[hit, "symbol"])


def member_counts(intervals: pd.DataFrame, sessions) -> pd.Series:
    sessions = pd.DatetimeIndex(sessions)
    counts = np.zeros(len(sessions), dtype=int)
    for row in intervals.itertuples(index=False):
        end = row.end if not pd.isna(row.end) else FAR_FUTURE
        counts += (sessions >= row.start) & (sessions <= end)
    return pd.Series(counts, index=sessions)


def symbols_since(intervals: pd.DataFrame, start) -> list[str]:
    """Every symbol that was a member at any time on or after start."""
    end = intervals["end"].fillna(FAR_FUTURE)
    return sorted(set(intervals.loc[end >= pd.Timestamp(start), "symbol"]))


def download(timeout: int = 60, waits: tuple[int, ...] = (10, 60)) -> str:
    """The source as text. A website that is busy for a moment is asked again after each wait (seconds)."""
    import requests

    for wait in (*waits, None):
        try:
            r = requests.get(SOURCE_URL, timeout=timeout)
            r.raise_for_status()
            return r.text
        except requests.RequestException:
            if wait is None:
                raise
            time.sleep(wait)
