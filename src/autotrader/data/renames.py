"""Declared ticker renames: which ticker holds a renamed company's price history at the source.

The membership list keeps a company's old ticker for the years before a rename (FB until 2022),
but Yahoo files the whole history under the current ticker (META) and returns nothing for the
old one, or, once someone reuses the old ticker, another company's prices. Each row of
renames.csv is checked before it is added: the old ticker's membership ends the day the
new one starts, and the price-holding ticker's prices run on without a jump across that day.
Chains point straight at the final ticker (SYMC and NLOK both point at GEN).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from autotrader.config import REPO_ROOT

COLUMNS = ["old_symbol", "price_symbol", "note"]


def load_renames(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else REPO_ROOT / "renames.csv"
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False)
    for col in ("old_symbol", "price_symbol"):
        df[col] = df[col].str.strip()
    return df[COLUMNS].reset_index(drop=True)


def price_symbols(renames: pd.DataFrame) -> set[str]:
    """Tickers to download so that renamed companies have prices, members or not."""
    return set(renames["price_symbol"])


def _concat(parts: list[pd.DataFrame], like: pd.DataFrame) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else like.iloc[0:0].copy()


def apply_to_prices(bars: pd.DataFrame, actions: pd.DataFrame,
                    renames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each old ticker a copy of its price ticker's bars and actions (splits, dividends).
    Whatever the source returned under the old ticker itself is dropped: it is either nothing
    or another company's prices."""
    if renames.empty:
        return bars, actions
    old = set(renames["old_symbol"])
    b = [bars[~bars["symbol"].isin(old)]]
    a = [actions[~actions["symbol"].isin(old)]]
    for o, p in zip(renames["old_symbol"], renames["price_symbol"]):
        b.append(bars[bars["symbol"] == p].assign(symbol=o))
        a.append(actions[actions["symbol"] == p].assign(symbol=o))
    b_out = _concat(b, bars).sort_values(["symbol", "date"]).reset_index(drop=True)
    a_out = _concat(a, actions).sort_values(["symbol", "date", "kind"]).reset_index(drop=True)
    return b_out, a_out


def trim_overlaps(intervals: pd.DataFrame, renames: pd.DataFrame) -> pd.DataFrame:
    """Membership days are inclusive, so on a rename day the old and the new ticker are both
    members. End the earlier ticker's interval the day before, so one company is never two
    members with the same prices. Only tickers of the same renamed company are touched."""
    if renames.empty:
        return intervals
    family: dict[str, set[str]] = {}
    for o, p in zip(renames["old_symbol"], renames["price_symbol"]):
        family.setdefault(p, {p}).add(o)
    group_of = {s: members for members in family.values() for s in members}
    out = intervals.copy()
    for i, row in out.iterrows():
        group = group_of.get(row["symbol"])
        if group is None or pd.isna(row["end"]):
            continue
        others = out.loc[out["symbol"].isin(group - {row["symbol"]}), "start"]
        if (others == row["end"]).any():
            out.at[i, "end"] = row["end"] - pd.Timedelta(days=1)
    return out
