"""Checks run on every load. Errors stop the run; warnings are printed on every report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.config import REPO_ROOT
from autotrader.data.membership import member_counts, members_on, membership_mask
from autotrader.panel import Panel

# A download is saved only when it is complete enough to plan from. On 2026-12-13, 5 of 503 members (1.0%) had no
# price for ordinary reasons: takeovers and renames that the member list did not show yet.
MIN_PRICED = 0.98
# Members that had a price last time and have none now. A few can be takeovers. But the last group of 100 tickers is a
# small one (4 members on 2026-12-21: YUM, ZBH, ZBRA, ZTS), so losing it would never show in the share above.
# A stock that came back without its history counts with them.
MAX_VANISHED = 3
FEW_DAYS = 5   # a stock may lose this many of its recent days, the market series none: its days are the calendar

# A raw closing price never changes afterwards. If a symbol's whole past comes back multiplied by one number, the
# source has put it on another scale. Differences under half a percent are rounding and late corrections.
RESCALED_FROM = 0.005
RESCALED_SPREAD = 0.002   # the most by which the days may disagree about that number
RESCALED_DAYS = 20        # so many days of the last snapshot must show it; of the closes in known_closes.csv, one is enough
RECENT_SESSIONS = 300     # how far back in the last snapshot to look: more than a year, the longest any strategy needs
KNOWN_COLUMNS = ["symbol", "date", "close", "note"]


@dataclass
class QualityReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    coverage: pd.DataFrame = field(default_factory=pd.DataFrame)
    missing_symbols: list[str] = field(default_factory=list)
    big_moves: pd.DataFrame = field(default_factory=pd.DataFrame)
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_markdown(self) -> str:
        lines = ["# Data quality report", ""]
        lines.append(f"**Status:** {'OK' if self.ok else 'ERRORS - runs that need this data will stop'}")
        lines.append("")
        if self.errors:
            lines += ["## Errors", ""] + [f"- {e}" for e in self.errors] + [""]
        if self.warnings:
            lines += ["## Warnings", ""] + [f"- {w}" for w in self.warnings] + [""]
        if not self.coverage.empty:
            lines += ["## How many index members have prices, by year", "",
                      "| Year | Members (any day) | With prices | Share |", "|---|---|---|---|"]
            for year, row in self.coverage.iterrows():
                lines.append(f"| {year} | {int(row.members)} | {int(row.members_with_prices)} | "
                             f"{row.members_with_prices_share:.1%} |")
            lines.append("")
        if not self.dropped.empty:
            lines += [f"## Cleaning: removed {len(self.dropped)} row(s) with a non-positive price", "",
                      "| Date | Symbol | Open | Close | Volume |", "|---|---|---|---|---|"]
            for r in self.dropped.head(50).itertuples(index=False):
                lines.append(f"| {pd.Timestamp(r.date).date()} | {r.symbol} | {r.open} | {r.close} | {r.volume} |")
            lines.append("")
        if self.missing_symbols:
            lines += [f"## Members with no prices at all ({len(self.missing_symbols)})", "",
                      ", ".join(self.missing_symbols), ""]
        if not self.big_moves.empty:
            lines += [f"## Moves over 50% in a day without a split ({len(self.big_moves)})", "",
                      "| Date | Symbol | Move |", "|---|---|---|"]
            for r in self.big_moves.head(50).itertuples(index=False):
                lines.append(f"| {r.date.date()} | {r.symbol} | {r.move:+.1%} |")
            lines.append("")
        return "\n".join(lines)


def clean_bars(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Declared cleaning rule: a row with a non-positive price is removed (treated as a missing day)
    and listed. Snapshots keep the download as it came; cleaning happens when it is loaded."""
    bad = (bars[["open", "high", "low", "close"]] <= 0).any(axis=1)
    return bars[~bad].reset_index(drop=True), bars[bad].reset_index(drop=True)


def newest_prices(bars: pd.DataFrame) -> tuple[pd.Timestamp, set[str]]:
    """The newest day in a download, and the symbols with a usable price on it."""
    good, _ = clean_bars(bars)
    day = pd.Timestamp(good["date"].max())
    return day, set(good.loc[good["date"] == day, "symbol"])


def lost_history(bars: pd.DataFrame, previous: pd.DataFrame, symbols, most: int) -> set[str]:
    """Which of these symbols now lack more than `most` of the days they had in the last snapshot. Without its past a
    stock cannot be ranked, so the plan would sell it, although it has a price on the newest day."""
    old, _ = clean_bars(previous)
    recent = sorted(old["date"].unique())[-RECENT_SESSIONS:]
    old = old.loc[old["date"].isin(recent) & old["symbol"].isin(symbols), ["symbol", "date"]]
    both = old.merge(clean_bars(bars)[0][["symbol", "date"]].drop_duplicates(), how="left", indicator=True)
    lost = both.loc[both["_merge"] == "left_only", "symbol"].value_counts()
    return set(lost.index[lost > most])


def some_names(symbols: list[str], most: int = 15) -> str:
    more = f" and {len(symbols) - most} more" if len(symbols) > most else ""
    return ", ".join(symbols[:most]) + more


def load_known_closes(path: Path | None = None) -> pd.DataFrame:
    """Closing prices known to be right, for a past that the source has on the wrong scale (known_closes.csv)."""
    path = Path(path) if path else REPO_ROOT / "known_closes.csv"
    if not path.exists():
        return pd.DataFrame(columns=KNOWN_COLUMNS)
    df = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False)
    df["symbol"] = df["symbol"].str.strip()
    df["date"], df["close"] = pd.to_datetime(df["date"]), df["close"].astype(float)
    return df[KNOWN_COLUMNS]


def _missing_split(own: pd.DataFrame, splits: pd.DataFrame, last: pd.Timestamp, factor: float) -> tuple | None:
    """The day and ratio of a split that the source has worked into the older prices but does not list. Without it,
    putting those prices back would look like a crash on the day after `last`. own: the symbol's bars."""
    own = own[own["close"] > 0].sort_values("date")
    later = own[own["date"] > last]
    if later.empty:
        return None
    day, move = later["date"].iloc[0], later["close"].iloc[0] / own.loc[own["date"] <= last, "close"].iloc[-1]
    if (splits["date"] <= day).any() or abs(np.log(move * factor)) <= abs(np.log(move)):
        return None
    return day, 1 / factor


def undo_rescaling(bars: pd.DataFrame, actions: pd.DataFrame, known: pd.DataFrame,
                   min_days: int) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Put a past that the source has on another scale back on the right one. Also returns what was done, and which
    differences were left alone, in sentences for the quality report.
    known: closes [symbol, date, close] known to be right. min_days: on how many of them the scale must be off.

    Yahoo listed a spin-off of International Paper on 2026-12-07 as a 1.118-for-1 split but left the older prices as
    they were. Undoing that split (data/yahoo.py) then made all of them 11.8% too high. The split itself stays: the
    return over that day needs it."""
    if known.empty:
        return bars, actions, []
    closes = bars.loc[bars["date"] >= known["date"].min(), ["symbol", "date", "close"]]
    both = closes.merge(known[["symbol", "date", "close"]], on=["symbol", "date"], suffixes=("", "_known"))
    both = both[(both["close"] > 0) & (both["close_known"] > 0)]
    both["factor"] = both["close"] / both["close_known"]
    both["differs"] = (both["factor"] - 1).abs() >= RESCALED_FROM
    scale, added, put_back, left = np.ones(len(bars)), [], [], []
    for symbol, days in both[both["symbol"].isin(both.loc[both["differs"], "symbol"])].groupby("symbol"):
        last = days.loc[days["differs"], "date"].max()
        factors = days.loc[days["date"] <= last, "factor"]
        if days["differs"].sum() < min_days or factors.max() / factors.min() - 1 >= RESCALED_SPREAD:
            left.append(symbol)
            continue
        factor = factors.median()
        splits = actions[(actions["symbol"] == symbol) & (actions["kind"] == "split") & (actions["date"] > last)]
        # After missed evenings, `known` ends some days before the split that did this. Those days are off as well.
        cause = splits.loc[(splits["value"] / factor - 1).abs() < RESCALED_SPREAD, "date"].min()
        if pd.notna(cause) and not days["date"].between(last, cause, inclusive="neither").any():
            last = cause - pd.Timedelta(days=1)
        past = (bars["symbol"] == symbol) & (bars["date"] <= last)
        scale[past.to_numpy()] = factor
        note = f"up to {bars.loc[past, 'date'].max().date()}, divided by {factor:.5g}"
        split = _missing_split(bars[bars["symbol"] == symbol], splits, last, factor)
        if split:
            added.append((split[0], symbol, "split", split[1]))
            note += f"; added the split of {split[0].date()} that the source does not list"
        put_back.append(f"{symbol} ({note})")
    if put_back:
        bars = bars.assign(**{c: bars[c] / scale for c in ("open", "high", "low", "close")},
                           volume=bars["volume"] * scale)
    if added:
        new = pd.DataFrame(added, columns=["date", "symbol", "kind", "value"])
        actions = pd.concat([actions, new], ignore_index=True) if len(actions) else new
    notes = []
    if put_back:
        notes.append(f"old prices that the source has on another scale were put back: {some_names(put_back)}")
    if left:
        notes.append(f"old closing prices that differ from the known ones were left as downloaded: {some_names(left)}")
    return bars, actions, notes


def coverage_errors(bars: pd.DataFrame, intervals: pd.DataFrame, market: str, previous: pd.DataFrame) -> list[str]:
    """Why this download is too incomplete to be saved, if it is. Everything is judged on its newest day.
    previous: the bars of the last saved snapshot, empty if there is none."""
    day, priced = newest_prices(bars)
    if not priced:
        return ["the download is empty"]
    members = members_on(intervals, day)
    missing = sorted(members - priced)
    errors = []
    if market not in priced:
        errors.append(f"the market series {market} has no price on {day.date()}")
    if members and (len(members) - len(missing)) / len(members) < MIN_PRICED:
        errors.append(f"only {len(members) - len(missing)} of {len(members)} index members have a price on "
                      f"{day.date()}; missing: {some_names(missing)}")
    last_time, had = newest_prices(previous)
    vanished = [s for s in missing if s in had]
    short = sorted(lost_history(bars, previous, members & priced, FEW_DAYS))
    if market in priced and lost_history(bars, previous, [market], 0):
        errors.append(f"the market series {market} came back without days that the last download had")
    if vanished and len(vanished) + len(short) > MAX_VANISHED:
        errors.append(f"{len(vanished)} index members had a price on {last_time.date()} in the last download but have "
                      f"none on {day.date()}: {some_names(vanished)}")
    if short and len(vanished) + len(short) > MAX_VANISHED:
        errors.append(f"{len(short)} index members came back without days that the last download had: "
                      f"{some_names(short)}")
    return errors


def quality_report(panel: Panel, intervals: pd.DataFrame, sessions, market: str = "SPY",
                   member_range: tuple[int, int] = (480, 520), member_check_from="2001-01-01") -> QualityReport:
    rep = QualityReport()
    sessions = pd.DatetimeIndex(sessions)

    if sessions.has_duplicates:
        rep.errors.append("duplicate session dates")
    close = panel.close
    bad = (close <= 0) | (panel.open <= 0)
    if bool(bad.to_numpy().any()):
        where = bad.stack()
        where = where[where]
        first = where.index[0]
        rep.errors.append(f"non-positive prices in {len(where)} cells (first: {first[1]} on {first[0].date()})")
    if market not in close.columns or close[market].reindex(sessions).isna().any():
        rep.errors.append(f"the market series {market} is missing on some sessions")

    counts = member_counts(intervals, sessions)
    checked = counts[counts.index >= pd.Timestamp(member_check_from)]
    off = checked[(checked < member_range[0]) | (checked > member_range[1])]
    if len(off):
        rep.errors.append(f"member count outside {member_range} on {len(off)} sessions "
                          f"(e.g. {off.index[0].date()}: {off.iloc[0]})")

    member_symbols = sorted(set(intervals["symbol"]))
    mask = membership_mask(intervals, sessions, member_symbols)
    has_price = close.reindex(index=sessions, columns=member_symbols).notna()
    rows = {}
    for year, idx in mask.groupby(mask.index.year).groups.items():
        m = mask.loc[idx]
        members = m.any()
        with_prices = (m & has_price.loc[idx]).any()
        n, k = int(members.sum()), int((members & with_prices).sum())
        rows[year] = {"members": n, "members_with_prices": k,
                      "members_with_prices_share": (k / n) if n else np.nan}
    rep.coverage = pd.DataFrame.from_dict(rows, orient="index")
    member_any = mask.any()
    rep.missing_symbols = sorted(s for s in member_symbols
                                 if member_any.get(s, False) and not has_price[s].any())
    if rep.missing_symbols:
        rep.warnings.append(f"{len(rep.missing_symbols)} index members have no prices at all "
                            "(mostly companies that no longer trade); results are survivor-biased and provisional")

    prev = close.ffill().shift(1)
    move = (close * panel.split) / prev - 1.0
    valid = (close > 0) & (prev > 0)
    big = move.where(valid & (move.abs() > 0.5)).stack().dropna()
    rep.big_moves = pd.DataFrame({"date": big.index.get_level_values(0), "symbol": big.index.get_level_values(1),
                                  "move": big.to_numpy()})
    if len(rep.big_moves):
        rep.warnings.append(f"{len(rep.big_moves)} one-day moves over 50% without a split; check them")
    return rep
