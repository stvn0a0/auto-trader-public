"""Download pipeline: membership, prices, actions and the trading calendar, as dated snapshots."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Callable

import pandas as pd

from autotrader.calendar import TradingCalendar
from autotrader.data import membership, quality, yahoo
from autotrader.data import renames as rename_list
from autotrader.data.store import SnapshotStore
from autotrader.declarations import Declarations
from autotrader.panel import Panel, build_panel


@dataclass
class UpdateSummary:
    stamp: str
    symbols_requested: int
    symbols_with_prices: int
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    quality_ok: bool
    report_path: Path
    saved: bool = True          # False: the download was too incomplete, so the last good snapshot stays
    errors: list[str] = field(default_factory=list)


NEW_YORK = "America/New_York"
DAY_DONE = time(16, 30)  # New York. The market closes at 16:00, and half an hour later the day's prices are in
LIST_MAX_AGE_DAYS = 14   # the index changes a few names a month, so a list this old is still nearly right
LIST_QUIET_DAYS = 3      # up to this age a reused list is as good as new, and no reason for an alarm
LIST_MAX_CHANGES = 60    # more names than this changing at once means a broken file, not a rebalance


def current_membership(store: SnapshotStore, fetch: Callable[[], str],
                       stamp: str) -> tuple[pd.DataFrame, str | None, str, bool]:
    """Today's member list, or the last good one when the source is gone or broken: then with a sentence that says
    so, the same one every day, the reason apart from it, because its details can differ from day to day, and
    whether the list is old enough for a person to hear about it."""
    saved = store.stamps("membership")
    today = pd.to_datetime(stamp[:8], format="%Y%m%d", errors="coerce")
    today = pd.Timestamp.today().normalize() if pd.isna(today) else today
    try:
        fresh = membership.parse_intervals(fetch())
        if saved:
            before, now = (membership.members_on(x, today) for x in (store.read_latest("membership"), fresh))
            if len(before ^ now) > LIST_MAX_CHANGES:
                raise ValueError(f"{len(before ^ now)} names differ from the last list")
        return fresh, None, "", False
    except Exception as e:
        problem, reason = "the S&P 500 member list could not be used", f"{type(e).__name__}: {str(e)[:200]}"
        made = pd.to_datetime(saved[-1][:8], format="%Y%m%d", errors="coerce") if saved else pd.NaT
        if pd.isna(made) or (today - made).days > LIST_MAX_AGE_DAYS:
            raise RuntimeError(f"{problem} ({reason}), and there is no saved list from the last "
                               f"{LIST_MAX_AGE_DAYS} days") from e
        return (store.read_latest("membership"), f"{problem}; using the member list saved on {made.date()}", reason,
                (today - made).days > LIST_QUIET_DAYS)


ASK_AGAIN_ROUNDS = 2
ASK_AGAIN_GROUP = 20     # small groups, so that one bad answer costs little


def _replace(old: pd.DataFrame, new: pd.DataFrame, symbols: set[str]) -> pd.DataFrame:
    """`old`, with everything about these symbols taken from `new` instead."""
    parts = [p for p in (old[~old["symbol"].isin(symbols)], new[new["symbol"].isin(symbols)]) if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else old.iloc[0:0]


def _ask_again(bars: pd.DataFrame, actions: pd.DataFrame, wanted: set[str], market: str, previous: pd.DataFrame,
               fetch: Callable) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Yahoo sometimes returns nothing for a whole group of tickers, or only their newest days. Ask once more, and
    then once again, for each wanted symbol without a price on the newest day or without days that the last snapshot
    has. Whatever comes back replaces the first answer for that symbol."""
    for _ in range(ASK_AGAIN_ROUNDS):
        missing = sorted((wanted - quality.newest_prices(bars)[1])
                         | quality.lost_history(bars, previous, wanted, quality.FEW_DAYS)
                         | quality.lost_history(bars, previous, [market], 0))
        for i in range(0, len(missing), ASK_AGAIN_GROUP):
            group = missing[i:i + ASK_AGAIN_GROUP]
            new_bars, new_actions = fetch(group)
            found = set(new_bars["symbol"]) & set(group)
            bars, actions = _replace(bars, new_bars, found), _replace(actions, new_actions, found)
    return bars, actions


def _check_scale(bars: pd.DataFrame, actions: pd.DataFrame, previous: pd.DataFrame, old_symbols: pd.Series,
                 known_closes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Compare the raw prices with the last snapshot and with the closes in known_closes.csv. The last snapshot can be
    wrong itself, so those correct it first. Old tickers are left out: their prices in it are copies."""
    newest = sorted(previous["date"].unique())[-quality.RECENT_SESSIONS:]
    recent = previous[previous["date"].isin(newest) & ~previous["symbol"].isin(old_symbols)]
    recent, _, _ = quality.undo_rescaling(recent, actions, known_closes, 1)
    bars, actions, notes = quality.undo_rescaling(bars, actions, recent, quality.RESCALED_DAYS)
    bars, actions, more = quality.undo_rescaling(bars, actions, known_closes, 1)
    return bars, actions, notes + more


def update(store: SnapshotStore, decl: Declarations, stamp: str, results: Path,
           fetch_membership: Callable[[], str] = membership.download,
           fetch_prices: Callable = yahoo.fetch, end=None, renames: pd.DataFrame | None = None,
           keep=(), changes: pd.DataFrame | None = None, known_closes: pd.DataFrame | None = None,
           now=None) -> UpdateSummary:
    """renames: the declared ticker renames (renames.csv when not given). They are applied before
    the snapshots are written, so a corrected history always comes with a new snapshot stamp.
    keep: symbols to download whether or not they are on the member list (what the account wants or owns).
    changes: corrections to the member list (membership_changes.csv when not given).
    known_closes: closing prices known to be right (known_closes.csv when not given).
    now: the time of the download, with a time zone (the current time when not given)."""
    now = pd.Timestamp.now(tz=NEW_YORK) if now is None else pd.Timestamp(now).tz_convert(NEW_YORK)
    today = now.tz_localize(None).normalize()
    renames = rename_list.load_renames() if renames is None else renames
    changes = membership.load_changes() if changes is None else changes
    known_closes = quality.load_known_closes() if known_closes is None else known_closes
    intervals, list_warning, list_reason, list_is_old = current_membership(store, fetch_membership, stamp)
    intervals = rename_list.trim_overlaps(membership.apply_changes(intervals, changes), renames)
    symbols = sorted(set(membership.symbols_since(intervals, decl.data.start)) | set(decl.data.benchmarks)
                     | {decl.data.market} | rename_list.price_symbols(renames) | set(keep))
    end = pd.Timestamp(end) if end is not None else today + pd.Timedelta(days=1)

    def fetch(names):
        """Half a day must never enter a snapshot. Today's row is dropped only here, because yahoo.fetch needs
        it to undo a split that takes effect today. Today's splits and dividends are known already, and stay."""
        got, events = fetch_prices(names, decl.data.start, end)
        return (got if now.time() >= DAY_DONE else got[got["date"] < today]), events

    bars, actions = fetch(symbols)
    last_day, _ = quality.newest_prices(bars)
    price_symbol = dict(zip(renames["old_symbol"], renames["price_symbol"]))
    wanted = membership.members_on(intervals, last_day) | set(keep) | set(decl.data.benchmarks) | {decl.data.market}
    previous = store.read_latest("bars") if store.stamps("bars") else bars.iloc[0:0]
    bars, actions = _ask_again(bars, actions, {price_symbol.get(s, s) for s in wanted}, decl.data.market, previous, fetch)
    bars, actions, scale_notes = _check_scale(bars, actions, previous, renames["old_symbol"], known_closes)
    bars, actions = rename_list.apply_to_prices(bars, actions, renames)
    bars = bars.sort_values(["symbol", "date"]).reset_index(drop=True)
    sessions = pd.DatetimeIndex(sorted(bars.loc[bars["symbol"] == decl.data.market, "date"].unique()))

    gaps = quality.coverage_errors(bars, intervals, decl.data.market, previous)
    clean, dropped = quality.clean_bars(bars)
    if gaps:  # save nothing, so the last good snapshot stays the newest one
        rep = quality.QualityReport(errors=gaps)
    else:
        if list_warning is None:  # a reused list keeps its own date, so it can still grow too old
            store.write("membership", intervals, stamp)
        store.write("bars", bars, stamp)
        store.write("actions", actions.reset_index(drop=True), stamp)
        store.write("calendar", pd.DataFrame({"session": sessions}), stamp)
        panel = build_panel(clean, actions, sessions)
        rep = quality.quality_report(panel, intervals, sessions, market=decl.data.market)
    rep.dropped = dropped
    rep.warnings += scale_notes
    # What a person should hear about. The evening job raises an alarm the first time it sees a sentence, so the same
    # situation must give the same sentence every day: no counts and no times.
    notices = [list_warning] if list_is_old else []
    overdue = membership.overdue_rebalance(intervals, today)
    if overdue is not None:
        notices.append(f"the S&P 500 member list shows no change around the index change of {overdue.date()}, "
                       "so it may be out of date")
    rep.warnings += notices
    if list_warning:
        if not list_is_old:
            rep.warnings.append(list_warning)
        rep.warnings.append(f"why the member list could not be used: {list_reason}")
    if len(dropped):
        rep.warnings.append(f"removed {len(dropped)} row(s) with a non-positive price (declared cleaning rule)")
    out = Path(results) / "data"
    out.mkdir(parents=True, exist_ok=True)
    end_note = "This download was not saved; any earlier snapshot stays in use." if gaps else f"Snapshot: {stamp}"
    (out / "quality.md").write_text(rep.to_markdown() + f"\n\n{end_note}\n", encoding="utf-8")
    (out / "quality.json").write_text(json.dumps({
        "stamp": stamp, "ok": rep.ok, "saved": not gaps, "errors": rep.errors, "warnings": rep.warnings,
        "notices": notices,
        "missing_symbols": rep.missing_symbols,
        "coverage": {str(k): v for k, v in rep.coverage.to_dict(orient="index").items()},
    }, indent=2, default=str), encoding="utf-8")
    return UpdateSummary(stamp, len(symbols), int(bars["symbol"].nunique()), sessions.min(), sessions.max(),
                         rep.ok, out / "quality.md", saved=not gaps, errors=rep.errors)


def load(store: SnapshotStore) -> tuple[Panel, pd.DataFrame, TradingCalendar]:
    """The latest snapshots as a panel, the membership intervals and the calendar."""
    bars, _ = quality.clean_bars(store.read_latest("bars"))
    actions = store.read_latest("actions")
    intervals = store.read_latest("membership")
    sessions = pd.DatetimeIndex(store.read_latest("calendar")["session"])
    return build_panel(bars, actions, sessions), intervals, TradingCalendar(sessions)


def snapshot_id(store: SnapshotStore) -> str:
    return store.stamps("bars")[-1] if store.stamps("bars") else "none"
