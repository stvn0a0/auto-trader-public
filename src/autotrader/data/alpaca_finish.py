"""Finish a blocked Alpaca download offline, using the Yahoo snapshot as a referee.

    python -m autotrader.data.alpaca_finish --partial alpaca-study.partial \
      --membership sp500_ticker_start_end.csv --renames renames.csv \
      --second data --out data/alpaca-study

Reads the completed request checkpoints; it has no network code and needs no keys. Nothing in the
download is changed. The result is a new snapshot that alpaca_slots can read, with every decision
in its manifest. The rules are in second_source.py, and the exceptions are in three files at the repo
root: ticker_owners.csv, dividend_reviews.csv and delistings.csv.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.bench.simulator import load_delistings
from autotrader.config import REPO_ROOT
from autotrader.data import alpaca_actions, alpaca_history as history, renames, second_source as ss
from autotrader.data.store import SnapshotStore

MERGERS = {"cash_mergers", "stock_mergers", "stock_and_cash_mergers"}


def _no_network(route, params):
    raise history.DataError("A request checkpoint is missing; finish the download first")


def referee(store: SnapshotStore, rename_path, owner_aliases):
    """The second source's dividends and split ratios by (symbol, day), under the old tickers too."""
    extra = pd.DataFrame([(o, p, "ticker_owners.csv") for o, p in owner_aliases.items()], columns=renames.COLUMNS)
    mapping = pd.concat([renames.load_renames(rename_path), extra], ignore_index=True)
    empty = pd.DataFrame(columns=["date", "symbol"])
    _, a = renames.apply_to_prices(empty, store.read_latest("actions"), mapping)
    a = a[a.date.between(history.START, history.END)]
    return tuple({(r.symbol, r.date): float(r.value) for r in a[a.kind.eq(kind)].itertuples()}
                 for kind in ("dividend", "split"))


def price_spin_offs(events, symbols, aliases, ratios, bars):
    """A recorded spin-off that neither source priced: use the opening drop, if there is one."""
    b = bars.sort_values(["symbol", "date"])
    implied = dict(zip(zip(b.symbol, b.date), b.groupby("symbol").close.shift() / b.open))
    added = []
    for e in events:
        s, d = e["terms"].get("source_symbol"), pd.Timestamp(e["date"])
        if e["type"] != "spin_offs" or s not in symbols:
            continue
        for name in [aliases.get(s, s), *[o for o, p in aliases.items() if p == aliases.get(s, s)]]:
            near = any(k[0] == name and abs((k[1] - d).days) <= 4 for k in ratios)
            x = implied.get((name, d), np.nan)
            if not near and np.isfinite(x) and np.log(x) > ss.SMALLEST_MOVE:
                ratios[(name, d)] = float(x)
                added.append({"symbol": name, "date": str(d.date()), "basis": "spin_off_priced_at_open", "used": float(x)})
    return added


def settle_flags(flags: pd.DataFrame, bars, ratios, delistings):
    """Drop the noncash flags that the prices or the exception files already explain."""
    last = bars.groupby("symbol").date.max()
    listed = set(delistings.symbol)
    b = bars.sort_values(["symbol", "date"])
    move = dict(zip(zip(b.symbol, b.date), np.log(b.open / b.groupby("symbol").close.shift())))
    why = Counter()

    def explained(r):
        end = last.get(r.symbol)
        if end is None or r.date > end + pd.Timedelta(days=30):
            return "no_prices_at_the_event"
        if r.type == "spin_offs":
            if any(k[0] == r.symbol and abs((k[1] - r.date).days) <= 4 for k in ratios):
                return "spin_off_priced"
            return None
        if end < history.END and abs((end - r.date).days) <= 12:
            return "listed_in_delistings" if r.symbol in listed else None
        if (end - r.date).days >= 28 or end == history.END:
            jump = move.get((r.symbol, r.date), 0.0)
            return "kept_trading_without_a_jump" if not abs(jump) > ss.PRICE_TOLERANCE else None
        return None

    keep = []
    for r in flags.itertuples(index=False):
        reason = explained(r)
        why[reason or "still_open"] += 1
        keep.append(reason is None)
    return flags[keep].reset_index(drop=True), dict(why)


def finish(partial: Path, out: Path, membership_path: Path, rename_path: Path, second: Path):
    history.demand(not out.exists(), "Output already exists; choose a new directory")
    identity = {"schema": history.BAR_CHECKPOINT_SCHEMA, "membership_sha256": history.digest(membership_path),
                "renames_sha256": history.digest(rename_path)}
    history.demand(json.loads((partial / "plan.json").read_text(encoding="utf-8")) == identity, "These are not the download's inputs")
    iv, asof, pairs, unused = history.read_universe(membership_path, rename_path)
    bars, events, counts, receipt = history.get_inputs(_no_network, partial / "requests", asof)
    diagnostic = {"raw_provider_bar_rows": len(bars), "raw_provider_action_rows": len(events),
                  "raw_tickers_without_bars": sorted(set(asof) - set(bars.symbol)), "action_exclusions": counts,
                  "rename_rows_not_in_use_preholdout": unused, "requests": receipt}

    bars = bars[bars.volume.gt(0) | bars.symbol.eq("SPY")]
    bars, verified = history.reconcile_aliases(bars, iv, pairs)
    events, earlier = ss.drop_previous_owner_records(events, iv, pairs)
    bars, iv, events, owner_aliases = ss.separate_owners(bars, iv, events, ss.load_owners())
    bars, later = ss.drop_later_owners(bars, iv)
    aliases, symbols = {**pairs, **owner_aliases}, set(asof) | set(iv.symbol)

    store = SnapshotStore(second)
    cash2, split2 = referee(store, rename_path, owner_aliases)
    reviews = ss.load_reviews()

    def cash_rule(rows, symbol, day):
        key = (symbol, pd.Timestamp(day))
        return ss.settle_cash(rows, cash2.get(key), reviews.get(key), day)

    rows, flags, audit = alpaca_actions.settle(events, symbols, aliases, cash_rule=cash_rule)
    # Records dated after a stock's last bar can't reach a portfolio; the rest must all be settled.
    stop = bars.groupby("symbol").date.max()
    audit["unresolved_events"] = [e for e in audit["unresolved_events"]
                                  if pd.Timestamp(e.get("date", "2016")) <= stop.get(e.get("symbol"), history.START)]
    history.demand(not audit["unresolved_events"], "Still blocked: " + ", ".join(
        f'{e["symbol"]} {e.get("date")} ({e["reason"]})' for e in audit["unresolved_events"][:20]))
    acts = history.to_frame(rows, history.ACT_COLS)
    booked = set(zip(acts.symbol, acts.date))
    missing = {k: v for k, v in reviews.items() if k not in booked and k[0] in stop and k[1] <= stop[k[0]]}
    # A dropped record's date counts for every name of that company (ABC and COR share one history).
    other_names = {(o, d) for (s, d) in earlier for o, p in aliases.items() if p == s}
    only_second = ss.missing_dividends({k: v for k, v in cash2.items() if k[0] in symbols and k[0] != "SPY"},
                                       booked | set(missing), earlier | other_names, bars)
    acts = pd.concat([acts, history.to_frame([[str(d.date()), s, "dividend", v] for (s, d), v in
                                              {**only_second, **missing}.items()], history.ACT_COLS)], ignore_index=True)

    first = {(r.symbol, r.date): float(r.value) for r in acts[acts.kind.eq("split")].itertuples()}
    split2 = {k: v for k, v in split2.items() if k[0] in symbols}
    ratios, split_audit = ss.settle_splits(first, split2, bars)
    split_audit += price_spin_offs(events, symbols, aliases, ratios, bars)
    acts = pd.concat([acts[acts.kind.ne("split")], history.to_frame(
        [[str(d.date()), s, "split", v] for (s, d), v in ratios.items()], history.ACT_COLS)], ignore_index=True)

    # An action needs a price that day to be booked; before the first or after the last bar it can't matter.
    span = bars.groupby("symbol").date.agg(["min", "max"])
    inside = acts.symbol.isin(span.index) & acts.date.gt(acts.symbol.map(span["min"])) & acts.date.le(acts.symbol.map(span["max"]))
    acts = acts[inside | acts.symbol.eq("SPY")].drop_duplicates(["date", "symbol", "kind"]).reset_index(drop=True)
    priced = pd.MultiIndex.from_frame(acts[["symbol", "date"]]).isin(pd.MultiIndex.from_frame(bars[["symbol", "date"]]))
    unpriced = [f"{r.symbol} {r.date.date()} {r.kind}" for r in acts[~priced].itertuples()]
    acts = acts[priced].reset_index(drop=True)
    both = acts.groupby(["symbol", "date"]).kind.nunique()
    history.demand(not (both > 1).any(), f"Split and dividend on one day: {list(both[both > 1].index)[:10]}")

    delistings = load_delistings()
    last = bars.groupby("symbol").date.max()
    member_end = iv.groupby("symbol").end.max()
    unlisted = sorted(s for s, d in last.items() if d < history.END and s not in set(delistings.symbol)
                      and member_end.get(s, history.START) >= history.EVAL)
    history.demand(not unlisted, f"Stopped trading with no reason in delistings.csv: {unlisted}")
    wrong = sorted(r.symbol for r in delistings.itertuples() if r.symbol in last and last[r.symbol] != r.last_date)
    history.demand(not wrong, f"delistings.csv dates differ from the last bar: {wrong}")

    review, explained = settle_flags(history.to_frame(flags, history.REVIEW_COLS).drop_duplicates(), bars, ratios, delistings)
    bars, sessions, checks = history.validate(bars, acts, iv, counts)
    diagnostic["action_reconciliation"] = audit
    diagnostic["second_source"] = {
        "snapshot": store.stamps("actions")[-1], "actions_sha256": history.digest(store.latest_path("actions")),
        "files_sha256": {n: history.digest(REPO_ROOT / n) for n in ("ticker_owners.csv", "dividend_reviews.csv", "delistings.csv")},
        "splits_and_spin_offs": split_audit, "records_from_a_tickers_previous_owner": len(earlier),
        "bars_from_a_tickers_later_owner": later, "reviewed_amounts_the_download_lacks": sorted(f"{s} {d.date()}" for s, d in missing),
        "dividends_only_the_second_source_has": [[s, str(d.date()), v] for (s, d), v in sorted(only_second.items())],
        "actions_without_a_price_that_day": unpriced, "noncash_flags": explained}
    return history.write_snapshot(out, identity, (bars, acts, iv, sessions, review), verified, checks, diagnostic)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("partial", "membership", "renames", "second", "out"):
        p.add_argument(f"--{name}", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        path = finish(a.partial, a.out, a.membership, a.renames, a.second)
    except history.DataError as e:
        p.exit(2, f"Not finished: {e}\n")
    m = json.loads(path.read_text(encoding="utf-8"))
    s = m["second_source"]
    print(f"Ready: {path}")
    print("coverage by year:", {y: f"{v:.2%}" for y, v in m["quality"]["coverage_by_year"].items()})
    print("cash decisions:", {k[5:]: v for k, v in m["action_reconciliation"]["counts"].items() if k.startswith("cash:")})
    print("split decisions:", dict(Counter(x["basis"] for x in s["splits_and_spin_offs"])))
    print("noncash flags:", s["noncash_flags"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
