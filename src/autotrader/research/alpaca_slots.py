"""Run the offline 25 vs. 50 vs. SPY comparison on a validated pre-2025 snapshot."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.bench import metrics
from autotrader.bench.simulator import BenchData, load_delistings
from autotrader.config import REPO_ROOT
from autotrader.data import alpaca_history as history, spy_reference
from autotrader.declarations import load_declarations
from autotrader.panel import build_panel, split_factor
from autotrader.research.slot_comparison import _exposure, _stats, paired_runs
from autotrader.signals.registry import FeatureContext


def _recheck_study_inputs(frames, quality):
    """A matching file hash is not evidence of complete bars or valid membership."""
    iv = frames["membership"].sort_values(["symbol", "start"])
    previous_end = iv.groupby("symbol").end.shift()
    history.demand(iv.symbol.notna().all() and iv.symbol.str.fullmatch(history.SYMBOL).all()
                   and iv.start.le(iv.end).all() and (previous_end.isna() | iv.start.gt(previous_end)).all(),
                   "Invalid or overlapping point-in-time membership intervals")

    bars, actions = frames["bars"], frames["actions"]
    # The importer strips zero-volume bars before writing a ready snapshot.
    # Never feed a placeholder bar to the execution model, even if resealed.
    values = bars[[*history.PRICES, "volume"]].to_numpy(dtype=float)
    history.demand(np.isfinite(values).all() and (values > 0).all()
                   and bars.open.between(bars.low, bars.high).all()
                   and bars.close.between(bars.low, bars.high).all(),
                   "Invalid OHLC or non-trading volume in study bars")
    history.demand(actions.kind.isin(["dividend", "split"]).all()
                   and np.isfinite(actions.value).all() and actions.value.gt(0).all(),
                   "Invalid modeled corporate action")

    # A missing SPY close would otherwise be forward-filled by the total-return
    # index. Reuse the importer checks before building or scoring the panel.
    _, _, checks = history.validate(bars, actions, iv, {})
    coverage = {str(year): ratio for year, ratio in checks["coverage_by_year"].items()}
    history.demand(quality.get("missing_member_days_by_symbol") == checks["missing_member_days_by_symbol"]
                   and quality.get("coverage_by_year") == coverage,
                   "Study member-day coverage differs from the validated manifest")


def load_snapshot(root: Path):
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    history.demand(
        (m["schema"], m["status"], m["provider"], m["feed"], m["adjustment"]) ==
        (history.SCHEMA, "ready", history.HOST, "sip", "raw"), "Snapshot is not a validated Alpaca SIP build")
    history.demand((m["warmup_start"], m["evaluation_start"], m["end"]) ==
                   tuple(str(d.date()) for d in (history.START, history.EVAL, history.END)), "Unexpected study dates")
    history.demand(m["stamp"] == "alpaca-2016-2024", "Unexpected study snapshot stamp")
    paths = {k: root / k / f'{m["stamp"]}.parquet' for k in history.DATASETS}
    for name, column in (("bars", "date"), ("actions", "date"), ("calendar", "session"),
                         ("review_actions", "date"), ("membership", "start"), ("membership", "end")):
        dates = pd.to_datetime(pd.read_parquet(paths[name], columns=[column])[column])
        history.demand(dates.notna().all() and dates.between(history.START, history.END).all(),
                       f"{name} dates are outside the allowed 2016–2024 study")
    for name, filename in paths.items():
        history.demand(history.digest(filename) == m["snapshot_sha256"][name], f"{name} snapshot hash differs")
    frames = {k: pd.read_parquet(p) for k, p in paths.items()}
    sessions = pd.DatetimeIndex(frames["calendar"].session)
    history.demand(sessions.equals(history.expected_sessions()), "Verified calendar differs from study calendar")
    # Independently recheck even a resealed ready snapshot. Never replace a vendor amount here.
    history.demand(m["action_reconciliation"]["unresolved_events"] == [], "Unresolved corporate actions")
    history.demand(not frames["review_actions"].symbol.eq("SPY").any(), "Unmodeled SPY action")
    m["quality"]["spy_issuer_check"] = spy_reference.check_snapshot(frames["actions"])
    _recheck_study_inputs(frames, m["quality"])
    return frames, sessions, m


def opening_data(panel):
    """Fills use the opening print, adjusted ONLY for effective splits.

    One unit owns F shares after a cumulative F-for-1 split. The same F
    therefore scales both the price and the ex-date cash per share. Neither
    the dividend nor today's close is an input to the opening price.
    """
    f = split_factor(panel)
    cash = panel.dividend * f
    history.demand((np.isfinite(f) & (f > 0) & np.isfinite(cash) & (cash >= 0)).all().all(),
                   "Invalid split or cash distribution")
    history.demand(not (panel.split.ne(1) & cash.ne(0)).any().any(),
                   "Same-day split/dividend share basis is unresolved")
    has_price = panel.close.notna()
    history.demand(has_price.equals(panel.open.notna()), "Unpaired open or close")
    for prices in (panel.open, panel.close):
        history.demand((~has_price | (np.isfinite(prices) & (prices > 0))).all().all(),
                       "Invalid opening or closing print")
    missing = (panel.split.ne(1) | cash.ne(0)) & ~has_price & has_price.cummax()
    if missing.any().any():
        t, i = np.argwhere(missing.to_numpy())[0]
        raise history.DataError(f"Unpriced corporate action for {panel.symbols[i]} on {panel.sessions[t].date()}")
    data = BenchData.from_frames(panel.open * f, (panel.close * f).ffill())
    data.cash_per_unit = cash[data.symbols].to_numpy(dtype=float)
    return data


def spy_benchmark(ctx, index, starting_cash, cost_bps):
    """Buy once at the same next open as both strategies; cash dividends reinvested."""
    spy = ctx.tri["SPY"].reindex(index)
    entry = ctx.raw.open.loc[index[1], "SPY"]
    first_close = ctx.raw.close.loc[index[1], "SPY"]
    history.demand(spy.gt(0).all() and np.isfinite(spy).all() and entry > 0 and first_close > 0,
                   "SPY dates or total-return marks are missing")
    # A new buyer owns no distribution on the entry date. Mark that first
    # close in raw shares, then chain total returns only AFTER that close.
    shares = starting_cash / (1 + cost_bps / 10_000) / entry
    eq = (spy / spy.iloc[1]) * (shares * first_close)
    eq.iloc[0] = starting_cash
    return eq


def unmodeled_exposure(events, r):
    """Flag actions when held at the last close before the event."""
    if events.empty:
        return []
    index = r.equity.index
    rows = []
    active = set(r.position_values.columns)
    ever_held = {symbol for holdings in r.holdings.values() for symbol in holdings}
    for e in events[events.symbol.isin(active)].itertuples(index=False):
        pos = index.searchsorted(e.date, side="left") - 1
        held_previous = (0 <= pos < len(index) - 1 and e.date <= index[-1]
                         and e.symbol in r.holdings.get(index[pos], ()))
        # A process date is not an exposure date. Err on the side of flagging any
        # held affected symbol when the actual event date was not supplied.
        non_dated_risk = e.date_basis == "process_date_only" and e.symbol in ever_held
        if held_previous or non_dated_risk:
            rows.append({"session": str(e.date.date()), "symbol": e.symbol, "type": e.type,
                         "date_basis": e.date_basis})
    return rows


def study_context(frames, sessions):
    """The finished 2016-2024 data as a context, the settings with their dates moved to where it starts,
    the untouched settings, and the known reasons why companies stopped trading."""
    original = load_declarations(REPO_ROOT / "declarations.toml")
    history.demand(original.lock.start > history.END, "The study would reach the declared holdout")
    # Local-only dates; no edits to frozen declarations or production rules.
    decl = replace(original, data=replace(original.data, start=history.START, first_decision=history.EVAL))
    ctx = FeatureContext(build_panel(frames["bars"], frames["actions"], sessions), frames["membership"], decl)
    delistings = load_delistings()
    if not delistings.empty:
        delistings = delistings[delistings.last_date.le(history.END)]
    return ctx, decl, original, delistings


def price_only_curves(ctx, decl, delistings):
    """The 25-stock account and the market on price changes alone, which is all a practice account shows (it
    pays no dividends). The picks are the same as ever: rankings count dividends, here and live."""
    data = opening_data(ctx.raw)
    data.cash_per_unit = np.zeros_like(data.cash_per_unit)
    runs, _ = paired_runs(ctx, decl, delistings=delistings, execution_data=data)
    account = runs[25].equity
    return account, ctx.adj.close[ctx.market].reindex(account.index)


def study_curves(root: Path):
    """price_only_curves on the finished snapshot in `root`."""
    frames, sessions, _ = load_snapshot(root)
    ctx, decl, _, delistings = study_context(frames, sessions)
    return price_only_curves(ctx, decl, delistings)


def compare(root: Path):
    frames, sessions, m = load_snapshot(root)
    ctx, decl, original, delistings = study_context(frames, sessions)
    runs, _ = paired_runs(ctx, decl, delistings=delistings, execution_data=opening_data(ctx.raw))
    idx = runs[25].equity.index
    all_events = frames["review_actions"]
    history.demand(not all_events.symbol.eq("SPY").any(), "SPY has an unmodeled recorded corporate action")
    spy = spy_benchmark(ctx, idx, decl.live.paper_equity, decl.costs.one_way_bps)
    r_spy = float(spy.iloc[-1] / spy.iloc[0] - 1)

    by_slots = {}
    for slots, result in runs.items():
        exposure = unmodeled_exposure(all_events, result)
        raw_events = result.delisting_events.assign(date=lambda x: x.date.map(str)).to_dict("records")
        stats = _stats(result)
        by_slots[str(slots)] = {**stats, "net_return_minus_spy": stats["net_return"] - r_spy,
                               **_exposure(result, slots), "unmodeled_actions_while_held": exposure,
                               "dividend_reinvested": result.dividend_reinvested,
                               "dividend_to_cash_after_exit": result.dividend_to_cash,
                               "delisting_events": raw_events}
    # A stop with a reason in delistings.csv is settled; an unlisted one needs a look.
    incomplete = any(x["unmodeled_actions_while_held"] or any(e["reason"] == "unknown" for e in x["delisting_events"])
                     for x in by_slots.values())
    status = "provisional_result"
    if incomplete:
        status = "review_required_action_or_delisting_exposure"
    elif not all_events.empty or m["quality"].get("missing_member_days_by_symbol"):
        # An action affecting an unheld candidate can still move it across a rank cutoff.
        status = "review_required_unmodeled_ranking_or_price_gaps"
    return {
        "study": "provisional Alpaca SIP pre-holdout comparison; not a reproduction of the Yahoo backtest",
        "status": status,
        "unmodeled_review_rows_including_aliases": len(all_events),
        "start": str(idx[0].date()), "end": str(idx[-1].date()),
        "first_trade_session": str(idx[1].date()),
        "execution": "split-only opening prints; closing TRI for ranking only",
        "dividend_convention": "prior holders only; reinvest at ex-date close or credit at close after exit; "
                               "no same-open spending; not payable-date settlement",
        "weekly_decisions": len(runs[25].targets), "rung": "2",
        "one_way_cost_bps": decl.costs.one_way_bps, "starting_cash": decl.live.paper_equity,
        "SPY": {"net_return": r_spy, "annualized_net_return": metrics.cagr(spy),
                "max_drawdown": metrics.max_drawdown(spy),
                "assumption": "dividends reinvested, buy at common first trade open, one entry fee, no end liquidation"},
        "portfolios_by_maximum_slots": by_slots,
        "quality": m["quality"],
        "snapshot_sha256": m["snapshot_sha256"],
        "research_declarations_hash": original.hash,
        "holdout_accessed": False,
        "cautions": ["Missing prices and unresolved corporate actions can bias comparisons.",
                     "A recorded unmodeled event or stop requires review before interpreting relative results.",
                     "Alpaca daily bars can differ from prior Yahoo bars; this is a new evaluation window.",
                     "No implication about future performance."],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        print(json.dumps(compare(a.snapshot), indent=2, allow_nan=False))
    except history.DataError as e:
        p.exit(2, f"Comparison stopped: {e}\n")
    except (OSError, ValueError, KeyError, TypeError):
        p.exit(2, "Comparison stopped: invalid or missing snapshot or manifest.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
