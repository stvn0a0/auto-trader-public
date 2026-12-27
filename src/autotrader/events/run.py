"""Rungs 4a (earnings filter) and 4b (news labels)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader import config
from autotrader.bench import metrics
from autotrader.bench.simulator import BenchData, load_delistings, simulate
from autotrader.calendar import TradingCalendar
from autotrader.data.store import SnapshotStore
from autotrader.declarations import Declarations
from autotrader.events import earnings
from autotrader.events.edgar import EdgarClient, MissingUserAgent
from autotrader.research.context import lock_for, log
from autotrader.research.rules import RuleResult
from autotrader.research.run import FOOTER, evaluation_window
from autotrader.signals.registry import FeatureContext


def worst_days(equity: pd.Series, share: float = 0.01) -> float:
    r = equity.pct_change(fill_method=None).dropna()
    k = max(1, int(len(r) * share))
    return float(np.sort(r.to_numpy())[:k].mean())


def evaluate_filter(without: pd.Series, with_filter: pd.Series, max_cost_pp: float) -> RuleResult:
    w0, w1 = worst_days(without), worst_days(with_filter)
    cost_pp = (metrics.cagr(without) - metrics.cagr(with_filter)) * 100
    adopted = w1 > w0 and cost_pp <= max_cost_pp
    text = (f"Average of the worst 1% of days: {w0:.2%} without the filter, {w1:.2%} with it; return cost "
            f"{cost_pp:+.2f} points a year (adopted only if the worst days improve and the cost is at most "
            f"{max_cost_pp} points).")
    return RuleResult("4a", "adopted" if adopted else "not_adopted",
                      {"worst_days_without": w0, "worst_days_with": w1, "return_cost_pp": cost_pp}, text)


def _append(results_doc: Path, stamp: str, title: str, body: str) -> None:
    results_doc = Path(results_doc)
    if not results_doc.exists():
        results_doc.parent.mkdir(parents=True, exist_ok=True)
        results_doc.write_text("# Results\n\nEvery verdict, newest at the bottom. Free-data results are provisional.\n", encoding="utf-8")
    with results_doc.open("a", encoding="utf-8") as f:
        f.write(f"\n## {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} · {title}\n\n{body}\n")


def write_4b_report(results_dir: Path, results_doc: Path, stamp: str) -> Path:
    out = Path(results_dir) / "rungs"
    out.mkdir(parents=True, exist_ok=True)
    reasons = [
        "No news archive that goes back before the date-limited models' cutoffs is in hand. Checked on 22 December "
        "2026: the practice account can read Alpaca's news back to 29 April 2026, not to 2015 as hoped.",
        "The published date-limited models (ChronoBERT / ChronoGPT vintages) are small; a way to turn their "
        "output into the four-part label, and a trial budget for it, must be declared before testing.",
        "The forward log only starts when labelling is switched on, and a few months of news cannot reach a verdict.",
    ]
    md = ("# Rung 4b: news labelled by a language model\n\n**Verdict: NOT TESTABLE YET**\n\n"
          + "\n".join(f"- {r}" for r in reasons)
          + "\n\nWhat would make it testable: a news archive from before those cutoffs. Then declare the model, the "
            "labelling method and the number of tries in declarations.toml, and run it as a counted trial. Raw news is "
            "saved every evening either way.\n\n" + FOOTER + "\n")
    path = out / "4b.md"
    path.write_text(md, encoding="utf-8")
    (out / "4b.json").write_text(json.dumps({"rung": "4b", "verdict": {"outcome": "not_testable_yet",
                                                                        "provisional": True, "reasons": reasons}}), encoding="utf-8")
    _append(results_doc, stamp, "Rung 4b: NOT TESTABLE YET", reasons[0])
    return path


def run_events_rung(rung_id: str, ctx: FeatureContext, cal: TradingCalendar, decl: Declarations, stamp: str) -> int:
    results = config.results_dir()
    doc = config.REPO_ROOT / "docs" / "RESULTS.md"
    if rung_id == "4b":
        print(f"rung 4b: not testable yet -> {write_4b_report(results, doc, stamp)}")
        return 0
    try:
        client = EdgarClient.from_env()
    except MissingUserAgent as e:
        print(f"rung 4a needs SEC filings: {e}")
        return 1
    store = SnapshotStore(config.data_dir())
    lock = lock_for(decl)
    start, end = evaluation_window(decl, lock, cal)
    decisions = cal.week_end_sessions(start, end)
    decisions = decisions[decisions < end]
    ciks = client.ticker_ciks()
    symbols = [s for s in ctx.raw.symbols if s in ciks and ctx.eligible[s].any()]
    rows = []
    for s in symbols:
        for d in client.earnings_dates(ciks[s]):
            rows.append((s, d))
    dates_df = pd.DataFrame(rows, columns=["symbol", "date"])
    store.write("earnings_dates", dates_df, stamp)
    by_symbol = {s: sorted(g["date"]) for s, g in dates_df.groupby("symbol")}
    blocked = earnings.blocked_by_date(by_symbol, decisions, cal, decl.earnings_filter.window_sessions)
    data = BenchData.from_context(ctx)
    scores = ctx.score_frame("2", decisions)
    cost = decl.costs.one_way_bps
    base = simulate(data, scores, decisions, decl, cost, delistings=load_delistings(), end=end, record=False)
    filt = simulate(data, scores, decisions, decl, cost, delistings=load_delistings(), end=end, record=False,
                    blocked=blocked)
    res = evaluate_filter(base.equity, filt.equity, decl.earnings_filter.max_return_cost_pp)
    log().record({"rung": "4a", "config": {"window_sessions": decl.earnings_filter.window_sessions},
                  "declarations_hash": decl.hash, "outcome": res.outcome, **res.numbers}, stamp)
    out = results / "rungs"
    out.mkdir(parents=True, exist_ok=True)
    word = "ADOPTED" if res.outcome == "adopted" else "NOT ADOPTED"
    (out / "4a.md").write_text(f"# Rung 4a: skip new buys just before earnings\n\n**Verdict: {word}** (provisional)\n\n"
                               f"{res.text}\n\nEarnings dates for {len(by_symbol)} companies from SEC 8-K Item 2.02 "
                               f"filings.\n\n{FOOTER}\n", encoding="utf-8")
    (out / "4a.json").write_text(json.dumps({"rung": "4a", "verdict": {"outcome": res.outcome, "provisional": True,
                                                                        "reasons": [res.text]}, "numbers": res.numbers}), encoding="utf-8")
    _append(doc, stamp, f"Rung 4a: {word} (provisional)", res.text)
    print(f"rung 4a: {res.outcome} - {res.text}")
    return 0
