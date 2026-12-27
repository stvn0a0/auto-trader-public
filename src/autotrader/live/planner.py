"""Evening planner: decide tomorrow's target list from data up to today's close.

The strategy is given the data and its own previous target list, never the broker account.
On the last session of a week it re-ranks (exactly as the test bench does); on other days the
targets stay the same and the next morning only finishes anything left undone. A ranking that was
missed is made up on the next evening, from the closes it should have used.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from autotrader.bench.portfolio import select_targets
from autotrader.calendar import TradingCalendar
from autotrader.declarations import Declarations
from autotrader.signals.registry import FeatureContext


@dataclass
class Plan:
    plan_date: pd.Timestamp       # the trading day these targets are for
    rung: str
    targets: list[str]
    changed: bool
    summary: str
    data_through: pd.Timestamp    # the last session whose close the plan used
    ref_prices: dict = field(default_factory=dict)   # raw close on data_through, for the price check
    ready: bool = False


def is_week_end(d: pd.Timestamp, cal: TradingCalendar) -> bool:
    d = pd.Timestamp(d)
    nxt = cal.next(d)
    a, b = d.isocalendar(), nxt.isocalendar()
    return (a.year, a.week) != (b.year, b.week)


def make_plan(ctx: FeatureContext, rung_id: str, prev_targets: list[str], plan_date, decl: Declarations,
              decide_on, quiet=()) -> Plan:
    """decide_on: the sessions to re-rank on, oldest first, each from its own closes as the bench does. It is
    empty on an ordinary evening, the last session of a week on a ranking evening, and several sessions
    after evenings that were missed. quiet: targets without a price for now; they keep their slots."""
    plan_date, data_through = pd.Timestamp(plan_date), ctx.sessions[-1]
    ref = {s: float(v) for s, v in ctx.raw.close.loc[data_through].dropna().items()}
    decide_on = pd.DatetimeIndex(decide_on)
    if not len(decide_on):
        return Plan(plan_date, rung_id, list(prev_targets), False,
                    f"{plan_date.date()}: not a rebalance day; keep the same {len(prev_targets)} "
                    "targets and finish anything left undone.", data_through, ref)
    quiet = [s for s in prev_targets if s in set(quiet)]
    rule = replace(decl.portfolio, slots=decl.portfolio.slots - len(quiet))
    targets = [s for s in prev_targets if s not in quiet]
    frame = ctx.score_frame(rung_id, decide_on)
    lines = []
    for d in decide_on:
        scores, before = frame.loc[d], targets
        targets = select_targets(scores, before, rule)
        when = f" on the closes of {d.date()}" if len(decide_on) > 1 else ""
        for s in targets:
            if s not in before:
                lines.append(f"  buy {s}: ranked {scores[s]:.0%}{when} "
                             f"(enters only from the top {decl.portfolio.enter_top_fraction:.0%})")
        for s in before:
            if s not in targets:
                r = scores.get(s)
                why = "no longer eligible" if r is None or pd.isna(r) else f"fell to {r:.0%}, below the top third"
                lines.append(f"  sell {s}: {why}{when}")
    targets = targets + quiet
    if quiet:
        lines.append(f"  no price for now, so kept: {', '.join(quiet)}")
    if set(targets) == set(prev_targets):
        lines.append("  no changes")
    head = (f"{plan_date.date()} plan from rung {rung_id} using closes of {', '.join(str(d.date()) for d in decide_on)}: "
            f"hold {len(targets)} of {decl.portfolio.slots} slots.")
    return Plan(plan_date, rung_id, targets, set(targets) != set(prev_targets), "\n".join([head, *lines]),
                data_through, ref)
