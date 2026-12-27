"""Run one rung through the test bench and write its verdict.

A rung run: score every stock at each weekly decision, simulate the 25-slot portfolio at normal
and double costs, simulate the yardsticks, measure the ranking against later returns every 21
sessions, apply the rule sheet, then write results/rungs/<id>.md and .json, append a dated
section to docs/RESULTS.md and record the run in the experiment log.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.bench import metrics
from autotrader.bench.simulator import BenchData, load_delistings, simulate
from autotrader.bench.yardsticks import equal_holding, random_portfolios
from autotrader.calendar import TradingCalendar
from autotrader.declarations import Declarations
from autotrader.research import rules
from autotrader.research.explog import ExperimentLog
from autotrader.research.lock import Lock
from autotrader.research.report_card import rank_ic
from autotrader.research.returns import forward_open_returns
from autotrader.signals.registry import FeatureContext

FOOTER = ("Free-data stage: Yahoo has no prices for many companies that left the index, so these results are "
          "survivor-biased and provisional. This is research software, not financial advice.")

OUTCOME_WORDS = {"pass": "PASS", "fail": "FAIL", "cannot_tell": "CANNOT TELL YET"}


@dataclass
class RungReport:
    rung: str
    verdict: rules.Verdict
    rules: dict
    numbers: dict
    paths: dict = field(default_factory=dict)
    ic: pd.Series | None = None
    sim: object | None = None


def evaluation_window(decl: Declarations, lock: Lock, cal: TradingCalendar, start=None):
    """Rules 1 to 4 and the ladder always use the years before the lock, opened or not."""
    start = pd.Timestamp(start or decl.data.first_decision)
    return start, cal.previous(decl.lock.start)


def locked_window(decl: Declarations, cal: TradingCalendar):
    """Rule 5's period: from the lock's first day to the end of the data (only once the lock is open)."""
    return cal.sessions[cal.sessions >= decl.lock.start][0], cal.sessions[-1]


def ic_series(ctx: FeatureContext, cal: TradingCalendar, lock: Lock, rung_id: str, start, end, horizon: int,
              scores: pd.DataFrame | None = None) -> pd.Series:
    dates = cal.every(horizon, start, end)
    last_ok = len(cal.sessions) - 2 - horizon
    dates = dates[[cal.sessions.get_loc(d) <= last_ok for d in dates]]
    # A period that ends before the lock keeps the same dates when the lock is opened: the last decisions of 2024 are
    # judged by prices of 2025, so they never count for rules 1 to 4 or the ladder.
    dates = (lock.before if pd.Timestamp(end) < lock.decl.start else lock.allowed)(dates, horizon, cal)
    lock.check(dates, horizon, cal)
    ranks = scores.reindex(dates) if scores is not None else ctx.score_frame(rung_id, dates)
    fwd = forward_open_returns(ctx.tr_open, horizon).reindex(dates)
    return rank_ic(ranks, fwd, dates)


def _randoms_key(data: BenchData, elig: pd.DataFrame, decl: Declarations, cost_bps: float,
                 n: int, end: pd.Timestamp) -> str:
    """Fingerprint the benchmark inputs, not just their dimensions. Bump the version if
    random portfolio simulation changes. The research hash excludes starting equity."""
    stop = int(data.sessions.searchsorted(end, side="right"))
    header = ["randoms-v2", decl.hash, decl.live.paper_equity, cost_bps, n, data.symbols, list(elig.columns)]
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode())

    # Keep prices and dates within the evaluation window. A last bar on or after
    # the final session is equivalent to the simulator; never hash its later date.
    for values in (
        data.sessions[:stop].as_unit("ns").asi8, elig.index.as_unit("ns").asi8,
        data.open[:stop], data.close[:stop], np.minimum(data.last_bar, stop - 1),
        elig.to_numpy(dtype=bool),
    ):
        digest.update(str((values.shape, values.dtype.str)).encode())
        digest.update(np.ascontiguousarray(values))
    return digest.hexdigest()


def _randoms(data, elig, decl, cost_bps, n, end, cache_dir: Path, key: str) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"randoms_{key}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    out = random_portfolios(data, elig, elig.index, decl, cost_bps, n, decl.random.seed, end=end)
    out.to_parquet(path)
    return out


def run_rung(ctx: FeatureContext, cal: TradingCalendar, rung_id: str, decl: Declarations, lock: Lock,
             log: ExperimentLog, stamp: str, randoms_n: int | None, results_dir: Path, results_doc: Path,
             benchmarks=None, data_label: str = "free-data stage (yfinance)", start=None, config: dict | None = None,
             data: BenchData | None = None, scores: pd.DataFrame | None = None) -> RungReport:
    results_dir = Path(results_dir)
    start, end = evaluation_window(decl, lock, cal, start)
    decisions = cal.week_end_sessions(start, end)
    decisions = decisions[decisions < end]
    data = data or BenchData.from_context(ctx)
    delistings = load_delistings()
    if scores is None:
        scores = ctx.score_frame(rung_id, decisions)
    cost = decl.costs.one_way_bps
    cost2 = cost * decl.costs.stress_multiplier

    sim = simulate(data, scores.reindex(decisions), decisions, decl, cost, delistings=delistings, end=end)
    sim2 = simulate(data, scores.reindex(decisions), decisions, decl, cost2, delistings=delistings, end=end,
                    record=False)
    sim_alt = simulate(data, scores.reindex(decisions), decisions, decl, cost, delistings=delistings, end=end,
                       unknown_loss=decl.delisting.alt_unknown_loss, record=False)
    elig = ctx.eligible.reindex(decisions).fillna(False)
    eq = equal_holding(data, elig, decisions, decl, cost, end=end, delistings=delistings)
    eq2 = equal_holding(data, elig, decisions, decl, cost2, end=end, delistings=delistings)

    n = decl.random.count if randoms_n is None else randoms_n
    key = _randoms_key(data, elig, decl, cost, n, end) if n > 0 else None
    randoms = _randoms(data, elig, decl, cost, n, end, results_dir / "cache", key) if key else None

    ic = ic_series(ctx, cal, lock, rung_id, start, end, decl.rules.horizon_sessions,
                   scores=scores if decl.rungs[rung_id].kind == "model" else None)
    locked = (None, None, None)
    if lock.is_open() and cal.sessions[-1] >= decl.lock.start:
        l_start, l_end = locked_window(decl, cal)
        l_dec = cal.week_end_sessions(l_start, l_end)
        l_dec = l_dec[l_dec < l_end]
        l_scores = scores if decl.rungs[rung_id].kind == "model" else ctx.score_frame(rung_id, l_dec)
        l_sim = simulate(data, l_scores.reindex(l_dec), l_dec, decl, cost, delistings=delistings, end=l_end,
                         record=False)
        l_eq = equal_holding(data, ctx.eligible.reindex(l_dec).fillna(False), l_dec, decl, cost, end=l_end,
                             delistings=delistings)
        l_ic = ic_series(ctx, cal, lock, rung_id, l_start, l_end, decl.rules.horizon_sessions,
                         scores=scores if decl.rungs[rung_id].kind == "model" else None)
        locked = (l_ic, l_sim.equity, l_eq.equity)
    rr = {
        "1": rules.rule1(ic, decl.rules),
        "2": rules.rule2(sim.equity, eq.equity, None if randoms is None else randoms["annual_return"], decl.rules),
        "3": rules.rule3(sim2.equity, eq2.equity),
        "4": rules.rule4(sim.monthly_turnover, decl.rules),
        "5": rules.rule5(*locked, lock.is_open(), decl.rules),
    }
    verdict = rules.combine(rr, lock.is_open())
    verdict.provisional = verdict.provisional or "free-data" in data_label

    bench_names = tuple(benchmarks) if benchmarks is not None else tuple(decl.data.benchmarks)
    bench = {b: metrics.excess_cagr(sim.equity, ctx.tri[b].dropna()) for b in bench_names if b in ctx.tri}
    numbers = {
        "window": [str(start.date()), str(end.date())],
        "strategy": metrics.summary(sim.equity),
        "equal_holding": metrics.summary(eq.equity),
        "excess_vs_equal_holding": metrics.cagr(sim.equity) - metrics.cagr(eq.equity),
        "excess_vs_benchmarks": bench,
        "random_portfolios": None if randoms is None else {
            "cache_key": key,
            "count": int(len(randoms)), "median_return": float(randoms["annual_return"].median()),
            "median_turnover": float(randoms["mean_monthly_turnover"].median())},
        "alt_delisting_loss_cagr": metrics.cagr(sim_alt.equity),
        "mean_monthly_turnover": float(sim.monthly_turnover.mean()),
        "costs_paid": sim.costs_paid,
        "skipped_trades": sim.skipped,
        "delisting_events": int(len(sim.delisting_events)),
        "decisions": int(len(decisions)),
    }
    entry = {
        "rung": rung_id, "config": config or {}, "declarations_hash": decl.hash, "data": data_label,
        "verdict": verdict.outcome, "provisional": verdict.provisional, "lock_open": lock.is_open(),
        "randoms_cache_key": key,
        "rule1_t": rr["1"].numbers.get("t"), "rule1_mean": rr["1"].numbers.get("mean"),
        "cagr": numbers["strategy"]["cagr"], "excess_vs_equal_holding": numbers["excess_vs_equal_holding"],
    }
    run_id = log.record(entry, stamp)
    numbers["trials_for_rung"] = log.trials(rung_id)
    numbers["trials_total"] = log.trials()
    numbers["lock_openings"] = 1 if lock.is_open() else 0

    rep = RungReport(rung_id, verdict, {k: v.__dict__ for k, v in rr.items()}, numbers, ic=ic, sim=sim)
    rep.paths = _write(rep, decl, results_dir, results_doc, stamp, run_id, data_label)
    return rep


def _pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:+.2%}"


def render_markdown(rep: RungReport, decl: Declarations, stamp: str, run_id: str, data_label: str) -> str:
    rung = decl.rungs[rep.rung]
    v = rep.verdict
    n = rep.numbers
    lines = [
        f"# Rung {rep.rung}: {rung.description}", "",
        f"**Verdict: {OUTCOME_WORDS[v.outcome]}**" + (" (provisional)" if v.provisional else ""), "",
        "Why: " + "; ".join(v.reasons), "",
        f"Run {run_id} · data: {data_label} · decisions {n['window'][0]} to {n['window'][1]} "
        f"({n['decisions']} weekly) · declarations {decl.hash}", "",
        "## The rules", "",
    ]
    for k in ("1", "2", "3", "4", "5"):
        r = rep.rules[k]
        lines.append(f"- **Rule {k}: {r['outcome'].replace('_', ' ')}.** {r['text']}")
    s, e = n["strategy"], n["equal_holding"]
    lines += [
        "", "## Results after costs", "",
        "| | This rung | Every eligible stock, held equally |", "|---|---|---|",
        f"| Return a year | {_pct(s['cagr'])} | {_pct(e['cagr'])} |",
        f"| Ups and downs (volatility a year) | {s['ann_vol']:.1%} | {e['ann_vol']:.1%} |",
        f"| Worst drop from a peak | {s['max_drawdown']:.1%} | {e['max_drawdown']:.1%} |",
        f"| Return per unit of risk (Sharpe) | {s['sharpe']:.2f} | {e['sharpe']:.2f} |", "",
        "Gap against other yardsticks (return a year, this rung minus the yardstick): "
        + ", ".join(f"{b} {_pct(x)}" for b, x in n["excess_vs_benchmarks"].items()) + ".", "",
    ]
    if n["random_portfolios"]:
        rp = n["random_portfolios"]
        lines.append(f"Random 25-stock portfolios ({rp['count']}): median return {_pct(rp['median_return'])} a year, "
                     f"median turnover {rp['median_turnover']:.0%} a month.")
    lines += [
        f"Trading: {n['mean_monthly_turnover']:.0%} of the portfolio replaced a month; ${n['costs_paid']:,.0f} paid in "
        f"assumed costs on a $5,000 start; {n['skipped_trades']} trades delayed by the 15% price check; "
        f"{n['delisting_events']} held stocks stopped trading (return with a 55% loss instead of 100%: "
        f"{_pct(n['alt_delisting_loss_cagr'])}).", "",
        f"Experiments so far: {n['trials_for_rung']} for this rung, {n['trials_total']} in total. "
        f"Lock openings: {n['lock_openings']}.", "",
        "A pass would mean \"beat holding every eligible stock equally\", never \"beat the index\".", "",
        FOOTER, "",
    ]
    return "\n".join(lines)


def _write(rep: RungReport, decl, results_dir: Path, results_doc: Path, stamp: str, run_id: str, data_label: str):
    out = Path(results_dir) / "rungs"
    out.mkdir(parents=True, exist_ok=True)
    md = render_markdown(rep, decl, stamp, run_id, data_label)
    (out / f"{rep.rung}.md").write_text(md, encoding="utf-8")
    (out / f"{rep.rung}.json").write_text(json.dumps({
        "rung": rep.rung, "run_id": run_id, "stamp": stamp, "verdict": rep.verdict.__dict__,
        "rules": rep.rules, "numbers": rep.numbers,
    }, indent=2, default=str), encoding="utf-8")
    rep.sim.equity.to_frame().to_parquet(out / f"{rep.rung}_equity.parquet")
    results_doc = Path(results_doc)
    if not results_doc.exists():
        results_doc.parent.mkdir(parents=True, exist_ok=True)
        results_doc.write_text("# Results\n\nEvery verdict, newest at the bottom. Free-data results are provisional.\n", encoding="utf-8")
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    v = rep.verdict
    with results_doc.open("a", encoding="utf-8") as f:
        f.write(f"\n## {day} · Rung {rep.rung}: {OUTCOME_WORDS[v.outcome]}"
                f"{' (provisional)' if v.provisional else ''}\n\n"
                f"{decl.rungs[rep.rung].description} Why: {'; '.join(v.reasons)}. "
                f"Return {_pct(rep.numbers['strategy']['cagr'])} a year against "
                f"{_pct(rep.numbers['equal_holding']['cagr'])} for equal-holding. "
                f"Details: results/rungs/{rep.rung}.md (run {run_id}).\n")
    return {"md": out / f"{rep.rung}.md", "json": out / f"{rep.rung}.json"}


def run_ladder(ctx: FeatureContext, cal: TradingCalendar, decl: Declarations, lock: Lock, log: ExperimentLog,
               stamp: str, results_dir: Path, results_doc: Path, new_scores: pd.DataFrame, start,
               new_id: str = "3", old_id: str = "2") -> rules.RuleResult:
    """Does the new rung beat the rung in charge on identical dates?"""
    start, end = evaluation_window(decl, lock, cal, start)
    decisions = cal.week_end_sessions(start, end)
    decisions = decisions[decisions < end]
    data = BenchData.from_context(ctx)
    cost = decl.costs.one_way_bps
    old_scores = ctx.score_frame(old_id, decisions)
    sim_new = simulate(data, new_scores.reindex(decisions), decisions, decl, cost, end=end, record=False)
    sim_old = simulate(data, old_scores, decisions, decl, cost, end=end, record=False)
    h = decl.rules.horizon_sessions
    ic_new = ic_series(ctx, cal, lock, new_id, start, end, h, scores=new_scores)
    ic_old = ic_series(ctx, cal, lock, old_id, start, end, h)
    res = rules.ladder(ic_new, ic_old, sim_new.equity, sim_old.equity, decl.rules)
    log.record({"rung": f"ladder:{new_id}>{old_id}", "config": {}, "declarations_hash": decl.hash,
                "outcome": res.outcome, "t": res.numbers.get("t"), "return_gap": res.numbers.get("return_gap")}, stamp)
    out = Path(results_dir) / "rungs"
    out.mkdir(parents=True, exist_ok=True)
    words = "replaces it" if res.outcome == "replaces" else "no detectable improvement: the simpler rung stays in charge"
    md = (f"# Ladder: rung {new_id} against rung {old_id}\n\n**Result: {words}** (provisional)\n\n"
          f"Identical dates: {start.date()} to {end.date()} ({len(decisions)} weekly decisions, {len(ic_new.dropna())} "
          f"ranking periods).\n\n{res.text}\n\nRung {new_id}: {_pct(metrics.cagr(sim_new.equity))} a year; "
          f"rung {old_id}: {_pct(metrics.cagr(sim_old.equity))} a year, after costs.\n\n{FOOTER}\n")
    (out / f"ladder_{new_id}_vs_{old_id}.md").write_text(md, encoding="utf-8")
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    with Path(results_doc).open("a", encoding="utf-8") as f:
        f.write(f"\n## {day} · Ladder: rung {new_id} vs rung {old_id}: {words} (provisional)\n\n{res.text}\n")
    return res
