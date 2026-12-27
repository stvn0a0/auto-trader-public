"""The two scheduled jobs (evening plan, morning send is in executor.py) and the guard drill."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from autotrader.calendar import TradingCalendar
from autotrader.declarations import Declarations
from autotrader.live import guards, pause
from autotrader.live.alerts import Heartbeat
from autotrader.live.book import closing_values
from autotrader.live.broker import Broker
from autotrader.live.executor import run_send
from autotrader.live.planner import Plan, is_week_end, make_plan
from autotrader.live.state import StateStore
from autotrader.research.explog import code_version
from autotrader.signals.registry import FeatureContext

MAX_QUIET = 2       # targets without a price on the same evening before the data itself is in doubt
PATIENCE = 5        # sessions a target may stay without a price before the ranking lets it go
RESUME_HOLDS = 21   # sessions a resume by hand lasts before the pause rule may act again


def _broker_calendar(broker: Broker, around: pd.Timestamp, back: int = 40, ahead: int = 20) -> list:
    return broker.calendar(around - pd.Timedelta(days=back), around + pd.Timedelta(days=ahead))


def last_completed_session(broker: Broker) -> pd.Timestamp:
    now = broker.clock().timestamp
    days = _broker_calendar(broker, now.tz_localize(None).normalize())
    done = [d.date for d in days if d.close <= now]
    return pd.Timestamp(done[-1]).normalize()


class BadData(RuntimeError):
    """No plan can be made from tonight's data. Bad data stops the run; it never turns into a sale."""


def _sessions_without_price(ctx: FeatureContext, store: StateStore, symbol: str, plan_date) -> int:
    closes = ctx.raw.close
    last = closes[symbol].last_valid_index() if symbol in closes.columns else None
    if last is None:  # the source dropped the whole history: an earlier plan still knows its last price
        last = store.last_priced(symbol, before=plan_date)
    return len(ctx.sessions) if last is None else int((ctx.sessions > last).sum())


def _check_coverage(ctx: FeatureContext, sessions) -> list[str]:
    """A sudden drop in how many stocks have prices means a failed download batch."""
    out = []
    for d in sessions:
        if d not in ctx.sessions:
            out.append(f"no prices for the session of {d.date()}")
            continue
        i = ctx.sessions.get_loc(d)
        before, now = (int(ctx.eligible.iloc[k].sum()) for k in (max(i - 1, 0), i))
        if before and now < 0.9 * before:
            out.append(f"only {now} stocks qualify on {d.date()} against {before} the session before; "
                       "a download probably failed")
    return out


def _decide(ctx: FeatureContext, store: StateStore, decl: Declarations, broker: Broker, rung_id: str,
            quality) -> tuple[Plan, list[str]]:
    """The plan for the next session, and anything the owner should hear about."""
    data_through = ctx.sessions[-1]
    fresh = guards.data_fresh(data_through, last_completed_session(broker))
    if not fresh.ok:
        raise BadData(fresh.reason)
    cal = TradingCalendar([d.date for d in _broker_calendar(broker, data_through)])
    plan_date = cal.next(data_through)
    # Start from the plan before this one, so running the job twice for the same day gives the same plan.
    prior = store.latest_plan(before=plan_date)
    targets = prior.targets if prior else []
    decided = prior.data_through if prior else cal.previous(data_through)
    due = [d for d in cal.sessions if decided < d <= data_through and is_week_end(d, cal)]

    problems = ["data quality errors: " + "; ".join(quality.errors)] if quality is not None and not quality.ok else []
    close_today = ctx.raw.close.loc[data_through]
    silent = [s for s in targets if s not in close_today.index or pd.isna(close_today[s])]
    # A missing price alone can be the download's fault. If the broker no longer trades the stock either, it is
    # gone, and the ranking lets it go like the test bench does.
    gone = [s for s in silent if not broker.asset(s).tradable]
    quiet = [s for s in silent if s not in gone and _sessions_without_price(ctx, store, s, plan_date) <= PATIENCE]
    if len(quiet) > MAX_QUIET:
        problems.append(f"no price today for {len(quiet)} current targets: {', '.join(quiet)}")
    problems += _check_coverage(ctx, sorted({*due, data_through}))
    if problems:
        raise BadData("bad data, no plan made: " + " | ".join(problems))
    news = [f"{s} no longer trades: the company was probably taken over or renamed. Its slot is filled again at "
            "the weekly ranking" for s in gone if s in prior.ref_prices]
    news += [f"{s} has no price tonight and keeps its slot for now. If that lasts longer than a week, the slot is "
             "filled again at the weekly ranking" for s in quiet if s in prior.ref_prices]
    plan = make_plan(ctx, rung_id, targets, plan_date, decl, decide_on=due, quiet=quiet)
    plan.ready = True
    return plan, news


def _pause_if_behind(ctx: FeatureContext, store: StateStore, decl: Declarations, level: dict,
                     spy_price: pd.Series) -> list[str]:
    """Stop new buys when the account fell further behind the index than the backtest calls normal."""
    value = closing_values(store.fills(), decl.live.paper_equity, ctx.raw.close, ctx.raw.split)
    stop, gap = pause.should_pause(value, spy_price, level["level"], level["window"])
    resumed = store.last_resume()
    respected = resumed is not None and int((ctx.sessions > resumed).sum()) < RESUME_HOLDS
    if not stop or respected or store.pause_state()[0]:
        return []
    reason = f"behind the index by {gap:+.1%} over {level['window']} sessions (frozen level {level['level']:+.1%})"
    store.set_pause(True, reason)
    return [f"New buys are paused: {reason}. They stay paused until you run `autotrader live resume`"]


def evening(ctx: FeatureContext, store: StateStore, decl: Declarations, broker: Broker, rung_id: str,
            heartbeat: Heartbeat, out_dir: Path, pause_level: dict | None = None,
            spy_price: pd.Series | None = None, quality=None, snapshot: str | None = None,
            notices=(), will_retry: bool = False) -> Plan | None:
    """Plan the next session from data through the last close. Returns None (and alerts) when the data is
    stale or bad: quality errors, several targets with no price today, or a sudden drop in how many stocks
    have prices. snapshot: the stamp of the download, kept with the plan. notices: remarks about the download,
    each worth an alarm the first evening it appears. will_retry: the job tries again by itself, so a refusal
    is only written down."""
    if decl.rungs[rung_id].kind == "model":
        raise NotImplementedError("live trading of rung 3 needs a model refit job; the paper run uses rung 2")
    run_id = f"evening-{pd.Timestamp.now(tz='America/New_York'):%Y%m%dT%H%M%S.%f}"
    store.start_run(run_id, "evening", code_version())

    def failed(outcome: str, text: str, ping: str) -> None:
        store.finish_run(run_id, outcome, text)
        if not will_retry:
            heartbeat.fail("evening plan", ping)

    try:
        plan, news = _decide(ctx, store, decl, broker, rung_id, quality)
        store.save_plan(plan, snapshot)
        if pause_level and spy_price is not None:
            news += _pause_if_behind(ctx, store, decl, pause_level, spy_price)
        out = Path(out_dir) / "live"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"plan-{plan.plan_date.date()}.txt").write_text(plan.summary + "\n", encoding="utf-8")
    except BadData as e:
        failed("refused", str(e), str(e))
        return None
    except Exception as e:  # only the kind of error leaves the PC: its text can hold private details
        failed("crashed", type(e).__name__, f"crashed ({type(e).__name__}); the log on the PC has the details")
        raise
    told = store.last_message("evening", "planned")
    text = ". ".join([*news, *notices, plan.summary.splitlines()[0]])
    store.finish_run(run_id, "planned", text)
    alarm = news or any(n not in told for n in notices)
    (heartbeat.fail if alarm else heartbeat.ok)("evening plan", text)  # one message, and an alarm only for what is new
    return plan


# ---------------------------------------------------------------- guard drill

AUTOMATED_DRILLS = ("kill switch", "no plan", "stale data", "price check", "holdings mismatch", "pause",
                    "account settings")
MANUAL_DRILLS = {
    "repeated order id": "run `autotrader live check-duplicate --account dev` during market hours",
    "outside the window": "run `autotrader live send` before 9:45 New York time and confirm it refuses",
    "missed run": "skip one scheduled run and confirm the phone alert arrives",
}


def drill(broker: Broker, store: StateStore, decl: Declarations, scratch: Path | None = None,
          probe: tuple[str, ...] = ("SPY", "QQQ", "IWM", "DIA")) -> dict:
    """Trigger each automated guard once against the broker, in dry-run, and record that it stopped the run.
    Needs the market to be open (the price and pause checks come after the window check)."""
    scratch = Path(scratch or tempfile.mkdtemp())
    clock = broker.clock()
    today = clock.timestamp.tz_localize(None).normalize()
    days = _broker_calendar(broker, today)
    prev = max(d.date for d in days if d.date.normalize() < today)
    positions = broker.positions()
    symbols = [p.symbol for p in positions] or [probe[0]]
    trades = {s: broker.last_trade(s) for s in set(symbols) | set(probe)}
    ref = {s: t.price if t else 0.0 for s, t in trades.items()}

    def fresh_store(name: str) -> StateStore:
        return StateStore(scratch / f"drill-{name.replace(' ', '-')}.sqlite")

    def plan(targets, ref_prices=None, data_through=prev) -> Plan:
        return Plan(today, "2", targets, True, "drill", pd.Timestamp(data_through), ref_prices or ref, ready=True)

    def run(st: StateStore, kill: Path | None = None):
        return run_send(broker, st, decl, kill or scratch / "no-such-file", Heartbeat(None), "drill",
                        dry_run=True, sleep=lambda s: None, run_id=f"drill-{pd.Timestamp.now().value}")

    results = {}

    st = fresh_store("kill")
    st.save_plan(plan(symbols))
    kill = scratch / "STOP"
    kill.write_text("drill", encoding="utf-8")
    r = run(st, kill)
    kill.unlink()
    results["kill switch"] = (r.outcome == "refused" and any("kill switch" in x for x in r.reasons), r.reasons)

    r = run(fresh_store("noplan"))
    results["no plan"] = (r.outcome == "refused" and any("no plan" in x for x in r.reasons), r.reasons)

    st = fresh_store("stale")
    st.save_plan(plan(symbols, data_through=prev - pd.Timedelta(days=7)))
    r = run(st)
    results["stale data"] = (r.outcome == "refused" and any("stale" in x for x in r.reasons), r.reasons)

    st = fresh_store("price")
    far = {k: v * 2 for k, v in ref.items()}
    st.save_plan(plan(list(probe), ref_prices=far))
    r = run(st)
    results["price check"] = (r.outcome == "halted", r.reasons)

    st = fresh_store("mismatch")
    st.save_plan(plan(symbols))
    st.save_positions("2000-01-01T00:00:00", {"ZZZZ": 5.0})
    r = run(st)
    results["holdings mismatch"] = (r.outcome == "refused" and any("ZZZZ" in x for x in r.reasons), r.reasons)

    st = fresh_store("pause")
    st.set_pause(True, "drill")
    held_now = {p.symbol for p in positions}
    st.save_plan(plan(sorted(held_now | set(probe))))
    r = run(st)
    paused_buys = [s for s, why in r.skipped if why.startswith("paused")]
    results["pause"] = (r.outcome == "dry_run" and bool(paused_buys)
                        and not any(o.side == "buy" for o in r.orders), r.reasons)

    g = guards.account_settings(broker.account_config())
    results["account settings"] = (g.ok, [g.reason])

    for name, (ok, reasons) in results.items():
        store.record_drill(name, ok, json.dumps(reasons)[:500])
    return results
