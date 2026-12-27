"""The scoreboard: one static, dark page built by the nightly job (site/index.html).

It opens with the answer to "is everything all right, and do I have to do anything?", worked out from the
live loop's records. SPY is the main yardstick: the headline gives the gap to SPY, and the ladder compares
each rung with SPY before equal-holding (the frozen rules' yardstick). Shows the paper account at each close
against SPY and SPMO (price changes only, because practice accounts pay no dividends), or the backtest of the
rung in charge until something was bought; what it holds and why a chosen stock is missing; the latest change
of the list; the ladder with every verdict; the experiment and lock counts; and the runs. Chart colors are
blue, orange and aqua steps chosen for a #191919 background.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable
from pathlib import Path
from textwrap import shorten

import numpy as np
import pandas as pd

from autotrader.live.state import StateStore

SERIES_COLORS = ["#338ced", "#e76624", "#00a888"]  # blue, orange, aqua (dark steps)
WORDS = {"pass": "Pass", "fail": "Fail", "cannot_tell": "Cannot tell yet", "not_testable_yet": "Not testable yet",
         "adopted": "Adopted", "not_adopted": "Not adopted"}
RUNG_NAMES = {"1": "Original 20-day score", "1b": "Its seven ingredients, equal weights",
              "2": "Plain momentum average", "3": "Machine-learning ranker", "4a": "Earnings filter",
              "4b": "News labels"}
JOBS = {"evening": "evening", "send": "morning", "dry_run": "morning (rehearsal)", "accept_holdings": "by hand"}
OUTCOMES = {"planned": "plan made", "sent": "done", "incomplete": "done, but not everything worked",
            "refused": "sent no orders", "halted": "stopped part-way", "crashed": "crashed",
            "running": "never finished", "no_session": "no trading that day", "dry_run": "nothing sent",
            "accepted": "holdings accepted"}
MAX_RUN = pd.Timedelta(hours=1)  # Windows stops a job after an hour: a run still marked as running then has crashed
CLOSE = pd.Timedelta(hours=16)   # when the market closes, New York time
EVENING = pd.Timedelta(hours=18, minutes=30)  # when the evening job starts
AGAIN = "It tries again by itself on the next weekday, so you do not have to do anything now."
YEAR = 260                       # sessions: a shorter history shows its first and last day instead of years


# ---------------------------------------------------------------- words and numbers

def _esc(x) -> str:
    return html.escape(str(x))


def _pts(x: float | None) -> str:
    """A fraction as signed percentage points with a real minus sign: -0.0121 -> '−1.2'."""
    if x is None:
        return "–"
    v = round(float(x) * 100, 1)
    return "0.0" if v == 0 else f"{'+' if v > 0 else '−'}{abs(v):.1f}"


def _money(x: float) -> str:
    return f"{'−' if x < 0 else ''}${abs(x):,.2f}"


def _day(when) -> str:
    """A date the way people say it: Mon Dec 28."""
    d = pd.Timestamp(when)
    return f"{d:%a %b} {d.day}"


def _cut(text: str, limit: int) -> str:
    """Text that may be too long for its place: cut on a word, and never inside a `command`."""
    cut = shorten(text, limit, placeholder="…")
    return f"{cut[:cut.rindex('`')].rstrip()}…" if cut.endswith("…") and cut.count("`") % 2 else cut


def _sentence(text: str) -> str:
    """Text from the records as one sentence, with a full stop."""
    text = _cut(text, 300)
    return text if text.endswith((".", "…")) else f"{text}."


def _with_commands(text: str) -> str:
    """Escaped, with `commands` set apart."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _esc(text))


# ---------------------------------------------------------------- is everything all right?

def _open(r, now: pd.Timestamp) -> bool:
    """Still at work, as far as anyone can tell."""
    return r.outcome == "running" and now - pd.Timestamp(r.started) <= MAX_RUN


def _outcome(r, now: pd.Timestamp) -> str:
    if _open(r, now):
        return "at work"
    return "made no plan" if (r.kind, r.outcome) == ("evening", "refused") else OUTCOMES.get(r.outcome, r.outcome)


def _newest(runs: pd.DataFrame, kind: str, now: pd.Timestamp):
    """The newest run of one job that says something. A day without trading does not, nor does a run at work."""
    return next((r for r in runs[runs["kind"] == kind].itertuples()
                 if r.outcome != "no_session" and not _open(r, now)), None)


def _late(r) -> bool:
    """A run of the evening job before the close: the morning job starts with one when its plan is missing."""
    at = pd.Timestamp(r.started)
    return r.kind == "evening" and at - at.normalize() < CLOSE


def _evening_again(since: pd.Timestamp) -> str:
    """AGAIN for the evening job. If it went wrong before its hour on a weekday, its next try is the same day."""
    soon = since.weekday() < 5 and since - since.normalize() < EVENING
    return AGAIN.replace("on the next weekday", "this evening") if soon else AGAIN


def _missed_morning(store: StateStore, runs: pd.DataFrame, now: pd.Timestamp) -> pd.Timestamp | None:
    """The newest day that had a list, if no morning run was written down on it or since, not even a failed one."""
    today = now.tz_localize(None).normalize()
    plan = store.latest_plan(before=today + pd.Timedelta(days=1) if now - now.normalize() >= CLOSE else today)
    if plan is None or not plan.targets:
        return None
    newest = max(runs.loc[(runs["kind"] == "send") & (runs["outcome"] != "no_session"), "started"], default="")
    return plan.plan_date if newest < str(plan.plan_date.date()) else None


def _missed_evening(store: StateStore, runs: pd.DataFrame, now: pd.Timestamp) -> pd.Timestamp | None:
    """The newest weekday evening, if the next plan is missing and nobody wrote down why: a failed download stops
    the evening job before it can. Before the very first plan there is nothing to miss."""
    evening = pd.offsets.BDay().rollback((now.tz_localize(None) - EVENING).normalize())
    plan = store.latest_plan()
    if plan is None or plan.plan_date > evening:
        return None
    newest = max(runs.loc[runs["kind"] == "evening", "started"], default="")
    return evening if newest < (evening + CLOSE).isoformat() else None


def _way_out(store: StateStore, runs: pd.DataFrame, r) -> tuple[bool, str]:
    """After a run that did not do its job: does it need the owner, and what comes next?"""
    failed = {name: reason for name, ok, reason in store.checks(r.run_id) if not ok}
    command = None
    if "kill switch" in failed or "suspended" in failed.get("account settings", ""):
        command = "unstop"
    elif "account settings" in failed:
        command = "setup-account"
    if command:
        return True, (f"Nothing is sent until you run `autotrader live {command}`. If you have done that already, "
                      "all is set.")
    if "holdings match records" in failed:
        if ((runs["kind"] == "accept_holdings") & (runs["started"] > r.started)).any():
            return False, f"You have accepted the holdings since. {AGAIN}"
        return True, "Look at the practice account. If what it holds is right, run `autotrader live accept-holdings`."
    return False, _evening_again(pd.Timestamp(r.started)) if r.kind == "evening" else AGAIN


def _trouble(store: StateStore, runs: pd.DataFrame, now: pd.Timestamp) -> list[tuple[str, str, str]]:
    """Everything that is not normal: (color, what happened, why and what comes next)."""
    out = []
    send, evening = _newest(runs, "send", now), _newest(runs, "evening", now)
    for r in (send, evening):  # only the morning job can need the owner, so it goes first
        if r is None or r.outcome not in ("refused", "halted", "crashed", "running"):
            continue
        at = pd.Timestamp(r.started)
        job = f"evening job, run late at {at:%H:%M} on {_day(at)}," if _late(r) else f"{JOBS[r.kind]} job of {_day(at)}"
        what = f"he {job} {_outcome(r, now)}."
        why = f"Reason: {_sentence(r.message.split('. Nothing was traded')[0])}"  # the advice after that is given below
        if r.outcome == "crashed":
            why += " The log on the PC has the details."
        elif r.outcome == "running":
            why = "The PC may have been switched off while it was at work."
        needs_owner, next_step = _way_out(store, runs, r)
        out.append(("bad", f"You have to do something: t{what}", f"{why} {next_step}") if needs_owner else
                   ("unsure", f"T{what}", f"{why} {next_step}"))
    missed = _missed_morning(store, runs, now)
    if missed is not None:
        out.append(("unsure", f"The morning job did not run on {_day(missed)}, so no orders went out.",
                    f"The PC may have been off, or the job stopped before it began. Check that the PC is on. {AGAIN}"))
    if send is not None and send.outcome == "incomplete":
        out.append(("unsure", f"The orders of {_day(send.started)} went out, but not everything worked.",
                    f"Details: {_sentence(send.message)} The next morning run tries again by itself. "
                    "You do not have to do anything now."))
    missed = _missed_evening(store, runs, now)
    if missed is not None:
        maybe = "It may still be at work" if missed.date() == now.date() else "The PC may have been off"
        out.append(("unsure", f"The evening job of {_day(missed)} made no plan.",
                    f"{maybe}, or the download of the prices failed. {_evening_again(now)}"))
    paused, reason = store.pause_state()
    if paused:
        out.append(("unsure", "New buys are paused.",
                    f"Reason: {_sentence(reason)} Sales still go out, and nothing is broken. It buys again when you "
                    "run `autotrader live resume`."))
    return out


def _state(store: StateStore, runs: pd.DataFrame, now: pd.Timestamp) -> str:
    """The answer to "is everything all right, and do I have to do anything?"."""
    says = _trouble(store, runs, now)
    nothing = "You do not have to do anything."
    if not says and (store.fills()["side"] == "buy").any():
        send = _newest(runs, "send", now)
        says = [("good", f"Everything is working. {nothing}",
                 f"The last morning run, {_day(send.started)}: {_sentence(send.message)}" if send is not None else "")]
    elif not says:
        plan = store.latest_plan()
        says = [("good", f"Nothing has been bought yet, and nothing is wrong. {nothing}",
                 f"The first list is ready: {len(plan.targets)} stocks. Its first orders go out on "
                 f"{_day(plan.plan_date)} at about 10:00 New York time." if plan and plan.targets else
                 "The first list of stocks is made after the last trading day of a week. Its orders go out the next "
                 "trading morning, at about 10:00 New York time.")]
    return "".join(f'<p class="{color}"><b>{_esc(what)}</b> {_with_commands(why)}</p>' for color, what, why in says)


def _run_rows(runs: pd.DataFrame, now: pd.Timestamp) -> str:
    rows = []
    for r in runs.itertuples():
        at = pd.Timestamp(r.started)
        job = "evening (run late)" if _late(r) else JOBS.get(r.kind, r.kind)
        rows.append(f"<tr><td>{_esc(job)}</td><td>{_day(at)}, {at:%H:%M}</td>"
                    f"<td>{_esc(_outcome(r, now))}</td>"
                    f"<td class='muted full'>{_with_commands(_cut(r.message, 160))}</td></tr>")
    return "".join(rows)


# ---------------------------------------------------------------- what it holds

def _written(store: StateStore, send) -> dict[tuple[str, str], str]:
    """What the newest morning run wrote down about the orders that did not go through, by (symbol, side)."""
    skips = [] if send is None else store.skips_for(send.started[:10])
    limit = r"would trade more than (\d+%) of equity today"
    plain = r"left for the next morning (at most \1 of the account is traded in one day)"
    return {(s["symbol"], s["side"]): re.sub(limit, plain, s["reason"].removeprefix(f"{s['symbol']}: "))
            for s in skips if s["run_id"] == send.run_id}


def _reasons(store: StateStore, send, plan, last_close) -> Callable[[str, str], str]:
    """A function (symbol, side) -> why an order that belongs to the list does not show in the holdings: what was
    done since the last close, what the newest morning run wrote down, or what comes next."""
    since = {(f.symbol, f.side): f.date for f in store.fills().itertuples()
             if last_close is None or f.date > last_close}
    written = _written(store, send)
    at, account, _ = store.last_positions()
    paused, _ = store.pause_state()
    day = None if send is None else pd.Timestamp(send.started[:10])

    def why(symbol: str, side: str) -> str:
        buy = side == "buy"
        no = "not held: " if buy else ""
        if (symbol, side) in since:
            when = _day(since[symbol, side])
            return (f"bought on {when}, first closing price still to come" if buy else
                    f"sold on {when}, it leaves this table with the next close")
        if buy and paused:
            return "not held: new buys are paused"
        reason = written.get((symbol, side))
        if reason and not reason.startswith("paused"):  # a pause that is still written down is over by now
            return no + reason
        if buy and account.get(symbol, 0) > 0:
            return "in the practice account, but not bought by this program"
        if not buy and at and not account.get(symbol, 0) > 0:
            return "the practice account no longer has it, so it stays at its last price"
        if plan and (day is None or plan.plan_date > day):
            return f"{'not held yet: the next orders go' if buy else 'the sale goes'} out on {_day(plan.plan_date)}"
        return no + ("no reason recorded" if day is None else f"the morning job of {_day(day)} did not get that far")
    return why


def _holds(store: StateStore, send, held: tuple[pd.DataFrame, float] | None, last_close) -> str:
    """Every chosen stock: its worth and how it did, or why it is missing. Then what is held though no longer
    chosen, and the cash, so the table adds up to the last value of the account."""
    plan = store.latest_plan()
    targets = plan.targets if plan else []
    stocks, cash = held if held is not None else (pd.DataFrame(), 0.0)
    if not targets and stocks.empty:
        return "<p class='muted'>Nothing yet.</p>"
    why, written = _reasons(store, send, plan, last_close), _written(store, send)

    def row(symbol: str, note: str) -> str:
        s = stocks.loc[symbol]
        old = ("no closing price yet, so it counts at what was paid" if pd.isna(s.priced) else
               f"last price from {_day(s.priced)}" if s.priced < last_close else "")
        note = "; ".join(filter(None, [note, old]))
        change = _pts(s.change)
        color = {"+": "up", "−": "down"}.get(change[0], "")
        return (f"<tr><td>{_esc(symbol)}{f' <small>{_esc(note)}</small>' if note else ''}</td>"
                f"<td class='num'>{_money(s.worth)}</td>"
                f"<td class='num {color}'>{change}%</td></tr>")

    missing: dict[str, list[str]] = {}
    for s in sorted(set(targets) - set(stocks.index)):
        missing.setdefault(why(s, "buy"), []).append(s)
    rows = [row(s, written.get((s, "buy"), "")) for s in stocks.index if s in targets]
    rows += [f"<tr><td colspan='3'>{_esc(', '.join(names))} <small>{_esc(reason)}</small></td></tr>"
             for reason, names in missing.items()]
    left = [s for s in stocks.index if s not in targets]
    if left:
        rows += ["<tr><th colspan='3'>Held, but no longer chosen</th></tr>", *(row(s, why(s, "sell")) for s in left)]
    if stocks.empty:
        return f"<table><tbody>{''.join(rows)}</tbody></table>"
    totals = "".join(f"<tr><td>{name}</td><td class='num'>{_money(x)}</td><td></td></tr>"
                     for name, x in (("Cash", cash), ("Whole account", stocks["worth"].sum() + cash)))
    return ("<table><thead><tr><th>Stock</th><th class='num'>Worth</th><th class='num'>Since bought</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody><tfoot>{totals}</tfoot></table>"
            f"<p class='muted note'>Worth at the close of {_day(last_close)}. Since bought: against the average price "
            "paid, without dividends.</p>")


def _latest_change(store: StateStore) -> str:
    """What came onto the list and what left it the last time it changed, with the reasons, folded away."""
    plan = store.latest_plan()
    while plan is not None and not plan.changed:
        plan = store.latest_plan(before=plan.plan_date)
    if plan is None:
        return ""
    before, now = set(store.latest_targets(before=plan.plan_date)), set(plan.targets)
    reasons = "".join(f"<li>{_esc(line.strip())}</li>" for line in plan.summary.splitlines()[1:])
    return f"""<section id="change">
<details class="card"><summary>The latest change of the list, for {_day(plan.plan_date)}: {len(now - before)}&nbsp;in,
{len(before - now)}&nbsp;out</summary>
<ul>{reasons}</ul>
<p class="muted note">Ranked 99% means a better score than 99% of the stocks it compared.</p></details>
</section>"""


# ---------------------------------------------------------------- the chart

def _spy_headline(account: pd.Series, benchmarks: dict[str, pd.Series], results: Path) -> str:
    """The gap to SPY, the bar every version has to clear, in plain numbers."""
    if len(account) >= 2:
        spy = benchmarks.get("SPY")
        if spy is None:
            return ""
        both = pd.concat({"acct": account, "spy": spy.reindex(account.index).ffill()}, axis=1).dropna()
        if len(both) < 2:
            return ""
        first, last = both.iloc[0], both.iloc[-1]
        gap = (last["acct"] / first["acct"]) - (last["spy"] / first["spy"])
        return (f'<p class="hero"><b>{_pts(gap)} points against SPY</b> '
                f'<span class="muted">since {both.index[0].date()}, price changes only</span></p>')
    p = results / "rungs" / "2.json"
    if not p.exists():
        return ""
    n = json.loads(p.read_text(encoding="utf-8")).get("numbers", {})
    gap = (n.get("excess_vs_benchmarks") or {}).get("SPY")
    if gap is None:
        return ""
    w = n.get("window") or []
    when = f", {w[0][:4]}–{w[1][:4]}" if len(w) == 2 else ""
    return (f'<p class="hero"><b>{_pts(gap)} points a year against SPY</b> '
            f'<span class="muted">rung 2 backtest{when}, after costs</span></p>')


def _indexed(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Every line as growth of 100 from the first common date."""
    frame = pd.concat(series, axis=1).dropna(how="all").ffill().dropna()
    return frame / frame.iloc[0] * 100 if len(frame) else frame


def _decimals(frame: pd.DataFrame) -> int:
    """One while the lines move by a few points only, because whole numbers would repeat on the axis."""
    return 1 if frame.max().max() - frame.min().min() < 20 else 0


def _ticks(lo: float, hi: float) -> np.ndarray:
    """Evenly spaced numbers for the axis, three to eight of them, in round steps from the 100 every line starts at."""
    step = next(m * 10.0 ** e for e in range(-1, 9) for m in (1, 2, 5) if (hi - lo) / (m * 10.0 ** e) <= 7.5)
    return 100 + np.arange(np.ceil((lo - 100) / step), np.floor((hi - 100) / step) + 1) * step


def line_chart_svg(series: dict[str, pd.Series], width: int = 760, height: int = 300, names: bool = True) -> str:
    """Lines indexed to 100 at the first common date, one y-axis, direct labels at the line ends (unless the
    names are shown elsewhere), and the data for a crosshair tooltip in a data attribute."""
    frame = _indexed(series)
    if frame.empty:
        return "<p class='muted'>No data yet.</p>"
    digits = _decimals(frame)
    longest = max(len(f"{name} {v:.{digits}f}") for name, v in frame.iloc[-1].items())
    left, right, top, bottom = 48, 16 + int(7.0 * longest) if names else 10, 16, 28
    w, h = width - left - right, height - top - bottom
    lo, hi = float(frame.min().min()), float(frame.max().max())
    pad = max((hi - lo) * 0.06, 0.25)  # two equal days still get an axis
    lo, hi = lo - pad, hi + pad
    n = len(frame)
    xs = left + np.arange(n) / max(n - 1, 1) * w

    def y(v):
        return top + (hi - v) / (hi - lo) * h

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="Growth of 100, '
             f'{_esc(", ".join(series))}">']
    for t in _ticks(lo, hi):
        yy = y(t)
        parts.append(f'<line x1="{left}" x2="{left + w}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>'
                     f'<text x="{left - 8}" y="{yy + 4:.1f}" class="tick" text-anchor="end">{t:.{digits}f}</text>')
    marks = []  # (x, text, anchor)
    if n < YEAR:
        marks = [(xs[0], frame.index[0].date(), "start"), (xs[-1], frame.index[-1].date(), "end")][:n]
    else:
        years, free = frame.index.year, width + 8
        for i in reversed(np.flatnonzero(np.r_[True, years[1:] != years[:-1]])):
            if xs[i] + 36 <= free:  # a mark that would touch the next one is left out
                marks.insert(0, (xs[i], years[i], "start"))
                free = xs[i]
    parts += [f'<text x="{x:.1f}" y="{height - 8}" class="tick day" text-anchor="{anchor}">{text}</text>'
              for x, text, anchor in marks]
    ends = []
    for k, (name, col) in enumerate(frame.items()):
        color = SERIES_COLORS[k % len(SERIES_COLORS)]
        d = "M" + " L".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, col.to_numpy()))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        parts.append(f'<circle cx="{left + w}" cy="{y(col.iloc[-1]):.1f}" r="4" fill="{color}"/>')
        ends.append((y(col.iloc[-1]), name, col.iloc[-1]))
    if names:
        ends.sort()
        at = [yy for yy, _, _ in ends]
        for i in range(1, len(at)):  # keep the names apart, and the lowest one above the dates
            at[i] = max(at[i], at[i - 1] + 14)
        at[-1] = min(at[-1], top + h)
        for i in reversed(range(len(at) - 1)):
            at[i] = min(at[i], at[i + 1] - 14)
        parts += [f'<text x="{left + w + 8}" y="{yy + 4:.1f}" class="label">{_esc(name)} {v:.{digits}f}</text>'
                  for yy, (_, name, v) in zip(at, ends)]
    points = {"dates": [str(d.date()) for d in frame.index], "names": list(frame.columns),
              "values": frame.round(2).to_numpy().T.tolist(), "x0": left, "w": w}
    parts.append(f'<rect class="hit" x="{left}" y="{top}" width="{w}" height="{h}" '
                 f"data-points='{_esc(json.dumps(points))}'/>")
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{top}" y2="{top + h}" visibility="hidden"/>')
    parts.append("</svg>")
    return "".join(parts)


def _chart(series: dict[str, pd.Series]) -> str:
    """The same lines twice: wide with the names at their ends, and narrow for a phone with the names above."""
    frame = _indexed(series)
    if frame.empty:
        return line_chart_svg(series)
    names = "".join(f'<span><i style="background:{SERIES_COLORS[k % len(SERIES_COLORS)]}"></i>{_esc(name)} '
                    f"{v:.{_decimals(frame)}f}</span> " for k, (name, v) in enumerate(frame.iloc[-1].items()))
    return (f'<div class="wide">{line_chart_svg(series)}</div>'
            f'<div class="narrow"><p class="legend">{names}</p>{line_chart_svg(series, 340, 240, names=False)}</div>')


# ---------------------------------------------------------------- the ladder

def _rungs(results: Path) -> list[dict]:
    out = []
    for rid in ["1", "1b", "2", "3", "4a", "4b"]:
        p = results / "rungs" / f"{rid}.json"
        if p.exists():
            out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def _ladder(results: Path) -> str:
    rows = []
    for r in _rungs(results):
        v = r.get("verdict", {})
        n = r.get("numbers", {})
        strat = (n.get("strategy") or {}).get("cagr")
        vs_spy = (n.get("excess_vs_benchmarks") or {}).get("SPY")
        turn = n.get("mean_monthly_turnover")
        cls = {"pass": "good", "fail": "bad"}.get(v.get("outcome"), "unsure")
        reasons = v.get("reasons") or [""]
        rows.append(
            f"<tr><td>{_esc(r['rung'])}</td><td>{_esc(RUNG_NAMES.get(r['rung'], ''))}</td>"
            f"<td><span class='badge {cls}'>{_esc(WORDS.get(v.get('outcome'), v.get('outcome', '–')))}</span>"
            f"{' <span class=muted>provisional</span>' if v.get('provisional') else ''}</td>"
            f"<td data-th='Return a year'>{'–' if strat is None else f'{_pts(strat)}%'}</td>"
            f"<td data-th='vs SPY'><b>{_pts(vs_spy)}</b></td>"
            f"<td data-th='vs equal-holding' class='muted'>{_pts(n.get('excess_vs_equal_holding'))}</td>"
            f"<td data-th='Monthly turnover'>{'–' if turn is None else f'{turn:.0%}'}</td>"
            f"<td class='muted full'>{_esc(reasons[0] if r['rung'] == '4b' else '; '.join(reasons))}</td></tr>")
    if not rows:
        return "<p class='muted'>No verdicts yet.</p>"
    return ("<div class='scroll'><table class='stack'><thead><tr><th>Rung</th><th>What it is</th><th>Verdict</th>"
            "<th>Return a year</th><th>vs SPY, points a year</th><th>vs equal-holding</th>"
            f"<th>Monthly turnover</th><th>Why</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")


def _complete_data(results: Path) -> str:
    """How the rung in charge did on prices that include the companies that no longer trade."""
    path = results / "alpaca" / "comparison.json"
    if not path.exists():
        return ""
    study = json.loads(path.read_text(encoding="utf-8"))
    ours = study["portfolios_by_maximum_slots"]["25"]["annualized_net_return"]
    return (f" On complete data, {study['start'][:4]} to {study['end'][:4]}, rung {study['rung']} made {ours:.1%} a year "
            f"and SPY {study['SPY']['annualized_net_return']:.1%}.")


def _count_trials(results: Path) -> int:
    p = results / "experiments.jsonl"
    if not p.exists():
        return 0
    keys = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            keys.add(json.dumps([e.get("rung"), e.get("config", {}), e.get("declarations_hash")], sort_keys=True))
    return len(keys)


# ---------------------------------------------------------------- the page

STYLE = """
:root { color-scheme: dark; --bg:#111; --surface:#191919; --line:#2b2b2b; --text:#efefef; --muted:#9c9c9c;
  --good:#0aac23; --bad:#dc3c3d; --unsure:#fbb315; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 -apple-system, "Segoe UI", Inter, sans-serif;
  overflow-wrap: break-word; }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 28px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 17px; margin: 32px 0 10px; color: var(--text); }
.muted { color: var(--muted); }
.note { margin: 10px 0 0; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 18px 20px; }
code { font-size: 13px; background: #242424; border-radius: 5px; padding: 2px 6px; white-space: nowrap; }

#state p, #old { background: var(--surface); border: 1px solid var(--line); border-left: 4px solid var(--unsure);
  border-radius: 12px; padding: 14px 18px; margin: 16px 0 0; color: #c8c8c8; }
#state b, #old b { display: block; font-size: 17px; font-weight: 600; color: var(--text); }
#state .good { border-left-color: var(--good); }
#state .bad, #old { border-left-color: var(--bad); }
#old { display: none; }
.stale #old { display: block; }
.stale #state { opacity: .55; }

.status { display:flex; gap:10px; flex-wrap:wrap; margin: 16px 0 0; }
.pill { border:1px solid var(--line); border-radius:14px; padding:4px 12px; font-size:13px; }
.pill.on { border-color: var(--bad); color: #ffb3b3; }

table { width:100%; border-collapse: collapse; font-size: 14px; }
th, td { text-align:left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 500; }
small { color: var(--muted); font-size: 13px; margin-left: 6px; }
.num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.up { color: #6fe07f; }
.down { color: #ff9a9a; }
tfoot tr:last-child td { font-weight: 600; border-bottom: 0; }
.badge { border-radius: 6px; padding: 2px 8px; font-size: 13px; font-weight: 600; white-space: nowrap; }
.badge.good { background: rgba(10,172,35,.15); color: #6fe07f; }
.badge.bad { background: rgba(220,60,61,.15); color: #ff9a9a; }
.badge.unsure { background: rgba(251,179,21,.13); color: #fbd36b; }
.scroll { overflow-x: auto; }

summary { cursor: pointer; }
details ul { margin: 12px 0 0; padding-left: 20px; font-size: 14px; columns: 2 320px; }

.hero { font-size: 20px; margin: 0 0 12px; }
.hero b { font-weight: 650; }
.hero .muted { font-size: 14px; margin-left: 6px; }
svg.chart { width:100%; height:auto; display:block; }
svg .grid { stroke: var(--line); stroke-width: 1; }
svg .tick { fill: var(--muted); font-size: 11px; }
svg .label { fill: var(--text); font-size: 12px; }
svg .cross { stroke: var(--muted); stroke-width: 1; }
svg .hit { fill: transparent; cursor: crosshair; }
.legend { margin: 0 0 8px; font-size: 13px; }
.legend span { display: inline-block; margin-right: 14px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.narrow { display: none; }
#holds td { padding: 5px 10px; }
#holds .num { width: 130px; }
#change { margin-top: 12px; }
#runs th, #runs td:not(.full) { white-space: nowrap; }
#runs .full, small, .pill { overflow-wrap: anywhere; }
#tip { position: fixed; pointer-events:none; background:#222; border:1px solid var(--line); border-radius:8px;
  padding:6px 10px; font-size:12px; display:none; white-space:pre; }
footer { margin-top: 40px; font-size: 13px; color: var(--muted); }

@media (max-width: 600px) {
  main { padding: 20px 14px 48px; }
  .card { padding: 14px; }
  .wide { display: none; }
  .narrow { display: block; }
  .hero .muted { display: block; margin-left: 0; }
  #holds td, #holds th { padding: 6px 4px; }
  #holds .num { width: auto; }
  #holds td small { display: block; margin-left: 0; }
  .stack thead { display: none; }
  .stack tr { display: block; padding: 10px 0; border-bottom: 1px solid var(--line); }
  .stack td { display: inline-block; padding: 0 10px 0 0; border: 0; }
  .stack td.full, #ladder td:nth-child(3) { display: block; }
  .stack td[data-th]::before { content: attr(data-th) " "; color: var(--muted); font-weight: 400; }
}
"""

SCRIPT = """
// A page that the PC no longer rebuilds says so by itself.
function checkAge() {
  const days = (Date.now() - Date.parse(document.querySelector("main").dataset.built)) / 86400000;
  document.body.classList.toggle("stale", days > 4);
}
checkAge();
setInterval(checkAge, 3600000);

// The day and the values under the mouse (or the finger).
const tip = document.getElementById("tip");
document.querySelectorAll("svg.chart").forEach(svg => {
  const hit = svg.querySelector(".hit"), cross = svg.querySelector(".cross");
  const data = JSON.parse(hit.dataset.points), last = data.dates.length - 1;
  hit.addEventListener("mousemove", e => {
    const mouse = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    const i = Math.max(0, Math.min(last, Math.round((mouse.x - data.x0) / data.w * last)));
    const x = data.x0 + i / Math.max(last, 1) * data.w;
    cross.setAttribute("x1", x);
    cross.setAttribute("x2", x);
    cross.setAttribute("visibility", "visible");
    const day = document.createElement("b");
    day.textContent = data.dates[i];
    tip.replaceChildren(day, ...data.names.map((name, k) => "\\n" + name + ": " + data.values[k][i]));
    tip.style.display = "block";
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = (e.clientY + 14) + "px";
  });
  hit.addEventListener("mouseleave", () => {
    tip.style.display = "none";
    cross.setAttribute("visibility", "hidden");
  });
});
"""


def build_site(store: StateStore, results_dir: Path, out_dir: Path,
               benchmarks: dict[str, pd.Series] | None = None, account: pd.Series | None = None,
               held: tuple[pd.DataFrame, float] | None = None, now: pd.Timestamp | None = None) -> Path:
    """account: book.closing_values, the paper account at each close from the last one before the first purchase.
    held: book.holdings, the stocks and the cash at the last of those closes.
    benchmarks: price changes only when the account has a line of its own, total return for the backtest."""
    results = Path(results_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    benchmarks = benchmarks or {}
    account = pd.Series(dtype=float) if account is None else account
    now = pd.Timestamp.now(tz="America/New_York") if now is None else now

    if len(account) >= 2:
        chart_title = "Paper account against SPY (price changes only)"
        series = {"Paper account": account}
        for name, s in benchmarks.items():
            series[name] = s.reindex(account.index).ffill()
        chart = _chart(series)
        chart_note = "Practice accounts pay no dividends, so both sides are compared on price changes only."
    else:
        eq_path = results / "rungs" / "2_equity.parquet"
        chart_title = (("" if len(account) else "No paper run yet. ")
                       + "Backtest of rung 2, the rung in charge, against SPY (provisional)")
        if eq_path.exists():
            eq = pd.read_parquet(eq_path)["equity"]
            series = {"Rung 2 backtest": eq}
            for name, s in benchmarks.items():
                series[name] = s.reindex(eq.index).ffill()
            chart = _chart(series)
        else:
            chart = "<p class='muted'>Nothing to show until the first backtest is run.</p>"
        chart_note = ("Total return, after assumed costs, on free data that is missing companies that no longer "
                      f"trade.{_complete_data(results)} A backtest says more about how bumpy the ride is than about "
                      "future profit.")

    history = store.runs(1000)
    holds = _holds(store, _newest(history, "send", now), held, account.index[-1] if len(account) else None)
    paused, _ = store.pause_state()
    run_rows = _run_rows(history.head(8), now)
    runs = ("<table class='stack'><thead><tr><th>Job</th><th>New York time</th><th>Outcome</th><th>Message</th></tr>"
            f"</thead><tbody>{run_rows}</tbody></table>") if run_rows else "<p class='muted'>No scheduled runs yet.</p>"
    drills = store.drills()
    drill_text = ", ".join(f"{_esc(k)}&nbsp;{'✓' if v[0] else '✗'}" for k, v in drills.items()) or "not run yet"

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Auto trader · paper only</title>
<style>{STYLE}</style></head>
<body><main data-built="{now.isoformat(timespec='seconds')}">
<h1>Auto trader</h1>
<div class="muted">Paper money only · ranks about 500 large US stocks weekly, holds 25 ·
built {_day(now)}, {now:%H:%M} New York time</div>
<p id="old"><b>This page is out of date: it was last built on {_day(now)}.</b> The PC may be off, or the evening
job may not be running. Look at the PC. What follows is how things stood then.</p>
<section id="state">{_state(store, history, now)}</section>
<div class="status">
  <span class="pill {'on' if paused else ''}">Pause: {'ON' if paused else 'off'}</span>
  <span class="pill">Lock on 2025 and 2026: {'opened' if (results / "lock.json").exists() else 'closed'}</span>
  <span class="pill">Experiments: {_count_trials(results)}</span>
  <span class="pill">Guard drill: {drill_text}</span>
</div>

<section id="chart">
<h2>{_esc(chart_title)}</h2>
{_spy_headline(account, benchmarks, results)}
<div class="card">{chart}<p class="muted note">{_esc(chart_note)} Lines start at 100.</p></div>
</section>

<section id="holds">
<h2>What it holds</h2>
<div class="card">{holds}</div>
</section>
{_latest_change(store)}

<section id="ladder">
<h2>The ladder</h2>
<div class="card">{_ladder(results)}
<p class="muted note">Verdicts follow the frozen test rules, which compare each rung with holding every eligible
stock equally. SPY is the bar for real money: a rung that trails it after costs loses to simply holding the
index.{_complete_data(results)}</p></div>
</section>

<section id="runs">
<h2>System health</h2>
<div class="card">{runs}</div>
</section>

<footer>Free-data results are provisional (the price source is missing many companies that left the index).
This is a personal research and engineering project, not financial advice.</footer>
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
</body></html>"""
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path
