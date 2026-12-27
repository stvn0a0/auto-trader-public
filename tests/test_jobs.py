from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autotrader.declarations import load_declarations
from autotrader.live import pause
from autotrader.live.fake_broker import FakeBroker
from autotrader.live.jobs import AUTOMATED_DRILLS, drill, evening
from autotrader.live.state import StateStore
from autotrader.calendar import TradingCalendar
from autotrader.live.alerts import Heartbeat
from autotrader.live.broker import Order, OrderRequest
from autotrader.live.planner import is_week_end
from autotrader.signals.registry import FeatureContext
from tests.conftest import synthetic_panel


def test_pause_levels_and_trigger():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    bench = pd.Series(np.cumprod(1 + rng.normal(0.0004, 0.01, 400)), index=idx)
    strat = bench * np.cumprod(1 + rng.normal(0, 0.004, 400))
    lv = pause.levels_from_backtest(strat, bench, window=63, percentile=0.05)
    assert lv["level"] < 0
    worse = strat.copy()
    worse.iloc[-20:] *= 0.8
    assert pause.should_pause(worse, bench, lv["level"], 63)[0]
    assert not pause.should_pause(bench, bench, lv["level"], 63)[0]


@pytest.fixture
def decl():
    return load_declarations()


def _ctx(p, decl):
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    return FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)


def test_evening_writes_ready_plan_and_refuses_stale(tmp_path, decl):
    p = synthetic_panel(n_days=320, n_stocks=40, seed=31, start="2025-09-01")
    last = p.sessions[-1]
    sessions = pd.bdate_range(p.sessions[0], last + pd.Timedelta(days=20))
    b = FakeBroker(prices={}, cash=5000, now=f"{last.date()} 18:30", sessions=sessions)
    st = StateStore(tmp_path / "s.sqlite")
    plan = evening(_ctx(p, decl), st, decl, b, "2", Heartbeat(None), tmp_path)
    assert plan is not None and plan.ready and plan.plan_date == sessions[sessions > last][0]
    assert st.plan_for(plan.plan_date).targets == plan.targets
    b.now = b.now + pd.Timedelta(days=3)  # data not updated since
    assert evening(_ctx(p, decl), st, decl, b, "2", Heartbeat(None), tmp_path) is None


def test_drill_records_every_automated_guard(tmp_path, decl):
    b = FakeBroker(prices={s: 10.0 for s in ["A", "B", "C", "D"]}, cash=5000, now="2026-12-14 10:30")
    st = StateStore(tmp_path / "s.sqlite")
    results = drill(b, st, decl, tmp_path, probe=("A", "B", "C", "D"))
    assert set(results) == set(AUTOMATED_DRILLS)
    assert all(ok for ok, _ in results.values()), results
    assert set(st.drills()) >= set(AUTOMATED_DRILLS)


# ---------------------------------------------------------------- review fix: bad data stops the evening plan

from autotrader.data.quality import QualityReport
from autotrader.panel import Panel


def _evening_setup(tmp_path, decl, seed=41):
    p = synthetic_panel(n_days=320, n_stocks=40, seed=seed, start="2025-09-01")
    last = p.sessions[-1]
    sessions = pd.bdate_range(p.sessions[0], last + pd.Timedelta(days=20))
    b = FakeBroker(prices={}, cash=5000, now=f"{last.date()} 18:30", sessions=sessions)
    return p, b, StateStore(tmp_path / "s.sqlite")


def _drop_last_bar(p, symbols):
    close = p.close.copy()
    close.loc[p.sessions[-1], symbols] = float("nan")
    return Panel(open=p.open, high=p.high, low=p.low, close=close, volume=p.volume, split=p.split, dividend=p.dividend)


class Phone(Heartbeat):
    def __init__(self):
        super().__init__(None)
        self.calls = []

    def ok(self, job, message=""):
        self.calls.append(("ok", message))

    def fail(self, job, message):
        self.calls.append(("fail", message))


class Evenings:
    """Run the evening job on any past session of a synthetic market."""

    def __init__(self, tmp_path, decl, seed=41, n_days=320):
        self.p, _, self.st = _evening_setup(tmp_path, decl, seed)
        self.decl, self.dir, self.phone = decl, tmp_path, Phone()
        self.sessions = pd.bdate_range(self.p.sessions[0], self.p.sessions[-1] + pd.Timedelta(days=20))
        self.cal = TradingCalendar(self.sessions)
        self.week_ends = [d for d in self.p.sessions[-40:-1] if is_week_end(d, self.cal)]

    def run(self, d, panel=None, at=None, dead=(), **kw):
        """dead: companies that the broker no longer trades."""
        b = FakeBroker(prices=dict.fromkeys(self.p.symbols, 10.0), cash=5000, now=f"{pd.Timestamp(at or d).date()} 18:30",
                       sessions=self.sessions, dead=set(dead))
        panel = self.p.as_of(d) if panel is None else panel
        return evening(_ctx(panel, self.decl), self.st, self.decl, b, "2", self.phone, self.dir, **kw)


@pytest.fixture
def ev(tmp_path, decl):
    return Evenings(tmp_path, decl)


def test_a_repeated_evening_gives_the_same_plan(ev):
    """The jobs also start on market holidays: the plan and its reasons must survive the second run."""
    T = ev.week_ends[-1]
    ev.run(ev.cal.previous(T))
    first = ev.run(T)
    again = ev.run(T, at=T + pd.Timedelta(days=1))
    assert first.targets and again == first and "buy" in again.summary


def test_lists_equal_the_bench_even_when_evenings_are_missed(ev, decl):
    from autotrader.bench.simulator import BenchData, simulate

    ctx = _ctx(ev.p, decl)
    decisions = pd.DatetimeIndex(ev.week_ends[-5:])
    bench = simulate(BenchData.from_context(ctx), ctx.score_frame("2", decisions), decisions, decl, cost_bps=5).targets
    ev.run(ev.cal.previous(decisions[0]))
    missed = {decisions[0], decisions[2], ev.cal.next(decisions[2]), ev.cal.next(ev.cal.next(decisions[2]))}
    checked = 0
    for d in ev.cal.between(decisions[0], ev.p.sessions[-2]):  # the last session is a week end of its own
        if d in missed:
            continue
        due = decisions[decisions <= d][-1]
        assert ev.run(d).targets == bench[due], d
        checked += 1
    assert checked > 10


def test_a_quiet_target_keeps_its_slot_and_is_reported_once(ev, decl):
    T, U = ev.week_ends[-2:]
    first = ev.run(T)
    quiet = first.targets[0]
    ev.phone.calls.clear()
    gap = _drop_last_bar(ev.p.as_of(U), [quiet])
    plan = ev.run(U, gap)
    assert quiet in plan.targets and len(plan.targets) <= decl.portfolio.slots
    rank = _ctx(gap, decl).score_frame("2", [U]).loc[U]  # the others follow the rule, ranked among those with a price
    others = [s for s in plan.targets if s != quiet]
    assert others and all(rank[s] >= (2 / 3 if s in first.targets else 0.9) - 1e-9 for s in others)
    assert ev.phone.calls[0][0] == "fail" and f"{quiet} has no price" in ev.phone.calls[0][1]
    ev.phone.calls.clear()
    V = ev.cal.next(U)
    ev.st.save_plan(plan)
    ev.run(V, _drop_last_bar(ev.p.as_of(V), [quiet]))
    assert ev.phone.calls[0][0] == "ok"  # already told


def test_three_quiet_targets_mean_bad_data(ev):
    T = ev.week_ends[-1]
    U = ev.cal.next(T)
    first = ev.run(T)
    assert ev.run(U, _drop_last_bar(ev.p.as_of(U), first.targets[:3])) is None
    assert ev.phone.calls[-1][0] == "fail" and first.targets[0] in ev.phone.calls[-1][1]
    assert ev.run(U) is not None


def test_a_company_that_stays_quiet_leaves_at_a_later_ranking(ev):
    T, U, V = ev.week_ends[-3:]
    dead = ev.run(T).targets[0]
    close = ev.p.close.copy()
    close.loc[close.index > T, dead] = float("nan")
    ghost = Panel(open=ev.p.open, high=ev.p.high, low=ev.p.low, close=close, volume=ev.p.volume, split=ev.p.split,
                  dividend=ev.p.dividend)
    plans = {d: ev.run(d, ghost.as_of(d)) for d in ev.cal.between(ev.cal.next(T), V)}
    assert dead in plans[U].targets and dead not in plans[V].targets  # five quiet sessions at U, ten at V


def test_evenings_are_on_record_with_the_download_they_used(ev):
    T = ev.week_ends[-1]
    ev.run(T, snapshot="20260105T153000")
    ev.run(T, quality=QualityReport(errors=["member count outside range"]))
    runs = ev.st.runs()
    assert sorted(runs["outcome"]) == ["planned", "refused"] and set(runs["kind"]) == {"evening"}
    assert list(ev.st.plan_snapshots().values()) == ["20260105T153000"]


def test_no_alarm_for_a_problem_that_will_be_tried_again(ev):
    T = ev.week_ends[-1]
    assert ev.run(T, quality=QualityReport(errors=["bad"]), will_retry=True) is None
    assert ev.phone.calls == [] and ev.st.runs().iloc[0]["outcome"] == "refused"


def _bought_long_ago(ev, sessions_ago=80):
    day = ev.p.sessions[-sessions_ago]
    ev.st.record_intent(OrderRequest("S010", "buy", "c1", notional=1000.0), day, 1)
    ev.st.record_order(Order("o1", "c1", "S010", "buy", None, 1000.0, "filled", 10.0, float(ev.p.close.loc[day, "S010"])))


def test_the_pause_is_part_of_the_one_message(ev):
    T = ev.week_ends[-1]
    _bought_long_ago(ev)
    spy = ev.p.close["S000"]
    ev.run(T, pause_level={"level": 9.9, "window": 63}, spy_price=spy)  # any gap is below this level
    assert ev.st.pause_state()[0]
    assert len(ev.phone.calls) == 1 and ev.phone.calls[0][0] == "fail"
    assert "paused" in ev.phone.calls[0][1] and "hold" in ev.phone.calls[0][1]
    ev.run(T, pause_level={"level": 9.9, "window": 63}, spy_price=spy)
    assert ev.phone.calls[1][0] == "ok"  # already known


def test_a_resume_by_hand_holds_for_a_month(ev, monkeypatch):
    T = ev.week_ends[-1]
    _bought_long_ago(ev)
    kw = dict(pause_level={"level": 9.9, "window": 63}, spy_price=ev.p.close["S000"])
    monkeypatch.setattr("autotrader.live.state._now", lambda: f"{ev.cal.offset(T, -20).date()}T09:00:00-05:00")
    ev.st.set_pause(False, "resumed by hand")
    ev.run(T, **kw)
    assert not ev.st.pause_state()[0]
    ev.run(ev.cal.next(T), **kw)
    assert ev.st.pause_state()[0]


def test_nothing_bought_means_nothing_to_judge(ev):
    ev.run(ev.week_ends[-1], pause_level={"level": 9.9, "window": 63}, spy_price=ev.p.close["S000"])
    assert not ev.st.pause_state()[0]


def test_a_note_about_the_download_is_an_alarm_only_once(ev):
    T = ev.week_ends[-1]
    note = "the member list shows no change around 2026-12-21"
    ev.run(ev.cal.previous(T), notices=[note])
    ev.run(T, notices=[note])
    ev.run(ev.cal.next(T), notices=[note, "old closing prices of IP changed"])
    ev.run(ev.cal.offset(T, 2))
    assert [kind for kind, _ in ev.phone.calls] == ["fail", "ok", "fail", "ok"]
    assert all(note in text for _, text in ev.phone.calls[:3]) and note not in ev.phone.calls[3][1]


def test_a_crash_in_the_evening_is_recorded_and_reported(ev):
    with pytest.raises(TypeError):
        ev.run(ev.week_ends[-1], quality=SimpleNamespace(ok=False, errors=None))
    assert ev.st.runs().iloc[0]["outcome"] == "crashed" and ev.phone.calls[0][0] == "fail"


def test_evening_refuses_on_coverage_drop(tmp_path, decl):
    p, b, st = _evening_setup(tmp_path, decl, seed=42)
    broken = _drop_last_bar(p, p.symbols[3:15])  # a failed download batch
    assert evening(_ctx(broken, decl), st, decl, b, "2", Heartbeat(None), tmp_path) is None


def test_evening_refuses_on_quality_errors(tmp_path, decl):
    p, b, st = _evening_setup(tmp_path, decl, seed=43)
    bad = QualityReport(errors=["member count outside range"])
    assert evening(_ctx(p, decl), st, decl, b, "2", Heartbeat(None), tmp_path, quality=bad) is None


def _windows_script(name):
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / "scripts" / "windows" / name).read_text(encoding="utf-8")


def test_scheduled_job_looks_at_every_exit_code_and_keeps_its_order():
    """Reads the script as text, for computers without PowerShell; test_run_job.py really runs it."""
    import re

    from autotrader import cli

    text = _windows_script("run_job.ps1")
    lines = [line.strip() for line in text.splitlines()]
    # The program is started in one place. One that cannot start leaves the exit code of the step before it, so that
    # is wiped first; the next line looks at what came back.
    (at,) = [i for i, line in enumerate(lines) if "& $Exe" in line]
    assert lines[at - 1].startswith("$global:LASTEXITCODE = $null") and "$LASTEXITCODE" in lines[at + 1]
    # Whoever runs a step uses its answer. (In PowerShell an unused one would slip into the caller's own answer.)
    code = "\n".join(line for line in lines if not line.startswith("#"))
    unused = re.sub(r"\$code = Run-Step |\(Run-Step [^)]+\) -ne 0|Run-Step .+ \| Out-Null", "", code)
    assert "Run-Step " in code and "Run-Step " not in unused
    # The order of the steps, under names the real program knows.
    order = ["data update", "live plan", "live plan-ready", "live send --send",
             "news log", "scoreboard build", "live backup"]
    places = [text.index(f'"{step}') for step in order]
    assert places == sorted(places)
    assert '"$step --will-retry"' in text and '"live alert --job $monitor --reason"' in text
    for step in [*order, "live plan --will-retry", "live alert --job evening --reason why"]:
        args = cli.build_parser().parse_args(step.split())
        assert (args.group, args.command) in cli.COMMANDS, step
    # A warning on stderr must not end the job: the exit code decides.
    assert text.index('$ErrorActionPreference = "Continue"') < text.index("& $Exe")
    # Setting it can fail without a usable console, which must not stop the job either.
    assert text.index('= "Continue"') < text.index("[Console]::OutputEncoding") < text.index("& $Exe")


def test_scheduled_jobs_keep_their_hour_and_know_their_limit():
    tasks, job = _windows_script("register_tasks.ps1"), _windows_script("run_job.ps1")
    # A start with a time zone in it is a fixed moment: after the clocks change the job would run an hour off.
    places = [tasks.index(step) for step in ("$trigger = New-ScheduledTaskTrigger",
                                             "$trigger.StartBoundary = $at.ToString('s')", "Register-ScheduledTask ")]
    assert places == sorted(places)
    # Windows ends a job at this limit, so the script stops trying again in time.
    assert "-ExecutionTimeLimit (New-TimeSpan -Hours 1)" in tasks and "[int]$LimitMinutes = 60" in job


def test_windows_scripts_are_plain_ascii_and_agree_on_names():
    """Windows PowerShell reads files without a marker in its own encoding, so keep them ASCII."""
    from pathlib import Path

    from autotrader import config
    from autotrader.live import alerts

    folder = Path(__file__).resolve().parents[1] / "scripts" / "windows"
    for p in folder.glob("*.ps1"):
        assert p.read_bytes().isascii(), p.name
    setup = (folder / "setup_pc.ps1").read_text(encoding="utf-8")
    assert "AUTOTRADER_HEARTBEAT_URL_" in setup and "AUTOTRADER_HEARTBEAT_URL_" in Path(alerts.__file__).read_text(encoding="utf-8")
    assert '"AUTOTRADER_DATA"' in setup and '"AUTOTRADER_RESULTS"' in setup
    assert "Write-Host $url" not in setup
    # The tasks pass only -Job, so these are the folders the jobs really use. The page is outside the release folder.
    job = _windows_script("run_job.ps1")
    for default in (r'$Root = "C:\autotrader\current"', r'$Exe = "$Root\.venv\Scripts\autotrader.exe"',
                    r'$LogDir = "C:\autotrader\logs"', r'$SiteDir = "C:\autotrader\site"'):
        assert f"[string]{default}" in job
    assert "$env:AUTOTRADER_SITE = $SiteDir" in job
    assert "AUTOTRADER_SITE" in Path(config.__file__).read_text(encoding="utf-8")
    assert setup.index("live keys-stored") < setup.index("live store-keys")  # a rerun keeps saved keys
