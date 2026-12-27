"""The commands the scheduled jobs run, end to end on a made-up market and the stand-in broker."""

import json

import pandas as pd
import pytest

from autotrader import cli, config
from autotrader.data import quality, update
from autotrader.data.quality import QualityReport
from autotrader.data.store import SnapshotStore
from autotrader.live.broker import Order, OrderRequest
from autotrader.live.fake_broker import FakeBroker
from autotrader.live.planner import Plan
from tests.conftest import synthetic_panel


class Home:
    """The folders of one computer, with a made-up market already downloaded."""

    def __init__(self, monkeypatch, folder):
        self.mp, self.dir = monkeypatch, folder
        for name, path in dict(STATE="state/state.sqlite", DATA="data", RESULTS="results", SITE="site",
                               KILL_SWITCH="state/STOP").items():
            monkeypatch.setenv(f"AUTOTRADER_{name}", str(folder / path))
        self.sent = []
        monkeypatch.setattr("requests.post", lambda url, data=b"", **k: self.sent.append((url, data.decode())))
        for job in ("EVENING", "MORNING"):
            monkeypatch.setenv(f"AUTOTRADER_HEARTBEAT_URL_{job}", f"https://monitor.test/{job.lower()}")
        self.panel = synthetic_panel(n_days=320, n_stocks=40, seed=41, start="2025-09-01")
        self.sessions = pd.bdate_range(self.panel.sessions[0], self.panel.sessions[-1] + pd.Timedelta(days=20))
        self.last = self.panel.sessions[-1]
        self.next = self.sessions[self.sessions > self.last][0]
        self.stamps = 0

    def download(self, through=None):
        """Save a snapshot as `data update` would."""
        self.stamps += 1
        stamp = f"20261201T{self.stamps:06d}"
        p = self.panel.as_of(through or self.last)
        long = pd.concat([getattr(p, f).stack().rename(f) for f in ("open", "high", "low", "close", "volume")], axis=1)
        bars = long.dropna().rename_axis(["date", "symbol"]).reset_index()
        split = p.split.where(p.split != 1.0).stack().dropna()
        actions = pd.DataFrame([(d, s, "split", float(v)) for (d, s), v in split.items()],
                               columns=["date", "symbol", "kind", "value"])
        members = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2010-01-01"), "end": pd.NaT})
        st = SnapshotStore(config.data_dir())
        for name, df in dict(bars=bars, actions=actions, membership=members,
                             calendar=pd.DataFrame({"session": p.sessions})).items():
            st.write(name, df, stamp)
        return stamp

    def broker(self, now, **kw):
        b = FakeBroker(prices=dict(self.panel.close.iloc[-1].dropna()), cash=5000, now=str(now), sessions=self.sessions, **kw)
        self.mp.setattr(cli, "_broker", lambda label: b)
        return b


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(quality, "quality_report", lambda *a, **k: QualityReport())
    decl = cli.load_declarations()
    decl = decl.__class__(**{**decl.__dict__, "data": decl.data.__class__(**{**decl.data.__dict__, "market": "S000",
                                                                             "benchmarks": ["S000"]})})
    monkeypatch.setattr(cli, "load_declarations", lambda: decl)
    return Home(monkeypatch, tmp_path)


def _evening(home):
    return home.broker(f"{home.last.date()} 18:30")


def _morning(home, **kw):
    return home.broker(f"{home.next.date()} 10:00", **kw)


def test_the_evening_and_morning_commands_work_together(home, capsys):
    stamp = home.download()
    _evening(home)
    assert cli.main(["live", "plan"]) == 0
    assert list(cli._state().plan_snapshots().values()) == [stamp]
    b = _morning(home)
    assert cli.main(["live", "plan-ready"]) == 0
    assert cli.main(["live", "send"]) == 0 and not b.submitted  # a dry run
    assert cli.main(["live", "send", "--send"]) == 0
    assert "sent" in capsys.readouterr().out
    assert [u for u, _ in home.sent] == ["https://monitor.test/evening", "https://monitor.test/morning"]


def test_notes_from_the_download_reach_the_evening_message(home):
    stamp = home.download()
    _evening(home)
    report = config.results_dir() / "data" / "quality.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"stamp": "an older download", "notices": ["old news"]}), encoding="utf-8")
    assert cli.main(["live", "plan"]) == 0 and "old news" not in home.sent[-1][1]
    report.write_text(json.dumps({"stamp": stamp, "notices": ["look at IP"]}), encoding="utf-8")
    assert cli.main(["live", "plan"]) == 0
    assert "look at IP" in home.sent[-1][1] and home.sent[-1][0].endswith("/fail")


def test_saying_no_is_not_a_crash(home, capsys):
    """Exit code 3: the command decided against it and already told the monitor why, so the job must not
    send a second, vaguer alarm or try again."""
    home.download(through=home.panel.sessions[-2])
    _evening(home)
    assert cli.main(["live", "plan"]) == 3
    assert len(home.sent) == 1 and home.sent[0][0].endswith("/fail")
    _morning(home)
    assert cli.main(["live", "send", "--send"]) == 3  # no plan for today
    assert len(home.sent) == 2


def test_a_refusal_that_will_be_retried_stays_quiet(home):
    home.download(through=home.panel.sessions[-2])
    _evening(home)
    assert cli.main(["live", "plan", "--will-retry"]) == 3
    assert home.sent == []


def test_a_run_with_one_problem_still_counts_as_done(home):
    home.download()
    _evening(home)
    cli.main(["live", "plan"])
    target = cli._state().latest_targets()
    if not target:  # the last session is not always a week end: choose something to buy
        cli._state().save_plan(Plan(home.next, "2", ["S005", "S006"], True, "", home.last,
                                    dict(home.panel.close.iloc[-1].dropna()), True))
        target = ["S005"]
    _morning(home, refuse={target[0]: "asset is not fractionable"})
    assert cli.main(["live", "send", "--send"]) == 0
    assert "asset is not fractionable" in home.sent[-1][1] and home.sent[-1][0].endswith("/fail")


def test_plan_ready_tells_the_morning_job_what_to_do(home, capsys):
    _morning(home)
    assert cli.main(["live", "plan-ready"]) == 1  # a trading day without a plan: make it up
    home.broker(f"{home.next.date() + pd.offsets.Week(weekday=5)}"[:10] + " 10:00")
    assert cli.main(["live", "plan-ready"]) == 0  # a Saturday needs none
    home.download()
    _morning(home)
    assert cli.main(["live", "plan"]) == 0        # yesterday's closes, planned this morning
    assert cli.main(["live", "plan-ready"]) == 0


def test_backups_sit_next_to_the_records(home, capsys):
    cli._state().set_pause(True, "keep me")
    assert cli.main(["live", "backup"]) == 0
    copies = list((home.dir / "state" / "backups").glob("state-*.sqlite"))
    assert len(copies) == 1
    from autotrader.live.state import StateStore

    assert StateStore(copies[0]).pause_state() == (True, "keep me")


def test_the_download_follows_what_we_own_and_want(home, monkeypatch):
    """A company that is renamed or leaves the index must not lose its prices while we still hold it."""
    seen = {}

    def fake(store, decl, stamp, results, keep=(), **kw):
        seen["keep"] = set(keep)
        day = pd.Timestamp("2026-12-21")
        return update.UpdateSummary(stamp, 1, 1, day, day, True, results / "quality.md")

    monkeypatch.setattr(update, "update", fake)
    assert cli.main(["data", "update"]) == 0 and seen["keep"] == set()
    assert not config.state_path().exists()  # research on the Mac starts no live records
    st = cli._state()
    st.save_plan(Plan(home.next, "2", ["WANTED"], True, "", home.last, {}, True))
    st.save_positions("2026-12-21T10:00:00-05:00", {"OWNED": 1.0, "GONE": 0.0})
    assert cli.main(["data", "update"]) == 0 and seen["keep"] == {"WANTED", "OWNED"}


def test_the_repeated_order_drill_passes_only_on_the_real_refusal(home, capsys):
    b = home.broker("2026-12-22 10:00")
    b.prices["SPY"] = 600.0
    assert cli.main(["live", "check-duplicate"]) == 0
    assert cli._state().drills()["repeated order id"][0]
    real = b.submit

    def flaky(req: OrderRequest):
        if req.client_order_id in b.by_client:
            raise RuntimeError("connection reset")
        return real(req)

    monkey = pytest.MonkeyPatch()
    monkey.setattr(cli, "now_stamp", lambda: "later")
    b.submit = flaky
    assert cli.main(["live", "check-duplicate"]) == 1
    monkey.undo()
    ok, note, _ = cli._state().drills()["repeated order id"]
    assert not ok and "connection reset" in note


def test_a_frozen_pause_level_changes_only_with_a_reason(home, tmp_path, monkeypatch, capsys):
    from autotrader.research import alpaca_slots

    level = tmp_path / "pause_levels.json"
    level.write_text(json.dumps({"level": -0.07, "window": 63, "set_at": "20261213T211631"}), encoding="utf-8")
    monkeypatch.setattr(config, "pause_level_path", lambda: level)
    days = pd.bdate_range("2017-01-06", periods=400)
    spy = pd.Series(range(400), index=days) + 1000.0
    behind = spy - pd.Series(range(400), index=days) * 0.5
    monkeypatch.setattr(alpaca_slots, "study_curves", lambda root: (behind, spy))
    assert cli.main(["live", "pause-levels"]) == 1 and json.loads(level.read_text(encoding="utf-8"))["level"] == -0.07
    assert cli.main(["live", "pause-levels", "--reason", "measured on complete data"]) == 0
    now = json.loads(level.read_text(encoding="utf-8"))
    assert -0.07 < now["level"] < 0 and now["window"] == 63 and now["reason"] == "measured on complete data"
    assert now["earlier"] == [{"level": -0.07, "window": 63, "set_at": "20261213T211631"}]
    cli._state().record_intent(OrderRequest("S005", "buy", "c1", notional=100.0), home.last, 1)
    cli._state().record_order(Order("o1", "c1", "S005", "buy", None, 100.0, "filled", 1.0, 100.0))
    assert cli.main(["live", "pause-levels", "--reason", "changed my mind"]) == 1  # the paper run has begun


def test_the_pause_level_comes_with_the_release(tmp_path, monkeypatch):
    """The results folder on the PC is copied only once, so a corrected level would never reach it there."""
    monkeypatch.setenv("AUTOTRADER_RESULTS", str(tmp_path))
    assert config.pause_level_path() == config.REPO_ROOT / "results" / "pause_levels.json"
