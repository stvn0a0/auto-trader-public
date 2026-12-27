"""The live loop's records."""

import sqlite3

import pandas as pd
import pytest

from autotrader.live.broker import Order, OrderRequest
from autotrader.live.planner import Plan
from autotrader.live.state import StateStore


def _plan(day, targets, ready=True):
    return Plan(pd.Timestamp(day), "2", targets, True, "", pd.Timestamp(day) - pd.Timedelta(days=1),
                {s: 10.0 for s in targets}, ready=ready)


def _filled(st, cid, day, symbol, side, qty, price, ordered=None):
    st.record_intent(OrderRequest(symbol, side, cid, qty=ordered), day, 1)
    st.record_order(Order(f"id-{cid}", cid, symbol, side, ordered, None, "filled", qty, price))


def test_a_rerun_starts_from_the_plan_of_the_day_before(tmp_path):
    st = StateStore(tmp_path / "s.sqlite")
    st.save_plan(_plan("2026-12-24", ["A"]))
    st.save_plan(_plan("2026-12-28", ["B"]))
    st.save_plan(_plan("2026-12-29", ["C"], ready=False))
    assert st.latest_targets() == ["B"]
    assert st.latest_targets(before="2026-12-28") == ["A"]
    assert st.latest_plan(before="2026-12-24") is None


def test_every_plan_remembers_which_download_it_used(tmp_path):
    st = StateStore(tmp_path / "s.sqlite")
    st.save_plan(_plan("2026-12-24", ["A"]), snapshot="20261223T153102")
    assert st.plan_snapshots() == {"2026-12-24": "20261223T153102"}


def test_a_new_name_is_used_everywhere(tmp_path):
    st = StateStore(tmp_path / "s.sqlite")
    st.save_plan(_plan("2026-12-24", ["A", "B"]))
    st.save_positions("2026-12-24T10:10:00-05:00", {"A": 1.5, "B": 2.0})
    _filled(st, "c1", "2026-12-24", "A", "buy", 1.5, 10.0)
    st.record_company("A", "AA", "renamed")
    st.record_company("AA", "AAA", "renamed again")
    assert st.latest_plan().targets == ["AAA", "B"] and st.latest_plan().ref_prices == {"AAA": 10.0, "B": 10.0}
    assert st.last_positions()[1] == {"AAA": 1.5, "B": 2.0}
    assert st.order_fills() == {"id-c1": ("AAA", "buy", 1.5)}
    assert list(st.fills()["symbol"]) == ["AAA"]


def test_fills_know_how_much_of_the_holding_they_sold(tmp_path):
    st = StateStore(tmp_path / "s.sqlite")
    _filled(st, "c1", "2026-12-24", "A", "buy", 4.0, 10.0)
    _filled(st, "c2", "2026-12-28", "A", "sell", 1.0, 11.0, ordered=4.0)
    f = st.fills()
    assert list(f["part"]) == [1.0, 0.25] and list(f["date"]) == [pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-28")]


def test_the_history_of_pauses_is_kept(tmp_path):
    st = StateStore(tmp_path / "s.sqlite")
    assert st.last_resume() is None
    st.set_pause(True, "behind")
    st.set_pause(False, "resumed by hand")
    assert st.pause_state()[0] is False and list(st.pauses()["reason"]) == ["behind", "resumed by hand"]
    assert st.last_resume() is not None


def test_a_backup_is_a_complete_copy(tmp_path):
    st = StateStore(tmp_path / "s.sqlite")
    st.save_plan(_plan("2026-12-24", ["A"]))
    copy = st.backup(tmp_path / "backups", "20261224T101500", keep=2)
    assert StateStore(copy).latest_targets() == ["A"]
    st.backup(tmp_path / "backups", "20261225T101500", keep=2)
    st.backup(tmp_path / "backups", "20261226T101500", keep=2)
    assert [p.name for p in sorted((tmp_path / "backups").iterdir())] == ["state-20261225T101500.sqlite",
                                                                          "state-20261226T101500.sqlite"]


def test_the_records_are_closed_after_every_use(tmp_path, monkeypatch):
    """Windows does not delete or move a file that is still open, and Python closes a forgotten one whenever it likes."""
    opened, connect = [], sqlite3.connect

    class Watched(sqlite3.Connection):
        shut = False

        def close(self):
            self.shut = True
            super().close()

    def watched(*args, **kwargs):
        opened.append(connect(*args, factory=Watched, **kwargs))
        return opened[-1]

    monkeypatch.setattr(sqlite3, "connect", watched)
    st = StateStore(tmp_path / "s.sqlite")
    st.save_plan(_plan("2026-12-24", ["A"]))
    st.backup(tmp_path / "backups", "20261224T101500")
    with pytest.raises(sqlite3.OperationalError):  # also when something goes wrong halfway
        with st._c() as c:
            c.execute("delete from plans")
            c.execute("select * from no_such_table")
    assert st.latest_targets() == ["A"]  # and then nothing of it is kept
    assert len(opened) > 5 and [c for c in opened if not c.shut] == []


def test_a_database_from_the_first_releases_still_opens(tmp_path):
    path = tmp_path / "s.sqlite"
    with sqlite3.connect(path) as c:
        c.execute("create table plans (plan_date text primary key, rung text, targets text, changed int, summary text, "
                  "data_through text, ref_prices text, ready int, created text)")
        c.execute("insert into plans values ('2026-12-22','2','[]',0,'','2026-12-21','{}',1,'x')")
    st = StateStore(path)
    assert st.latest_plan().targets == [] and st.skips_for("2026-12-22") == []
