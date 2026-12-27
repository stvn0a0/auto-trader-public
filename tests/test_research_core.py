import json

import numpy as np
import pandas as pd
import pytest

from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.research.explog import ExperimentLog
from autotrader.research.lock import Lock, LockAlreadyOpened, LockedPeriodError
from autotrader.research.returns import forward_open_returns


@pytest.fixture
def cal():
    return TradingCalendar(pd.bdate_range("2024-10-01", "2025-03-31"))


def test_lock_blocks_late_2024_decision(tmp_path, cal):
    lock = Lock(load_declarations().lock, tmp_path / "lock.json")
    lock.check([pd.Timestamp("2024-11-01")], 21, cal)  # window ends 2024-12-03: allowed
    with pytest.raises(LockedPeriodError):
        lock.check([pd.Timestamp("2024-12-20")], 21, cal)
    allowed = lock.allowed(cal.between("2024-11-01", "2024-12-31"), 21, cal)
    assert allowed.max() < pd.Timestamp("2024-12-02")


def test_lock_opens_once(tmp_path, cal):
    lock = Lock(load_declarations().lock, tmp_path / "lock.json")
    assert not lock.is_open()
    lock.open_once(["1", "1b", "2", "3"], stamp="20270101T000000")
    assert lock.is_open()
    lock.check([pd.Timestamp("2025-02-03")], 21, cal)
    with pytest.raises(LockAlreadyOpened):
        lock.open_once(["4a"], stamp="20270102T000000")
    assert json.loads((tmp_path / "lock.json").read_text(encoding="utf-8"))["rungs"] == ["1", "1b", "2", "3"]


def test_trial_count_counts_distinct_configs(tmp_path):
    log = ExperimentLog(tmp_path / "experiments.jsonl")
    log.record({"rung": "2", "config": {"a": 1}, "declarations_hash": "h1"}, stamp="s1")
    log.record({"rung": "2", "config": {"a": 1}, "declarations_hash": "h1"}, stamp="s2")  # a re-run, not a new trial
    log.record({"rung": "2", "config": {"a": 2}, "declarations_hash": "h1"}, stamp="s3")
    log.record({"rung": "1", "config": {}, "declarations_hash": "h2"}, stamp="s4")
    assert log.trials("2") == 2 and log.trials() == 3
    assert len(log.entries()) == 4
    assert all("code_version" in e for e in log.entries())


def test_forward_return_starts_next_open():
    idx = pd.bdate_range("2024-01-01", periods=30)
    op = pd.DataFrame({"X": np.arange(1, 31, dtype=float)}, index=idx)
    fwd = forward_open_returns(op, 5)
    d = idx[3]
    assert fwd.loc[d, "X"] == pytest.approx(op["X"].iloc[3 + 1 + 5] / op["X"].iloc[3 + 1] - 1)
    assert fwd["X"].iloc[-6:].isna().all()
