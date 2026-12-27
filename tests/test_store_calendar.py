import pandas as pd
import pytest

from autotrader.calendar import TradingCalendar
from autotrader.data.store import SnapshotStore


def _frame(v):
    return pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "symbol": ["AAA"], "close": [v]})


def test_write_never_overwrites(tmp_path):
    store = SnapshotStore(tmp_path)
    store.write("bars", _frame(1.0), stamp="20261213T000000")
    with pytest.raises(FileExistsError):
        store.write("bars", _frame(2.0), stamp="20261213T000000")


def test_read_latest_picks_newest(tmp_path):
    store = SnapshotStore(tmp_path)
    store.write("bars", _frame(1.0), stamp="20261212T000000")
    store.write("bars", _frame(2.0), stamp="20261213T000000")
    assert store.read_latest("bars")["close"].iloc[0] == 2.0
    assert store.stamps("bars") == ["20261212T000000", "20261213T000000"]
    assert store.query("select max(close) as m from bars")["m"].iloc[0] == 2.0


def test_read_latest_missing_dataset_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        SnapshotStore(tmp_path).read_latest("nothing")


def _march_2024():
    days = pd.bdate_range("2024-03-18", "2024-04-05")
    return TradingCalendar(days.drop(pd.Timestamp("2024-03-29")))  # Good Friday closed


def test_week_end_on_good_friday_week():
    cal = _march_2024()
    ends = cal.week_end_sessions("2024-03-18", "2024-04-05")
    assert list(ends) == [pd.Timestamp("2024-03-22"), pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-05")]


def test_offset_crosses_holiday():
    cal = _march_2024()
    assert cal.next("2024-03-28") == pd.Timestamp("2024-04-01")
    assert cal.previous("2024-04-01") == pd.Timestamp("2024-03-28")
    assert cal.offset("2024-03-27", 2) == pd.Timestamp("2024-04-01")
    assert cal.offset("2024-04-01", -1) == pd.Timestamp("2024-03-28")
    assert not cal.is_session("2024-03-29")


def test_previous_of_non_session_is_last_session_before():
    cal = _march_2024()
    assert cal.previous("2024-03-30") == pd.Timestamp("2024-03-28")
    assert cal.latest_on_or_before("2024-03-29") == pd.Timestamp("2024-03-28")


def test_every_nth_session():
    cal = _march_2024()
    picked = cal.every(5, "2024-03-18", "2024-04-05")
    assert list(picked[:2]) == [pd.Timestamp("2024-03-18"), pd.Timestamp("2024-03-25")]
