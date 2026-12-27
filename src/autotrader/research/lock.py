"""The lock: decisions dated in 2025 and 2026 stay unscored until it is opened, once.

A decision is "in the lock" when its forward window (next session's open plus the horizon)
reaches the lock's first day, so labels stop one horizon before the lock.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from autotrader.calendar import TradingCalendar
from autotrader.declarations import LockDecl


class LockedPeriodError(RuntimeError):
    pass


class LockAlreadyOpened(RuntimeError):
    pass


class Lock:
    def __init__(self, decl: LockDecl, state_file: Path):
        self.decl = decl
        self.state_file = Path(state_file)

    def is_open(self) -> bool:
        return self.state_file.exists()

    def state(self) -> dict | None:
        return json.loads(self.state_file.read_text(encoding="utf-8")) if self.is_open() else None

    def _window_end(self, d: pd.Timestamp, horizon: int, cal: TradingCalendar) -> pd.Timestamp:
        try:
            return cal.offset(cal.latest_on_or_before(d), 1 + horizon)
        except KeyError:
            return pd.Timestamp.max.normalize()

    def reaches_lock(self, d, horizon: int, cal: TradingCalendar) -> bool:
        return self._window_end(pd.Timestamp(d), horizon, cal) >= self.decl.start

    def before(self, dates, horizon: int, cal: TradingCalendar) -> pd.DatetimeIndex:
        """The dates whose whole forward window ends before the lock's first day, whether the lock is open or not."""
        dates = pd.DatetimeIndex(dates)
        return dates[[not self.reaches_lock(d, horizon, cal) for d in dates]]

    def allowed(self, dates, horizon: int, cal: TradingCalendar) -> pd.DatetimeIndex:
        """The dates that may be scored now (all of them once the lock is open)."""
        return pd.DatetimeIndex(dates) if self.is_open() else self.before(dates, horizon, cal)

    def check(self, dates, horizon: int, cal: TradingCalendar) -> None:
        if self.is_open():
            return
        bad = [d for d in pd.DatetimeIndex(dates) if self.reaches_lock(d, horizon, cal)]
        if bad:
            raise LockedPeriodError(
                f"{len(bad)} decision(s) reach the locked period starting {self.decl.start.date()} "
                f"(first: {bad[0].date()}); the lock is opened once, for rungs 1 to 3 together")

    def open_once(self, rungs: list[str], stamp: str) -> None:
        if self.is_open():
            raise LockAlreadyOpened(f"the lock was already opened: {self.state()}")
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({"opened_at": stamp, "rungs": list(rungs)}, indent=2), encoding="utf-8")
