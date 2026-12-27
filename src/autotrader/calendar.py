"""The one trading calendar used by both the test bench and the live loop.

In the bench the sessions come from the market series' own trading days; in the live loop
they come from the broker's calendar. Either way, code asks this object, never a weekday rule.
"""

from __future__ import annotations

import pandas as pd


def _ts(d) -> pd.Timestamp:
    return pd.Timestamp(d).normalize()


class TradingCalendar:
    def __init__(self, sessions):
        idx = pd.DatetimeIndex(pd.to_datetime(sessions)).normalize().unique().sort_values()
        self.sessions = idx

    def __len__(self) -> int:
        return len(self.sessions)

    def is_session(self, d) -> bool:
        return _ts(d) in self.sessions

    def _pos(self, d) -> int:
        return self.sessions.get_loc(_ts(d))

    def latest_on_or_before(self, d) -> pd.Timestamp:
        i = self.sessions.searchsorted(_ts(d), side="right") - 1
        if i < 0:
            raise KeyError(f"no session on or before {d}")
        return self.sessions[i]

    def previous(self, d) -> pd.Timestamp:
        i = self.sessions.searchsorted(_ts(d), side="left") - 1
        if i < 0:
            raise KeyError(f"no session before {d}")
        return self.sessions[i]

    def next(self, d) -> pd.Timestamp:
        i = self.sessions.searchsorted(_ts(d), side="right")
        if i >= len(self.sessions):
            raise KeyError(f"no session after {d}")
        return self.sessions[i]

    def offset(self, d, n: int) -> pd.Timestamp:
        """The session n sessions after (n > 0) or before (n < 0) the session d."""
        i = self._pos(d) + n
        if i < 0 or i >= len(self.sessions):
            raise KeyError(f"offset {n} from {d} leaves the calendar")
        return self.sessions[i]

    def between(self, a, b) -> pd.DatetimeIndex:
        s = self.sessions
        return s[(s >= _ts(a)) & (s <= _ts(b))]

    def week_end_sessions(self, a, b) -> pd.DatetimeIndex:
        """The last session of each ISO week between a and b."""
        s = self.between(a, b)
        if len(s) == 0:
            return s
        iso = s.isocalendar()
        key = iso["year"].astype(int) * 100 + iso["week"].astype(int)
        last = pd.Series(s, index=s).groupby(key.values).max()
        return pd.DatetimeIndex(last.values).sort_values()

    def every(self, n: int, a, b) -> pd.DatetimeIndex:
        return self.between(a, b)[::n]
