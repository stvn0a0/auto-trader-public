"""FeatureContext: one place that turns a panel into signals, ranks and rung scores.

The test bench and the live planner both build one of these, so they compute exactly the same
numbers. Every frame is causal; tests rebuild the context on a truncated panel and check that
nothing on or before the cut changes.
"""

from __future__ import annotations

import pandas as pd

from autotrader.data.membership import membership_mask
from autotrader.declarations import Declarations
from autotrader.panel import Panel, split_adjusted, total_return_index, tr_open
from autotrader.signals import evidence, legacy
from autotrader.universe import eligible

LEGACY_NAMES = set(legacy.COLUMNS)


def _ffill_within_life(p: Panel) -> Panel:
    started = p.close.notna().cummax()
    price = {f: getattr(p, f).ffill().where(started) for f in ("open", "high", "low", "close")}
    vol = p.volume.where(p.close.notna(), 0.0).where(started)
    return Panel(volume=vol, split=p.split, dividend=p.dividend, **price)


class FeatureContext:
    def __init__(self, panel: Panel, intervals: pd.DataFrame, decl: Declarations,
                 market: str | None = None, min_dollar_volume: float | None = None):
        self.raw = panel
        self.decl = decl
        self.market = market or decl.data.market
        self.adj = _ffill_within_life(split_adjusted(panel))
        self.tri = total_return_index(panel)
        self.tr_open = tr_open(panel)
        mask = membership_mask(intervals, panel.sessions, panel.symbols)
        self.eligible = eligible(panel, mask, decl.universe, min_dollar_volume)
        self._full: dict[str, pd.DataFrame] = {}
        self._legacy: dict[pd.Timestamp, pd.DataFrame] = {}
        self._model_scores: dict[str, pd.DataFrame] = {}

    @property
    def sessions(self) -> pd.DatetimeIndex:
        return self.raw.sessions

    # ------------------------------------------------------------ raw signal values

    def _evidence(self, name: str) -> pd.DataFrame:
        if name not in self._full:
            fn = {
                "mom_12_1": lambda: evidence.momentum(self.tri, 252, 21),
                "mom_6_1": lambda: evidence.momentum(self.tri, 126, 21),
                "high_52w": lambda: evidence.high_52w(self.adj.close, 252),
                "vol_60": lambda: evidence.volatility(self.tri, 60),
                "beta_252": lambda: evidence.beta(self.tri, self.market, 252),
                "ret_5": lambda: evidence.past_return(self.tri, 5),
                "ret_21": lambda: evidence.past_return(self.tri, 21),
            }.get(name)
            if fn is None:
                raise KeyError(f"unknown signal: {name}")
            self._full[name] = fn()
        return self._full[name]

    def _legacy_frame(self, name: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
        missing = [d for d in dates if d not in self._legacy]
        for d in missing:
            self._legacy[d] = legacy.components_at(self.adj, d)
        return pd.DataFrame({d: self._legacy[d][name] for d in dates}).T.reindex(
            index=dates, columns=self.raw.symbols)

    def signal(self, name: str, dates=None) -> pd.DataFrame:
        dates = self.sessions if dates is None else pd.DatetimeIndex(dates)
        if name in LEGACY_NAMES:
            return self._legacy_frame(name, dates)
        return self._evidence(name).reindex(dates)

    def direction(self, name: str) -> int:
        try:
            return self.decl.signal(name).direction
        except KeyError:
            return 1

    # ------------------------------------------------------------ ranks and rung scores

    def percentile_rank(self, values: pd.DataFrame) -> pd.DataFrame:
        """Rank each row among the stocks eligible that day (1.0 = highest), NaN elsewhere."""
        elig = self.eligible.reindex(index=values.index, columns=values.columns, fill_value=False)
        return values.where(elig & values.notna()).rank(axis=1, pct=True)

    _pct_rank = percentile_rank

    def rank(self, name: str, dates=None) -> pd.DataFrame:
        """Percentile rank among eligible stocks that day, 1.0 = best, direction applied."""
        return self._pct_rank(self.signal(name, dates) * self.direction(name))

    def set_model_scores(self, rung_id: str, scores: pd.DataFrame) -> None:
        self._model_scores[rung_id] = scores

    def score_frame(self, rung_id: str, dates=None) -> pd.DataFrame:
        """The rung's score for each stock and date as a percentile rank (1.0 = best)."""
        dates = self.sessions if dates is None else pd.DatetimeIndex(dates)
        rung = self.decl.rungs[rung_id]
        if rung.kind == "legacy":
            return self.rank("score_20", dates)
        if rung.kind == "equal_average":
            ranks = [self.rank(s, dates) for s in rung.signals]
            mean = sum(ranks) / len(ranks)
            return self._pct_rank(mean)
        if rung.kind == "model":
            if rung_id not in self._model_scores:
                raise KeyError("model scores for rung 3 are set by models.rung3 before use")
            return self._pct_rank(self._model_scores[rung_id].reindex(index=dates, columns=self.raw.symbols))
        raise ValueError(f"unknown rung kind: {rung.kind}")
