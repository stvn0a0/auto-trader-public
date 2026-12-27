"""The slot rule that turns a ranking into a portfolio. The same rule is used by every rung,
by the random portfolios, by the test bench and by the live planner."""

from __future__ import annotations

import numpy as np
import pandas as pd

from autotrader.declarations import PortfolioDecl

EPS = 1e-12


def select_targets(scores: pd.Series, prev: list[str], p: PortfolioDecl, blocked: set | None = None) -> list[str]:
    """scores: percentile rank per symbol (1.0 = best, NaN = not eligible today).

    Keep previous names that are still eligible and ranked in the top third; fill each empty slot
    with the highest-ranked name not already held, but only from the top tenth (ties by symbol);
    leave a slot in cash when nothing qualifies. Never more than `slots` names. Names in `blocked`
    (for example about to report earnings) are not bought, but a held one is kept.
    """
    s = scores.dropna()
    keep_line = 1.0 - p.exit_outside_top_fraction
    enter_line = 1.0 - p.enter_top_fraction
    kept = [x for x in prev if x in s.index and s[x] >= keep_line - EPS][: p.slots]
    room = p.slots - len(kept)
    if room <= 0:
        return kept
    cand = s[(s >= enter_line - EPS) & ~s.index.isin(kept) & ~s.index.isin(list(blocked or ()))]
    cand = cand.sort_index().sort_values(ascending=False, kind="mergesort")
    return kept + list(cand.index[:room])


def select_targets_idx(row: np.ndarray, prev: list[int], p: PortfolioDecl, blocked: list[int] | None = None) -> list[int]:
    """The same rule on integer positions (symbols sorted, so ties break by symbol)."""
    keep_line = 1.0 - p.exit_outside_top_fraction
    enter_line = 1.0 - p.enter_top_fraction
    kept = [i for i in prev if not np.isnan(row[i]) and row[i] >= keep_line - EPS][: p.slots]
    room = p.slots - len(kept)
    if room <= 0:
        return kept
    ok = ~np.isnan(row) & (row >= enter_line - EPS)
    if kept:
        ok[kept] = False
    if blocked:
        ok[blocked] = False
    cand = np.flatnonzero(ok)
    if len(cand) == 0:
        return kept
    order = np.lexsort((cand, -row[cand]))
    return kept + [int(i) for i in cand[order][:room]]
