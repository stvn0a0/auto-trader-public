"""Rolling (walk-forward) splits: train on all earlier years (at least three), test on the next one."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_year: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_years(first_decision, last_allowed, min_train_years: int = 3) -> list[Fold]:
    first_decision, last_allowed = pd.Timestamp(first_decision), pd.Timestamp(last_allowed)
    folds = []
    for year in range(first_decision.year + min_train_years, last_allowed.year + 1):
        test_start = pd.Timestamp(year=year, month=1, day=1)
        test_end = min(pd.Timestamp(year=year, month=12, day=31), last_allowed)
        folds.append(Fold(first_decision, pd.Timestamp(year=year - 1, month=12, day=31), year, test_start, test_end))
    return folds
