"""The pause rule: when the paper account falls further behind the index over the last 63
sessions than the backtest says is normal, stop new buys (exits still go) until `live resume` is run.

The level is set once from the backtest and frozen before the paper run starts. Both sides are
measured on price changes only, because practice accounts pay no dividends, and the backtest runs
on data that still has the companies that no longer trade.
"""

from __future__ import annotations

import pandas as pd


def rolling_excess(strategy: pd.Series, bench: pd.Series, window: int) -> pd.Series:
    b = bench.reindex(strategy.index).ffill()
    return strategy / strategy.shift(window) - b / b.shift(window)


def levels_from_backtest(strategy: pd.Series, bench: pd.Series, window: int, percentile: float) -> dict:
    ex = rolling_excess(strategy, bench, window).dropna()
    return {"level": float(ex.quantile(percentile)), "window": window, "percentile": percentile,
            "observations": int(len(ex))}


def should_pause(account: pd.Series, bench: pd.Series, level: float, window: int) -> tuple[bool, float]:
    if len(account.dropna()) <= window:
        return False, float("nan")
    value = float(rolling_excess(account, bench, window).dropna().iloc[-1])
    return value < level, value
