"""Signals with published evidence behind them: momentum, 52-week high, low risk, reversal.

All take date x symbol frames and are causal (rolling windows look back only).
"""

from __future__ import annotations

import pandas as pd


def momentum(tri: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Return from `lookback` sessions ago to `skip` sessions ago (skips the latest month)."""
    return tri.shift(skip) / tri.shift(lookback) - 1.0


def past_return(tri: pd.DataFrame, n: int) -> pd.DataFrame:
    return tri / tri.shift(n) - 1.0


def high_52w(adj_close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Split-adjusted close divided by its highest close over the last `window` sessions."""
    return adj_close / adj_close.rolling(window, min_periods=window).max()


def volatility(tri: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    return tri.pct_change(fill_method=None).rolling(window, min_periods=window).std()


def beta(tri: pd.DataFrame, market: str, window: int = 252) -> pd.DataFrame:
    """Rolling beta of each stock's daily return on the market's daily return."""
    r = tri.pct_change(fill_method=None)
    m = r[market]
    mean_r = r.rolling(window, min_periods=window).mean()
    mean_m = m.rolling(window, min_periods=window).mean()
    mean_rm = r.mul(m, axis=0).rolling(window, min_periods=window).mean()
    cov = mean_rm - mean_r.mul(mean_m, axis=0)
    var = m.rolling(window, min_periods=window).var(ddof=0)
    return cov.div(var, axis=0)
