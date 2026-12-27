"""Plain performance numbers for an equity curve."""

from __future__ import annotations

import numpy as np
import pandas as pd


def years(equity: pd.Series) -> float:
    return max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)


def cagr(equity: pd.Series) -> float:
    eq = equity.dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return float("nan")
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years(eq)) - 1)


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change(fill_method=None).dropna()


def ann_vol(equity: pd.Series) -> float:
    return float(daily_returns(equity).std() * np.sqrt(252))


def sharpe(equity: pd.Series) -> float:
    r = daily_returns(equity)
    return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else float("nan")


def max_drawdown(equity: pd.Series) -> float:
    eq = equity.dropna()
    return float((eq / eq.cummax() - 1).min())


def rebase(series: pd.Series, index) -> pd.Series:
    s = series.reindex(index).ffill()
    return s / s.dropna().iloc[0]


def excess_cagr(equity: pd.Series, benchmark: pd.Series) -> float:
    """CAGR of the strategy minus CAGR of the benchmark over the same dates."""
    b = rebase(benchmark, equity.index)
    return cagr(equity) - cagr(b)


def summary(equity: pd.Series) -> dict:
    return {"cagr": cagr(equity), "ann_vol": ann_vol(equity), "sharpe": sharpe(equity),
            "max_drawdown": max_drawdown(equity), "start": str(equity.index[0].date()),
            "end": str(equity.index[-1].date())}
