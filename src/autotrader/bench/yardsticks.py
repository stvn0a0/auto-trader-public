"""Yardsticks every result is measured against: index funds, holding every eligible stock
equally, and 1,000 random 25-stock portfolios built by the same slot rule."""

from __future__ import annotations

import numpy as np
import pandas as pd

from autotrader.bench import metrics
from autotrader.bench.simulator import TAKEOVER_REASONS, BenchData, SimResult, simulate
from autotrader.declarations import Declarations


def index_curve(tri: pd.DataFrame, symbol: str) -> pd.Series:
    return tri[symbol].dropna()


def equal_holding(data: BenchData, eligible: pd.DataFrame, decision_dates, decl: Declarations, cost_bps: float,
                  end=None, unknown_loss: float | None = None, delistings: pd.DataFrame | None = None) -> SimResult:
    """Every eligible stock at an equal weight, fully rebalanced on the same weekly timing, same costs.
    A stock that cannot be traded on the rebalance day (no bar, or more than 15% from the previous
    close) keeps its current holding until the next rebalance."""
    cost = cost_bps / 1e4
    gap_limit = decl.costs.max_gap_from_prev_close
    unknown_loss = decl.delisting.unknown_loss if unknown_loss is None else unknown_loss
    reasons = {} if delistings is None else dict(zip(delistings["symbol"], delistings["reason"]))
    T, N = data.open.shape
    t_end = T - 1 if end is None else int(data.sessions.searchsorted(pd.Timestamp(end), side="right")) - 1
    elig = eligible.reindex(columns=data.symbols, fill_value=False).astype(bool).to_numpy()
    trade_at = {}
    for k, d in enumerate(pd.DatetimeIndex(decision_dates)):
        pos = data.sessions.get_loc(pd.Timestamp(d))
        if pos + 1 <= t_end:
            trade_at[pos + 1] = k
    start = min(trade_at)
    units = np.zeros(N)
    cash = float(decl.live.paper_equity)
    equity = np.full(t_end - start + 2, np.nan)
    equity[0] = cash
    sells = np.zeros(t_end - start + 2)
    stopped: set[int] = set()
    events, costs_paid, skipped = [], 0.0, 0
    for t in range(start, t_end + 1):
        k = t - start + 1
        o = data.open[t]
        c_prev = data.close[t - 1]
        for i in np.flatnonzero(units > 0):
            if i in stopped or data.last_bar[i] >= t or data.last_bar[i] >= T - 1:
                continue
            value = units[i] * data.close[data.last_bar[i], i]
            reason = reasons.get(data.symbols[i], "unknown")
            loss = 0.0 if reason in TAKEOVER_REASONS else unknown_loss
            cash += value * (1 - loss)
            events.append((data.sessions[t], data.symbols[i], reason, loss, value))
            units[i] = 0.0
            stopped.add(i)
        if t in trade_at:
            row = elig[trade_at[t]].copy()
            if stopped:
                row[list(stopped)] = False
            has = ~np.isnan(o)
            gap_ok = np.where(np.isnan(c_prev), True, np.abs(o / np.where(has, c_prev, np.nan) - 1) <= gap_limit)
            tradable = has & gap_ok
            skipped += int(np.sum(has & ~gap_ok & ((units > 0) | row)))
            mark = np.where(has, o, c_prev)
            E = cash + float(np.nansum(units * mark))
            n = int(row.sum())
            target = np.where(row, E / max(n, 1) * (1 - cost), 0.0)
            cur = np.nan_to_num(units * mark)
            delta = np.where(tradable, target - cur, 0.0)
            fee = float(np.sum(np.abs(delta))) * cost
            cash -= float(np.sum(delta)) + fee
            costs_paid += fee
            sells[k] = float(np.sum(np.clip(-delta, 0, None)))
            new_units = np.where(tradable & (target > 0), target / np.where(has, o, 1.0), 0.0)
            units = np.where(tradable, new_units, units)
        equity[k] = cash + float(np.nansum(units * data.close[t]))
    idx = data.sessions[start - 1:t_end + 1]
    eq = pd.Series(equity, index=idx, name="equity")
    s = pd.Series(sells, index=idx)
    month = idx.to_period("M")
    return SimResult(
        equity=eq, trades=pd.DataFrame(columns=["date", "symbol", "side", "value"]),
        monthly_turnover=s.groupby(month).sum() / eq.groupby(month).mean(), skipped=skipped,
        delisting_events=pd.DataFrame(events, columns=["date", "symbol", "reason", "loss", "value"]),
        targets={}, costs_paid=costs_paid,
    )


def random_scores(eligible: pd.DataFrame, seed: int, persistence: float) -> pd.DataFrame:
    """Random rankings that change about as slowly as a momentum signal: an AR(1) per stock,
    re-ranked among the eligible stocks at each decision."""
    rng = np.random.default_rng(seed)
    K, N = eligible.shape
    z = np.empty((K, N))
    z[0] = rng.standard_normal(N)
    w = np.sqrt(1 - persistence ** 2)
    for k in range(1, K):
        z[k] = persistence * z[k - 1] + w * rng.standard_normal(N)
    frame = pd.DataFrame(z, index=eligible.index, columns=eligible.columns)
    return frame.where(eligible.astype(bool)).rank(axis=1, pct=True)


def random_portfolios(data: BenchData, eligible: pd.DataFrame, decision_dates, decl: Declarations, cost_bps: float,
                      n: int, base_seed: int, end=None) -> pd.DataFrame:
    rows = []
    for i in range(n):
        seed = base_seed + i
        scores = random_scores(eligible, seed, decl.random.persistence)
        res = simulate(data, scores, decision_dates, decl, cost_bps, end=end, record=False)
        rows.append((seed, metrics.cagr(res.equity), float(res.monthly_turnover.mean())))
    return pd.DataFrame(rows, columns=["seed", "annual_return", "mean_monthly_turnover"])
