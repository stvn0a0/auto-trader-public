"""The test bench's portfolio simulator.

Decisions are made on the close of each decision date (the last session of each week) and
traded at the next session's open, sells first, then buys of 1/25 of equity each. A trade whose
price is more than 15% from the previous close is skipped and retried every session until it
goes through, exactly as the live loop does. Legacy inputs use embedded total returns. The
offline SIP comparison uses split-only fills and explicit ex-date cash. A held stock whose prices stop for good leaves at its last price
if delistings.csv records a takeover or a ticker change; otherwise it counts as a loss of `unknown_loss`. Knowing
that prices never resume uses the whole data set; it is used only to value a position that can
no longer be traded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.bench.portfolio import select_targets_idx
from autotrader.config import REPO_ROOT
from autotrader.declarations import Declarations

# Reasons that end a holding at its last price. Anything else counts as a loss.
TAKEOVER_REASONS = {"cash_takeover", "stock_takeover", "ticker_change", "takeover", "merger"}


@dataclass
class BenchData:
    sessions: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray    # T x N, NaN when there is no bar
    close: np.ndarray   # T x N, same units as open, carried across halts
    last_bar: np.ndarray  # N, index of the last session with a bar (-1 if none)
    # Only the offline SIP comparison opts into split-only units and explicit
    # ex-date entitlements. Legacy TRI inputs have dividends embedded already.
    cash_per_unit: np.ndarray | None = None

    @classmethod
    def from_frames(cls, tr_open: pd.DataFrame, tri: pd.DataFrame) -> "BenchData":
        symbols = sorted(tr_open.columns)
        o = tr_open[symbols].to_numpy(dtype=float)
        c = tri.reindex(index=tr_open.index, columns=symbols).to_numpy(dtype=float)
        has = ~np.isnan(o)
        last = np.where(has.any(axis=0), len(o) - 1 - np.argmax(has[::-1], axis=0), -1)
        return cls(pd.DatetimeIndex(tr_open.index), symbols, o, c, last)

    @classmethod
    def from_context(cls, ctx) -> "BenchData":
        return cls.from_frames(ctx.tr_open, ctx.tri)


@dataclass
class SimResult:
    equity: pd.Series
    trades: pd.DataFrame
    monthly_turnover: pd.Series
    skipped: int
    delisting_events: pd.DataFrame
    targets: dict
    costs_paid: float
    holdings: dict = field(default_factory=dict)
    position_values: pd.DataFrame | None = None
    dividend_reinvested: float = 0.0
    dividend_to_cash: float = 0.0


def load_delistings(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else REPO_ROOT / "delistings.csv"
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "last_date", "reason", "source"])
    return pd.read_csv(path, comment="#", parse_dates=["last_date"])


def simulate(data: BenchData, scores: pd.DataFrame, decision_dates, decl: Declarations, cost_bps: float,
             unknown_loss: float | None = None, delistings: pd.DataFrame | None = None,
             end=None, record: bool = True, blocked: dict | None = None) -> SimResult:
    p = decl.portfolio
    cost = cost_bps / 1e4
    gap_limit = decl.costs.max_gap_from_prev_close
    unknown_loss = decl.delisting.unknown_loss if unknown_loss is None else unknown_loss
    reasons = {} if delistings is None else dict(zip(delistings["symbol"], delistings["reason"]))
    T, N = data.open.shape
    t_end = T - 1 if end is None else int(data.sessions.searchsorted(pd.Timestamp(end), side="right")) - 1
    final_index = T - 1

    score_mat = scores.reindex(columns=data.symbols).to_numpy(dtype=float)
    trade_at: dict[int, int] = {}
    for k, d in enumerate(pd.DatetimeIndex(decision_dates)):
        pos = data.sessions.get_loc(pd.Timestamp(d))
        if pos + 1 <= t_end:
            trade_at[pos + 1] = k
    if not trade_at:
        raise ValueError("no decision falls inside the simulated period")
    start = min(trade_at)

    units = np.zeros(N)
    cash = float(decl.live.paper_equity)
    targets: list[int] = []
    pending_sell: set[int] = set()
    pending_buy: list[int] = []
    skipped = 0
    costs_paid = 0.0
    reinvested = to_cash = 0.0
    stopped: set[int] = set()
    equity = np.full(t_end - start + 1, np.nan)
    sells_value = np.zeros(t_end - start + 1)
    trades, events, holdings, targets_log = [], [], {}, {}
    pos_vals = np.zeros((t_end - start + 1, N)) if record else None
    dec_dates = pd.DatetimeIndex(decision_dates)

    for t in range(start, t_end + 1):
        k = t - start
        o = data.open[t]
        c_prev = data.close[t - 1] if t > 0 else np.full(N, np.nan)

        # a held stock whose prices have stopped for good
        for i in np.flatnonzero(units > 0):
            if i in stopped or data.last_bar[i] >= t or data.last_bar[i] >= final_index:
                continue
            last_value = units[i] * data.close[data.last_bar[i], i]
            reason = reasons.get(data.symbols[i], "unknown")
            loss = 0.0 if reason in TAKEOVER_REASONS else unknown_loss
            cash += last_value * (1 - loss)
            events.append((data.sessions[t], data.symbols[i], reason, loss, last_value))
            units[i] = 0.0
            stopped.add(i)
            targets = [x for x in targets if x != i]
            pending_sell.discard(i)

        # Capture entitlement BEFORE opening trades. A seller keeps it; a new
        # buyer gets none. It is part of opening NAV, not opening buying power.
        owed = units * data.cash_per_unit[t] if data.cash_per_unit is not None else None

        if t in trade_at:
            row = score_mat[trade_at[t]].copy()
            if stopped:
                row[list(stopped)] = np.nan
            blk = (blocked or {}).get(dec_dates[trade_at[t]], ())
            sym_pos = {s: j for j, s in enumerate(data.symbols)} if blk else {}
            targets = select_targets_idx(row, targets, p, [sym_pos[s] for s in blk if s in sym_pos])
            targets_log[dec_dates[trade_at[t]]] = [data.symbols[i] for i in targets]
            tset = set(targets)
            pending_sell = {i for i in np.flatnonzero(units > 0) if i not in tset}
            pending_buy = [i for i in targets if units[i] == 0]

        def gap_ok(i: int) -> bool:
            prev = c_prev[i]
            return np.isnan(prev) or abs(o[i] / prev - 1.0) <= gap_limit

        for i in sorted(pending_sell):
            if units[i] == 0:
                pending_sell.discard(i)
                continue
            if np.isnan(o[i]):
                continue
            if not gap_ok(i):
                skipped += 1
                continue
            gross = units[i] * o[i]
            cash += gross * (1 - cost)
            costs_paid += gross * cost
            sells_value[k] += gross
            trades.append((data.sessions[t], data.symbols[i], "sell", gross))
            units[i] = 0.0
            pending_sell.discard(i)

        if pending_buy:
            mark = np.where(np.isnan(o), c_prev, o)
            equity_open = cash + float(np.nansum(units * mark))
            if owed is not None:
                equity_open += float(owed.sum())
            still = []
            for i in pending_buy:
                if np.isnan(o[i]):
                    still.append(i)
                    continue
                if not gap_ok(i):
                    skipped += 1
                    still.append(i)
                    continue
                amount = min(p.new_holding_fraction * equity_open, cash)
                if amount < p.min_trade_dollars:
                    still.append(i)
                    continue
                units[i] = amount / (o[i] * (1 + cost))
                cash -= amount
                costs_paid += amount - amount / (1 + cost)
                trades.append((data.sessions[t], data.symbols[i], "buy", amount))
            pending_buy = still

        # Ex-date total-return convention, not a payable-date cash ledger.
        # Trades are all-in or full exits; only retained positions get a DRIP.
        # The opening orders above cannot see these closing prices or spend owed.
        if owed is not None:
            for i in np.flatnonzero(owed):
                credit = float(owed[i])
                if units[i] > 0:
                    units[i] += credit / data.close[t, i]
                    reinvested += credit
                else:
                    cash += credit
                    to_cash += credit

        values = units * data.close[t]
        equity[k] = cash + float(np.nansum(values))
        if record:
            pos_vals[k] = np.nan_to_num(values)
            order = [i for i in targets if units[i] > 0] + [i for i in np.flatnonzero(units > 0) if i not in targets]
            holdings[data.sessions[t]] = [data.symbols[i] for i in order]

    idx = trade_idx = data.sessions[start:t_end + 1]
    # the curve starts at the decision before the first trade, with the starting equity
    eq = pd.concat([pd.Series([float(decl.live.paper_equity)], index=data.sessions[start - 1:start]),
                    pd.Series(equity, index=idx)]).rename("equity")
    sells = pd.Series(np.append(0.0, sells_value), index=eq.index)
    idx = eq.index
    month = idx.to_period("M")
    turnover = sells.groupby(month).sum() / eq.groupby(month).mean()
    return SimResult(
        equity=eq,
        trades=pd.DataFrame(trades, columns=["date", "symbol", "side", "value"]),
        monthly_turnover=turnover,
        skipped=skipped,
        delisting_events=pd.DataFrame(events, columns=["date", "symbol", "reason", "loss", "value"]),
        targets=targets_log,
        costs_paid=costs_paid,
        dividend_reinvested=reinvested, dividend_to_cash=to_cash,
        holdings=holdings,
        position_values=(pd.DataFrame(pos_vals, index=trade_idx, columns=data.symbols) if record else None),
    )
