"""A synthetic-only paired comparison of research portfolio sizes.

Run with: python -m autotrader.research.slot_comparison
No downloads, trades, experiment-log writes or holdout access.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from autotrader.bench import metrics
from autotrader.bench.simulator import BenchData, SimResult, simulate
from autotrader.bench.yardsticks import equal_holding
from autotrader.calendar import TradingCalendar
from autotrader.config import REPO_ROOT
from autotrader.declarations import Declarations, load_declarations
from autotrader.panel import Panel
from autotrader.signals.registry import FeatureContext

SEED = 71


def synthetic_context(decl: Declarations, seed: int = SEED) -> FeatureContext:
    """Fake weekday bars on 500 invented tickers, with a warm-up year but no holdout."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(decl.data.start, periods=660)
    if dates[-1] >= decl.lock.start:
        raise ValueError("synthetic fixture must not reach the locked period")
    symbols = [f"SIM{i:03d}" for i in range(500)]
    shape = (len(dates), len(symbols))
    # Common moves, sector-like moves and independent noise are all invented.
    common = rng.normal(0.00025, 0.009, size=(len(dates), 1))
    groups = rng.normal(0.0, 0.006, size=(len(dates), 10)).repeat(50, axis=1)
    close = 60 * np.exp((common + groups + rng.normal(0.0, 0.012, size=shape)).cumsum(axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=shape))

    def frame(values):
        return pd.DataFrame(values, index=dates, columns=symbols)

    panel = Panel(
        open=frame(open_), high=frame(np.maximum(open_, close) * 1.01), low=frame(np.minimum(open_, close) * 0.99),
        close=frame(close), volume=frame(rng.uniform(800_000, 2_000_000, size=shape)),
        split=frame(1.0), dividend=frame(0.0),
    )
    intervals = pd.DataFrame({"symbol": symbols, "start": dates[0], "end": pd.NaT})
    return FeatureContext(panel, intervals, decl)


def paired_runs(ctx: FeatureContext, decl: Declarations,
                delistings: pd.DataFrame | None = None, *,
                execution_data: BenchData | None = None) -> tuple[dict[int, SimResult], SimResult | None]:
    """Same scores and dates; explicit execution data skips the synthetic-only yardstick."""
    if ctx.sessions.max() >= decl.lock.start:
        raise ValueError("slot comparison refuses sessions in or after the locked period")
    baseline = decl.portfolio
    if baseline.slots != 25 or baseline.new_holding_fraction != 1 / 25:
        raise ValueError("this comparison requires the declared 25-slot, 1/25 baseline")
    cal = TradingCalendar(ctx.sessions)
    end = cal.previous(decl.lock.start)
    decisions = cal.week_end_sessions(decl.data.first_decision, end)
    decisions = decisions[decisions < end]
    scores = ctx.score_frame("2", decisions)
    data = execution_data if execution_data is not None else BenchData.from_context(ctx)
    if execution_data is not None and (not data.sessions.equals(ctx.sessions)
                                       or data.symbols != sorted(ctx.raw.symbols)
                                       or data.cash_per_unit is None):
        raise ValueError("split-only execution inputs do not match the research panel")
    cost = decl.costs.one_way_bps
    alternative = replace(decl, portfolio=replace(baseline, slots=50, new_holding_fraction=1 / 50))

    runs = {
        n: simulate(data, scores, decisions, settings, cost, end=end, delistings=delistings)
        for n, settings in ((25, decl), (50, alternative))
    }
    if execution_data is not None:
        if not runs[25].equity.index.equals(runs[50].equity.index):
            raise RuntimeError("the curves do not share the same evaluation dates")
        return runs, None
    eligible = ctx.eligible.reindex(decisions).fillna(False)
    yardstick = equal_holding(data, eligible, decisions, decl, cost, end=end, delistings=delistings)
    if not all(r.equity.index.equals(yardstick.equity.index) for r in runs.values()):
        raise RuntimeError("the curves do not share the same evaluation dates")
    return runs, yardstick


def _stats(result: SimResult) -> dict:
    equity = result.equity
    return {
        "net_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "annualized_net_return": metrics.cagr(equity),
        "max_drawdown": metrics.max_drawdown(equity),
        "mean_monthly_sell_turnover": float(result.monthly_turnover.mean()),
        "costs_paid": float(result.costs_paid),
    }


def _exposure(result: SimResult, slots: int) -> dict:
    targets = np.array([len(x) for x in result.targets.values()])
    held = np.array([len(x) for x in result.holdings.values()])
    position_values = result.position_values.sum(axis=1)
    cash_share = 1 - position_values / result.equity.reindex(position_values.index)
    return {
        "mean_targets_per_decision": float(targets.mean()),
        "decisions_at_target_capacity": int((targets == slots).sum()),
        "mean_daily_holdings": float(held.mean()),
        "max_daily_holdings": int(held.max()),
        "mean_daily_cash_fraction": float(cash_share.mean()),
        "skipped_trades": int(result.skipped),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED, help="seed for invented market data")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    decl = load_declarations(REPO_ROOT / "declarations.toml")
    ctx = synthetic_context(decl, args.seed)
    runs, eq = paired_runs(ctx, decl)
    window = runs[25].equity.index
    rows = {n: {**_stats(r), **_exposure(r, n)} for n, r in runs.items()}
    print(json.dumps({
        "dataset": "synthetic only; no inference about market performance",
        "seed": args.seed,
        "input_symbols": len(ctx.raw.symbols),
        "start": window[0].date().isoformat(),
        "end": window[-1].date().isoformat(),
        "weekly_decisions": len(runs[25].targets),
        "rung": "2",
        "starting_cash": decl.live.paper_equity,
        "one_way_cost_bps": decl.costs.one_way_bps,
        "minimum_buy_dollars": decl.portfolio.min_trade_dollars,
        "entry_top_fraction": decl.portfolio.enter_top_fraction,
        "retention_top_fraction": decl.portfolio.exit_outside_top_fraction,
        "portfolios_by_slot_cap": rows,
        "equal_weight_synthetic": _stats(eq),
        "spy": "not compared; no real prices were used",
        "holdout": "not accessed",
    }, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
