"""Turn a plan into orders: sells for held names no longer targeted (using the broker's own
share count), buys of 1/25 of equity for targeted names not held."""

from __future__ import annotations

from typing import Callable

import pandas as pd

from autotrader.declarations import Declarations
from autotrader.live.broker import Account, Asset, OrderRequest, Position
from autotrader.live.planner import Plan


def client_order_id(label: str, rung: str, plan_date, symbol: str, side: str, attempt: int) -> str:
    return f"{label}-r{rung}-{pd.Timestamp(plan_date):%Y%m%d}-{symbol}-{side}-{attempt}"


def build_orders(plan: Plan, positions: list[Position], account: Account, asset: Callable[[str], Asset],
                 decl: Declarations, label: str, attempt: int | Callable[[str, str], int]):
    """attempt: a number, or a function (symbol, side) -> number (used after a crash)."""
    att = attempt if callable(attempt) else (lambda s, side: attempt)
    held = {p.symbol: p.qty for p in positions if p.qty > 0}
    targets = set(plan.targets)
    sells = [OrderRequest(s, "sell", client_order_id(label, plan.rung, plan.plan_date, s, "sell", att(s, "sell")),
                          qty=q)
             for s, q in sorted(held.items()) if s not in targets]
    buys, skipped = [], []
    amount = round(account.equity * decl.portfolio.new_holding_fraction, 2)
    for s in plan.targets:
        if s in held:
            continue
        a = asset(s)
        if not a.tradable:
            skipped.append((s, "not tradable at the broker"))
        elif not a.fractionable:
            skipped.append((s, "cannot be bought in fractions"))
        elif amount < decl.portfolio.min_trade_dollars:
            skipped.append((s, f"under the ${decl.portfolio.min_trade_dollars:.0f} minimum"))
        else:
            buys.append(OrderRequest(s, "buy", client_order_id(label, plan.rung, plan.plan_date, s, "buy", att(s, "buy")),
                                     notional=amount))
    return sells, buys, skipped
