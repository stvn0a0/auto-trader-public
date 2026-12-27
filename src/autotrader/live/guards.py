"""Safety guards. Each returns ok plus a plain-language reason, and every result is recorded."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from autotrader.declarations import LiveDecl
from autotrader.live.broker import AccountConfig, CalendarDay, Clock, Position


@dataclass
class GuardResult:
    ok: bool
    reason: str
    waits: bool = False   # not a fault: a daily limit is used up, and tomorrow has a new one


def account_settings(cfg: AccountConfig) -> GuardResult:
    if cfg.suspend_trade:
        return GuardResult(False, "the account is suspended from trading (the broker-side stop is on)")
    if cfg.max_margin_multiplier != 1:
        return GuardResult(False, f"borrowing is on (margin multiplier {cfg.max_margin_multiplier}); it must be 1")
    if not cfg.no_shorting:
        return GuardResult(False, "short selling is allowed on the account; it must be off")
    return GuardResult(True, "no borrowing, no short selling")


def kill_switch(path: Path) -> GuardResult:
    p = Path(path).expanduser()
    return GuardResult(False, f"kill switch file is present: {p}") if p.exists() else GuardResult(True, f"no kill switch at {p}")


def plan_ready(plan, today: pd.Timestamp) -> GuardResult:
    if plan is None:
        return GuardResult(False, f"no plan exists for {today.date()}")
    if not plan.ready:
        return GuardResult(False, f"the plan for {today.date()} did not pass its checks")
    if pd.Timestamp(plan.plan_date).normalize() != today:
        return GuardResult(False, f"the plan is for {plan.plan_date.date()}, not {today.date()}")
    return GuardResult(True, f"plan for {today.date()} is ready")


def market_window(clock: Clock, day: CalendarDay | None, live: LiveDecl) -> GuardResult:
    if day is None or not clock.is_open:
        return GuardResult(False, "outside the sending window: the market is not open")
    h, m = (int(x) for x in live.send_window_start.split(":"))
    start = day.open.normalize() + pd.Timedelta(hours=h, minutes=m)
    end = day.close - pd.Timedelta(minutes=live.send_latest_minutes_before_close)
    if not (start <= clock.timestamp <= end):
        return GuardResult(False, f"outside the sending window ({start:%H:%M} to {end:%H:%M} New York time; "
                                  f"now {clock.timestamp:%H:%M})")
    return GuardResult(True, f"inside the sending window ({start:%H:%M} to {end:%H:%M})")


def data_fresh(data_through: pd.Timestamp, last_completed: pd.Timestamp) -> GuardResult:
    if pd.Timestamp(data_through).normalize() != pd.Timestamp(last_completed).normalize():
        return GuardResult(False, f"stale data: the plan used closes of {pd.Timestamp(data_through).date()}, "
                                  f"but the most recent completed session is {pd.Timestamp(last_completed).date()}")
    return GuardResult(True, f"data runs through {pd.Timestamp(data_through).date()}")


def price_check(symbol: str, last: float | None, ref: float | None, limit: float) -> GuardResult:
    if last is None or ref is None or ref <= 0:
        return GuardResult(False, f"{symbol}: no fresh price to check against yesterday's close")
    move = last / ref - 1
    if abs(move) > limit:
        return GuardResult(False, f"{symbol}: price {last:.2f} is {move:+.0%} from yesterday's close {ref:.2f}")
    return GuardResult(True, f"{symbol}: price within {limit:.0%} of yesterday's close")


def traded_today(symbol: str, trade, today: pd.Timestamp) -> GuardResult:
    """The last trade of a quiet stock can be yesterday's, and then it says nothing about today's price."""
    if trade is None or trade.at.tz_localize(None).normalize() == today:
        return GuardResult(True, f"{symbol}: its last trade is from today")
    return GuardResult(False, f"{symbol}: no trade seen today yet (the last one is from {trade.at.date()})")


def held(symbol: str, positions: list[Position]) -> GuardResult:
    if any(p.symbol == symbol and p.qty > 0 for p in positions):
        return GuardResult(True, f"{symbol} is held")
    return GuardResult(False, f"{symbol} is not held at the broker; never sell what is not held")


def size_limits(notional: float, equity: float, traded_today: float, orders_today: int, live: LiveDecl) -> GuardResult:
    if notional > live.max_order_fraction * equity + 1e-6:
        return GuardResult(False, f"order of ${notional:,.2f} is above {live.max_order_fraction:.0%} of equity")
    if traded_today + notional > live.max_daily_fraction * equity + 1e-6:
        return GuardResult(False, f"would trade more than {live.max_daily_fraction:.0%} of equity today", waits=True)
    if orders_today + 1 > live.max_orders_per_day:
        return GuardResult(False, f"more than {live.max_orders_per_day} orders today", waits=True)
    return GuardResult(True, "within size limits")
