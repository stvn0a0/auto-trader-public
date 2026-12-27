"""What the trading loop needs from a broker. The real one is Alpaca's practice account
(alpaca_broker.py); tests use FakeBroker (fake_broker.py). The broker is the record of truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

TERMINAL = {"filled", "canceled", "expired", "rejected", "done_for_day", "replaced"}


class DuplicateClientOrderId(RuntimeError):
    pass


class OrderRefused(RuntimeError):
    """The broker said no to this one order (not enough cash, a name it does not know). The others can still go."""


class OrderUnanswered(RuntimeError):
    """No clear answer, and no trace of the order: it may still turn up, so it is never sent a second time."""


@dataclass(frozen=True)
class Clock:
    timestamp: pd.Timestamp   # New York time
    is_open: bool
    next_open: pd.Timestamp
    next_close: pd.Timestamp


@dataclass(frozen=True)
class CalendarDay:
    date: pd.Timestamp
    open: pd.Timestamp        # New York time
    close: pd.Timestamp       # New York time (1 pm on early-close days)


@dataclass(frozen=True)
class Trade:
    price: float
    at: pd.Timestamp          # New York time


@dataclass
class Account:
    equity: float
    cash: float
    trading_blocked: bool = False
    status: str = "ACTIVE"
    buying_power: float | None = None


@dataclass
class AccountConfig:
    max_margin_multiplier: int
    no_shorting: bool
    suspend_trade: bool


@dataclass
class Position:
    symbol: str
    qty: float
    market_value: float


@dataclass
class Asset:
    symbol: str
    tradable: bool
    fractionable: bool


@dataclass
class OrderRequest:
    symbol: str
    side: str                 # "buy" | "sell"
    client_order_id: str
    notional: float | None = None
    qty: float | None = None


@dataclass
class Order:
    id: str
    client_order_id: str
    symbol: str
    side: str
    qty: float | None
    notional: float | None
    status: str
    filled_qty: float
    filled_avg_price: float | None

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL


class Broker(Protocol):
    def clock(self) -> Clock: ...
    def calendar(self, start, end) -> list[CalendarDay]: ...
    def account(self) -> Account: ...
    def account_config(self) -> AccountConfig: ...
    def set_account_config(self, **kw) -> AccountConfig: ...
    def positions(self) -> list[Position]: ...
    def open_orders(self) -> list[Order]: ...
    def order_by_client_id(self, client_order_id: str) -> Order | None: ...
    def get_order(self, order_id: str) -> Order: ...
    def submit(self, req: OrderRequest) -> Order: ...
    def cancel(self, order_id: str) -> None: ...
    def cancel_all(self) -> None: ...
    def asset(self, symbol: str) -> Asset: ...
    def last_trade(self, symbol: str) -> Trade | None: ...
    def splits_between(self, symbols, start, end) -> dict[str, float]:
        """Product of split ratios per symbol with ex-date after start and on or before end."""
        ...
