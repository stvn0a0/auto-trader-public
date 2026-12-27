"""An in-memory broker for tests: fills, partial fills, delays, rejections and duplicate ids."""

from __future__ import annotations

import itertools

import pandas as pd

from autotrader.live.broker import (
    Account, AccountConfig, Asset, CalendarDay, Clock, DuplicateClientOrderId, Order, OrderRefused, OrderRequest,
    Position, Trade,
)

NY = "America/New_York"


class FakeBroker:
    def __init__(self, prices: dict[str, float], cash: float, positions: dict[str, float] | None = None,
                 now: str = "2026-12-14 10:00", sessions=None, early_close: set | None = None,
                 partial_fill_symbols: set | None = None, delay_fills: bool = False,
                 not_fractionable: set | None = None, config: AccountConfig | None = None,
                 splits: dict | None = None, refuse: dict | None = None, dead: set | None = None):
        """refuse: symbol -> the broker's words. dead: companies that no longer trade (they stay in the account)."""
        self.prices = dict(prices)
        self.cash = float(cash)
        self.qty: dict[str, float] = dict(positions or {})
        self.now = pd.Timestamp(now, tz=NY)
        self.sessions = pd.DatetimeIndex(sessions) if sessions is not None else pd.bdate_range("2026-01-01", "2027-12-31")
        self.early_close = {pd.Timestamp(d) for d in (early_close or set())}
        self.partial = set(partial_fill_symbols or set())
        self.delay = delay_fills
        self.not_fractionable = set(not_fractionable or set())
        self.config = config or AccountConfig(max_margin_multiplier=1, no_shorting=True, suspend_trade=False)
        self.splits = {k: [(pd.Timestamp(d), float(r)) for d, r in v] for k, v in (splits or {}).items()}
        self.orders: dict[str, Order] = {}
        self.by_client: dict[str, str] = {}
        self.submitted: list[OrderRequest] = []
        self.refuse = dict(refuse or {})
        self.dead = set(dead or set())
        self.trade_times: dict[str, pd.Timestamp] = {}
        self._ids = itertools.count(1)

    # ---------------------------------------------------------------- time
    def _day(self, d) -> CalendarDay:
        d = pd.Timestamp(d).normalize()
        close_h = 13 if d in self.early_close else 16
        return CalendarDay(d, pd.Timestamp(d.date(), tz=NY) + pd.Timedelta(hours=9, minutes=30),
                           pd.Timestamp(d.date(), tz=NY) + pd.Timedelta(hours=close_h))

    def clock(self) -> Clock:
        today = self.now.tz_localize(None).normalize()
        is_session = today in self.sessions
        day = self._day(today) if is_session else None
        is_open = bool(is_session and day.open <= self.now < day.close)
        nxt = self.sessions[self.sessions > today][0]
        return Clock(self.now, is_open, self._day(nxt).open, (day or self._day(nxt)).close)

    def calendar(self, start, end) -> list[CalendarDay]:
        return [self._day(d) for d in self.sessions if pd.Timestamp(start) <= d <= pd.Timestamp(end)]

    # ---------------------------------------------------------------- account
    def account(self) -> Account:
        equity = self.cash + sum(p.market_value for p in self.positions())
        return Account(equity=equity, cash=self.cash, trading_blocked=self.config.suspend_trade, buying_power=self.cash)

    def account_config(self) -> AccountConfig:
        return AccountConfig(**self.config.__dict__)

    def set_account_config(self, **kw) -> AccountConfig:
        for k, v in kw.items():
            setattr(self.config, k, v)
        return self.account_config()

    def positions(self) -> list[Position]:
        return [Position(s, q, 0.0 if s in self.dead else q * self.prices.get(s, 0.0))
                for s, q in sorted(self.qty.items()) if q > 1e-12]

    def asset(self, symbol: str) -> Asset:
        return Asset(symbol, symbol in self.prices and symbol not in self.dead, symbol not in self.not_fractionable)

    def last_trade(self, symbol: str) -> Trade | None:
        price = self.prices.get(symbol)
        return None if price is None else Trade(price, self.trade_times.get(symbol, self.now))

    def splits_between(self, symbols, start, end) -> dict[str, float]:
        out = {}
        for s in symbols:
            ratio = 1.0
            for d, r in self.splits.get(s, []):
                if pd.Timestamp(start) < d <= pd.Timestamp(end):
                    ratio *= r
            if ratio != 1.0:
                out[s] = ratio
        return out

    # ---------------------------------------------------------------- orders
    def open_orders(self) -> list[Order]:
        return [o for o in self.orders.values() if not o.terminal]

    def order_by_client_id(self, client_order_id: str) -> Order | None:
        oid = self.by_client.get(client_order_id)
        return self.orders[oid] if oid else None

    def get_order(self, order_id: str) -> Order:
        return self.orders[order_id]

    def submit(self, req: OrderRequest) -> Order:
        if req.client_order_id in self.by_client:
            raise DuplicateClientOrderId(req.client_order_id)
        if self.config.suspend_trade:
            raise RuntimeError("account is suspended from trading")
        if req.symbol in self.refuse:
            raise OrderRefused(self.refuse[req.symbol])
        self.submitted.append(req)
        oid = f"o{next(self._ids)}"
        o = Order(oid, req.client_order_id, req.symbol, req.side, req.qty, req.notional, "new", 0.0, None)
        self.orders[oid] = o
        self.by_client[req.client_order_id] = oid
        price = self.prices.get(req.symbol)
        if price is None:
            o.status = "rejected"
        elif req.side == "buy" and (req.notional or 0) > self.cash + 1e-9:
            o.status = "rejected"
        elif req.side == "sell" and (req.qty or 0) > self.qty.get(req.symbol, 0.0) + 1e-9:
            o.status = "rejected"
        elif not self.delay:
            self._fill(o)
        return o

    def _fill(self, o: Order) -> None:
        price = self.prices[o.symbol]
        qty = (o.notional / price) if o.side == "buy" else o.qty
        frac = 0.5 if o.symbol in self.partial else 1.0
        q = qty * frac
        if o.side == "buy":
            self.cash -= q * price
            self.qty[o.symbol] = self.qty.get(o.symbol, 0.0) + q
        else:
            self.cash += q * price
            self.qty[o.symbol] = self.qty.get(o.symbol, 0.0) - q
            if self.qty[o.symbol] <= 1e-12:
                self.qty.pop(o.symbol)
        o.filled_qty, o.filled_avg_price = q, price
        o.status = "filled" if frac == 1.0 else "partially_filled"

    def advance(self, seconds: float = 0) -> None:
        """Let time pass: delayed orders fill."""
        self.now = self.now + pd.Timedelta(seconds=seconds)
        for o in list(self.orders.values()):
            if o.status == "new":
                self._fill(o)

    def end_of_day(self) -> None:
        for o in self.orders.values():
            if not o.terminal:
                o.status = "canceled"

    def cancel(self, order_id: str) -> None:
        o = self.orders[order_id]
        if not o.terminal:
            o.status = "canceled"

    def cancel_all(self) -> None:
        for o in self.orders.values():
            if not o.terminal:
                o.status = "canceled"
