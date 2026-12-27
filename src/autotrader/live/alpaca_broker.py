"""The Alpaca practice account behind the Broker interface (alpaca-py)."""

from __future__ import annotations

import json
import time

import pandas as pd
import requests

from autotrader.live.broker import (
    Account, AccountConfig, Asset, CalendarDay, Clock, DuplicateClientOrderId, Order, OrderRefused, OrderRequest,
    OrderUnanswered, Position, Trade,
)
from autotrader.live.secrets import Keys, assert_practice
from autotrader.net import patient

NY = "America/New_York"
SAID_NO = (400, 403, 404, 422, 429)   # Alpaca read the order and turned it down


def _f(x) -> float | None:
    return None if x is None or x == "" else float(x)


def _v(x) -> str:
    return getattr(x, "value", x)


def _words(error) -> str:
    """Alpaca's own explanation, without the code numbers around it."""
    try:
        return str(json.loads(str(error))["message"])[:200]
    except (ValueError, KeyError, TypeError):
        return f"answer {error.status_code}"


def order_from_alpaca(o) -> Order:
    return Order(id=str(o.id), client_order_id=o.client_order_id, symbol=o.symbol, side=str(_v(o.side)),
                 qty=_f(o.qty), notional=_f(o.notional), status=str(_v(o.status)),
                 filled_qty=_f(o.filled_qty) or 0.0, filled_avg_price=_f(o.filled_avg_price))


class AlpacaBroker:
    def __init__(self, keys: Keys, paper_url: str):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        assert_practice(paper_url, keys.key_id, paper_url)
        self._t = patient(TradingClient(keys.key_id, keys.secret, paper=True))
        self._t._retry_codes = [429]   # by default it also resends after a 504, when an order may have arrived
        base = str(_v(getattr(self._t, "_base_url", paper_url)))
        assert_practice(base, keys.key_id, paper_url)
        self._d = patient(StockHistoricalDataClient(keys.key_id, keys.secret))
        self._keys = keys

    def clock(self) -> Clock:
        c = self._t.get_clock()
        ts = lambda x: pd.Timestamp(x).tz_convert(NY)
        return Clock(ts(c.timestamp), bool(c.is_open), ts(c.next_open), ts(c.next_close))

    def calendar(self, start, end) -> list[CalendarDay]:
        from alpaca.trading.requests import GetCalendarRequest

        days = self._t.get_calendar(GetCalendarRequest(start=pd.Timestamp(start).date(), end=pd.Timestamp(end).date()))
        out = []
        for d in days:
            date = pd.Timestamp(d.date)
            out.append(CalendarDay(date, pd.Timestamp(d.open).tz_localize(NY) if pd.Timestamp(d.open).tzinfo is None
                                   else pd.Timestamp(d.open).tz_convert(NY),
                                   pd.Timestamp(d.close).tz_localize(NY) if pd.Timestamp(d.close).tzinfo is None
                                   else pd.Timestamp(d.close).tz_convert(NY)))
        return out

    def account(self) -> Account:
        a = self._t.get_account()
        return Account(equity=float(a.equity), cash=float(a.cash), trading_blocked=bool(a.trading_blocked),
                       status=str(_v(a.status)), buying_power=_f(a.buying_power))

    def account_config(self) -> AccountConfig:
        c = self._t.get_account_configurations()
        return AccountConfig(int(float(c.max_margin_multiplier)), bool(c.no_shorting), bool(c.suspend_trade))

    def set_account_config(self, **kw) -> AccountConfig:
        c = self._t.get_account_configurations()
        for k, v in kw.items():
            setattr(c, k, str(v) if k == "max_margin_multiplier" else v)
        self._t.set_account_configurations(c)
        return self.account_config()

    def positions(self) -> list[Position]:
        # A company that stopped trading stays in the account, without a value.
        return [Position(p.symbol, float(p.qty), _f(p.market_value) or 0.0) for p in self._t.get_all_positions()]

    def open_orders(self) -> list[Order]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        return [order_from_alpaca(o) for o in self._t.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))]

    def order_by_client_id(self, client_order_id: str) -> Order | None:
        from alpaca.common.exceptions import APIError

        try:
            return order_from_alpaca(self._t.get_order_by_client_id(client_order_id))
        except APIError as e:
            if getattr(e, "status_code", None) == 404 or "not found" in str(e).lower():
                return None
            raise

    def get_order(self, order_id: str) -> Order:
        return order_from_alpaca(self._t.get_order_by_id(order_id))

    def submit(self, req: OrderRequest) -> Order:
        from alpaca.common.exceptions import APIError
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        r = MarketOrderRequest(symbol=req.symbol, side=OrderSide(req.side), time_in_force=TimeInForce.DAY,
                               client_order_id=req.client_order_id,
                               **({"notional": round(req.notional, 2)} if req.notional is not None else {"qty": req.qty}))
        try:
            return order_from_alpaca(self._t.submit_order(r))
        except APIError as e:
            if "client_order_id" in str(e).lower() and "unique" in str(e).lower():
                raise DuplicateClientOrderId(req.client_order_id) from e
            if e.status_code in SAID_NO:
                raise OrderRefused(_words(e)) from e
            if (e.status_code or 0) < 500:
                raise
            problem = f"Alpaca answered {e.status_code}"
        except requests.exceptions.RequestException as e:
            problem = f"no answer from Alpaca ({type(e).__name__})"
        return self._look_for(req.client_order_id, problem)

    def _look_for(self, client_order_id: str, problem: str) -> Order:
        """The order may have arrived although the answer didn't, so look for it instead of sending it again."""
        from alpaca.common.exceptions import APIError

        for pause in (1, 3, 6):
            time.sleep(pause)
            try:
                found = self.order_by_client_id(client_order_id)
            except (APIError, requests.exceptions.RequestException):
                continue
            if found is not None:
                return found
        raise OrderUnanswered(problem)

    def cancel(self, order_id: str) -> None:
        self._t.cancel_order_by_id(order_id)

    def cancel_all(self) -> None:
        self._t.cancel_orders()

    def asset(self, symbol: str) -> Asset:
        from alpaca.common.exceptions import APIError

        try:
            a = self._t.get_asset(symbol)
        except APIError as e:
            if e.status_code == 404:   # a name Alpaca doesn't know, or no longer knows
                return Asset(symbol, False, False)
            raise
        return Asset(a.symbol, bool(a.tradable), bool(a.fractionable))

    def splits_between(self, symbols, start, end) -> dict[str, float]:
        from autotrader.data.alpaca_data import fetch_actions

        symbols, first, last = list(symbols), pd.Timestamp(start) + pd.Timedelta(days=1), pd.Timestamp(end)
        if not symbols or first > last:   # Alpaca answers a backwards range with an error
            return {}
        acts = fetch_actions(self._keys.key_id, self._keys.secret, symbols, first, last)
        acts = acts[acts["kind"] == "split"]
        return {s: float(g["value"].prod()) for s, g in acts.groupby("symbol")}

    def last_trade(self, symbol: str) -> Trade | None:
        from alpaca.common.exceptions import APIError
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestTradeRequest

        try:
            res = self._d.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))
        except APIError as e:
            if e.status_code in (400, 404, 422):   # not a name it has prices for
                return None
            raise
        t = res.get(symbol) if isinstance(res, dict) else None
        return Trade(float(t.price), pd.Timestamp(t.timestamp).tz_convert(NY)) if t is not None else None
