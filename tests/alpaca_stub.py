"""An offline stand-in for Alpaca's web service.

It sits one layer below AlpacaBroker: it answers requests.Session.request with JSON shaped like Alpaca's
documentation, so the real adapter and the real alpaca-py library run unchanged. Nothing leaves the machine.
"""

import json
import re
import uuid

import pandas as pd
import requests

NY = "America/New_York"
OPEN_STATES = ("pending_new", "accepted", "new", "partially_filled")


class Resp:
    def __init__(self, code, body):
        self.status_code, self._body = code, body
        self.text = "" if body is None else json.dumps(body)
        self.request = None

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.exceptions.HTTPError(f"{self.status_code} error")
            error.response = self
            raise error


def refusal(code, message):
    return Resp(code, {"code": code * 100000, "message": message})


class Stub:
    """refuse: symbol -> Resp for its orders. reject_later: accepted first, then rejected.
    lost: the order arrives but the answer never does. down: 500, and the order never arrives.
    unknown: names Alpaca has never heard of. dead: companies it no longer trades (still in the account).
    trade_age: symbol -> how old its last trade is. relabel: old name -> new name, applied to the account."""

    def __init__(self, now, prices, cash, sessions, positions=None, fill_after=1, early=(), refuse=None,
                 reject_later=(), lost=(), down=(), unknown=(), dead=(), whole_only=(), trade_age=None):
        self.now = pd.Timestamp(now, tz=NY)
        self.prices, self.cash, self.sessions = dict(prices), cash, sessions
        self.pos = dict(positions or {})
        self.fill_after, self.early = fill_after, {pd.Timestamp(x) for x in early}
        self.refuse, self.reject_later = dict(refuse or {}), set(reject_later)
        self.lost, self.down = set(lost), set(down)
        self.unknown, self.dead, self.whole_only = set(unknown), set(dead), set(whole_only)
        self.trade_age = dict(trade_age or {})
        self.orders, self.by_cid, self.log = {}, {}, []
        self.actions: dict[str, list] = {}
        self.config = {"fractional_trading": True, "max_margin_multiplier": "1", "no_shorting": True,
                       "suspend_trade": False, "trade_confirm_email": "all", "ptp_no_exception_entry": False}

    def install(self, monkeypatch):
        monkeypatch.setattr(requests.Session, "request", lambda session, method, url, **kw: self.request(method, url, **kw))
        return self

    # ---------------------------------------------------------------- orders
    def _order_json(self, o):
        t = self.now.isoformat()
        return {"id": o["id"], "client_order_id": o["cid"], "created_at": t, "updated_at": t, "submitted_at": t,
                "asset_id": str(uuid.uuid4()), "symbol": o["symbol"], "asset_class": "us_equity",
                "notional": o["notional"], "qty": o["qty"], "filled_qty": o["filled"], "filled_avg_price": o["avg"],
                "order_class": "", "order_type": "market", "type": "market", "side": o["side"],
                "time_in_force": o["tif"], "limit_price": None, "stop_price": None, "status": o["status"],
                "extended_hours": False, "legs": None}

    def _tick(self, o):
        """Every question asked lets a little time pass: open orders fill (or are turned down late)."""
        if o["status"] not in ("pending_new", "accepted", "new"):
            return
        o["age"] += 1
        if o["symbol"] in self.reject_later:
            o["status"] = "rejected"
        elif o["age"] >= self.fill_after:
            price = self.prices[o["symbol"]]
            qty = float(o["qty"]) if o["qty"] else round(float(o["notional"]) / price, 9)
            sign = 1 if o["side"] == "buy" else -1
            self.pos[o["symbol"]] = round(self.pos.get(o["symbol"], 0.0) + sign * qty, 9)
            if self.pos[o["symbol"]] <= 0:
                self.pos.pop(o["symbol"])
            self.cash -= sign * qty * price
            o.update(status="filled", filled=f"{qty:.9f}", avg=f"{price}")

    def _place(self, j):
        cid, s = j["client_order_id"], j["symbol"]
        if s in self.down:
            return Resp(500, {"code": 50010000, "message": "internal server error"})
        if cid in self.by_cid:
            return Resp(422, {"code": 40010001, "message": "client_order_id must be unique"})
        if s in self.refuse:
            return self.refuse[s]
        if j["side"] == "buy" and float(j["notional"]) > self.cash:
            return Resp(403, {"code": 40310000, "message": "insufficient buying power"})
        if j["side"] == "sell" and float(j["qty"]) > self.pos.get(s, 0) + 1e-9:
            return Resp(403, {"code": 40310000, "message": f"insufficient qty available for order (requested: {j['qty']}, "
                                                           f"available: {self.pos.get(s, 0)})"})
        o = dict(id=str(uuid.uuid4()), cid=cid, symbol=s, side=j["side"], tif=j["time_in_force"], status="pending_new",
                 notional=None if j.get("notional") is None else str(j["notional"]),
                 qty=None if j.get("qty") is None else str(j["qty"]), filled="0", avg=None, age=0)
        self.orders[o["id"]], self.by_cid[cid] = o, o["id"]
        if s in self.lost:
            raise requests.exceptions.ReadTimeout("no answer")
        return Resp(200, self._order_json(o))

    # ---------------------------------------------------------------- answers
    def request(self, method, url, **kw):
        path = re.sub(r"^https://[^/]+", "", url)
        self.log.append((method, path, url.split("/")[2]))
        for o in list(self.orders.values()):
            self._tick(o)
        return self.route(method, path, kw.get("params") or {}, kw.get("json") or {})

    def route(self, method, path, q, j):
        if path == "/v2/clock":
            day, now = self.now.tz_localize(None).normalize(), self.now.tz_localize(None)
            opens, closes = day + pd.Timedelta("9:30:00"), day + pd.Timedelta(hours=13 if day in self.early else 16)
            return Resp(200, {"timestamp": self.now.isoformat(), "is_open": bool(opens <= now < closes and day in self.sessions),
                              "next_open": (opens + pd.Timedelta(days=1)).tz_localize(NY).isoformat(),
                              "next_close": closes.tz_localize(NY).isoformat()})
        if path == "/v2/calendar":
            return Resp(200, [{"date": str(d.date()), "open": "09:30", "close": "13:00" if d in self.early else "16:00",
                               "session_open": "0400", "session_close": "2000", "settlement_date": str(d.date())}
                              for d in self.sessions if pd.Timestamp(q["start"]) <= d <= pd.Timestamp(q["end"])])
        if path == "/v2/account":
            equity = self.cash + sum(v * self.prices[s] for s, v in self.pos.items())
            return Resp(200, {"id": str(uuid.uuid4()), "account_number": "PA3FAKE00000", "status": "ACTIVE", "currency": "USD",
                              "cash": f"{self.cash:.2f}", "equity": f"{equity:.2f}", "buying_power": f"{self.cash:.2f}",
                              "trading_blocked": False, "transfers_blocked": False, "account_blocked": False,
                              "created_at": self.now.isoformat(), "multiplier": "1", "shorting_enabled": False,
                              "trade_suspended_by_user": False})
        if path == "/v2/account/configurations":
            if method == "PATCH":
                self.config.update(j)
            return Resp(200, self.config)
        if path == "/v2/positions":
            return Resp(200, [{"asset_id": str(uuid.uuid4()), "symbol": s, "exchange": "NASDAQ", "asset_class": "us_equity",
                               "avg_entry_price": "1", "qty": f"{v:.9f}", "side": "long", "cost_basis": "1",
                               "market_value": None if s in self.dead else f"{v * self.prices[s]:.6f}"}
                              for s, v in sorted(self.pos.items())])
        m = re.match(r"/v2/assets/(.+)", path)
        if m:
            s = m.group(1)
            if s in self.unknown or s not in self.prices:
                return Resp(404, {"code": 40410000, "message": f"asset not found for {s}"})
            alive = s not in self.dead
            return Resp(200, {"id": str(uuid.uuid4()), "class": "us_equity", "exchange": "NASDAQ", "symbol": s, "name": s,
                              "status": "active" if alive else "inactive", "tradable": alive, "marginable": True,
                              "shortable": True, "easy_to_borrow": True, "fractionable": s not in self.whole_only})
        if path == "/v2/orders" and method == "GET":
            want_open = q.get("status", "open") == "open"
            return Resp(200, [self._order_json(o) for o in self.orders.values() if (o["status"] in OPEN_STATES) == want_open])
        if path == "/v2/orders" and method == "POST":
            return self._place(j)
        if path == "/v2/orders" and method == "DELETE":
            still_open = [o for o in self.orders.values() if o["status"] in OPEN_STATES]
            for o in still_open:
                o["status"] = "canceled"
            return Resp(207, [{"id": o["id"], "status": 200} for o in still_open])
        if path == "/v2/orders:by_client_order_id":
            oid = self.by_cid.get(q["client_order_id"])
            if not oid:
                return Resp(404, {"code": 40410000, "message": f"order not found for {q['client_order_id']}"})
            return Resp(200, self._order_json(self.orders[oid]))
        m = re.match(r"/v2/orders/(.+)", path)
        if m:
            o = self.orders[m.group(1)]
            if method == "DELETE":
                o["status"] = "canceled"
                return Resp(204, None)
            return Resp(200, self._order_json(o))
        if path == "/v2/stocks/trades/latest":
            names = str(q["symbols"]).split(",")
            if any(s in self.unknown for s in names):
                return Resp(400, {"message": f"invalid symbol: {names[0]}"})
            return Resp(200, {"trades": {
                s: {"t": (self.now - pd.Timedelta(self.trade_age.get(s, "0s"))).isoformat(), "x": "V", "p": self.prices[s],
                    "s": 1, "c": ["@"], "i": 1, "z": "C"} for s in names if s in self.prices}})
        if path.startswith("/v1") and "corporate-actions" in path:
            return Resp(200, {"corporate_actions": self.actions, "next_page_token": None})
        raise AssertionError(f"unexpected {method} {path}")
