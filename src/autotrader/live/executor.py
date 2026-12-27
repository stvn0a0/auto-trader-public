"""Morning sender: the only code that places orders.

Order of events: every guard first (account settings, kill switch, a ready plan for exactly
today, the sending window, fresh data, holdings that match the records); then price checks for
every planned order (three or more failures stop the run before anything is sent); then cancel
anything left open; send sells and wait for each to finish; size buys from the cash the broker
actually reports; send buys and wait; record everything. Dry run is the default.

One stock's trouble stays that stock's trouble: a refused order, a name the broker does not know
or a holding that stopped trading is written down and the rest goes on. The outcome is "sent" when
everything went as planned (a daily limit or a pause doing its job is part of the plan) and
"incomplete" when something new went wrong.
"""

from __future__ import annotations

import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from autotrader.declarations import Declarations
from autotrader.live import guards
from autotrader.live.alerts import Heartbeat
from autotrader.live.broker import (
    TERMINAL, Broker, DuplicateClientOrderId, Order, OrderRefused, OrderRequest, OrderUnanswered, Position,
)
from autotrader.live.orders import build_orders
from autotrader.live.planner import Plan
from autotrader.live.reconcile import ReconcileResult, reconcile
from autotrader.live.state import StateStore
from autotrader.research.explog import code_version

LOCK_STALE_SECONDS = 3600
MAX_UNANSWERED = 3      # orders without an answer before the run stops: the broker, not the stock, is in trouble
SETTLE_TRIES = 6        # how often to read the holdings again when they lag behind the orders that just filled


@dataclass
class SendReport:
    outcome: str                                         # sent | incomplete | dry_run | no_session | refused | halted
    reasons: list[str] = field(default_factory=list)     # what went wrong, in plain words
    orders: list = field(default_factory=list)
    skipped: list = field(default_factory=list)          # (symbol, why) for everything planned but not traded
    summary: str = ""


def _day(stamp) -> pd.Timestamp:
    t = pd.Timestamp(stamp)
    return (t.tz_localize(None) if t.tzinfo else t).normalize()


def _wait(broker: Broker, orders: list[Order], timeout: float, poll: float, sleep) -> list[Order]:
    waited = 0.0
    current = list(orders)
    while any(not o.terminal for o in current) and waited < timeout:
        sleep(poll)
        waited += poll
        current = [o if o.terminal else broker.get_order(o.id) for o in current]
    return current


def _refresh_orders(broker: Broker, store: StateStore, since) -> None:
    """Bring every unfinished order planned since `since` up to date from the broker, including one that
    reached the broker just before a crash, so its fills are counted."""
    for cid in store.unsettled(since):
        o = broker.order_by_client_id(cid)
        if o is not None:
            store.record_order(o)


def _attempts(store: StateStore, plan_date):
    """Attempt number per (symbol, side): reuse an id that never reached the broker; otherwise
    move to the next attempt."""
    latest = {(it["symbol"], it["side"]): it for it in store.intents_for(plan_date)}
    reached = store.order_states()

    def attempt(symbol: str, side: str) -> int:
        it = latest.get((symbol, side))
        if it is None:
            return 1
        return it["attempt"] + 1 if it["client_order_id"] in reached else it["attempt"]
    return attempt


def _fills_since_snapshot(store: StateStore, fills_at: dict[str, float]) -> list[tuple[str, str, float]]:
    out = []
    for oid, (sym, side, filled) in store.order_fills().items():
        delta = filled - float(fills_at.get(oid, 0.0))
        if delta > 1e-12:
            out.append((sym, side, delta))
    return out


def _read_holdings(broker: Broker, store: StateStore, since) -> tuple[list[Position], dict[str, float]]:
    """The holdings, and the filled quantity of every order at that same moment: read again if an order
    filled in between."""
    for _ in range(5):
        _refresh_orders(broker, store, since)
        fills = store.order_fills()
        positions = broker.positions()
        _refresh_orders(broker, store, since)
        if store.order_fills() == fills:
            break
    return positions, {oid: filled for oid, (_, _, filled) in fills.items()}


def _save_holdings(broker: Broker, store: StateStore, positions: list[Position], fills: dict[str, float]) -> None:
    store.save_positions(broker.clock().timestamp.isoformat(), {p.symbol: p.qty for p in positions}, fills)


def accept_holdings(broker: Broker, store: StateStore, reason: str) -> None:
    """Re-baseline the records on what the broker holds, after the owner has checked an unexplained
    difference (for example a cash merger)."""
    now = broker.clock().timestamp
    run_id = f"accept-{now:%Y%m%dT%H%M%S}"
    store.start_run(run_id, "accept_holdings", code_version())
    at, _, _ = store.last_positions()
    _save_holdings(broker, store, *_read_holdings(broker, store, _day(at or now) - pd.Timedelta(days=1)))
    store.finish_run(run_id, "accepted", reason)


def _take_lock(store: StateStore, path: Path, owner: str) -> bool:
    """False when another send holds the lock. Looking and writing are one step: of two sends that look at the same
    moment, both would find it free, or both would find it old."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with store.exclusive():
        if path.exists() and time.time() - path.stat().st_mtime < LOCK_STALE_SECONDS:
            return False
        path.write_text(owner, encoding="utf-8")
        return True


def _release_lock(store: StateStore, path: Path, owner: str) -> None:
    """Remove the lock if it is still ours: once it is old, another send may have taken it over."""
    with store.exclusive():
        if path.exists() and path.read_text(encoding="utf-8") == owner:
            path.unlink()


def run_send(broker: Broker, store: StateStore, decl: Declarations, kill_path: Path, heartbeat: Heartbeat,
             label: str, dry_run: bool = True, sleep=time.sleep, run_id: str | None = None,
             lock_path: Path | None = None) -> SendReport:
    lock_path = Path(lock_path) if lock_path else Path(kill_path).expanduser().parent / "send.lock"
    kind = "dry_run" if dry_run else "send"
    run_id = run_id or f"{kind}-{pd.Timestamp.now(tz='America/New_York'):%Y%m%dT%H%M%S}"
    run = _Run(broker, store, decl, Path(kill_path), heartbeat, label, dry_run, sleep, run_id)
    store.start_run(run_id, kind, code_version())
    owner = f"{run_id} pid {os.getpid()} {uuid.uuid4().hex}"
    if not dry_run and not _take_lock(store, lock_path, owner):
        run.rep.reasons.append(f"another send is running (lock file {lock_path}); "
                               "delete it only if no send is running")
        return run.finish("refused")
    try:
        return run.go()
    except BaseException as e:  # only the kind of error leaves the PC: its text can hold private details
        store.finish_run(run_id, "crashed", type(e).__name__)
        if not dry_run:
            heartbeat.fail("morning send", f"crashed ({type(e).__name__}); the log on the PC has the details")
        raise
    finally:
        if not dry_run:
            _release_lock(store, lock_path, owner)


class _Run:
    """One pass of the sender."""

    def __init__(self, broker, store, decl, kill_path, heartbeat, label, dry_run, sleep, run_id):
        self.broker, self.store, self.decl, self.live = broker, store, decl, decl.live
        self.kill_path, self.heartbeat, self.label = kill_path, heartbeat, label
        self.dry_run, self.sleep, self.run_id = dry_run, sleep, run_id
        self.rep = SendReport("refused")
        self.notes: list[str] = []        # worth telling, nothing wrong
        self.normal: Counter = Counter()  # planned orders that a limit or a pause held back, by reason
        self.lasting: list[str] = []      # trouble that was already reported after the last send
        self.known = store.known_problems(run_id)
        self.ref: dict[str, float] = {}
        self.splits: dict[str, float] | None = None
        self.traded, self.count, self.unanswered = 0.0, 0, 0
        self.sent: list[Order] = []

    # ---------------------------------------------------------------- what happened, for the records and the phone
    def check(self, name: str, g: guards.GuardResult) -> bool:
        """A guard for the whole run."""
        self.store.record_check(self.run_id, name, g.ok, g.reason)
        if not g.ok:
            self.rep.reasons.append(g.reason)
        return g.ok

    def skip(self, symbol: str, side: str, why: str, normal: str | None = None) -> None:
        """A planned order that did not go through. normal: a short label when nothing is wrong."""
        self.rep.skipped.append((symbol, why))
        if not self.dry_run:
            self.store.record_skip(self.run_id, self.today, symbol, side, why, problem=normal is None)
        if normal is not None:
            self.normal[normal] += 1
            return
        text = f"{side} {symbol}: {why.removeprefix(f'{symbol}: ')}"
        (self.lasting if (symbol, side) in self.known else self.rep.reasons).append(text)

    def finish(self, outcome: str) -> SendReport:
        """A problem is an alarm once: a monitor that stays on "down" could not report the next one."""
        self.rep.outcome = outcome
        text = "; ".join([*self.rep.reasons, *([self.rep.summary] if self.rep.summary else []), *self.notes,
                          *(["still: " + "; ".join(self.lasting)] if self.lasting else [])])
        self.store.finish_run(self.run_id, outcome, text)
        if self.dry_run:  # only the real job may report to its monitor
            return self.rep
        ping = self.heartbeat.fail if outcome in ("refused", "halted", "incomplete") else self.heartbeat.ok
        ping("morning send", f"{outcome}: {text}" if text else outcome)
        return self.rep

    def summarise(self, plan: Plan, positions: list[Position]) -> str:
        have = {p.symbol for p in positions if p.qty > 0}
        states = self.store.order_states()
        done = Counter(o.side for o in self.sent if states[o.client_order_id][0] == "filled")
        parts = [f"holding {len(have & set(plan.targets))} of {len(plan.targets)} chosen stocks" if plan.targets
                 else "no stocks chosen yet"]
        parts += [f"{word} {done[side]}" for side, word in (("sell", "sold"), ("buy", "bought")) if done[side]]
        return "; ".join(parts + [f"{n} {label}" for label, n in self.normal.items()])

    # ---------------------------------------------------------------- the steps
    def go(self) -> SendReport:
        broker, store = self.broker, self.store
        clock = broker.clock()
        today = self.today = _day(clock.timestamp)
        days = broker.calendar(today - pd.Timedelta(days=12), today)
        day = self.day = next((d for d in days if d.date.normalize() == today), None)
        if day is None:  # a weekend or market holiday: nothing to do, and nothing wrong
            self.rep.reasons.append(f"no trading session on {today.date()}")
            return self.finish("no_session")
        before = [d.date for d in days if d.date.normalize() < today]
        plan = store.plan_for(today)
        ok = all([
            self.check("account settings", guards.account_settings(broker.account_config())),
            self.check("kill switch", guards.kill_switch(self.kill_path)),
            self.check("plan ready", guards.plan_ready(plan, today)),
            self.check("sending window", guards.market_window(clock, day, self.live)),
        ])
        if not (ok and self.check("data fresh", guards.data_fresh(plan.data_through, before[-1] if before else today))
                and self.holdings_match()):
            return self.finish("refused")
        plan = store.plan_for(today)  # read again: a holding may just have been recognised under a new name

        sells, buys = self.planned_orders(plan)
        if not self.prices_make_sense(plan, sells, buys):
            return self.finish("halted")
        if self.dry_run:
            self.rep.orders = sells + buys
            return self.finish("dry_run")

        for o in broker.open_orders():
            broker.cancel(o.id)
        if any(not o.terminal for o in _wait(broker, broker.open_orders(), 30, self.live.poll_seconds, self.sleep)):
            self.rep.reasons.append("could not cancel orders that were still open")
            return self.finish("halted")
        self.count_earlier_orders()
        if not (self.send_sells(sells) and self.send_buys(buys)):
            return self.finish("halted")

        self.report_unfinished()
        positions = self.record_holdings()
        account = broker.account()
        store.record_equity(today, account.equity, account.cash)
        self.rep.summary = self.summarise(plan, positions)
        return self.finish("incomplete" if self.rep.reasons else "sent")

    def compare(self, positions: list[Position]) -> ReconcileResult:
        at, snap, fills_at = self.store.last_positions()
        if self.splits is None:
            names = sorted(set(snap) | {p.symbol for p in positions})
            self.splits = self.broker.splits_between(names, _day(at), self.today)
        return reconcile({p.symbol: p.qty for p in positions}, snap, _fills_since_snapshot(self.store, fills_at),
                         self.splits, {p.symbol: (p.market_value / p.qty if p.qty else 0.0) for p in positions},
                         self.live.reconcile_tolerance_dollars)

    def holdings_match(self) -> bool:
        at, _, _ = self.store.last_positions()
        since = self.today if at is None else min(_day(at) - pd.Timedelta(days=1), self.today)
        positions, fills = _read_holdings(self.broker, self.store, since)
        if at is None:  # the first run: what the account holds now is where the records start
            if not self.dry_run:
                _save_holdings(self.broker, self.store, positions, fills)
            return True
        rec = self.compare(positions)
        for old, new in rec.renamed.items():
            self.store.record_company(old, new, "the same share count appeared at the broker under this name")
            self.notes.append(f"{old} is now called {new}")
        return self.check("holdings match records", guards.GuardResult(rec.ok, "holdings match the records" if rec.ok else (
            "; ".join(rec.unexplained) + ". Nothing was traded. Look at the practice account; if what it holds is right, "
            "run `autotrader live accept-holdings`")))

    def planned_orders(self, plan: Plan) -> tuple[list[OrderRequest], list[OrderRequest]]:
        broker = self.broker
        sells, buys, unbuyable = build_orders(plan, broker.positions(), broker.account(), broker.asset, self.decl,
                                              self.label, _attempts(self.store, self.today))
        for symbol, why in unbuyable:
            self.skip(symbol, "buy", why)
        for r in [r for r in sells if not broker.asset(r.symbol).tradable]:
            self.skip(r.symbol, "sell", "no longer trades, so it stays in the practice account", normal="no longer trading")
            sells.remove(r)
        paused, why = self.store.pause_state()
        if paused:
            for r in buys:
                self.skip(r.symbol, "buy", f"paused: {why}", normal="waiting while new buys are paused")
            buys = []
        return sells, buys

    def prices_make_sense(self, plan: Plan, sells: list[OrderRequest], buys: list[OrderRequest]) -> bool:
        """Take out every order whose price looks wrong. False when so many do that the data must be bad."""
        # yesterday's close, adjusted for any split that took effect since (a split is not a price move)
        symbols = [r.symbol for r in sells + buys]
        since_plan = self.broker.splits_between(symbols, plan.data_through, self.today) if symbols else {}
        self.ref = {s: v / since_plan.get(s, 1.0) for s, v in plan.ref_prices.items()}
        wrong = 0
        for bucket in (sells, buys):
            for r in list(bucket):
                trade = self.broker.last_trade(r.symbol)
                g = guards.traded_today(r.symbol, trade, self.today)
                if g.ok:
                    g = guards.price_check(r.symbol, trade.price if trade else None, self.ref.get(r.symbol),
                                           self.decl.costs.max_gap_from_prev_close)
                    wrong += not g.ok
                self.store.record_check(self.run_id, f"price {r.symbol}", g.ok, g.reason)
                if not g.ok:
                    self.skip(r.symbol, r.side, g.reason)
                    bucket.remove(r)
        if wrong >= self.live.gap_halt_count:
            self.rep.reasons.insert(0, f"{wrong} orders failed the price check at once; that points to bad data")
            return False
        return True

    def count_earlier_orders(self) -> None:
        """What an earlier run today already used up of the daily limits. A refused order used no money."""
        states = self.store.order_states()
        for it in self.store.intents_for(self.today):
            self.count += 1
            status, filled, price = states.get(it["client_order_id"], (None, 0.0, 0.0))
            if status in TERMINAL:
                self.traded += filled * price
            elif status is not None:
                self.traded += it["notional"] or (it["qty"] or 0.0) * self.ref.get(it["symbol"], 0.0)

    def submit(self, req: OrderRequest) -> bool:
        """Send one order. False when the whole run has to stop."""
        if not self.check("kill switch", guards.kill_switch(self.kill_path)):
            return False
        broker, store = self.broker, self.store
        try:
            trade = broker.last_trade(req.symbol)
        except Exception:  # no answer is no price
            trade = None
        g = guards.traded_today(req.symbol, trade, self.today)
        if g.ok:
            g = guards.price_check(req.symbol, trade.price if trade else None, self.ref.get(req.symbol),
                                   self.decl.costs.max_gap_from_prev_close)
        store.record_check(self.run_id, f"price {req.symbol}", g.ok, g.reason)
        if not g.ok:  # minutes can have passed since the prices were checked for all orders at once
            self.skip(req.symbol, req.side, g.reason)
            return True
        # The last question before the order: waiting for sells or for a slow answer can take until after the close.
        if not self.check("sending window", guards.market_window(broker.clock(), self.day, self.live)):
            return False
        store.record_intent(req, self.today, int(req.client_order_id.rsplit("-", 1)[1]))
        store.record_quote(req.client_order_id, trade.price, trade.at, self.ref.get(req.symbol))
        self.count += 1
        dollars = req.notional or (req.qty or 0.0) * trade.price
        try:
            try:
                order = broker.submit(req)
            except DuplicateClientOrderId:
                order = broker.order_by_client_id(req.client_order_id)
                if order is None:
                    raise OrderUnanswered("the broker says this order exists but cannot show it")
        except OrderRefused as e:
            self.skip(req.symbol, req.side, f"refused: {e}")
            return True
        except OrderUnanswered as e:  # it may still turn up, so its money counts as spent
            self.traded += dollars
            self.unanswered += 1
            self.skip(req.symbol, req.side, str(e))
            if self.unanswered >= MAX_UNANSWERED:
                self.rep.reasons.insert(0, f"{self.unanswered} orders got no answer from the broker")
                return False
            return True
        store.record_order(order)
        self.sent.append(order)
        self.rep.orders.append(req)
        self.traded += dollars
        return True

    def wait_for(self, side: str) -> None:
        for o in _wait(self.broker, [o for o in self.sent if o.side == side], self.live.fill_timeout_seconds,
                       self.live.poll_seconds, self.sleep):
            self.store.record_order(o)

    def send_sells(self, sells: list[OrderRequest]) -> bool:
        positions = self.broker.positions()
        for r in sells:
            g = guards.held(r.symbol, positions)
            self.store.record_check(self.run_id, f"held {r.symbol}", g.ok, g.reason)
            if not g.ok:  # an order from an earlier run filled in the meantime
                self.skip(r.symbol, "sell", g.reason, normal="already sold")
            elif not self.submit(r):
                return False
        self.wait_for("sell")
        return True

    def send_buys(self, buys: list[OrderRequest]) -> bool:
        account = self.broker.account()
        spendable = account.cash if account.buying_power is None else min(account.cash, account.buying_power)
        budget = spendable * (1 - self.live.cash_buffer)
        have = {p.symbol for p in self.broker.positions() if p.qty > 0}
        for r in buys:
            if r.symbol in have:  # an order from an earlier run filled in the meantime
                continue
            notional = round(min(r.notional or 0.0, budget), 2)
            if notional < self.decl.portfolio.min_trade_dollars:
                self.skip(r.symbol, "buy", "not enough settled cash after the sells", normal="waiting for cash")
                continue
            g = guards.size_limits(notional, account.equity, self.traded, self.count, self.live)
            self.store.record_check(self.run_id, f"size {r.symbol}", g.ok, g.reason)
            if not g.ok:
                self.skip(r.symbol, "buy", g.reason, normal="waiting for tomorrow (daily limit)" if g.waits else None)
                continue
            used = self.traded
            if not self.submit(OrderRequest(r.symbol, "buy", r.client_order_id, notional=notional)):
                return False
            budget -= self.traded - used
        self.wait_for("buy")
        return True

    def report_unfinished(self) -> None:
        """The last word on every order sent: an accepted order can still be turned down, or fill only in part."""
        _refresh_orders(self.broker, self.store, self.today)
        states = self.store.order_states()
        for o in self.sent:
            status, filled, _ = states[o.client_order_id]
            if status == "filled":
                continue
            part = "only part of it filled; " if filled > 0 else ""
            self.skip(o.symbol, o.side, f"{part}the order ended as {status}" if status in TERMINAL else
                      f"{part}still {status} after {self.live.fill_timeout_seconds / 60:.0f} minutes")

    def record_holdings(self) -> list[Position]:
        """Save what the account holds, once it agrees with the orders that just filled. If it never does, the
        old record stays, so tomorrow's check stops the run for a person to look at."""
        for i in range(SETTLE_TRIES):
            positions, fills = _read_holdings(self.broker, self.store, self.today)
            rec = self.compare(positions)
            if rec.ok:
                _save_holdings(self.broker, self.store, positions, fills)
                return positions
            if i < SETTLE_TRIES - 1:
                self.sleep(self.live.poll_seconds)
        self.rep.reasons.append("the holdings do not match the orders that just filled: " + "; ".join(rec.unexplained))
        return positions
