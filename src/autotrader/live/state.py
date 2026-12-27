"""The live loop's own records (SQLite): plans, intended orders, broker order states, checks,
runs, the pause switch, guard drills, position snapshots and daily account values.

Some of it can never be rebuilt later, so it is written down when it happens: the price at the
moment of sending, why a planned order was not sent, and which download each plan was made from.
A new kind of record gets a new table, because a running copy already has the old ones."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import pandas as pd

from autotrader.live.broker import TERMINAL, Order, OrderRequest
from autotrader.live.planner import Plan

SCHEMA = """
create table if not exists plans (plan_date text primary key, rung text, targets text, changed int, summary text,
  data_through text, ref_prices text, ready int, created text);
create table if not exists intents (client_order_id text primary key, plan_date text, symbol text, side text,
  notional real, qty real, attempt int, created text);
create table if not exists orders (client_order_id text primary key, order_id text, symbol text, side text,
  status text, filled_qty real, filled_avg_price real, updated text);
create table if not exists checks (run_id text, at text, name text, ok int, reason text);
create table if not exists runs (run_id text primary key, kind text, started text, finished text, outcome text,
  message text, code_version text);
create table if not exists pause (id int primary key, on_ int, reason text, at text);
create table if not exists drills (guard text primary key, at text, ok int, note text);
create table if not exists positions (at text primary key, qty text, fills text);
create table if not exists equity (date text primary key, equity real, cash real);
create table if not exists quotes (client_order_id text primary key, price real, traded_at text, ref real, at text);
create table if not exists skips (run_id text, plan_date text, symbol text, side text, reason text, problem int, at text);
create table if not exists inputs (plan_date text primary key, snapshot text, at text);
create table if not exists pauses (at text, on_ int, reason text);
create table if not exists companies (old text primary key, new text, note text, at text);
"""


def _now() -> str:
    return pd.Timestamp.now(tz="America/New_York").isoformat()


class StateStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._c() as c:
            c.executescript(SCHEMA)
            try:  # older files made before the fills column existed
                c.execute("alter table positions add column fills text")
            except sqlite3.OperationalError:
                pass

    @contextmanager
    def _c(self):
        """The records, for one block: all of it is saved or, after an error, none. Then the file is closed, which
        sqlite3 leaves to us. Windows does not delete or move a file that is still open."""
        with closing(sqlite3.connect(self.path)) as c, c:
            yield c

    @contextmanager
    def exclusive(self):
        """For a few lines that only one program may be in at a time; another one waits. If a program dies inside, the
        system lets the next one in. No other records can be written until the block ends."""
        with self._c() as c:
            c.execute("begin immediate")
            yield

    def backup(self, folder: Path, stamp: str, keep: int = 60) -> Path:
        """A complete copy in `folder`, keeping the newest `keep` copies."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"state-{stamp}.sqlite"
        with self._c() as c, closing(sqlite3.connect(path)) as copy:
            c.backup(copy)
        for old in sorted(folder.glob("state-*.sqlite"))[:-keep]:
            old.unlink()
        return path

    # ---------------------------------------------------------------- companies that changed their name
    def record_company(self, old: str, new: str, note: str) -> None:
        with self._c() as c:
            c.execute("insert or replace into companies values (?,?,?,?)", (old, new, note, _now()))

    def _names(self):
        """A function from any earlier ticker to the one in use now."""
        with self._c() as c:
            new = dict(c.execute("select old, new from companies").fetchall())

        def name(symbol: str) -> str:
            seen = {symbol}
            while symbol in new and new[symbol] not in seen:
                symbol = new[symbol]
                seen.add(symbol)
            return symbol
        return name

    # ---------------------------------------------------------------- plans
    def save_plan(self, p: Plan, snapshot: str | None = None) -> None:
        """snapshot: the stamp of the download the plan was made from."""
        day = str(p.plan_date.date())
        with self._c() as c:
            c.execute("insert or replace into plans values (?,?,?,?,?,?,?,?,?)",
                      (day, p.rung, json.dumps(p.targets), int(p.changed), p.summary,
                       str(p.data_through.date()), json.dumps(p.ref_prices), int(p.ready), _now()))
            if snapshot is not None:
                c.execute("insert or replace into inputs values (?,?,?)", (day, snapshot, _now()))

    def plan_snapshots(self) -> dict[str, str]:
        with self._c() as c:
            return dict(c.execute("select plan_date, snapshot from inputs order by plan_date").fetchall())

    def _plan(self, row) -> Plan:
        name = self._names()
        targets = list(dict.fromkeys(name(s) for s in json.loads(row[2])))
        return Plan(pd.Timestamp(row[0]), row[1], targets, bool(row[3]), row[4], pd.Timestamp(row[5]),
                    {name(s): v for s, v in json.loads(row[6]).items()}, bool(row[7]))

    def plan_for(self, d) -> Plan | None:
        with self._c() as c:
            row = c.execute("select * from plans where plan_date = ?", (str(pd.Timestamp(d).date()),)).fetchone()
        return self._plan(row) if row else None

    def latest_plan(self, before=None) -> Plan | None:
        """The newest ready plan, or the newest one for a day earlier than `before`."""
        limit = "9999" if before is None else str(pd.Timestamp(before).date())
        with self._c() as c:
            row = c.execute("select * from plans where ready = 1 and plan_date < ? order by plan_date desc limit 1",
                            (limit,)).fetchone()
        return self._plan(row) if row else None

    def last_priced(self, symbol: str, before) -> pd.Timestamp | None:
        """The last session on which a plan made before `before` had a price for this symbol."""
        name = self._names()
        with self._c() as c:
            for through, ref in c.execute("select data_through, ref_prices from plans where ready = 1 and plan_date < ? "
                                          "order by plan_date desc", (str(pd.Timestamp(before).date()),)):
                if symbol in {name(s) for s in json.loads(ref)}:
                    return pd.Timestamp(through)
        return None

    def latest_targets(self, before=None) -> list[str]:
        p = self.latest_plan(before)
        return p.targets if p else []

    # ---------------------------------------------------------------- orders
    def record_intent(self, req: OrderRequest, plan_date, attempt: int) -> None:
        with self._c() as c:
            c.execute("insert or ignore into intents values (?,?,?,?,?,?,?,?)",
                      (req.client_order_id, str(pd.Timestamp(plan_date).date()), req.symbol, req.side, req.notional,
                       req.qty, attempt, _now()))

    def intents_for(self, plan_date) -> list[dict]:
        with self._c() as c:
            rows = c.execute("select client_order_id, symbol, side, notional, qty, attempt from intents "
                             "where plan_date = ? order by created", (str(pd.Timestamp(plan_date).date()),)).fetchall()
        return [dict(zip(["client_order_id", "symbol", "side", "notional", "qty", "attempt"], r)) for r in rows]

    def unsettled(self, plan_date) -> list[str]:
        """Client order ids planned on or after plan_date that the broker has not given a final answer on, as far
        as we know (an order that never reached the broker is one of them)."""
        marks = ",".join("?" * len(TERMINAL))
        with self._c() as c:
            rows = c.execute("select i.client_order_id from intents i left join orders o on o.client_order_id = "
                             f"i.client_order_id where i.plan_date >= ? and (o.status is null or o.status not in ({marks})) "
                             "order by i.created", (str(pd.Timestamp(plan_date).date()), *sorted(TERMINAL))).fetchall()
        return [r[0] for r in rows]

    def order_states(self) -> dict[str, tuple[str, float, float]]:
        """Client order id -> (status, filled shares, average price), as last seen."""
        with self._c() as c:
            rows = c.execute("select client_order_id, status, filled_qty, filled_avg_price from orders").fetchall()
        return {r[0]: (r[1], float(r[2] or 0.0), float(r[3] or 0.0)) for r in rows}

    def record_order(self, o: Order) -> None:
        with self._c() as c:
            c.execute("insert or replace into orders values (?,?,?,?,?,?,?,?)",
                      (o.client_order_id, o.id, o.symbol, o.side, o.status, o.filled_qty, o.filled_avg_price, _now()))

    def orders(self) -> pd.DataFrame:
        with self._c() as c:
            return pd.read_sql("select * from orders order by updated", c)

    def order_fills(self) -> dict[str, tuple[str, str, float]]:
        """Filled quantity per broker order id, as last seen."""
        name = self._names()
        with self._c() as c:
            rows = c.execute("select order_id, symbol, side, filled_qty from orders").fetchall()
        return {r[0]: (name(r[1]), r[2], float(r[3] or 0.0)) for r in rows}

    def fills(self) -> pd.DataFrame:
        """Every order that filled, in order: date, symbol, side, qty, price, and part (how much of what was
        ordered, which for a sell is how much of the holding, went through)."""
        name = self._names()
        with self._c() as c:
            rows = c.execute("select i.plan_date, o.symbol, o.side, o.filled_qty, o.filled_avg_price, i.qty from orders o "
                             "join intents i on i.client_order_id = o.client_order_id where o.filled_qty > 0 "
                             "and o.filled_avg_price > 0 order by i.plan_date, i.created").fetchall()
        return pd.DataFrame([(pd.Timestamp(d), name(s), side, q, price, min(q / ordered, 1.0) if ordered else 1.0)
                             for d, s, side, q, price, ordered in rows],
                            columns=["date", "symbol", "side", "qty", "price", "part"])

    def record_quote(self, client_order_id: str, price: float | None, traded_at, ref: float | None) -> None:
        """The market price at the moment of sending; later it is compared with the fill and the official open."""
        with self._c() as c:
            c.execute("insert or replace into quotes values (?,?,?,?,?)",
                      (client_order_id, price, None if traded_at is None else pd.Timestamp(traded_at).isoformat(), ref,
                       _now()))

    def quotes(self) -> pd.DataFrame:
        with self._c() as c:
            return pd.read_sql("select * from quotes order by at", c).set_index("client_order_id")

    def record_skip(self, run_id: str, plan_date, symbol: str, side: str, reason: str, problem: bool) -> None:
        """problem: something went wrong, rather than a limit or a pause doing its job."""
        with self._c() as c:
            c.execute("insert into skips values (?,?,?,?,?,?,?)",
                      (run_id, str(pd.Timestamp(plan_date).date()), symbol, side, reason, int(problem), _now()))

    def skips_for(self, plan_date) -> list[dict]:
        name = self._names()
        with self._c() as c:
            rows = c.execute("select run_id, symbol, side, reason, problem from skips where plan_date = ? order by at",
                             (str(pd.Timestamp(plan_date).date()),)).fetchall()
        return [{"run_id": r[0], "symbol": name(r[1]), "side": r[2], "reason": r[3], "problem": bool(r[4])} for r in rows]

    def known_problems(self, run_id: str) -> set[tuple[str, str]]:
        """(symbol, side) of what already went wrong in the last send before this one that got through its guards."""
        name = self._names()
        with self._c() as c:
            last = c.execute("select run_id from runs where kind = 'send' and outcome in ('sent', 'incomplete') "
                             "and run_id != ? order by started desc limit 1", (run_id,)).fetchone()
            rows = c.execute("select symbol, side from skips where problem = 1 and run_id = ?", last).fetchall() if last else []
        return {(name(s), side) for s, side in rows}

    # ---------------------------------------------------------------- runs, checks, pause, drills
    def start_run(self, run_id: str, kind: str, code_version: str) -> None:
        with self._c() as c:
            c.execute("insert or replace into runs values (?,?,?,?,?,?,?)",
                      (run_id, kind, _now(), None, "running", "", code_version))

    def finish_run(self, run_id: str, outcome: str, message: str = "") -> None:
        with self._c() as c:
            c.execute("update runs set finished = ?, outcome = ?, message = ? where run_id = ?",
                      (_now(), outcome, message, run_id))

    def runs(self, limit: int = 50) -> pd.DataFrame:
        with self._c() as c:
            return pd.read_sql(f"select * from runs order by started desc limit {int(limit)}", c)

    def last_message(self, kind: str, outcome: str) -> str:
        """What the newest run that ended this way said."""
        with self._c() as c:
            row = c.execute("select message from runs where kind = ? and outcome = ? order by started desc limit 1",
                            (kind, outcome)).fetchone()
        return row[0] if row else ""

    def record_check(self, run_id: str, name: str, ok: bool, reason: str) -> None:
        with self._c() as c:
            c.execute("insert into checks values (?,?,?,?,?)", (run_id, _now(), name, int(ok), reason))

    def checks(self, run_id: str) -> list[tuple[str, bool, str]]:
        with self._c() as c:
            return [(r[0], bool(r[1]), r[2]) for r in
                    c.execute("select name, ok, reason from checks where run_id = ?", (run_id,)).fetchall()]

    def pause_state(self) -> tuple[bool, str]:
        with self._c() as c:
            row = c.execute("select on_, reason from pause where id = 1").fetchone()
        return (bool(row[0]), row[1]) if row else (False, "")

    def set_pause(self, on: bool, reason: str) -> None:
        with self._c() as c:
            c.execute("insert or replace into pause values (1, ?, ?, ?)", (int(on), reason, _now()))
            c.execute("insert into pauses values (?, ?, ?)", (_now(), int(on), reason))

    def pauses(self) -> pd.DataFrame:
        """Every time new buys were stopped or allowed again, oldest first."""
        with self._c() as c:
            return pd.read_sql("select at, on_, reason from pauses order by rowid", c)

    def last_resume(self) -> pd.Timestamp | None:
        """The day new buys were last allowed again by hand."""
        with self._c() as c:
            row = c.execute("select at from pauses where on_ = 0 order by rowid desc limit 1").fetchone()
        return pd.Timestamp(row[0]).tz_localize(None).normalize() if row else None

    def record_drill(self, guard: str, ok: bool, note: str) -> None:
        with self._c() as c:
            c.execute("insert or replace into drills values (?,?,?,?)", (guard, _now(), int(ok), note))

    def drills(self) -> dict[str, tuple[bool, str, str]]:
        with self._c() as c:
            return {r[0]: (bool(r[2]), r[3], r[1]) for r in c.execute("select * from drills").fetchall()}

    # ---------------------------------------------------------------- positions and equity
    def save_positions(self, at: str, qty: dict[str, float], fills: dict[str, float] | None = None) -> None:
        """A snapshot of the broker's holdings, and the filled quantity of every known order at that moment
        (so later fills are counted by order id, never by comparing clocks)."""
        with self._c() as c:
            c.execute("insert or replace into positions values (?,?,?)", (at, json.dumps(qty), json.dumps(fills or {})))

    def last_positions(self) -> tuple[str | None, dict[str, float], dict[str, float]]:
        name = self._names()
        with self._c() as c:
            row = c.execute("select at, qty, fills from positions order by at desc limit 1").fetchone()
        if not row:
            return None, {}, {}
        return row[0], {name(s): q for s, q in json.loads(row[1]).items()}, json.loads(row[2] or "{}")

    def record_equity(self, date, equity: float, cash: float) -> None:
        with self._c() as c:
            c.execute("insert or replace into equity values (?,?,?)", (str(pd.Timestamp(date).date()), equity, cash))

    def equity_history(self) -> pd.DataFrame:
        with self._c() as c:
            df = pd.read_sql("select * from equity order by date", c)
        if len(df):
            df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date") if len(df) else df
