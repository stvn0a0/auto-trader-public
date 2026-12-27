"""Command line: `autotrader <group> <command>`. Run `autotrader -h` for the list."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

import pandas as pd

from autotrader import config
from autotrader.data.store import SnapshotStore
from autotrader.declarations import load_declarations

COMMANDS: dict[tuple[str, str], callable] = {}
SAID_NO = 3  # exit code: decided against it and already told the monitor why, so no second alarm and no new try


def command(group: str, name: str):
    def wrap(fn):
        COMMANDS[(group, name)] = fn
        return fn
    return wrap


def _windows_console() -> bool:
    import ctypes
    import msvcrt

    mode = ctypes.c_uint32()
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))


def at_a_terminal() -> bool:
    """A person is typing. On Windows, empty input (`< NUL`) also claims to be a terminal."""
    return sys.stdin.isatty() and (os.name != "nt" or _windows_console())


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%dT%H%M%S")


def store() -> SnapshotStore:
    return SnapshotStore(config.data_dir())


# ------------------------------------------------------------------ data

@command("data", "update")
def data_update(args) -> int:
    from autotrader.data import update

    keep: set[str] = set()
    if config.state_path().exists():  # the live loop runs here: keep prices for all it wants or owns
        live = _state()
        keep = set(live.latest_targets()) | {s for s, qty in live.last_positions()[1].items() if qty > 0}
    summary = update.update(store(), load_declarations(), now_stamp(), config.results_dir(), keep=sorted(keep))
    if summary.saved:
        print(f"snapshot {summary.stamp}: {summary.symbols_with_prices}/{summary.symbols_requested} symbols with "
              f"prices, {summary.first_date.date()} to {summary.last_date.date()}")
    else:
        print("nothing was saved; any earlier snapshot stays in use")
    print(f"quality: {'OK' if summary.quality_ok else 'ERRORS'} -> {summary.report_path}")
    for error in summary.errors:
        print(f"  error: {error}")
    return 0 if summary.quality_ok else 1


@command("data", "check")
def data_check(args) -> int:
    from autotrader.data import quality, update

    decl = load_declarations()
    panel, intervals, cal = update.load(store())
    rep = quality.quality_report(panel, intervals, cal.sessions, market=decl.data.market)
    print(rep.to_markdown())
    return 0 if rep.ok else 1


DEAD_TICKERS = ["SIVB", "TWTR", "ATVI", "FRC", "XLNX", "CELG", "CERN", "DISCA", "ABMD", "CTXS"]


@command("data", "alpaca-check")
def data_alpaca_check(args) -> int:
    """Hands-on check of Alpaca's free daily history: whole-market bars? how far back? dead companies?"""
    from autotrader.data import alpaca_data
    from autotrader.live.secrets import load_keys

    k = load_keys(args.account)
    client = alpaca_data.data_client(k.key_id, k.secret)
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    out = {}
    for feed in ("sip", "iex"):
        try:
            spy = alpaca_data.fetch_bars(client, ["SPY"], "2015-01-01", end, feed=feed)
            out[feed] = (len(spy), str(spy["date"].min().date()) if len(spy) else None,
                         float(spy["volume"].median()) if len(spy) else None)
        except Exception as e:
            out[feed] = f"refused: {e}"
    print(f"SPY daily bars by feed (rows, first date, median volume): {out}")
    dead = alpaca_data.fetch_bars(client, DEAD_TICKERS, "2015-01-01", end, feed="sip" if isinstance(out.get("sip"), tuple) else "iex")
    found = sorted(set(dead["symbol"]))
    print(f"dead companies with history: {len(found)} of {len(DEAD_TICKERS)} ({', '.join(found) or 'none'})")
    print("Full-market (sip) history with real volume and dead companies -> use Alpaca for the free-data stage; "
          "otherwise keep yfinance and consider paid data that includes dead companies.")
    return 0


# ------------------------------------------------------------------ news

@command("news", "log")
def news_log(args) -> int:
    """Save the news since the last snapshot (raw, timestamped); label it if labelling is switched on."""
    from autotrader.live.secrets import load_keys
    from autotrader.news import labeller
    from autotrader.news.store import fetch_alpaca_news

    st = store()
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(hours=26)
    if st.stamps("news"):
        last = st.read_latest("news")
        if len(last):
            start = pd.Timestamp(last["created_at"].max())
    k = load_keys(args.account)
    df = fetch_alpaca_news(k.key_id, k.secret, start, end)
    stamp = now_stamp()
    st.write("news", df, stamp)
    print(f"news: {len(df)} items saved ({start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC)")
    if labeller.enabled() and len(df):
        import json as _json

        lab = labeller.Labeller()
        rows = [lab.label({"id": r.id, "headline": r.headline, "summary": r.summary,
                           "symbols": _json.loads(r.symbols)}) for r in df.itertuples()]
        st.write("news_labels", pd.DataFrame(rows), stamp)
        print(f"labels: {len(rows)} written with {labeller.MODEL} ({labeller.INSTRUCTIONS_VERSION})")
    return 0


# ------------------------------------------------------------------ scoreboard

@command("scoreboard", "build")
def scoreboard_build(args) -> int:
    from autotrader.live.book import closing_values, holdings
    from autotrader.research.context import load_context
    from autotrader.scoreboard.build import build_site

    decl = load_declarations()
    bench, account, held = {}, None, None
    try:
        ctx, _ = load_context(store(), decl)
        book = _state().fills(), decl.live.paper_equity, ctx.raw.close, ctx.raw.split
        account, held = closing_values(*book), holdings(*book)
        # price changes only next to the paper account, which gets no dividends; total return for the backtest
        source = ctx.adj.close if len(account) >= 2 else ctx.tri
        bench = {b: source[b].dropna() for b in decl.data.benchmarks if b in source}
    except FileNotFoundError:
        pass
    path = build_site(_state(), config.verdicts_dir(), config.site_dir(), bench, account=account, held=held)
    print(f"scoreboard -> {path}")
    return 0


# ------------------------------------------------------------------ research

@command("research", "report-cards")
def research_report_cards(args) -> int:
    from autotrader.research.context import load_context, lock_for
    from autotrader.research.report_card import write_report_cards

    decl = load_declarations()
    ctx, cal = load_context(store(), decl)
    names = [s.name for s in decl.signals]
    path = write_report_cards(ctx, lock_for(decl), cal, config.results_dir(), names,
                              start=decl.data.first_decision, end=decl.lock.start)
    print(f"report cards -> {path}")
    return 0


@command("research", "rung")
def research_rung(args) -> int:
    from autotrader.research.context import load_context, lock_for, log
    from autotrader.research.run import run_rung

    decl = load_declarations()
    if args.id not in decl.rungs and args.id not in ("4a", "4b"):
        print(f"unknown rung {args.id}; declared: {', '.join(decl.rungs)}, 4a, 4b", file=sys.stderr)
        return 2
    ctx, cal = load_context(store(), decl)
    kwargs = {}
    if args.id == "3":
        from autotrader.models.rung3 import rung3_scores

        stamp = now_stamp()
        scores, info = rung3_scores(ctx, cal, decl, lock_for(decl), log(), stamp)
        out = config.results_dir() / "rungs"
        out.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(out / "3_scores.parquet")
        print(f"rung 3 settings chosen on inner validation years: {info['chosen']['selected_by_year']}")
        kwargs = {"scores": scores, "start": info["first_test_day"], "config": info["chosen"]}
    elif args.id in ("4a", "4b"):
        from autotrader.events.run import run_events_rung

        return run_events_rung(args.id, ctx, cal, decl, now_stamp())
    rep = run_rung(ctx, cal, args.id, decl, lock_for(decl), log(), now_stamp(), args.randoms,
                   config.results_dir(), config.REPO_ROOT / "docs" / "RESULTS.md", **kwargs)
    v = rep.verdict
    print(f"rung {args.id}: {v.outcome}{' (provisional)' if v.provisional else ''} - {'; '.join(v.reasons)}")
    print(f"report -> {rep.paths['md']}")
    return 0


@command("research", "ladder")
def research_ladder(args) -> int:
    from autotrader.research.context import load_context, lock_for, log
    from autotrader.research.run import run_ladder

    decl = load_declarations()
    path = config.results_dir() / "rungs" / "3_scores.parquet"
    if not path.exists():
        print("run `autotrader research rung --id 3` first", file=sys.stderr)
        return 1
    scores = pd.read_parquet(path)
    ctx, cal = load_context(store(), decl)
    res = run_ladder(ctx, cal, decl, lock_for(decl), log(), now_stamp(), config.results_dir(),
                     config.REPO_ROOT / "docs" / "RESULTS.md", scores, start=scores.index.min())
    print(f"ladder 3 vs 2: {res.outcome} - {res.text}")
    return 0


# ------------------------------------------------------------------ live (paper only)

def _broker(label: str):
    from autotrader.live.alpaca_broker import AlpacaBroker
    from autotrader.live.secrets import load_keys

    return AlpacaBroker(load_keys(label), load_declarations().live.paper_base_url)


def _state():
    from autotrader.live.state import StateStore

    return StateStore(config.state_path())


@command("live", "plan")
def live_plan(args) -> int:
    import json

    from autotrader.data import quality, update
    from autotrader.live.alerts import Heartbeat
    from autotrader.live.jobs import evening
    from autotrader.signals.registry import FeatureContext

    decl = load_declarations()
    panel, intervals, cal = update.load(store())
    ctx = FeatureContext(panel, intervals, decl)
    rep = quality.quality_report(panel, intervals, cal.sessions, market=decl.data.market)
    level_file = config.pause_level_path()
    level = json.loads(level_file.read_text(encoding="utf-8")) if level_file.exists() else None
    stamp = update.snapshot_id(store())
    report = config.results_dir() / "data" / "quality.json"  # written by `data update`
    download = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    notices = download.get("notices", []) if download.get("stamp") == stamp else []
    live = _state()
    plan = evening(ctx, live, decl, _broker(args.account), args.id or "2", Heartbeat.from_env("evening"),
                   config.results_dir(), level, ctx.adj.close[decl.data.market], quality=rep,
                   snapshot=stamp, notices=notices, will_retry=args.will_retry)
    if plan is None:
        print(f"no plan: {live.runs(1).iloc[0]['message']}")
        return SAID_NO
    print(plan.summary)
    return 0


@command("live", "plan-ready")
def live_plan_ready(args) -> int:
    """If today is a trading day, is there a plan for it? The morning job asks, and makes up for a missed evening."""
    b = _broker(args.account)
    today = b.clock().timestamp.tz_localize(None).normalize()
    if today not in [d.date.normalize() for d in b.calendar(today, today)]:
        print(f"{today.date()} is not a trading day")
        return 0
    plan = _state().plan_for(today)
    ready = plan is not None and plan.ready
    print(f"the plan for {today.date()} is {'ready' if ready else 'missing'}")
    return 0 if ready else 1


@command("live", "backup")
def live_backup(args) -> int:
    print(f"records copied to {_state().backup(config.backups_dir(), now_stamp())}")
    return 0


@command("live", "send")
def live_send(args) -> int:
    from autotrader.live.alerts import Heartbeat
    from autotrader.live.executor import run_send

    rep = run_send(_broker(args.account), _state(), load_declarations(), config.kill_switch_path(),
                   Heartbeat.from_env("morning"), label=args.account, dry_run=not args.send)
    print(f"{rep.outcome}{' (dry run: nothing was sent)' if rep.outcome == 'dry_run' else ''}"
          f"{': ' + rep.summary if rep.summary else ''}")
    for r in rep.reasons:
        print(f"  reason: {r}")
    for o in rep.orders:
        print(f"  {o.side} {o.symbol} {'$%.2f' % o.notional if o.notional else '%g shares' % o.qty}")
    for sym, why in rep.skipped:
        print(f"  skipped {sym}: {why}")
    return 0 if rep.outcome in ("sent", "incomplete", "dry_run", "no_session") else SAID_NO


@command("live", "stop")
def live_stop(args) -> int:
    path = config.kill_switch_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"stopped {now_stamp()} {args.reason}\n", encoding="utf-8")
    print(f"kill switch file written: {path}")
    steps = {"trading suspended on the account": lambda: _broker(args.account).set_account_config(suspend_trade=True),
             "all open orders cancelled": lambda: _broker(args.account).cancel_all()}
    code = 0
    for what, do in steps.items():  # each on its own: half a stop is better than none
        try:
            do()
            print(f"broker: {what}")
        except Exception as e:
            print(f"broker: NOT {what} ({e}); do it on Alpaca's website if needed")
            code = 1
    return code


@command("live", "unstop")
def live_unstop(args) -> int:
    path = config.kill_switch_path()
    if path.exists():
        path.unlink()
    _broker(args.account).set_account_config(suspend_trade=False)
    print("kill switch removed and broker suspension lifted")
    return 0


@command("live", "accept-holdings")
def live_accept_holdings(args) -> int:
    """After checking an unexplained holdings difference by hand: take the broker's holdings as the record."""
    from autotrader.live.executor import accept_holdings

    if not args.reason:
        print("give --reason: what you checked and why the broker's holdings are right", file=sys.stderr)
        return 2
    accept_holdings(_broker(args.account), _state(), args.reason)
    print("records re-based on the broker's holdings")
    return 0


@command("live", "resume")
def live_resume(args) -> int:
    _state().set_pause(False, f"resumed by hand {now_stamp()} {args.reason}")
    print("pause lifted: new buys allowed again")
    return 0


@command("live", "store-keys")
def live_store_keys(args) -> int:
    from autotrader.live import secrets
    from autotrader.live.alpaca_broker import AlpacaBroker

    if not at_a_terminal():
        print("run this yourself in a terminal: it asks for the practice account's keys", file=sys.stderr)
        return 2
    decl = load_declarations()

    def connect(keys):
        broker = AlpacaBroker(keys, decl.live.paper_base_url)
        return broker.account(), broker.set_account_config(max_margin_multiplier=1, no_shorting=True)

    try:
        account, cfg = secrets.store_keys(args.account, connect)
    except (secrets.MissingKeys, secrets.NotPracticeError) as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:  # never echo a response that could repeat what was sent
        print(f"Alpaca did not accept these keys ({type(e).__name__}); nothing was saved. Check both and try again.",
              file=sys.stderr)
        return 1
    print(f"saved keys for '{args.account}'. Practice account reached: ${account.equity:,.2f}, {account.status}. "
          f"Margin {cfg.max_margin_multiplier}x, short selling {'off' if cfg.no_shorting else 'ON'}.")
    if abs(account.equity - decl.live.paper_equity) > 1:
        print(f"note: the plan expects this account to start at ${decl.live.paper_equity:,.0f}")
    return 0


@command("live", "alert")
def live_alert(args) -> int:
    """The scheduled jobs call this when a step fails, so a broken download is never silent."""
    from autotrader.live.alerts import Heartbeat

    Heartbeat.from_env(args.job).fail(f"{args.job} job", args.reason or "a step failed; see the log")
    return 0


@command("live", "keys-stored")
def live_keys_stored(args) -> int:
    from autotrader.live.secrets import MissingKeys, load_keys

    try:
        load_keys(args.account)
    except MissingKeys:
        print(f"no keys stored for '{args.account}'")
        return 1
    print(f"keys for '{args.account}' are stored")
    return 0


@command("live", "setup-account")
def live_setup_account(args) -> int:
    cfg = _broker(args.account).set_account_config(max_margin_multiplier=1, no_shorting=True)
    print(f"account settings: margin multiplier {cfg.max_margin_multiplier}, no shorting {cfg.no_shorting}, "
          f"suspended {cfg.suspend_trade}")
    return 0


@command("live", "status")
def live_status(args) -> int:
    st = _state()
    plan = st.latest_plan()
    paused, why = st.pause_state()
    print(f"kill switch: {'ON' if config.kill_switch_path().exists() else 'off'} ({config.kill_switch_path()})")
    print(f"pause: {'ON - ' + why if paused else 'off'}")
    print(plan.summary if plan else "no plan yet")
    print(st.runs(10).to_string(index=False) if len(st.runs(10)) else "no runs yet")
    drills = st.drills()
    print("guard drill: " + (", ".join(f"{k} {'ok' if v[0] else 'FAILED'}" for k, v in drills.items()) or "not run"))
    return 0


@command("live", "pause-levels")
def live_pause_levels(args) -> int:
    """How far behind the index is still normal, from the finished 2016-2024 data. Frozen once the paper run starts."""
    import json

    from autotrader.live.pause import levels_from_backtest
    from autotrader.research import alpaca_slots

    out = config.pause_level_path()
    before = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    if before and not args.reason:
        print(f"the pause level is frozen at {before['level']:+.1%}; correcting it before the paper run starts "
              "needs --reason")
        return 1
    if config.state_path().exists() and len(_state().fills()):
        print("the paper run has started, so its pause level stays as it is")
        return 1
    live = load_declarations().live
    account, spy = alpaca_slots.study_curves(config.data_dir() / "alpaca-study")
    lv = levels_from_backtest(account, spy, live.pause_window_sessions, live.pause_percentile)
    lv.update({"from_rung": "2", "measured": f"price changes only, {account.index[0].date()} to "
               f"{account.index[-1].date()}, on data that includes companies that no longer trade",
               "set_at": now_stamp(), "reason": args.reason})
    if before:
        lv["earlier"] = [*before.pop("earlier", []), before]
    out.write_text(json.dumps(lv, indent=2) + "\n", encoding="utf-8")
    print(f"pause level frozen: {lv['level']:+.1%} over {lv['window']} sessions -> {out}")
    return 0


@command("live", "drill")
def live_drill(args) -> int:
    from autotrader.live.jobs import MANUAL_DRILLS, drill

    results = drill(_broker(args.account), _state(), load_declarations())
    for name, (ok, reasons) in results.items():
        print(f"{'ok    ' if ok else 'FAILED'} {name}: {'; '.join(reasons)[:160]}")
    print("Still to do by hand:")
    for name, how in MANUAL_DRILLS.items():
        print(f"  {name}: {how}")
    return 0 if all(ok for ok, _ in results.values()) else 1


@command("live", "check-duplicate")
def live_check_duplicate(args) -> int:
    from autotrader.live.broker import DuplicateClientOrderId, OrderRequest

    b = _broker(args.account)
    cid = f"{args.account}-dupcheck-{now_stamp()}"
    first = b.submit(OrderRequest("SPY", "buy", cid, notional=1.0))
    try:
        b.submit(OrderRequest("SPY", "buy", cid, notional=1.0))
        ok, note = False, "Alpaca ACCEPTED a repeated client order id: the local intent log is the only protection"
    except DuplicateClientOrderId:
        ok, note = True, "Alpaca refused the repeated client order id"
    except Exception as e:  # any other trouble proves nothing about repeated ids
        ok, note = False, f"this did not settle it ({type(e).__name__}: {e}); try again"
    _state().record_drill("repeated order id", ok, note)
    print(note, f"(first order {first.status}); close the $1 SPY position on the website or leave it")
    return 0 if ok else 1


# ------------------------------------------------------------------ lock

@command("lock", "status")
def lock_status(args) -> int:
    from autotrader.research.context import lock_for

    lock = lock_for(load_declarations())
    print(f"lock on 2025 and 2026: {'OPENED ' + str(lock.state()) if lock.is_open() else 'closed'}")
    return 0


@command("lock", "open")
def lock_open(args) -> int:
    """Open the lock once, for rungs 1, 1b, 2 and 3 together. Needs a person
    typing a confirmation at a terminal; it can never be undone."""
    from autotrader.research.context import lock_for

    lock = lock_for(load_declarations())
    if lock.is_open():
        print(f"the lock was already opened: {lock.state()}")
        return 1
    if not args.reason or not at_a_terminal():
        print("opening the lock is a one-time decision: run it yourself in a terminal with --reason "
              "(for example the data source chosen for the final test)", file=sys.stderr)
        return 2
    typed = input("This opens 2025 and 2026 for rungs 1, 1b, 2 and 3, once and for good. Type OPEN to confirm: ")
    if typed.strip() != "OPEN":
        print("not opened")
        return 1
    lock.open_once(["1", "1b", "2", "3"], f"{now_stamp()} {args.reason}")
    print("lock opened. Now run: autotrader research rung --id 1, --id 1b, --id 2, --id 3 (rule 5 is computed)")
    return 0


# ------------------------------------------------------------------ entry point

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autotrader", description="Evidence-ladder stock ranker (paper only).")
    p.add_argument("group", help="data | research | live | scoreboard | lock")
    p.add_argument("command", nargs="?", default="run")
    p.add_argument("--id", help="rung id, e.g. 1, 1b, 2, 3, 4a, 4b")
    p.add_argument("--send", action="store_true",
                   help="live send: actually send orders to the PRACTICE account (default is a dry run)")
    p.add_argument("--account", default="paper-run", help="account label for keys and order ids")
    p.add_argument("--randoms", type=int, default=None, help="number of random portfolios (default from declarations)")
    p.add_argument("--reason", default="", help="reason text for stop / resume / alert")
    p.add_argument("--job", default="evening", choices=["evening", "morning"], help="which monitor to alert")
    p.add_argument("--will-retry", action="store_true",
                   help="live plan: the job tries again by itself, so do not alert when there is no plan yet")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # the PC jobs redirect output to a log file
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    fn = COMMANDS.get((args.group, args.command))
    if fn is None:
        known = ", ".join(f"{g} {c}" for g, c in sorted(COMMANDS))
        print(f"unknown command '{args.group} {args.command}'. Known: {known}", file=sys.stderr)
        return 2
    try:
        return fn(args)
    except RuntimeError as e:
        if type(e).__name__ != "MissingKeys":  # by name, so commands without a broker don't load the keychain
            raise
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
