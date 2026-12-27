import json
import re
from html import unescape

import numpy as np
import pandas as pd
import pytest

from autotrader.live.book import closing_values, holdings
from autotrader.live.broker import Order, OrderRequest
from autotrader.live.planner import Plan
from autotrader.live.state import StateStore
from autotrader.scoreboard.build import build_site, line_chart_svg
from tests.test_cli_live import home  # noqa: F401  (a fixture: a computer with a made-up market)


def test_scoreboard_builds_empty(tmp_path):
    path = build_site(StateStore(tmp_path / "s.sqlite"), tmp_path / "results", tmp_path / "site")
    html = path.read_text(encoding="utf-8")
    assert "<html" in html and "No paper run yet" in html and "not financial advice" in html.lower()


def test_scoreboard_shows_verdicts_and_counts(tmp_path):
    results = tmp_path / "results"
    (results / "rungs").mkdir(parents=True)
    (results / "rungs" / "2.json").write_text(json.dumps({
        "rung": "2", "verdict": {"outcome": "cannot_tell", "provisional": True, "reasons": ["rule 1: cannot tell"]},
        "numbers": {"strategy": {"cagr": 0.14}, "equal_holding": {"cagr": 0.137}, "mean_monthly_turnover": 0.14},
    }), encoding="utf-8")
    (results / "experiments.jsonl").write_text('{"rung": "2", "config": {}, "declarations_hash": "h"}\n', encoding="utf-8")
    idx = pd.bdate_range("2016-01-04", periods=50)
    pd.DataFrame({"equity": np.linspace(5000, 6000, 50)}, index=idx).to_parquet(results / "rungs" / "2_equity.parquet")
    html = build_site(StateStore(tmp_path / "s.sqlite"), results, tmp_path / "site").read_text(encoding="utf-8")
    assert "Cannot tell yet" in html and "Experiments" in html and "<svg" in html


def _rung2(results, spy=-0.0121, eh=0.0026):
    (results / "rungs").mkdir(parents=True, exist_ok=True)
    (results / "rungs" / "2.json").write_text(json.dumps({
        "rung": "2", "verdict": {"outcome": "cannot_tell", "provisional": True, "reasons": ["rule 1: cannot tell"]},
        "numbers": {"window": ["2016-01-04", "2024-12-31"], "strategy": {"cagr": 0.14},
                    "equal_holding": {"cagr": 0.1374}, "excess_vs_equal_holding": eh,
                    "excess_vs_benchmarks": {"SPY": spy, "SPMO": -0.0319}, "mean_monthly_turnover": 0.14},
    }), encoding="utf-8")


def test_ladder_compares_with_spy_before_equal_holding(tmp_path):
    results = tmp_path / "results"
    _rung2(results)
    html = build_site(StateStore(tmp_path / "s.sqlite"), results, tmp_path / "site").read_text(encoding="utf-8")
    assert html.index("vs SPY") < html.index("vs equal-holding")
    assert "−1.2" in html and "+0.3" in html  # points a year, from the rung's saved numbers


def test_the_complete_data_has_its_say(tmp_path):
    """The free prices miss companies that no longer trade, which flatters rung 2. The run without that gap is quoted too."""
    results = tmp_path / "results"
    _rung2(results)
    (results / "alpaca").mkdir()
    (results / "alpaca" / "comparison.json").write_text(json.dumps({
        "rung": "2", "start": "2017-01-06", "end": "2024-12-31", "SPY": {"annualized_net_return": 0.14508},
        "portfolios_by_maximum_slots": {"25": {"annualized_net_return": 0.12016}, "50": {"annualized_net_return": 0.1126}},
    }), encoding="utf-8")
    html = build_site(StateStore(tmp_path / "s.sqlite"), results, tmp_path / "site").read_text(encoding="utf-8")
    said = "On complete data, 2017 to 2024, rung 2 made 12.0% a year and SPY 14.5%."
    assert said in _words(_section(html, "ladder")) and said in _words(_section(html, "chart"))


def test_headline_gives_the_backtest_gap_to_spy(tmp_path):
    results = tmp_path / "results"
    _rung2(results)
    html = build_site(StateStore(tmp_path / "s.sqlite"), results, tmp_path / "site").read_text(encoding="utf-8")
    assert "points a year against SPY" in html and "2016–2024" in html


def test_headline_gives_the_paper_account_gap_to_spy(tmp_path):
    idx = pd.bdate_range("2027-01-04", periods=3)
    account = pd.Series([5000.0, 5250.0, 5500.0], index=idx)
    spy = pd.Series([600.0, 615.0, 630.0], index=idx)  # +5% against the account's +10%
    html = build_site(StateStore(tmp_path / "s.sqlite"), tmp_path / "results", tmp_path / "site", {"SPY": spy},
                      account=account).read_text(encoding="utf-8")
    assert "+5.0 points against SPY" in html and "since 2027-01-04" in html


def test_the_value_the_broker_reports_in_the_morning_is_not_shown(tmp_path):
    """It is taken minutes after the open, so it cannot be compared with SPY's close."""
    store = StateStore(tmp_path / "s.sqlite")
    for d in pd.bdate_range("2027-01-04", periods=3):
        store.record_equity(d, 5000.0, 0.0)
    html = build_site(store, tmp_path / "results", tmp_path / "site").read_text(encoding="utf-8")
    assert "Paper account against SPY" not in html


def _filled(st, cid, day, symbol, side, qty, price):
    st.record_intent(OrderRequest(symbol, side, cid, qty=qty if side == "sell" else None), day, 1)
    st.record_order(Order(f"id-{cid}", cid, symbol, side, qty, None, "filled", qty, price))


def test_the_command_values_the_account_at_the_closes(home):
    """The line starts at the last close before the first purchase and compares price changes only; until
    something is bought, the page shows the backtest with dividends counted on both sides."""
    from autotrader import cli, config

    seen = []
    home.mp.setattr("autotrader.scoreboard.build.build_site",
                    lambda *a, **kw: seen.append((a, kw)) or build_site(*a, **kw))
    home.download()
    assert cli.main(["scoreboard", "build"]) == 0
    days, closes = home.sessions[home.sessions <= home.last][-4:], home.panel.close
    _filled(cli._state(), "c1", days[1], "S005", "buy", 10.0, closes.at[days[1], "S005"])
    assert cli.main(["scoreboard", "build"]) == 0
    html = (config.site_dir() / "index.html").read_text(encoding="utf-8")
    (before, no_account), (after, with_account) = seen
    assert no_account["account"].empty and list(with_account["account"].index) == list(days)
    grown = 10.0 * (closes.at[days[3], "S005"] - closes.at[days[1], "S005"])
    assert with_account["account"].iloc[-1] == pytest.approx(5000 + grown)
    stocks, cash = with_account["held"]
    assert list(stocks.index) == ["S005"] and stocks["worth"].sum() + cash == pytest.approx(5000 + grown)
    assert f"&quot;{days[0].date()}&quot;" in html and "No paper run yet" not in html
    ends = [s["S000"].iloc[-1] / s["S000"].iloc[0] for s in (before[3], after[3])]
    assert ends[0] > ends[1]  # S000 pays dividends: counted for the backtest, not next to the practice account


def test_line_chart_has_labels_and_one_axis():
    idx = pd.bdate_range("2024-01-01", periods=30)
    svg = line_chart_svg({"Account": pd.Series(np.linspace(100, 110, 30), index=idx),
                          "SPY": pd.Series(np.linspace(100, 105, 30), index=idx)})
    assert svg.count("<path") >= 2 and "Account" in svg and "SPY" in svg
    assert 'data-points' in svg  # hover layer data


def test_heartbeat_prefers_job_specific_url(monkeypatch):
    from autotrader.live.alerts import Heartbeat

    monkeypatch.setenv("AUTOTRADER_HEARTBEAT_URL", "https://hc.example/general")
    monkeypatch.setenv("AUTOTRADER_HEARTBEAT_URL_MORNING", "https://hc.example/morning")
    monkeypatch.delenv("AUTOTRADER_HEARTBEAT_URL_EVENING", raising=False)  # the PC has a real one
    assert Heartbeat.from_env("morning").url == "https://hc.example/morning"
    assert Heartbeat.from_env("evening").url == "https://hc.example/general"


def test_failed_step_alerts_the_right_monitor_without_logging_its_address(monkeypatch, capsys):
    import requests

    from autotrader import cli

    sent = []

    def post(url, data=None, timeout=None):
        sent.append((url, data.decode()))
        raise requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("AUTOTRADER_HEARTBEAT_URL_EVENING", "https://hc.example/secret-evening")
    assert cli.main(["live", "alert", "--job", "evening", "--reason", "data update failed"]) == 0
    assert sent == [("https://hc.example/secret-evening/fail", "evening job: data update failed")]
    out = capsys.readouterr()
    assert "secret-evening" not in out.out + out.err


def test_cli_send_is_a_dry_run_unless_asked(monkeypatch):
    from autotrader import cli

    seen = {}
    monkeypatch.setattr(cli, "_broker", lambda label: object())
    monkeypatch.setattr(cli, "_state", lambda: object())

    def fake_run_send(*a, **kw):
        seen.update(kw)
        from autotrader.live.executor import SendReport
        return SendReport("dry_run")

    import autotrader.live.executor as ex
    monkeypatch.setattr(ex, "run_send", fake_run_send)
    assert cli.main(["live", "send"]) == 0 and seen["dry_run"] is True
    assert cli.main(["live", "send", "--send"]) == 0 and seen["dry_run"] is False


def test_end_labels_fit_inside_the_chart():
    import re

    idx = pd.bdate_range("2024-01-01", periods=30)
    svg = line_chart_svg({"Rung 2 backtest": pd.Series(np.linspace(100, 325, 30), index=idx),
                          "SPY": pd.Series(np.linspace(100, 356, 30), index=idx)}, width=760)
    for x, text in re.findall(r'<text x="([\d.]+)" y="[\d.]+" class="label">([^<]+)</text>', svg):
        assert float(x) + 7.0 * len(text) <= 760, text


def test_ladder_uses_words_and_first_reason_only(tmp_path):
    results = tmp_path / "results"
    (results / "rungs").mkdir(parents=True)
    (results / "rungs" / "4b.json").write_text(json.dumps({
        "rung": "4b", "verdict": {"outcome": "not_testable_yet", "provisional": True,
                                  "reasons": ["first reason.", "second reason."]}}), encoding="utf-8")
    html = build_site(StateStore(tmp_path / "s.sqlite"), results, tmp_path / "site").read_text(encoding="utf-8")
    assert "Not testable yet" in html and "not_testable_yet" not in html
    assert "first reason." in html and "second reason." not in html


def test_lock_open_needs_a_person_at_a_terminal(monkeypatch, tmp_path):
    from autotrader import cli

    monkeypatch.setenv("AUTOTRADER_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.main(["lock", "open", "--reason", "data source decided"]) == 2
    assert not (tmp_path / "results" / "lock.json").exists()
    assert cli.main(["lock", "status"]) == 0


# ---------------------------------------------------------------- the page from the live loop's records

DAYS = pd.DatetimeIndex(["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30"])


class Records:
    """The live loop's records, written at the times a test chooses, and the page made from them."""

    def __init__(self, folder, monkeypatch):
        self.folder, self.mp, self.store = folder, monkeypatch, StateStore(folder / "s.sqlite")

    def run(self, kind, at, outcome, message="", failed=()):
        """One run of a job. at: New York time. failed: the guards that said no, as (name, reason)."""
        self.mp.setattr("autotrader.live.state._now", lambda: pd.Timestamp(at, tz="America/New_York").isoformat())
        run_id = f"{kind}-{at}"
        self.store.start_run(run_id, kind, "v1")
        for name, reason in failed:
            self.store.record_check(run_id, name, False, reason)
        if outcome != "running":
            self.store.finish_run(run_id, outcome, message)
        return run_id

    def plan(self, day, targets, changed=False, summary="no news"):
        d = pd.Timestamp(day)
        self.store.save_plan(Plan(d, "2", list(targets), changed, summary, d - pd.offsets.BDay(), {}, True))

    def fill(self, day, side, symbol, qty, price):
        _filled(self.store, f"{day}-{symbol}-{side}", day, symbol, side, qty, price)

    def page(self, now, prices=None, splits=None, through=None):
        """prices: closes on DAYS by symbol. through: the last close that was downloaded."""
        book = {}
        if prices is not None:
            close = pd.DataFrame(prices, index=DAYS, dtype=float).loc[:through]
            split = pd.DataFrame(1.0, index=close.index, columns=close.columns)
            for (day, symbol), ratio in (splits or {}).items():
                split.loc[pd.Timestamp(day), symbol] = ratio
            parts = self.store.fills(), 5000.0, close, split
            book = {"account": closing_values(*parts), "held": holdings(*parts)}
        path = build_site(self.store, self.folder / "results", self.folder / "site", now=pd.Timestamp(
            now, tz="America/New_York"), **book)
        return path.read_text(encoding="utf-8")


@pytest.fixture
def rec(tmp_path, monkeypatch):
    return Records(tmp_path, monkeypatch)


def _words(piece):
    """What a reader sees of a piece of the page."""
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", piece)).split())


def _section(html, name):
    return re.search(rf'<section id="{name}".*?</section>', html, re.S).group(0)


def _rows(html, name):
    return [[_words(c) for c in re.findall(r"<t[dh].*?</t[dh]>", row, re.S)]
            for row in re.findall(r"<tr.*?</tr>", _section(html, name), re.S)]


def _dollars(text):
    return float(text.replace("$", "").replace(",", ""))


def test_the_table_shows_what_each_stock_is_worth_and_how_it_did(rec):
    rec.plan("2026-12-31", ["B", "A"])
    rec.fill("2026-12-24", "buy", "A", 20.0, 10.0)
    rec.fill("2026-12-28", "buy", "A", 20.0, 14.0)
    rec.fill("2026-12-24", "buy", "B", 10.0, 20.0)
    prices = {"A": [10, 10, 14, 14, 15], "B": [20, 20, 20, 20, 19]}
    html = rec.page("2026-12-30 18:40", prices)
    rows = _rows(html, "holds")
    assert ["A", "$600.00", "+25.0%"] in rows and ["B", "$190.00", "−5.0%"] in rows
    assert ["Cash", "$4,320.00", ""] in rows and ["Whole account", "$5,110.00", ""] in rows
    assert "Wed Dec 30" in _words(_section(html, "holds"))  # the close these prices are from
    values = closing_values(rec.store.fills(), 5000.0, pd.DataFrame(prices, index=DAYS), pd.DataFrame(index=DAYS))
    assert sum(_dollars(r[1]) for r in rows if r[0] in ("A", "B", "Cash")) == pytest.approx(values.iloc[-1])


def test_a_chosen_stock_that_is_missing_has_its_recorded_reason(rec):
    """From the newest morning run only: an earlier run of the same day may have said something else."""
    rec.plan("2026-12-28", ["A", "B", "C"])
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    old = rec.run("send", "2026-12-28 09:50", "halted")
    for s in "AB":
        rec.store.record_skip(old, "2026-12-28", s, "buy", "an older reason", True)
    new = rec.run("send", "2026-12-28 10:00", "incomplete")
    rec.store.record_skip(new, "2026-12-28", "B", "buy", "would trade more than 60% of equity today", False)
    rec.store.record_skip(new, "2026-12-28", "C", "buy", "C: price 12.00 is +20% from yesterday's close 10.00", True)
    rows = _rows(rec.page("2026-12-28 18:40", {"A": [10] * 5}, through="2026-12-28"), "holds")
    assert ["B not held: left for the next morning (at most 60% of the account is traded in one day)"] in rows
    assert ["C not held: price 12.00 is +20% from yesterday's close 10.00"] in rows
    assert ["A", "$200.00", "0.0%"] in rows  # bought by the newest run, so its old trouble is over


def test_stocks_missing_for_the_same_reason_share_one_line(rec):
    rec.plan("2026-12-28", ["C", "A", "B"])
    run = rec.run("send", "2026-12-28 10:00", "sent")
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    for s in "CB":
        rec.store.record_skip(run, "2026-12-28", s, "buy", "not enough settled cash after the sells", False)
    rows = _rows(rec.page("2026-12-28 18:40", {"A": [10] * 5}, through="2026-12-28"), "holds")
    assert ["B, C not held: not enough settled cash after the sells"] in rows


def test_a_pause_explains_every_missing_stock_for_as_long_as_it_lasts(rec):
    rec.plan("2026-12-28", ["A", "B", "C"])
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    run = rec.run("send", "2026-12-28 10:00", "sent")
    rec.store.record_skip(run, "2026-12-28", "B", "buy", "paused: behind the index by -8.1% over 63 sessions", False)
    rec.store.record_skip(run, "2026-12-28", "C", "buy", "would trade more than 60% of equity today", False)
    rec.plan("2026-12-29", ["A", "B", "C"])
    prices = {"A": [10] * 5}
    rec.store.set_pause(True, "behind the index")
    paused = _rows(rec.page("2026-12-28 18:40", prices, through="2026-12-28"), "holds")
    assert ["B, C not held: new buys are paused"] in paused
    rec.store.set_pause(False, "resumed by hand")
    resumed = _rows(rec.page("2026-12-28 20:00", prices, through="2026-12-28"), "holds")
    assert ["B not held yet: the next orders go out on Tue Dec 29"] in resumed


def test_a_stock_new_on_the_list_waits_for_the_next_morning(rec):
    rec.plan("2026-12-28", ["A"])
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    rec.run("send", "2026-12-28 10:00", "sent")
    rec.plan("2026-12-31", ["B"], changed=True)
    rows = _rows(rec.page("2026-12-30 18:40", {"A": [10] * 5}), "holds")
    assert ["B not held yet: the next orders go out on Thu Dec 31"] in rows
    i = rows.index(["Held, but no longer chosen"])
    assert rows[i + 1] == ["A the sale goes out on Thu Dec 31", "$200.00", "0.0%"]


def test_a_stock_that_comes_back_waits_like_a_new_one(rec):
    """Its old purchase must not pass for one of today."""
    rec.fill("2026-12-24", "buy", "A", 20.0, 10.0)
    rec.fill("2026-12-28", "sell", "A", 20.0, 10.0)
    rec.run("send", "2026-12-30 10:00", "sent")
    rec.plan("2026-12-31", ["A"], changed=True)
    rows = _rows(rec.page("2026-12-30 18:40", {"A": [10] * 5}), "holds")
    assert ["A not held yet: the next orders go out on Thu Dec 31"] in rows


def test_a_holding_that_cannot_be_sold_says_so(rec):
    rec.plan("2026-12-30", ["B"])
    rec.fill("2026-12-24", "buy", "A", 20.0, 10.0)
    run = rec.run("send", "2026-12-30 10:00", "sent")
    reason = "no longer trades, so it stays in the practice account"
    rec.store.record_skip(run, "2026-12-30", "A", "sell", reason, False)
    rows = _rows(rec.page("2026-12-30 18:40", {"A": [10, 10, 11, None, None]}), "holds")
    assert [f"A {reason}; last price from Mon Dec 28", "$220.00", "+10.0%"] in rows


def test_a_split_is_not_a_loss_on_the_page(rec):
    rec.plan("2026-12-30", ["A"])
    rec.fill("2026-12-24", "buy", "A", 20.0, 10.0)
    rows = _rows(rec.page("2026-12-30 18:40", {"A": [10, 10, 2.5, 2.5, 3]}, {("2026-12-28", "A"): 4.0}), "holds")
    assert ["A", "$240.00", "+20.0%"] in rows


def test_only_a_real_change_has_a_color(rec):
    rec.plan("2026-12-28", ["DOWN", "FLAT", "UP"])
    for s in ("DOWN", "FLAT", "UP"):
        rec.fill("2026-12-24", "buy", s, 20.0, 10.0)
    prices = {"DOWN": [10, 10, 9, 9, 9], "FLAT": [10, 10, 10.001, 10.001, 10.001], "UP": [10, 10, 11, 11, 11]}
    cells = re.findall(r"class='num ?(\w*)'>([^<]+%)<", _section(rec.page("2026-12-30 18:40", prices), "holds"))
    assert cells == [("down", "−10.0%"), ("", "0.0%"), ("up", "+10.0%")]


def test_only_part_of_an_order_filled(rec):
    rec.plan("2026-12-28", ["A"])
    rec.fill("2026-12-28", "buy", "A", 5.0, 10.0)
    run = rec.run("send", "2026-12-28 10:00", "incomplete")
    rec.store.record_skip(run, "2026-12-28", "A", "buy", "only part of it filled; the order ended as canceled", True)
    rows = _rows(rec.page("2026-12-28 18:40", {"A": [10] * 5}, through="2026-12-28"), "holds")
    assert ["A only part of it filled; the order ended as canceled", "$50.00", "0.0%"] in rows


def test_orders_since_the_last_close_wait_for_their_price(rec):
    """The page can be built in the morning, or after a download that failed."""
    rec.plan("2026-12-24", ["A", "B"])
    rec.fill("2026-12-24", "buy", "A", 20.0, 10.0)
    rec.plan("2026-12-28", ["B"], changed=True)
    rec.fill("2026-12-28", "buy", "B", 20.0, 10.0)
    rec.fill("2026-12-28", "sell", "A", 20.0, 10.0)
    rec.run("send", "2026-12-28 10:00", "sent")
    rows = _rows(rec.page("2026-12-28 10:20", {"A": [10] * 5, "B": [10] * 5}, through="2026-12-24"), "holds")
    assert ["B bought on Mon Dec 28, first closing price still to come"] in rows
    assert ["A sold on Mon Dec 28, it leaves this table with the next close", "$200.00", "0.0%"] in rows


def test_the_first_purchase_without_a_close_yet(rec):
    """The account has one value so far, which is no line: the backtest stays, without denying the purchase."""
    rec.plan("2026-12-28", ["A"])
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    rec.run("send", "2026-12-28 10:00", "sent")
    html = rec.page("2026-12-28 10:20", {"A": [10] * 5}, through="2026-12-24")
    assert "No paper run yet" not in html and "Backtest of rung 2" in html
    assert ["A bought on Mon Dec 28, first closing price still to come"] in _rows(html, "holds")


def test_differences_between_the_records_and_the_practice_account(rec):
    """After a takeover that was accepted by hand, the account has a stock no order bought, and lacks one."""
    rec.plan("2026-12-30", ["NEW"])
    rec.fill("2026-12-24", "buy", "OLD", 20.0, 10.0)
    rec.run("send", "2026-12-30 10:00", "sent")
    rec.store.save_positions("2026-12-30T10:05:00-05:00", {"NEW": 10.0})
    rows = _rows(rec.page("2026-12-30 18:40", {"OLD": [10, 10, 11, 11, 11]}), "holds")
    assert ["NEW in the practice account, but not bought by this program"] in rows
    assert ["OLD the practice account no longer has it, so it stays at its last price", "$220.00", "+10.0%"] in rows


def test_before_the_first_purchase_the_list_is_shown(rec):
    assert "Nothing yet" in _words(_section(rec.page("2026-12-22 18:40", {"A": [10] * 5}), "holds"))
    rec.plan("2026-12-28", ["B", "A"], changed=True)
    html = rec.page("2026-12-24 18:40", {"A": [10] * 5}, through="2026-12-24")
    assert ["A, B not held yet: the next orders go out on Mon Dec 28"] in _rows(html, "holds")


def test_a_morning_that_stopped_early_leaves_the_rest_undone(rec):
    rec.plan("2026-12-28", ["A", "B"])
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    rec.run("send", "2026-12-28 10:00", "halted", "3 orders got no answer from the broker")
    rows = _rows(rec.page("2026-12-28 18:40", {"A": [10] * 5}, through="2026-12-28"), "holds")
    assert ["B not held: the morning job of Mon Dec 28 did not get that far"] in rows


# ---------------------------------------------------------------- is everything all right, and is there anything to do?

FINE = "Everything is working. You do not have to do anything."
AGAIN = "tries again by itself on the next weekday"


def _state(html):
    return _words(_section(html, "state"))


def _good_day(rec):
    """The first purchase on Mon Dec 28, and the evening after it."""
    rec.run("evening", "2026-12-24 18:30", "planned", "2026-12-28 plan from rung 2")
    rec.plan("2026-12-28", ["A"], changed=True)
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    rec.run("send", "2026-12-28 10:00", "sent", "holding 1 of 1 chosen stocks; bought 1")
    rec.run("evening", "2026-12-28 18:30", "planned", "2026-12-29: not a rebalance day")


def test_a_normal_day_needs_nothing_from_the_owner(rec):
    _good_day(rec)
    html = rec.page("2026-12-28 18:40")
    assert _state(html) == f"{FINE} The last morning run, Mon Dec 28: holding 1 of 1 chosen stocks; bought 1."
    assert '<p class="good">' in _section(html, "state")


def test_before_the_first_list_it_says_what_happens_next(rec):
    rec.run("evening", "2026-12-23 18:30", "planned", "2026-12-24: not a rebalance day")
    rec.plan("2026-12-24", [])
    rec.run("send", "2026-12-24 10:00", "sent", "no stocks chosen yet")
    text = _state(rec.page("2026-12-24 10:20"))
    assert "Nothing has been bought yet" in text and "You do not have to do anything" in text
    assert "made after the last trading day of a week" in text and "orders go out the next trading morning" in text


def test_with_the_first_list_it_says_when_the_orders_go_out(rec):
    rec.run("evening", "2026-12-24 18:30", "planned", "2026-12-28 plan from rung 2")
    rec.plan("2026-12-28", ["A", "B"], changed=True)
    text = _state(rec.page("2026-12-24 18:40"))
    assert "Nothing has been bought yet" in text and "You do not have to do anything" in text
    assert "The first list is ready: 2 stocks." in text
    assert "Its first orders go out on Mon Dec 28 at about 10:00 New York time." in text


@pytest.mark.parametrize("kind, outcome, message, said", [
    ("evening", "refused", "bad data, no plan made: 9 stocks qualify", "The evening job of Tue Dec 29 made no plan."),
    ("evening", "crashed", "KeyError", "The evening job of Tue Dec 29 crashed."),
    ("send", "refused", "stale data: closes of 2026-12-24", "The morning job of Tue Dec 29 sent no orders."),
    ("send", "halted", "3 orders got no answer", "The morning job of Tue Dec 29 stopped part-way."),
    ("send", "crashed", "ConnectionError", "The morning job of Tue Dec 29 crashed."),
])
def test_a_bad_run_is_named_until_the_same_job_works_again(rec, kind, outcome, message, said):
    _good_day(rec)
    rec.run(kind, f"2026-12-29 {'18:30' if kind == 'evening' else '10:00'}", outcome, message)
    html = rec.page("2026-12-29 18:40")
    text = _state(html)
    assert text.startswith(said) and message in text and AGAIN in text and FINE not in text
    assert '<p class="unsure">' in _section(html, "state")
    other = "send" if kind == "evening" else "evening"
    rec.run(other, "2026-12-30 09:00", "sent" if other == "send" else "planned", "fine")
    assert said in _state(rec.page("2026-12-30 09:10"))  # the other job says nothing about this one
    rec.run(kind, "2026-12-30 10:00", "sent" if kind == "send" else "planned", "fine")
    assert _state(rec.page("2026-12-30 10:20")).startswith(FINE)


@pytest.mark.parametrize("kind, outcome", [("dry_run", "refused"), ("dry_run", "crashed"), ("dry_run", "dry_run"),
                                           ("send", "no_session")])
def test_rehearsals_and_days_without_trading_are_no_news(rec, kind, outcome):
    _good_day(rec)
    rec.run(kind, "2026-12-29 10:00", outcome, "a rehearsal")
    text = _state(rec.page("2026-12-29 10:20"))
    assert text.startswith(FINE) and "Mon Dec 28" in text and "a rehearsal" not in text
    rec.run("send", "2026-12-30 10:00", "refused", "stale data")
    rec.run(kind, "2026-12-31 10:00", outcome, "a rehearsal")
    assert "sent no orders" in _state(rec.page("2026-12-31 10:20"))  # and they put nothing right


def test_a_run_that_never_ended_is_a_crash(rec):
    _good_day(rec)
    rec.run("send", "2026-12-29 10:00", "running")
    assert _state(rec.page("2026-12-29 10:50")).startswith(FINE)  # still at work
    text = _state(rec.page("2026-12-29 18:40"))
    assert text.startswith("The morning job of Tue Dec 29 never finished.") and AGAIN in text


def test_a_morning_that_never_started_is_not_normal(rec):
    """Without this the page would call a day fine on which nothing was sent."""
    _good_day(rec)
    rec.plan("2026-12-29", ["A"])
    assert _state(rec.page("2026-12-29 10:20")).startswith(FINE)
    text = _state(rec.page("2026-12-29 18:40"))
    assert text.startswith("The morning job did not run on Tue Dec 29, so no orders went out.") and AGAIN in text


def test_a_missed_morning_is_over_once_a_later_one_ran(rec):
    _good_day(rec)
    rec.plan("2026-12-31", ["A"])
    rec.run("evening", "2026-12-31 18:30", "planned", "2027-01-04 plan from rung 2")
    rec.plan("2027-01-04", ["A"])
    rec.run("send", "2027-01-01 10:00", "no_session", "the market is closed today")
    said = "The morning job did not run on Thu Dec 31"
    assert _state(rec.page("2027-01-01 10:20")).startswith(said)  # a holiday puts nothing right
    rec.run("send", "2027-01-04 10:00", "sent", "holding 1 of 1 chosen stocks")
    assert _state(rec.page("2027-01-04 10:20")).startswith(FINE)


def test_an_evening_without_a_plan_is_not_normal(rec):
    """A failed download stops the evening job before it can write anything down."""
    _good_day(rec)
    rec.run("send", "2026-12-29 10:00", "sent", "holding 1 of 1 chosen stocks")
    assert _state(rec.page("2026-12-29 10:20")).startswith(FINE)
    text = _state(rec.page("2026-12-29 18:40"))
    assert text.startswith("The evening job of Tue Dec 29 made no plan. It may still be at work, or the download")
    assert AGAIN in text and FINE not in text
    rec.run("evening", "2026-12-29 18:45", "planned", "2026-12-30: not a rebalance day")
    assert _state(rec.page("2026-12-29 18:50")).startswith(FINE)


def test_a_plan_made_up_for_in_the_morning_does_not_stand_in_for_the_next_evening(rec):
    """The morning job makes up for a missing plan with a late run of the evening job."""
    rec.run("evening", "2026-12-24 10:01", "planned", "2026-12-24: not a rebalance day")
    rec.plan("2026-12-24", [])
    rec.run("send", "2026-12-24 10:02", "sent", "no stocks chosen yet")
    assert "nothing is wrong" in _state(rec.page("2026-12-24 10:20"))
    assert _state(rec.page("2026-12-24 18:40")).startswith("The evening job of Thu Dec 24 made no plan.")


def test_a_missing_plan_is_still_missing_on_the_holiday_after_it(rec):
    rec.run("evening", "2026-12-23 18:30", "planned", "2026-12-24: not a rebalance day")
    rec.plan("2026-12-24", [])
    rec.run("send", "2026-12-24 10:00", "sent", "no stocks chosen yet")
    rec.run("send", "2026-12-25 10:00", "no_session", "the market is closed today")
    text = _state(rec.page("2026-12-25 10:20"))
    assert text.startswith("The evening job of Thu Dec 24 made no plan. The PC may have been off, or the download")
    assert "It tries again by itself this evening" in text
    rec.run("evening", "2026-12-25 18:30", "planned", "2026-12-28 plan from rung 2")
    rec.plan("2026-12-28", ["A"], changed=True)
    assert "nothing is wrong" in _state(rec.page("2026-12-25 18:40"))


def test_an_evening_without_a_run_is_no_news_while_the_next_plan_is_there(rec):
    """The evening before a holiday has made the plan for the day after it."""
    rec.run("evening", "2026-12-24 18:30", "planned", "2026-12-28 plan from rung 2")
    rec.plan("2026-12-28", ["A"], changed=True)
    assert "nothing is wrong" in _state(rec.page("2026-12-25 18:40"))


def test_a_late_run_of_the_evening_job_is_called_late(rec):
    _good_day(rec)
    rec.run("evening", "2026-12-29 10:01", "refused", "bad data, no plan made")
    html = rec.page("2026-12-29 10:20")
    text = _state(html)
    assert text.startswith("The evening job, run late at 10:01 on Tue Dec 29, made no plan.")
    assert "It tries again by itself this evening, so you do not have to do anything now." in text
    assert _rows(html, "runs")[1][:2] == ["evening (run late)", "Tue Dec 29, 10:01"]
    rec.run("evening", "2026-12-29 17:00", "refused", "bad data, no plan made")  # by hand, but after the close
    assert _state(rec.page("2026-12-29 17:10")).startswith("The evening job of Tue Dec 29 made no plan.")


@pytest.mark.parametrize("at, again", [
    ("2026-12-31 10:01", "this evening"), ("2026-12-31 18:31", "on the next weekday"),
    ("2027-01-02 09:05", "on the next weekday")])
@pytest.mark.parametrize("written", [True, False])
def test_it_says_when_the_evening_job_tries_again(rec, at, again, written):
    """There is no evening job on a Saturday, but Windows makes up for Friday's when the PC is switched on."""
    _good_day(rec)
    if written:
        rec.run("evening", at, "refused", "bad data, no plan made")
    text = _state(rec.page((pd.Timestamp(at) + pd.Timedelta(minutes=9)).isoformat(" ")))
    assert "made no plan" in text and f"It tries again by itself {again}," in text and text.count("tries again") == 1


def test_no_plan_is_expected_at_the_weekend_or_before_the_first_evening(rec):
    assert "Nothing has been bought yet" in _state(rec.page("2026-12-22 20:00"))
    _good_day(rec)
    rec.run("evening", "2027-01-01 18:30", "planned", "2027-01-04: not a rebalance day")
    assert _state(rec.page("2027-01-02 19:00")).startswith(FINE)


def test_trouble_with_one_stock_asks_nothing_of_the_owner(rec):
    _good_day(rec)
    rec.run("send", "2026-12-29 10:00", "incomplete", "buy B: refused: not fractionable; holding 1 of 2 chosen stocks")
    text = _state(rec.page("2026-12-29 18:40"))
    assert text.startswith("The orders of Tue Dec 29 went out, but not everything worked.") and FINE not in text
    assert "buy B: refused: not fractionable" in text and "You do not have to do anything now." in text


def test_a_pause_says_why_and_how_to_end_it(rec):
    _good_day(rec)
    rec.store.set_pause(True, "behind the index by -8.1% over 63 sessions (frozen level -7.7%)")
    text = _state(rec.page("2026-12-28 18:40"))
    assert text.startswith("New buys are paused.") and "behind the index by -8.1% over 63 sessions" in text
    assert "Sales still go out" in text and "autotrader live resume" in text and FINE not in text


@pytest.mark.parametrize("guard, reason, command", [
    ("kill switch", "kill switch file is present: C:\\STOP", "autotrader live unstop"),
    ("account settings", "the account is suspended from trading (the broker-side stop is on)",
     "autotrader live unstop"),
    ("account settings", "borrowing is on (margin multiplier 2); it must be 1", "autotrader live setup-account"),
    ("holdings match records", "Z: account has 5, records say 0. Nothing was traded. Look at the practice account; if "
     "what it holds is right, run `autotrader live accept-holdings`", "autotrader live accept-holdings"),
])
def test_what_only_the_owner_can_put_right_is_asked_for(rec, guard, reason, command):
    _good_day(rec)
    rec.run("send", "2026-12-29 10:00", "refused", reason, failed=[(guard, reason)])
    html = rec.page("2026-12-29 10:20")
    text = _state(html)
    assert text.startswith("You have to do something: the morning job of Tue Dec 29 sent no orders.")
    assert reason[:30] in text and text.count(command) == 1 and "by itself" not in text
    assert '<p class="bad">' in _section(html, "state")


def test_nothing_is_asked_once_the_holdings_were_accepted(rec):
    _good_day(rec)
    reason = "Z: account has 5, records say 0. Nothing was traded."
    rec.run("send", "2026-12-29 10:00", "refused", reason, failed=[("holdings match records", reason)])
    rec.run("accept_holdings", "2026-12-29 12:00", "accepted", "checked on the website")
    text = _state(rec.page("2026-12-29 18:40"))
    assert "You have to" not in text and "You have accepted the holdings since" in text and AGAIN in text


def test_every_trouble_is_listed_with_the_owners_part_first(rec):
    _good_day(rec)
    rec.store.set_pause(True, "behind the index")
    rec.run("send", "2026-12-29 10:00", "refused", "kill switch file is present", failed=[("kill switch", "present")])
    rec.run("evening", "2026-12-29 18:30", "refused", "bad data, no plan made")
    text = _state(rec.page("2026-12-29 18:40"))
    said = "You have to do something", "The evening job of Tue Dec 29", "New buys are paused"
    parts = [text.index(s) for s in said]
    assert parts == sorted(parts)


def test_a_very_long_reason_is_cut_but_never_the_advice(rec):
    _good_day(rec)
    reason = "; ".join(f"S{i}: account has {i}, records say 0" for i in range(60))
    rec.run("send", "2026-12-29 10:00", "refused", reason, failed=[("holdings match records", reason)])
    text = _state(rec.page("2026-12-29 18:40"))
    assert len(text) < 700 and "…" in text and "autotrader live accept-holdings" in text


def test_the_page_carries_the_time_it_was_built(rec):
    """The browser compares it with the clock, so a page the PC no longer rebuilds says so by itself."""
    html = rec.page("2026-12-24 18:41")
    assert 'data-built="2026-12-24T18:41:00-05:00"' in html and "built Thu Dec 24, 18:41 New York time" in _words(html)
    assert 'id="old"' in html and 'toggle("stale", days > 4)' in html


# ---------------------------------------------------------------- the latest change, and the table of runs

def test_the_latest_change_of_the_list_is_folded_away_with_its_reasons(rec):
    rec.plan("2026-12-28", ["A", "B"], changed=True, summary="2026-12-28 plan from rung 2 using closes of 2026-12-24: "
             "hold 2 of 25 slots.\n  buy A: ranked 99% (enters only from the top 10%)\n"
             "  buy B: ranked 97% (enters only from the top 10%)")
    rec.plan("2027-01-04", ["B", "C"], changed=True, summary="2027-01-04 plan from rung 2 using closes of 2026-12-31: "
             "hold 2 of 25 slots.\n  buy C: ranked 95% (enters only from the top 10%)\n"
             "  sell A: fell to 45%, below the top third")
    rec.plan("2027-01-05", ["B", "C"], summary="2027-01-05: not a rebalance day; keep the same 2 targets.")
    change = _section(rec.page("2027-01-04 18:40"), "change")
    assert "<details" in change and not re.search(r"<details[^>]* open", change)
    assert "for Mon Jan 4: 1 in, 1 out" in _words(re.search("<summary>.*?</summary>", change, re.S).group(0))
    assert [_words(x) for x in re.findall("<li>.*?</li>", change, re.S)] == [
        "buy C: ranked 95% (enters only from the top 10%)", "sell A: fell to 45%, below the top third"]


def test_no_change_to_show_before_the_first_list(rec):
    rec.plan("2026-12-24", [])
    assert 'id="change"' not in rec.page("2026-12-23 18:40")


def test_the_system_table_uses_words(rec):
    rec.run("evening", "2026-12-24 18:30", "planned", "2026-12-28 plan from rung 2")
    rec.run("dry_run", "2026-12-28 09:00", "dry_run")
    rec.run("send", "2026-12-28 10:03", "incomplete", "buy B: refused")
    rec.run("accept_holdings", "2026-12-28 12:00", "accepted", "checked on the website")
    head, *rows = _rows(rec.page("2026-12-28 18:40"), "runs")
    assert head == ["Job", "New York time", "Outcome", "Message"]
    assert rows == [["by hand", "Mon Dec 28, 12:00", "holdings accepted", "checked on the website"],
                    ["morning", "Mon Dec 28, 10:03", "done, but not everything worked", "buy B: refused"],
                    ["morning (rehearsal)", "Mon Dec 28, 09:00", "nothing sent", ""],
                    ["evening", "Thu Dec 24, 18:30", "plan made", "2026-12-28 plan from rung 2"]]


@pytest.mark.parametrize("kind, outcome, words", [
    ("evening", "refused", "made no plan"), ("send", "refused", "sent no orders"), ("evening", "crashed", "crashed"),
    ("send", "halted", "stopped part-way"), ("send", "no_session", "no trading that day"), ("send", "sent", "done"),
])
def test_every_outcome_has_words(rec, kind, outcome, words):
    rec.run(kind, "2026-12-28 10:00", outcome, "why")
    assert _rows(rec.page("2026-12-28 18:40"), "runs")[1][2] == words


def test_an_open_run_is_at_work_until_it_is_too_old(rec):
    rec.run("send", "2026-12-28 10:00", "running")
    assert _rows(rec.page("2026-12-28 10:20"), "runs")[1][2] == "at work"
    assert _rows(rec.page("2026-12-28 18:40"), "runs")[1][2] == "never finished"


def test_a_long_message_is_cut_on_a_word(rec):
    rec.run("send", "2026-12-28 10:00", "sent", "holding 15 of 25 chosen stocks " + "and more " * 60)
    message = _rows(rec.page("2026-12-28 18:40"), "runs")[1][3]
    assert len(message) <= 160 and message.endswith(("and…", "more…"))


def test_a_message_is_never_cut_inside_a_command(rec):
    for i, n in enumerate(range(24, 32)):  # the cut falls behind the command, on each of its words, and before it
        rec.run("send", f"2026-12-28 10:{i:02d}", "refused", "word " * n + "run `autotrader live accept-holdings` now")
    runs = _section(rec.page("2026-12-28 18:40"), "runs")
    messages = [_words(x) for x in re.findall(r"<td class='muted full'>.*?</td>", runs)]
    assert len(messages) == 8 and all(m.endswith("…") for m in messages)
    assert "`" not in runs and set(re.findall("<code>(.*?)</code>", runs)) == {"autotrader live accept-holdings"}


def test_nothing_from_the_records_can_change_the_page(rec):
    bad = "<script>alert(1)</script>"
    rec.plan("2026-12-28", [f"A{bad}", f"B{bad}"], changed=True, summary=f"head {bad}\n  buy {bad}")
    rec.fill("2026-12-28", "buy", f"A{bad}", 20.0, 10.0)
    run = rec.run("send", "2026-12-28 10:00", "incomplete", bad)
    for s in "AB":
        rec.store.record_skip(run, "2026-12-28", f"{s}{bad}", "buy", bad, True)
    rec.run("evening", "2026-12-28 18:30", bad, bad)
    rec.run(bad, "2026-12-28 18:35", "sent", bad)
    rec.store.record_drill(bad, True, bad)
    for paused in (False, True):  # a pause takes the place of the reasons in the table
        rec.store.set_pause(paused, bad)
        html = rec.page("2026-12-28 18:40", {f"A{bad}": [10] * 5}, through="2026-12-28")
        assert html.count("<script") == 1 and "&lt;script&gt;" in html


def test_the_page_needs_nothing_from_outside(rec):
    """One file: it must open on any computer, and reading it must tell nobody anything."""
    _good_day(rec)
    html = rec.page("2026-12-28 18:40", {"A": [10] * 5}, through="2026-12-28")
    assert not re.search(r"https?:|\bsrc=|\bhref=|@import|url\(", html)


# ---------------------------------------------------------------- the chart, for a few days as well as for years

def _line(start, values):
    return pd.Series(np.asarray(values, dtype=float), index=pd.bdate_range(start, periods=len(values)))


def _texts(svg, css):
    """(x, y, text) of every label of one kind."""
    found = re.findall(rf'<text x="([\d.]+)" y="([\d.]+)" class="{css}"[^>]*>([^<]+)</text>', svg)
    return [(float(x), float(y), text) for x, y, text in found]


def test_a_small_range_gets_one_decimal():
    """In the first weeks the lines move by less than a point: whole numbers would repeat on the axis."""
    svg = line_chart_svg({"Paper account": _line("2026-12-24", [5000, 4990, 5012]),
                          "SPY": _line("2026-12-24", [600, 601, 600.6])})
    ticks = [text for _, _, text in _texts(svg, "tick")]
    assert len(ticks) == len(set(ticks)) >= 4 and all(re.fullmatch(r"\d+\.\d", t) for t in ticks)
    assert {text for _, _, text in _texts(svg, "label")} == {"Paper account 100.2", "SPY 100.1"}


def test_even_two_equal_days_get_different_axis_labels():
    svg = line_chart_svg({"Paper account": _line("2026-12-24", [5000, 5000])})
    ticks = [text for _, _, text in _texts(svg, "tick")]
    assert len(ticks) == len(set(ticks)) >= 4


@pytest.mark.parametrize("end", [100, 100.4, 101, 103, 108, 119, 140, 190, 325, 900])
def test_the_axis_has_round_evenly_spaced_numbers_and_100_among_them(end):
    """Rounded labels on uneven lines would read 100.0, 100.3, 100.6, and the start would sit beside its line."""
    svg = line_chart_svg({"Paper account": _line("2026-12-24", np.linspace(100, end, 30))})
    at = {float(text): y for _, y, text in _texts(svg, "tick")}
    steps = np.diff(sorted(at))
    assert 100 in at and 3 <= len(at) <= 8 and np.allclose(steps, steps[0])
    assert at[100] - 4 == pytest.approx(float(re.search(r'd="M[\d.]+,([\d.]+)', svg).group(1)), abs=0.11)


def test_a_large_range_keeps_whole_numbers():
    svg = line_chart_svg({"Rung 2 backtest": _line("2016-01-04", np.linspace(100, 325, 600))})
    assert all(text.isdigit() for _, _, text in _texts(svg, "tick")) and "Rung 2 backtest 325" in svg


def test_a_short_history_shows_its_first_and_last_day():
    svg = line_chart_svg({"Paper account": _line("2026-12-24", np.linspace(5000, 5100, 30))})
    assert [text for _, _, text in _texts(svg, "tick day")] == ["2026-12-24", "2027-02-03"]


def test_a_long_history_shows_its_years():
    svg = line_chart_svg({"Paper account": _line("2024-01-01", np.linspace(100, 150, 600))})
    assert [text for _, _, text in _texts(svg, "tick day")] == ["2024", "2025", "2026"]


@pytest.mark.parametrize("width", [760, 340])
def test_year_marks_never_touch_or_leave_the_chart(width):
    """This one starts a week before new year, so its first two marks would sit on top of each other."""
    marks = _texts(line_chart_svg({"SPY": _line("2015-12-24", np.linspace(100, 350, 2600))}, width=width), "tick day")
    assert len(marks) >= 4 and all(b[0] - a[0] >= 30 for a, b in zip(marks, marks[1:]))
    assert marks[-1][0] + 26 <= width


def test_names_at_the_line_ends_stay_apart_and_the_dots_stay_on_the_lines():
    names = "Paper account", "SPY", "SPMO"
    svg = line_chart_svg({n: _line("2026-12-24", [100, 101, 99]) for n in names}, height=300)
    ys = sorted(y for _, y, _ in _texts(svg, "label"))
    assert all(b - a >= 13.9 for a, b in zip(ys, ys[1:])) and ys[-1] <= 300 - 28 + 4  # above the dates
    dots = re.findall(r'<circle cx="[\d.]+" cy="([\d.]+)"', svg)
    assert len(dots) == 3 and len(set(dots)) == 1


def test_a_phone_gets_its_own_chart_with_the_names_above_it(rec):
    """The wide chart shrinks to letters of 4 pixels on a phone."""
    rec.fill("2026-12-28", "buy", "A", 20.0, 10.0)
    chart = _section(rec.page("2026-12-30 18:40", {"A": [10, 10, 11, 12, 12]}), "chart")
    wide, narrow = (re.search(rf'<div class="{c}">.*?</div>', chart, re.S).group(0) for c in ("wide", "narrow"))
    assert "Paper account 100.8" in _words(re.search('<p class="legend">.*?</p>', narrow, re.S).group(0))
    assert _texts(wide, "label") and not _texts(narrow, "label")
    assert int(re.search(r'viewBox="0 0 (\d+)', narrow).group(1)) <= 360


def test_the_page_shows_the_results_that_came_with_the_code(home, capsys):  # noqa: F811
    """The PC's own results folder was filled once, at set-up. New verdicts arrive with each release instead."""
    from autotrader import cli, config

    (home.dir / "results" / "rungs").mkdir(parents=True)
    (home.dir / "results" / "rungs" / "2.json").write_text(json.dumps({
        "rung": "2", "verdict": {"outcome": "pass", "provisional": True, "reasons": ["an old copy"]}}), encoding="utf-8")
    assert cli.main(["scoreboard", "build"]) == 0
    html = (home.dir / "site" / "index.html").read_text(encoding="utf-8")
    ours = json.loads((config.REPO_ROOT / "results" / "rungs" / "2.json").read_text(encoding="utf-8"))
    assert "an old copy" not in html and ours["verdict"]["reasons"][0] in _words(_section(html, "ladder"))
