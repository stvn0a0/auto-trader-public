import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from autotrader.data import alpaca_actions as ca, alpaca_history as h
from autotrader.research import alpaca_slots as slots


def test_calendar_matches_known_nyse_counts_and_exception_dates():
    c = h.expected_sessions()
    assert c[0] == pd.Timestamp("2016-01-04")
    assert c[-1] == pd.Timestamp("2024-12-31")
    assert pd.Series(c.year).value_counts().sort_index().tolist() == [252, 251, 251, 252, 253, 252, 251, 250, 252]
    for closed in ["2018-12-05", "2022-06-20", "2024-03-29", "2024-09-02"]:
        assert pd.Timestamp(closed) not in c
    assert pd.Timestamp("2021-12-31") in c


def test_transport_is_get_only_tls_no_redirect_and_no_2025(monkeypatch):
    calls = []
    class Conn:
        def __init__(self, host, port, **kw):
            assert (host, port) == ("data.alpaca.markets", 443)
            assert kw["context"].check_hostname
        def request(self, method, path, headers):
            assert method == "GET"
            assert path.startswith(h.BARS + "?")
            calls.append(path)
        def getresponse(self):
            return type("R", (), {"status": 302})()
        def close(self):
            pass
    monkeypatch.setattr(h.http.client, "HTTPSConnection", Conn)
    f = h.open_market_data("fixture", "do-not-print")
    params = {"start": "2016-01-01", "end": "2024-12-31", "asof": "2024-12-31",
              "feed": "sip", "adjustment": "raw"}
    for route, p in [(h.BARS, {**params, "end": "2025-01-01"}), (h.BARS, {**params, "feed": "iex"}),
                     (h.BARS, {**params, "asof": "2025-01-01"}), ("/v2/orders", params)]:
        with pytest.raises(h.DataError):
            f(route, p)
    assert not calls
    with pytest.raises(h.DataError, match="302"):
        f(h.BARS, params)
    assert len(calls) == 1


def test_resume_never_accepts_partial_pagination(tmp_path):
    seen = []
    def one(route, params):
        seen.append(params.get("page_token"))
        if seen[-1]:
            raise h.DataError("HTTP 429")
        return {"bars": {"SPY": []}, "next_page_token": "p2"}
    with pytest.raises(h.DataError, match="429"):
        h.checkpoint(tmp_path, h.BARS, {"symbols": "SPY"}, lambda x: x, one)
    assert not list(tmp_path.glob("*.json"))
    def two(route, params):
        return {"bars": {"SPY": []}}
    saved = h.checkpoint(tmp_path, h.BARS, {"symbols": "SPY"}, lambda x: x, two)
    assert seen == [None, "p2"]
    assert saved == h.checkpoint(tmp_path, h.BARS, {"symbols": "SPY"}, lambda x: x,
                                 lambda *_: pytest.fail("completed checkpoint must be reused"))


def test_later_price_is_refused_and_future_action_only_counted():
    with pytest.raises(h.DataError, match="outside"):
        h.normalize_bars({"SPY": [{"t": "2025-01-02T05:00:00Z"}]}, {"SPY"})
    out = h.normalize_actions({"cash_dividends": [
        {"ex_date": "2025-01-02", "process_date": "2024-12-30", "rate": "never interpret"}]},
        pd.Timestamp("2024-01-01"), h.END)
    assert out["events"] == [] and out["counts"] == {"ex_date_outside_study": 1}


def test_alias_requires_matching_independent_bars_and_keeps_cash_actions():
    days = pd.bdate_range("2024-03-01", periods=5)
    records = [(d, s, 100, 101, 99, 100, 2_000_000) for s in ("OLD", "NEW") for d in days]
    bars = pd.DataFrame(records, columns=h.BAR_COLS)
    iv = pd.DataFrame({"symbol": ["OLD", "NEW"], "start": [days[0], days[4]], "end": [days[3], h.END]})
    b, audit = h.reconcile_aliases(bars, iv, {"OLD": "NEW"})
    events = [action("evt-id", symbol="NEW", cash=1.25)]
    a, r, info = ca.settle(events, {"NEW", "OLD"}, {"OLD": "NEW"})
    assert len(b) == 10 and len(a) == 2 and len(r) == 0 and not info["unresolved_events"]
    assert audit[0]["matched_sessions"] == 4
    bars.loc[0, "close"] = 99
    with pytest.raises(h.DataError, match="disagree"):
        h.reconcile_aliases(bars, iv, {"OLD": "NEW"})


def test_local_mocked_build_and_cli_comparison_refuses_tampering(tmp_path, monkeypatch, capsys):
    c = h.expected_sessions()
    syms = ["AAPL", "NVDA"] + [f"FIX{i:03}" for i in range(478)] + ["SPY", "SPMO"]
    # Model pre-2025 data with stable raw bars, plus the expected split ratios and SPY cash dates.
    dates = c.repeat(len(syms))
    sym = np.tile(syms, len(c))
    counts = len(dates)
    close = np.full(counts, 100.0)
    for s, d, n in (("AAPL", "2020-08-31", 4), ("NVDA", "2021-07-20", 4), ("NVDA", "2024-06-10", 10)):
        close[(sym == s) & (dates >= pd.Timestamp(d))] /= n
    bars = pd.DataFrame({"date": dates, "symbol": sym, "open": close, "close": close,
                         "low": close * .99, "high": close * 1.01, "volume": np.full(counts, 2_000_000)})
    quarterly = pd.Series(c, index=c).groupby(c.to_period("Q")).last()
    actions = h.to_frame([[d, "SPY", "dividend", 1.0] for d in quarterly] + [
        ["2020-08-31", "AAPL", "split", 4], ["2021-07-20", "NVDA", "split", 4],
        ["2024-06-10", "NVDA", "split", 10]], h.ACT_COLS)
    membership = tmp_path / "members.csv"
    membership.write_text("ticker,start_date,end_date\n" + "".join(f"{s},2010-01-01,\n" for s in syms[:-2]), encoding="utf-8")
    renames = tmp_path / "renames.csv"
    renames.write_text("old_symbol,price_symbol,note\nOLD,NEW,fixture unrelated to active universe\n", encoding="utf-8")
    events = [action(f"fixture-{i}", symbol=r.symbol, cash=r.value, date=str(r.date.date()),
                     kind="cash_dividends" if r.kind == "dividend" else "forward_splits")
              for i, r in enumerate(actions.itertuples(index=False))]
    def mocked_collect(get, root, by_symbol):
        assert set(by_symbol) == set(syms)
        return bars, events, {}, []
    monkeypatch.setattr(h, "get_inputs", mocked_collect)
    def no_network(*args):
        pytest.fail("mocked snapshot should never use network")
    snapshot = tmp_path / "snapshot"
    manifest = h.build(no_network, snapshot, membership, renames)
    assert json.loads(manifest.read_text(encoding="utf-8"))["quality"]["spy_distribution_quarters"] == 36
    res = subprocess.run([sys.executable, "-m", "autotrader.research.alpaca_slots", "--snapshot", str(snapshot)],
                         text=True, encoding="utf-8", capture_output=True)
    # The fixture has all 36 quarters, but invented ex-dates and payments. The real CLI must refuse it.
    assert res.returncode == 2 and not res.stdout and "differ from State Street" in res.stderr

    # Use an independent test-only digest to exercise the successful synthetic CLI path in-process.
    # There is no production flag, file, or environment variable for changing the issuer pin.
    import hashlib
    from autotrader.data import spy_reference
    expected = [[d.date().isoformat(), "1.000000"] for d in quarterly]
    fixture_pin = hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(spy_reference, "CASH_SHA256", fixture_pin)
    assert slots.main(["--snapshot", str(snapshot)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["quality"]["spy_issuer_check"]["cash_sha256"] == fixture_pin
    assert out["start"] == "2017-01-06" and out["end"] == "2024-12-31"
    assert out["SPY"]["net_return"] == pytest.approx((1.01 ** 32) / 1.0005 - 1)
    assert out["SPY"]["max_drawdown"] == pytest.approx(1/1.0005 - 1)
    assert out["holdout_accessed"] is False
    assert "net_return_minus_spy" in out["portfolios_by_maximum_slots"]["50"]

    b = snapshot / "bars" / "alpaca-2016-2024.parquet"
    edited = bars.iloc[:5].copy()
    edited.loc[edited.index[0], "close"] = 99.5
    edited.to_parquet(b, index=False)
    with pytest.raises(h.DataError, match="hash differs"):
        slots.load_snapshot(snapshot)
    # Even a refreshed checksum can't authorize holdout dates.
    edited.loc[edited.index[0], "date"] = pd.Timestamp("2025-01-02")
    edited.to_parquet(b, index=False)
    m = json.loads(manifest.read_text(encoding="utf-8"))
    m["snapshot_sha256"]["bars"] = h.digest(b)
    manifest.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(h.DataError, match="outside"):
        slots.load_snapshot(snapshot)

    # A missing SPY quarterly action cannot be silently replaced with price-only SPY.
    monkeypatch.setattr(h, "get_inputs", lambda *_: (bars, events[1:], {}, []))
    with pytest.raises(h.DataError, match="36 study quarters"):
        h.build(no_network, tmp_path / "bad_snapshot", membership, renames)
    assert not (tmp_path / "bad_snapshot").exists()
    assert (tmp_path / "bad_snapshot.partial" / "validation.json").is_file()

def action(eid, symbol="F", cash=0.15, special=False, date="2023-02-10", kind="cash_dividends", **fields):
    terms = {"id": eid, "symbol": symbol, "cusip": "TEST-CUSIP", "currency": "USD",
             "special": special, "record_date": "2023-02-13", "payable_date": "2023-03-01",
             "process_date": date, "ex_date": date}
    if kind == "cash_dividends":
        terms["rate"] = cash
    if kind == "forward_splits":
        terms.update(old_rate=1, new_rate=cash)
    terms.update(fields)
    return {"type": kind, "date": date, "date_basis": "ex_or_effective_date", "terms": terms}


def test_reconcile_regular_and_special_ford_without_guessing_from_amount():
    regular = action("regular")
    special = action("special", cash=0.65, special=True)
    result, _, audit = ca.settle([regular, special, regular], {"F"}, {})
    assert result == [["2023-02-10", "F", "dividend", 0.80]]
    assert audit["counts"]["identical_event_id_repeats_ignored"] == 1
    assert audit["combined_cash_events"][0]["payment_categories"] == ["ordinary_dividend", "special_dividend"]
    assert not audit["unresolved_events"]
    # Same amount can be legitimate, but only when documented payment categories differ.
    same_amount_special = action("second-special", special=True)
    result, _, audit = ca.settle([regular, same_amount_special], {"F"}, {})
    assert result[0][-1] == 0.30
    assert not audit["unresolved_events"]


@pytest.mark.parametrize("amount", [0.15, 0.65])
def test_distinct_ids_same_category_do_not_imply_distinct_entitlements(amount):
    result, _, audit = ca.settle([action("one"), action("two", cash=amount)], {"F"}, {})
    assert not result
    pending = audit["unresolved_events"][0]
    assert pending["reason"] == "distinct_ids_do_not_prove_distinct_payment_entitlements"
    assert [x["terms"]["id"] for x in pending["provider_events"]] == ["one", "two"]


def test_same_provider_id_changed_terms_remains_unresolved():
    _, _, audit = ca.settle([action("same"), action("same", cash=0.65)], {"F"}, {})
    assert audit["unresolved_events"][0]["reason"] == "one_event_id_has_conflicting_terms"


def test_split_and_cash_same_day_not_applied_with_unknown_share_units():
    actions, _, audit = ca.settle(
        [action("split", kind="forward_splits", cash=4), action("cash")], {"F"}, {})
    assert not actions
    assert audit["unresolved_events"][0]["reason"] == "multiple_splits_or_cash_split_order_unverified"


def test_capital_gain_legs_must_not_overlap():
    # A fund can distribute documented long-term gains plus a normal dividend.
    ordinary = action("dividend")
    long_term = action("long", kind="capital_gains_distributions", long_term_rate=0.21)
    result, _, info = ca.settle([ordinary, long_term], {"F"}, {})
    assert result[0][-1] == 0.36 and not info["unresolved_events"]
    repeated_leg = action("new-long", kind="capital_gains_distributions", long_term_rate=0.21)
    assert ca.settle([ordinary, long_term, repeated_leg], {"F"}, {})[2]["unresolved_events"]


def test_non_cash_flags_use_existing_holding_and_outside_counterparties_are_counted():
    records = [
        action("spin", kind="spin_offs", source_symbol="F", new_symbol="NEW"),
        action("merger", kind="stock_mergers", acquiree_symbol="F", acquirer_symbol="BUYER"),
        action("foreign-merger", kind="cash_mergers", acquiree_symbol="OUTSIDE", acquirer_symbol="F"),
        action("reorg", kind="reorganizations", symbol="F"),
    ]
    actions, review, audit = ca.settle(records, {"F"}, {})
    assert not actions and not audit["unresolved_events"]
    assert {(r[1], r[2]) for r in review} == {
        ("F", "spin_offs"), ("F", "stock_mergers"), ("F", "reorganizations")}
    assert audit["counts"]["affected_symbol_outside_universe:cash_mergers"] == 1


def test_non_cash_process_date_only_keeps_identity_not_economic_values():
    collected = h.normalize_actions({"worthless_removals": [
        {"id": "done", "symbol": "F", "process_date": "2024-12-29", "rate": "not adjudicated"}]},
        pd.Timestamp("2024-01-01"), h.END)
    event = collected["events"][0]
    assert event["date_basis"] == "process_date_only"
    assert "rate" not in event["terms"]
    rows, review, _ = ca.settle(collected["events"], {"F"}, {})
    assert not rows and review == [["2024-12-29", "F", "worthless_removals", "process_date_only"]]


def test_v1_bars_reused_without_ever_reading_v1_action_records(tmp_path):
    from hashlib import sha256
    p = {"symbols": "SPY"}
    for route, raw in [(h.BARS, {"v1_bars": True}), (h.ACTIONS, {"flattened_actions": True})]:
        key = sha256(json.dumps(["alpaca-sip-preholdout-v1", route, p], sort_keys=True).encode()).hexdigest()
        (tmp_path / f"{key}.json").write_text(json.dumps({"route": route, "params": p, "normalized": raw}), encoding="utf-8")
    old_bars = h.checkpoint(tmp_path, h.BARS, p, lambda x: x, lambda *_: pytest.fail("must reuse v1 bars"))
    assert old_bars["normalized"] == {"v1_bars": True}
    calls = []
    def changed(route, p):
        calls.append(route)
        return {"corporate_actions": {"cash_dividends": [{"id": "new-record"}]}}
    new = h.checkpoint(tmp_path, h.ACTIONS, p, lambda x: x, changed)
    assert calls == [h.ACTIONS] and new["version"] == h.ACTION_CHECKPOINT_SCHEMA
    assert new["normalized"]["cash_dividends"][0]["id"] == "new-record"
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_review_exposure_uses_affected_holdings_and_keeps_uncertain_dates():
    from types import SimpleNamespace
    sessions = pd.bdate_range("2023-02-08", periods=5)
    result = SimpleNamespace(
        equity=pd.Series(5000.0, index=sessions),
        position_values=pd.DataFrame({"F": 30.0, "GM": 0.0}, index=sessions),
        holdings={sessions[1]: ["F"]},
    )
    events = pd.DataFrame([
        [sessions[2], "F", "spin_offs", "ex_or_effective_date"],
        [sessions[4], "F", "worthless_removals", "process_date_only"],
        [sessions[2], "GM", "cash_mergers", "ex_or_effective_date"],
    ], columns=h.REVIEW_COLS)
    assert [x["type"] for x in slots.unmodeled_exposure(events, result)] == ["spin_offs", "worthless_removals"]
