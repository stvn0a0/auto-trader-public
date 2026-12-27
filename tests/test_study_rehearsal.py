"""Invented data only; call the same entry point as the offline comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autotrader.data import alpaca_history as h, spy_reference
from autotrader.research import alpaca_slots as slots, slot_comparison
from tests.test_alpaca_history import action


@pytest.fixture(scope="module")
def invented(tmp_path_factory):
    root = tmp_path_factory.mktemp("invented")
    sessions = h.expected_sessions()
    members = ["AAPL", "NVDA"] + [f"SIM{i:03d}" for i in range(497)]
    names = members + ["OUT", "IN", "SPY", "SPMO"]
    membership = root / "members.csv"
    membership.write_text("ticker,start_date,end_date\n" + "".join(f"{s},2016-01-01,\n" for s in members)
                          + "OUT,2016-01-01,2019-12-31\nIN,2020-01-02,\n", encoding="utf-8")
    renames = root / "renames.csv"
    renames.write_text("old_symbol,price_symbol,note\nUNUSED,OTHER,unrelated\n", encoding="utf-8")
    # Both OUT and IN have full price histories and outrank the other 499.
    # Only the point-in-time member may appear in each week's targets.
    growth = np.r_[np.linspace(.00001, .0004, len(members)), .0008, .0009, .0001, .0001]
    growth[:2] = [.00079, .00078]  # hold both split names throughout
    closes = 400. * np.exp(np.arange(len(sessions))[:, None] * growth)
    closes[(sessions >= "2018-02-14") & (sessions < "2018-05-01")] *= .8
    opens = np.vstack([closes[0], closes[:-1]])
    quarters = pd.Series(sessions, index=sessions).groupby(sessions.to_period("Q")).last()
    cash_dates = [d.date().isoformat() for d in quarters]
    cash_dates[4] = "2017-01-09"  # no SPY entitlement on the day of entry
    cash = [("SPY", d, 1.) for d in cash_dates] + [
        ("OUT", "2017-02-15", 2.), ("OUT", "2020-01-06", 1.), ("IN", "2020-01-06", 1.)]
    events = [action(f"cash-{i}", symbol=s, date=d, cash=value) for i, (s, d, value) in enumerate(cash)]
    for s, d, ratio in (("AAPL", "2020-08-31", 4), ("NVDA", "2021-07-20", 4), ("NVDA", "2024-06-10", 10)):
        for prices in (opens, closes):
            prices[sessions >= d, names.index(s)] /= ratio
        events.append(action(f"split-{d}", symbol=s, date=d, cash=ratio, kind="forward_splits"))
    bars = pd.DataFrame({"date": sessions.repeat(len(names)), "symbol": np.tile(names, len(sessions)),
                         "open": opens.ravel(), "close": closes.ravel(),
                         "high": np.maximum(opens, closes).ravel(), "low": np.minimum(opens, closes).ravel(),
                         "volume": 2_000_000})
    snapshot = root / "snapshot"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(h, "get_inputs", lambda *_: (bars, events, {}, []))
        h.build(lambda *_: pytest.fail("network attempted"), snapshot, membership, renames)
    # Exactly as in the existing mocked CLI test: the real issuer pin is
    # never replaced outside the test process. No production override.
    pairs = [[d, "1.000000"] for d in cash_dates]
    pin = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
    return snapshot, pin


@pytest.fixture
def study(invented, monkeypatch):
    snapshot, pin = invented
    monkeypatch.setattr(spy_reference, "CASH_SHA256", pin)
    return snapshot


def reseal(source: Path, target: Path, dataset: str, change):
    """Test-only corrupt copy with an updated checksum; never alter the base snapshot."""
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for key in h.DATASETS:
        path = Path(key) / (manifest["stamp"] + ".parquet")
        (target / key).mkdir()
        if key == dataset:
            change(pd.read_parquet(source / path)).to_parquet(target / path, index=False)
            manifest["snapshot_sha256"][key] = h.digest(target / path)
        else:
            (target / path).hardlink_to(source / path)
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def without(frame, symbol, when):
    return frame[~(frame.symbol.eq(symbol) & frame.date.eq(pd.Timestamp(when)))]


@pytest.mark.parametrize("dataset,change,reason", [
    ("bars", lambda df: without(df, "SPY", "2018-02-14"), "SPY SIP is missing"),
    ("bars", lambda df: without(df, "SIM000", "2018-02-14"), "member-day"),
    ("bars", lambda df: df[df.date.ge(h.EVAL)], "SPY SIP is missing"),
    ("membership", lambda df: df.iloc[:5], "membership count"),
    ("membership", lambda df: df.assign(end=pd.Timestamp("2025-01-02")), "outside"),
    ("membership", lambda df: df.assign(start=pd.Timestamp("2015-12-31")), "outside"),
    ("membership", lambda df: pd.concat([df, df.iloc[:1]], ignore_index=True), "overlapping"),
    ("actions", lambda df: without(df, "AAPL", "2020-08-31"), "Expected AAPL split"),
    ("actions", lambda df: df.assign(kind="unsupported"), "SPY action type"),
    ("bars", lambda df: df.assign(volume=0), "non-trading volume"),
    ("calendar", lambda df: df.iloc[1:], "Verified calendar differs"),
    ("calendar", lambda df: df.assign(session=pd.Timestamp("2015-12-31")), "outside"),
])
def test_resealed_incomplete_inputs_never_reach_simulation(study, tmp_path, dataset, change, reason,
                                                          capsys, monkeypatch):
    reseal(study, tmp_path, dataset, change)
    monkeypatch.setattr(slots, "build_panel", lambda *_: pytest.fail("invalid data reached the model"))
    with pytest.raises(SystemExit) as stopped:
        slots.main(["--snapshot", str(tmp_path)])
    streams = capsys.readouterr()
    assert stopped.value.code == 2 and not streams.out and reason in streams.err


@pytest.mark.parametrize("key,bad", [("warmup_start", "2015-12-31"), ("evaluation_start", "2016-01-01"),
                                    ("end", "2025-01-02")])
def test_manifest_cannot_change_evaluation_window(study, tmp_path, key, bad):
    manifest = json.loads((study / "manifest.json").read_text(encoding="utf-8"))
    manifest[key] = bad
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(h.DataError, match="Unexpected study dates"):
        slots.load_snapshot(tmp_path)


def test_disclosed_member_gap_still_requires_review(study, tmp_path):
    # A correctly reported small gap remains review-only under the policy;
    # a stale manifest claiming complete coverage fails the check above.
    reseal(study, tmp_path, "bars", lambda df: without(df, "SIM000", "2018-02-14"))
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["quality"]["missing_member_days_by_symbol"] = {"SIM000": 1}
    total = 251 * 500
    manifest["quality"]["coverage_by_year"]["2018"] = (total - 1) / total
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert slots.compare(tmp_path)["status"] == "review_required_unmodeled_ranking_or_price_gaps"


def test_invented_pair_and_spy_through_comparison_entry_point(study, monkeypatch, capsys):
    # Observe the real score, fills and marks without replacing any calculations.
    runs = {}
    simulate, benchmark = slot_comparison.simulate, slots.spy_benchmark

    def trace(data, scores, decisions, decl, cost, **kw):
        assert len(data.sessions[data.sessions.year == 2016]) == 252
        assert scores.notna().sum(axis=1).eq(500).all()
        assert scores.loc[:"2019-12-31", "IN"].isna().all()
        assert scores.loc["2020-01-02":, "OUT"].isna().all()
        assert len(decisions) == 417 and cost == 5
        result = simulate(data, scores, decisions, decl, cost, **kw)
        runs[decl.portfolio.slots] = result
        return result

    def trace_spy(*args):
        runs["SPY"] = benchmark(*args)
        return runs["SPY"]

    monkeypatch.setattr(slot_comparison, "simulate", trace)
    monkeypatch.setattr(slots, "spy_benchmark", trace_spy)
    assert slots.main(["--snapshot", str(study)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "provisional_result"
    assert not report["holdout_accessed"]
    assert (report["start"], report["first_trade_session"], report["end"]) == (
        "2017-01-06", "2017-01-09", "2024-12-31")
    sessions = h.expected_sessions()
    idx = sessions[sessions >= "2017-01-06"]
    assert len(idx) == 2009
    fee, start = 5 / 10_000, 5_000
    assert report["starting_cash"] == start and report["one_way_cost_bps"] == 5

    # Independent split-neutral close paths: no simulator units, holdings,
    # corporate-action factors or TRI used to calculate expected equity.
    t = np.arange(len(sessions))[sessions >= idx[0]]
    shock = np.where((idx >= "2018-02-14") & (idx < "2018-05-01"), .8, 1.)
    def price(rate):
        return 400 * np.exp(t * rate) * shock

    def check(actual, expected, row):
        assert actual.index.equals(idx)
        np.testing.assert_allclose(actual, expected, rtol=1e-10)
        peak = worst = 0.
        for value in expected:
            peak = max(peak, value)
            worst = min(worst, (value - peak) / peak)
        assert worst < -.19
        assert row["max_drawdown"] == pytest.approx(worst)
        assert row["net_return"] == pytest.approx(expected[-1] / start - 1)

    # SPY buys at the first opening print. Its first distribution falls on
    # that entry date, so only subsequent quarter-end credits are owed.
    spy = price(.0001)
    quarter_end = set(pd.Series(idx, index=idx).groupby(idx.to_period("Q")).last().iloc[1:])
    assert len(quarter_end) == 31
    shares = start / (1 + fee) / spy[0]
    expected_spy = [start]
    for d, mark in zip(idx[1:], spy[1:]):
        if d in quarter_end:
            shares += shares / mark
        expected_spy.append(shares * mark)
    check(runs["SPY"], expected_spy, report["SPY"])

    # Stable monotone ranks make the only rebalance a scheduled index swap.
    # OUT gets one retained dividend and one ex-date sale credit. The new
    # buyer of IN gets no ex-date credit and cannot spend the sale credit.
    drip = idx.get_loc(pd.Timestamp("2017-02-15"))
    swap = idx.get_loc(pd.Timestamp("2020-01-06"))
    old, new = price(.0008), price(.0009)
    for cap in (25, 50):
        result = runs[cap]
        first = result.trades.iloc[:cap]
        assert first.side.eq("buy").all() and first.date.eq(idx[1]).all()
        assert first.value.eq(start / cap).all()
        assert set(first.symbol) >= {"OUT", "AAPL", "NVDA"} and "IN" not in set(first.symbol)
        rest = result.trades.iloc[cap:]
        assert list(zip(rest.date, rest.symbol, rest.side)) == [(idx[swap], "OUT", "sell"), (idx[swap], "IN", "buy")]
        rates = np.linspace(.00001, .0004, 499)
        held = np.stack([price(r) for r in [*rates[-(cap - 3):], .00079, .00078]])
        budget = start / cap / (1 + fee)
        stable = (budget * held / held[:, :1]).sum(axis=0)
        units = budget / old[0]
        credited = units * 2
        expected = stable + old * units
        units += credited / old[drip]
        expected[drip:swap] = stable[drip:swap] + old[drip:swap] * units
        sold = units * old[swap - 1]
        proceeds = sold * (1 - fee)
        buy = min(proceeds, (proceeds + stable[swap - 1] + units) / cap)
        cash = proceeds - buy + units
        expected[swap:] = stable[swap:] + new[swap:] * buy / (1 + fee) / new[swap - 1] + cash
        expected[0] = start
        row = report["portfolios_by_maximum_slots"][str(cap)]
        assert row["max_daily_holdings"] == cap
        assert row["dividend_reinvested"] == pytest.approx(credited)
        assert row["dividend_to_cash_after_exit"] == pytest.approx(units)
        assert row["costs_paid"] == pytest.approx(((start + buy) / (1 + fee) + sold) * fee)
        assert list(rest.value) == pytest.approx([sold, buy])
        check(result.equity, expected, row)
