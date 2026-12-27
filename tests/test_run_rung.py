import json

import pandas as pd

from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.research.explog import ExperimentLog
from autotrader.research.lock import Lock
from autotrader.research.run import run_rung
from autotrader.signals.registry import FeatureContext
from tests.conftest import synthetic_panel


def test_run_rung_end_to_end_on_synthetic_panel(tmp_path):
    decl = load_declarations()
    p = synthetic_panel(n_days=700, n_stocks=60, seed=9, start="2015-01-02")
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    ctx = FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)
    cal = TradingCalendar(p.sessions)
    log = ExperimentLog(tmp_path / "experiments.jsonl")
    rep = run_rung(ctx, cal, "2", decl, Lock(decl.lock, tmp_path / "lock.json"), log, stamp="20261213T220000",
                   randoms_n=5, results_dir=tmp_path / "results", results_doc=tmp_path / "RESULTS.md",
                   benchmarks=(p.symbols[0],), data_label="synthetic")
    assert rep.verdict.outcome in {"pass", "fail", "cannot_tell"}
    assert rep.verdict.provisional
    md = (tmp_path / "results" / "rungs" / "2.md").read_text(encoding="utf-8")
    assert "Verdict" in md and "provisional" in md.lower() and "not financial advice" in md.lower()
    data = json.loads((tmp_path / "results" / "rungs" / "2.json").read_text(encoding="utf-8"))
    assert set(data["rules"]) == {"1", "2", "3", "4", "5"}
    assert log.trials("2") == 1
    assert "Rung 2" in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")


def test_ladder_compares_on_identical_dates(tmp_path):
    from autotrader.research.run import run_ladder

    decl = load_declarations()
    p = synthetic_panel(n_days=700, n_stocks=60, seed=10, start="2015-01-02")
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    ctx = FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)
    cal = TradingCalendar(p.sessions)
    start = p.sessions[400]
    new_scores = ctx.score_frame("2", p.sessions[p.sessions >= start])  # identical to rung 2: cannot replace it
    res = run_ladder(ctx, cal, decl, Lock(decl.lock, tmp_path / "lock.json"),
                     ExperimentLog(tmp_path / "e.jsonl"), "20261213T230000", tmp_path / "results",
                     tmp_path / "RESULTS.md", new_scores, start=start)
    assert res.outcome == "no_detectable_improvement"
    assert (tmp_path / "results" / "rungs" / "ladder_3_vs_2.md").exists()


def test_open_lock_computes_rule5_and_keeps_rules_1_to_4_before_the_lock(tmp_path):
    decl = load_declarations()
    p = synthetic_panel(n_days=820, n_stocks=60, seed=12, start="2022-09-01")  # runs into mid-2025
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    ctx = FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)
    cal = TradingCalendar(p.sessions)
    lock = Lock(decl.lock, tmp_path / "lock.json")
    lock.open_once(["1", "1b", "2", "3"], stamp="20270101T000000")
    rep = run_rung(ctx, cal, "2", decl, lock, ExperimentLog(tmp_path / "e.jsonl"), "20270101T010000",
                   randoms_n=3, results_dir=tmp_path / "results", results_doc=tmp_path / "RESULTS.md",
                   benchmarks=(p.symbols[0],), data_label="free-data stage (yfinance)")
    assert pd.Timestamp(rep.numbers["window"][1]) < pd.Timestamp("2025-01-01")
    r5 = rep.rules["5"]
    assert r5["outcome"] in {"met", "not_met"}
    assert "false_pass_rate" in r5["numbers"] and "useless strategy" in r5["text"]
    assert rep.verdict.provisional  # free data stays provisional even after the lock opens


def test_opening_the_lock_leaves_the_years_before_it_as_they_were(tmp_path):
    """The last decisions of 2024 are judged by prices of 2025, so they belong to neither period."""
    from autotrader.research.run import evaluation_window, ic_series, locked_window

    decl = load_declarations()
    p = synthetic_panel(n_days=820, n_stocks=60, seed=12, start="2022-09-01")  # runs into 2025
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    ctx = FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)
    cal = TradingCalendar(p.sessions)
    h = decl.rules.horizon_sessions
    lock = Lock(decl.lock, tmp_path / "lock.json")
    # 21 sessions apart, so that one of the dates is the last session before the lock
    start = cal.offset(cal.previous(decl.lock.start), -12 * h)
    start, end = evaluation_window(decl, lock, cal, start)

    def before_the_lock():
        return (ic_series(ctx, cal, lock, "2", start, end, h),
                ic_series(ctx, cal, lock, "3", start, end, h, scores=ctx.score_frame("2", cal.between(start, end))))

    closed = before_the_lock()
    lock.open_once(["1", "1b", "2", "3"], stamp="20270101T000000")
    for was, now in zip(closed, before_the_lock()):
        pd.testing.assert_series_equal(now, was)
        assert len(was) and cal.offset(now.index[-1], 1 + h) < decl.lock.start
    rule5 = ic_series(ctx, cal, lock, "2", *locked_window(decl, cal), h)
    assert len(rule5) and rule5.index[0] >= decl.lock.start


def test_randoms_cache_uses_corrected_prices_and_keeps_matching_hits(tmp_path, monkeypatch):
    from autotrader.panel import with_frames
    from autotrader.research import run

    decl = load_declarations()
    p = synthetic_panel(n_days=500, n_stocks=40, seed=7, with_actions=False)
    iv = pd.DataFrame({"symbol": p.symbols, "start": p.sessions[0], "end": pd.NaT})
    # A ticker correction can replace an entire price history without changing the
    # symbol list, calendar, or eligibility. Compare warm and cold runs on that input.
    old, new = p.symbols[3:5]
    corrected = with_frames(p, **{
        col: getattr(p, col).assign(**{old: getattr(p, col)[new]})
        for col in ("open", "high", "low", "close", "volume")
    })
    lock = Lock(decl.lock, tmp_path / "lock.json")
    log = ExperimentLog(tmp_path / "experiments.jsonl")
    calls = []
    original = run.random_portfolios

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(run, "random_portfolios", counted)

    def evaluate(panel, folder):
        ctx = FeatureContext(panel, iv, decl, market=p.symbols[0], min_dollar_volume=0.0)
        report = run_rung(ctx, TradingCalendar(p.sessions), "2", decl, lock, log, stamp="20261213T220000",
                          randoms_n=4, results_dir=tmp_path / folder, results_doc=tmp_path / "RESULTS.md",
                          benchmarks=(p.symbols[0],), data_label="synthetic")
        return report.numbers["random_portfolios"]

    before = evaluate(p, "warm")
    assert evaluate(p, "warm") == before
    assert len(calls) == 1
    after = evaluate(corrected, "warm")
    assert len(calls) == 2
    assert after == evaluate(corrected, "fresh")
    assert after["cache_key"] != before["cache_key"]
    assert log.entries()[-1]["randoms_cache_key"] == after["cache_key"]
    assert log.trials("2") == 1 and not lock.is_open()


def test_randoms_key_tracks_eligibility_and_equity_without_hashing_future_prices():
    from dataclasses import replace

    from autotrader.bench.simulator import BenchData
    from autotrader.research.run import _randoms_key

    decl = load_declarations()
    dates = pd.bdate_range("2020-01-01", periods=8)
    prices = pd.DataFrame({"A": 10.0, "B": 20.0}, index=dates)
    elig = pd.DataFrame(True, index=dates[:6:2], columns=prices.columns)

    def key(frame=prices, mask=elig, settings=decl):
        data = BenchData.from_frames(frame, frame)
        return _randoms_key(data, mask, settings, settings.costs.one_way_bps, 4, dates[5])

    baseline = key()
    assert key(prices.iloc[:6]) == baseline  # appending later sessions cannot change the key
    assert key(mask=elig.assign(A=False)) != baseline
    assert key(mask=elig[["B", "A"]]) != baseline  # RNG draws follow column order
    assert key(settings=replace(decl, live=replace(decl.live, paper_equity=10000))) != baseline
