import pandas as pd
import pytest

from autotrader.bench.portfolio import select_targets
from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.events import edgar, earnings

SUB = {
    "filings": {"recent": {
        "form": ["8-K", "10-Q", "8-K", "8-K", "4"],
        "items": ["2.02,9.01", "", "5.02", "2.02", ""],
        "filingDate": ["2024-11-01", "2024-11-01", "2024-09-01", "2024-08-01", "2024-07-01"],
        "acceptanceDateTime": ["2024-11-01T16:05:12.000Z", "2024-11-01T16:30:00.000Z", "2024-09-01T09:00:00.000Z",
                               "2024-08-01T16:10:00.000Z", "2024-07-01T12:00:00.000Z"],
    }, "files": []}
}


def test_earnings_dates_from_submissions():
    dates = edgar.earnings_dates_from_submissions(SUB)
    assert dates == [pd.Timestamp("2024-08-01"), pd.Timestamp("2024-11-01")]


def test_edgar_requires_user_agent():
    with pytest.raises(edgar.MissingUserAgent):
        edgar.EdgarClient(None)


def test_estimate_uses_only_past_dates():
    past = [pd.Timestamp(d) for d in ["2023-02-01", "2023-05-01", "2023-08-01", "2023-11-01", "2024-02-01"]]
    est = earnings.estimate_next(past, pd.Timestamp("2023-09-15"))
    assert est == pd.Timestamp("2023-10-30")  # Aug 1 + median(89, 92) days, using only dates known by then
    assert earnings.estimate_next(past[:1], pd.Timestamp("2023-03-01")) is None


def test_about_to_report_window():
    cal = TradingCalendar(pd.bdate_range("2024-01-01", "2024-12-31"))
    dates = {"X": [pd.Timestamp("2024-01-25"), pd.Timestamp("2024-04-25")],
             "Y": [pd.Timestamp("2024-02-20"), pd.Timestamp("2024-05-20")]}
    blocked = earnings.about_to_report(dates, pd.Timestamp("2024-07-19"), cal, window=5)
    assert blocked == {"X"}  # X expected about 2024-07-25; Y about 2024-08-19


def test_filter_blocks_buys_not_sells():
    p = load_declarations().portfolio
    scores = pd.Series({f"S{i:03d}": (i + 1) / 300 for i in range(300)})
    held = "S250"  # rank 0.84: kept even though it is about to report
    picked = select_targets(scores, [held], p, blocked={"S299", held})
    assert held in picked and "S299" not in picked and len(picked) == 25


def _curve(daily):
    idx = pd.bdate_range("2020-01-01", periods=len(daily))
    return pd.Series(5000 * (1 + pd.Series(daily, index=idx)).cumprod())


def test_filter_judged_as_risk_rule():
    import numpy as np
    from autotrader.events.run import evaluate_filter

    rng = np.random.default_rng(0)
    base = rng.normal(0.0005, 0.01, 1000)
    base[::100] = -0.06  # a few bad days
    softer = base.copy()
    softer[::100] = -0.03
    good = evaluate_filter(_curve(base), _curve(softer), max_cost_pp=0.5)
    assert good.outcome == "adopted"
    costly = evaluate_filter(_curve(base), _curve(softer - 0.0005), max_cost_pp=0.5)  # about 12 points a year of drag
    assert costly.outcome == "not_adopted"


def test_4b_report_says_not_testable(tmp_path):
    from autotrader.events.run import write_4b_report

    path = write_4b_report(tmp_path / "results", tmp_path / "RESULTS.md", "20261213T230000")
    text = path.read_text(encoding="utf-8")
    assert "not testable yet" in text.lower() and "archive" in text
