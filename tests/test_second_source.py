"""Invented records only. Each case mirrors one found in the 2016-2024 download."""
import numpy as np
import pandas as pd
import pytest

from autotrader.config import REPO_ROOT
from autotrader.data import second_source as ss


def terms(*rates, cusips=None, foreign=False):
    cusips = cusips or ["C1"] * len(rates)
    return [{"rate": r, "cusip": c, "foreign": foreign} for r, c in zip(rates, cusips)]


@pytest.mark.parametrize("rows, second, expected, basis", [
    (terms(5.0, foreign=True), 5.0, 5.0, "confirmed"),
    (terms(0.525, foreign=True), 0.70, 0.70, "restored_before_withholding"),       # 25% held back
    (terms(0.8619, foreign=True), 1.014, 1.014, "restored_before_withholding"),    # 15% held back
    (terms(0.9675), 1.29, 1.29, "restored_before_withholding"),                    # the flag was missing
    (terms(1.06, 1.06, cusips=["OLD", "NEW"]), 1.06, 1.06, "one_payment"),
    (terms(0.58, 0.20), 0.78, 0.78, "separate_payments"),
    (terms(0.075, 0.15), 0.15, 0.15, "one_payment"),                               # one row is the total
    (terms(0.48), 0.63552, 0.48, "kept_primary"),                                  # second source rescaled it
    (terms(0.30), None, 0.30, "single_source"),
    (terms(0.41, 0.41, cusips=["OLD", "NEW"]), None, 0.41, "one_payment"),
    (terms(0.17, foreign=True), None, 0.17, "single_source"),
])
def test_cash_is_settled_from_two_sources(rows, second, expected, basis):
    amount, why = ss.settle_cash(rows, second, None, pd.Timestamp("2021-05-03"))
    assert amount == pytest.approx(expected, abs=6e-4) and why == basis


def test_cash_without_enough_evidence_stays_blocked_unless_reviewed():
    d = pd.Timestamp("2024-02-01")
    assert ss.settle_cash(terms(3.0, 0.78), None, None, d) == (None, "different_amounts_need_review")
    assert ss.settle_cash(terms(3.0, 0.78), None, 3.78, d) == (3.78, "reviewed")
    # Withheld amounts first appear in 2023, so an unconfirmed foreign row after that is not trusted.
    assert ss.settle_cash(terms(0.5, foreign=True), None, None, d) == (None, "foreign_amount_unconfirmed")
    assert ss.settle_cash(terms(0.73, foreign=True), 0.073, None, d) == (None, "foreign_amount_conflicts")


def _bars(symbol, rows):
    f = pd.DataFrame(rows, columns=["date", "open", "close"])
    return f.assign(date=pd.to_datetime(f.date), symbol=symbol, high=f[["open", "close"]].max(axis=1),
                    low=f[["open", "close"]].min(axis=1), volume=1000)


def test_split_ratio_must_agree_with_the_opening_price():
    days = ["2018-11-12", "2018-11-13"]
    bars = pd.concat([_bars("GOOD", [(days[0], 100, 100), (days[1], 50, 50)]),
                      _bars("SPUN", [(days[0], 100, 100), (days[1], 54, 54)]),     # filed as 0.8, really a spin-off
                      _bars("LOST", [(days[0], 100, 100), (days[1], 72, 72)]),     # only the second source has it
                      _bars("NOISE", [(days[0], 100, 100), (days[1], 101, 101)]),  # a split that never happened
                      _bars("ALONE", [(days[0], 100, 100), (days[1], 63, 63)]),    # misfiled, no second source
                      _bars("BOGUS", [(days[0], 100, 100), (days[1], 101, 101)])])
    d = pd.Timestamp(days[1])
    first = {("GOOD", d): 2.0, ("SPUN", d): 0.8, ("NOISE", d): 0.88, ("ALONE", d): 1 / 3}
    second = {("GOOD", d): 2.0, ("SPUN", d): 1.837, ("LOST", d): 1.391, ("BOGUS", d): 0.02}
    ratios, audit = ss.settle_splits(first, second, bars)
    assert ratios[("GOOD", d)] == 2.0
    assert ratios[("SPUN", d)] == 1.837
    assert ratios[("LOST", d)] == 1.391
    assert ratios[("ALONE", d)] == pytest.approx(100 / 63)
    assert ("NOISE", d) not in ratios and ("BOGUS", d) not in ratios
    assert {a["symbol"]: a["basis"] for a in audit} == {
        "SPUN": "second_source_fits_price", "LOST": "second_source_only_fits_price",
        "ALONE": "price_implied", "NOISE": "dropped_no_price_move", "BOGUS": "second_source_rejected"}


def test_a_ticker_that_changed_owner_becomes_two_companies():
    bars = _bars("DOW", [("2017-08-30", 66, 66), ("2017-08-31", 66, 66), ("2019-04-02", 55, 55)])
    iv = pd.DataFrame({"symbol": ["DOW", "DOW"], "start": pd.to_datetime(["2016-01-01", "2019-04-02"]),
                       "end": pd.to_datetime(["2017-09-01", "2024-12-31"])})
    events = [{"type": "cash_dividends", "date": x, "date_basis": "ex_or_effective_date", "terms": {"symbol": "DOW", "id": x}}
              for x in ("2017-06-28", "2019-05-30")]
    owners = pd.DataFrame([("DOW", pd.Timestamp("2019-04-02"), "DOW/OLD", "", "x")], columns=ss.OWNER_COLS)
    b, v, e, aliases = ss.separate_owners(bars, iv, events, owners)
    assert b[b.symbol.eq("DOW/OLD")].date.max() == pd.Timestamp("2017-08-31")
    assert b[b.symbol.eq("DOW")].date.min() == pd.Timestamp("2019-04-02")
    assert dict(zip(v.symbol, v.end.dt.year)) == {"DOW/OLD": 2017, "DOW": 2024}
    assert [x["terms"]["symbol"] for x in e] == ["DOW/OLD", "DOW"] and aliases == {}


def test_an_old_owner_that_was_renamed_uses_its_successors_prices():
    # Ingersoll-Rand became TT in 2020 and Gardner Denver took over the IR ticker.
    bars = pd.concat([_bars("IR", [("2020-02-28", 32, 32), ("2020-03-03", 31, 31)]),
                      _bars("TT", [("2020-02-28", 129, 129), ("2020-03-03", 101, 101)])])
    iv = pd.DataFrame({"symbol": ["IR"], "start": pd.to_datetime(["2016-01-01"]), "end": pd.to_datetime(["2024-12-31"])})
    owners = pd.DataFrame([("IR", pd.Timestamp("2020-03-03"), "IR/OLD", "TT", "x")], columns=ss.OWNER_COLS)
    b, v, _, aliases = ss.separate_owners(bars, iv, [], owners)
    assert b[b.symbol.eq("IR/OLD")].close.tolist() == [129, 101] and aliases == {"IR/OLD": "TT"}
    assert b[b.symbol.eq("IR")].date.min() == pd.Timestamp("2020-03-03")
    assert v.set_index("symbol").loc["IR/OLD", "end"] == pd.Timestamp("2020-03-02")
    assert v.set_index("symbol").loc["IR", "start"] == pd.Timestamp("2020-03-03")


def test_prices_of_a_later_company_on_a_dead_ticker_are_dropped():
    bars = pd.concat([_bars("XL", [("2018-09-10", 57, 57), ("2018-09-11", 57, 57), ("2020-12-22", 19, 19)]),
                      _bars("MON", [("2021-03-01", 10, 10)]),
                      _bars("SMCI", [("2018-08-22", 15, 15), ("2020-01-14", 29, 29)]),
                      _bars("SPY", [("2018-08-22", 15, 15), ("2020-01-14", 29, 29)])])
    iv = pd.DataFrame({"symbol": ["XL", "MON", "SMCI"], "start": pd.to_datetime(["2016-01-01"] * 3),
                       "end": pd.to_datetime(["2018-09-12", "2018-06-07", "2024-12-31"])})
    out, dropped = ss.drop_later_owners(bars, iv)
    assert out[out.symbol.eq("XL")].date.max() == pd.Timestamp("2018-09-11")
    assert "MON" not in set(out.symbol) and (out.symbol == "SMCI").sum() == 2 and (out.symbol == "SPY").sum() == 2
    assert dropped == {"MON": 1, "XL": 1}


def test_records_from_before_a_company_took_the_ticker_are_dropped():
    # DOC was Physicians Realty until Healthpeak (PEAK) took the ticker in March 2024.
    ev = [{"type": "cash_dividends", "date": x, "terms": {"symbol": "DOC"}} for x in ("2023-06-30", "2024-05-16")]
    ev.append({"type": "cash_dividends", "date": "2023-05-18", "terms": {"symbol": "PEAK"}})
    iv = pd.DataFrame({"symbol": ["PEAK"], "start": pd.to_datetime(["2019-11-05"]), "end": pd.to_datetime(["2024-03-03"])})
    kept, dropped = ss.drop_previous_owner_records(ev, iv, {"PEAK": "DOC"})
    assert dropped == {("DOC", pd.Timestamp("2023-06-30"))} and [(e["terms"]["symbol"], e["date"]) for e in kept] == [("DOC", "2024-05-16"), ("PEAK", "2023-05-18")]


def test_dividends_only_the_second_source_has():
    day = pd.Timestamp
    bars = pd.concat([_bars("WELL", [("2016-02-05", 60, 60), ("2016-05-06", 61, 61), ("2016-08-05", 62, 62)]),
                      _bars("COR", [("2019-02-14", 85, 85), ("2019-03-28", 80, 80)])])
    second = {("WELL", day("2016-02-05")): 0.86, ("WELL", day("2016-05-09")): 0.86,  # no price on the 9th
              ("WELL", day("2016-08-05")): 0.86, ("COR", day("2019-03-28")): 1.10}
    booked = {("WELL", day("2016-08-04")), ("COR", day("2019-02-14"))}  # the same payment, a day apart
    previous_owner = {("COR", day("2019-03-28"))}                        # CoreSite's, not Cencora's
    assert ss.missing_dividends(second, booked, previous_owner, bars) == {("WELL", day("2016-02-05")): 0.86}


def test_repo_review_files_are_consistent():
    owners = ss.load_owners()
    assert owners.old_symbol.is_unique and owners.note.str.len().gt(0).all()
    reviews = ss.load_reviews()
    assert reviews and all(v > 0 for v in reviews.values())
    d = pd.read_csv(REPO_ROOT / "delistings.csv", comment="#", parse_dates=["last_date"])
    assert d.symbol.is_unique and d.last_date.lt("2025-01-01").all() and d.source.notna().all()
    assert set(d.reason) <= {"cash_takeover", "stock_takeover", "bankruptcy", "ticker_change", "other"}


def test_a_ticker_change_exits_at_the_last_price():
    from autotrader.bench.simulator import TAKEOVER_REASONS
    assert "ticker_change" in TAKEOVER_REASONS and "bankruptcy" not in TAKEOVER_REASONS
