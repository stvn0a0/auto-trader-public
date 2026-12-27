"""Synthetic, temporary rows only. The four close checks are public filing facts, not a dataset."""
import csv
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from autotrader.research import terminal_prices as prices
from tests.conftest import link_or_skip


def quote(date="2016-03-08", **changes):
    return {"date": date, "symbol": "CCE", "cusip": "19122T109", "listing_mic": "XNYS",
            "currency": "USD", "feed": "sip", "adjustment": "raw", "open": "10", "high": "500",
            "low": "1", "close": "48.96", "volume": "123456789", **changes}


def bard(date="2017-04-21", close="253.07", **changes):
    return quote(date, symbol="BCR", cusip="067383109", close=close, **changes)


def save(path, *rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=prices.HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return path, sha256(path.read_bytes()).hexdigest()


def run(tmp_path, *rows, symbol="CCE"):
    path, digest = save(tmp_path / "candidate.csv", *rows)
    return prices.screen(path, symbol, digest, details=True)


def test_old_cce_and_successor_are_never_one_security(tmp_path):
    result = run(tmp_path, quote(), quote("2016-03-31", close="50.7400"), quote("2016-05-27"),
                 quote("2016-05-28"), quote("2016-05-30"), quote("2016-05-31"),
                 quote("2016-05-31", cusip="G25839104"))
    assert result["status"] == "diagnostic_only_no_waiver"
    assert result["comparison_sessions"] == 102 and result["unflagged_sessions"] == 3
    assert result["absent_sessions"] == 99 and result["rows_outside_grid"] == 4
    assert result["row_flag_counts"]["not_a_session"] == 2
    assert result["row_flag_counts"]["at_or_after_suspension"] == 2
    assert result["row_flag_counts"]["received_security_not_old_share"] == 1
    assert result["row_flag_counts"]["duplicate_date"] == 2
    assert result["legal_close"] == "2016-05-28" and result["suspended_at_open"] == "2016-05-31"
    assert {x["status"] for x in result["filing_checks"].values()} == {"close_agrees_only"}
    assert not result["snapshot_created"] and not result["backtest_run"] and not result["corrections_applied"]


def test_bard_halt_does_not_define_last_trade_or_let_bd_fill_the_gap(tmp_path):
    out = run(tmp_path, bard(), bard("2017-06-29", "314.89"), bard("2017-12-29"), bard("2018-01-02"),
              quote("2017-12-28", symbol="BDX", cusip="075887109"), symbol="BCR")
    assert out["comparison_sessions"] == 502 and out["unflagged_sessions"] == 2
    assert out["flagged_sessions_in_grid"] == 1 and out["absent_sessions"] == 499
    assert "2017-12-28" not in out["absent_dates"]  # present but flagged, not counted twice
    assert out["suspended_at_open"] is None and out["rows_outside_grid"] == 2
    assert out["row_flag_counts"] == {"wrong_symbol": 1, "received_security_not_old_share": 1,
                                      "closing_day_needs_trade_evidence": 1, "after_legal_close": 1}
    assert [x["status"] for x in out["filing_checks"].values()] == ["close_agrees_only"] * 2


@pytest.mark.parametrize("field,value,flag", [
    ("cusip", "G25839104", "received_security_not_old_share"),
    ("cusip", "", "wrong_or_missing_cusip"), ("cusip", "19122T10", "wrong_or_missing_cusip"),
    ("symbol", "CCEP", "wrong_symbol"), ("listing_mic", "XLON", "check_listing_mic"),
    ("currency", "EUR", "check_currency"), ("feed", "venue_only", "check_feed"),
    ("adjustment", "split", "check_adjustment"), ("volume", "0", "no_positive_share_volume"),
    ("volume", "1.5", "no_positive_share_volume"), ("volume", "", "no_positive_share_volume"),
    ("open", "", "missing_or_invalid_price"), ("open", "0", "missing_or_invalid_price"),
    ("high", "NaN", "missing_or_invalid_price"), ("low", "-1", "missing_or_invalid_price"),
    ("low", "Infinity", "missing_or_invalid_price"), ("open", "1e1", "missing_or_invalid_price"),
    ("close", "48.9600000000000000001", "missing_or_invalid_price"),
    ("high", "48.959999999999999999", "inconsistent_ohlc"), ("low", "10.01", "inconsistent_ohlc"),
])
def test_stale_conflicting_or_incomplete_rows_cannot_match_a_close(tmp_path, field, value, flag):
    result = run(tmp_path, quote(**{field: value}))
    assert result["row_flag_counts"] == {flag: 1} and result["unflagged_sessions"] == 0
    assert result["filing_checks"]["2016-03-08"]["status"] == "not_comparable"
    assert result["filing_checks"]["2016-03-31"]["status"] == "absent_in_export"


@pytest.mark.parametrize("conflicting", [quote(), quote(close="90"), quote(cusip="G25839104")])
def test_duplicates_in_either_order_invalidate_both_rows(tmp_path, conflicting):
    for rows in [(quote(), conflicting), (conflicting, quote())]:
        result = run(tmp_path, *rows)
        assert result["flagged_rows"] == 2 and result["flagged_sessions_in_grid"] == 1
        assert result["row_flag_counts"]["duplicate_date"] == 2 and result["unflagged_sessions"] == 0
        assert result["filing_checks"]["2016-03-08"]["status"] == "not_comparable"


@pytest.mark.parametrize("close", ["185.29", "317.00", "253.070000000000000001"])
def test_acquirer_price_implied_consideration_and_near_matches_differ(tmp_path, close):
    result = run(tmp_path, bard(close=close), symbol="BCR")
    assert result["filing_checks"]["2017-04-21"]["status"] == "differs_for_review"
    assert result["row_flag_counts"] == {"filing_close_differs": 1}
    assert result["unflagged_sessions"] == 0 and close not in json.dumps(result)


def test_repeated_ohlcv_uses_session_order_and_requires_all_fields(tmp_path):
    out = run(tmp_path, quote(), quote("2016-03-07", close="48.9600"), quote("2016-03-04", volume="54321"),
              quote("2016-03-09"), quote("2016-03-11"))
    assert out["row_flag_counts"] == {"same_ohlcv_as_previous_session": 2}
    assert [row["date"] for row in out["issues"]] == ["2016-03-08", "2016-03-09"]
    assert out["filing_checks"]["2016-03-08"]["status"] == "not_comparable"
    assert out["unflagged_sessions"] == 3


def test_full_synthetic_grid_still_offers_no_waiver(tmp_path):
    days = [d.date().isoformat() for d in prices.h.expected_sessions() if d.date().isoformat() < "2016-05-28"]
    out = run(tmp_path, *(quote(d, close="50.74" if d == "2016-03-31" else "48.96", volume=str(i))
                          for i, d in enumerate(days, 1)))
    assert out["unflagged_sessions"] == out["comparison_sessions"] == 102
    assert not out["issues"] and not out["absent_dates"]
    assert out["status"] == "diagnostic_only_no_waiver" and not out["snapshot_created"]


def test_public_cli_redacts_input_and_does_not_change_files(tmp_path, capsys):
    path, digest = save(tmp_path / "private.csv", quote(cusip="PRIVATE", close="99.123456"))
    args = ["--symbol", "CCE", "--csv", str(path), "--sha256", digest]
    assert prices.main(args) == 0
    output = capsys.readouterr().out
    assert all(x not in output for x in ["PRIVATE", "99.123456", "123456789", str(path)])
    assert "issues" not in json.loads(output)
    assert prices.main(args + ["--details"]) == 0
    assert json.loads(capsys.readouterr().out)["issues"] == [
        {"line": 2, "date": "2016-03-08", "flags": ["wrong_or_missing_cusip"]}]
    assert list(tmp_path.iterdir()) == [path] and sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("problem", ["hash", "link", "empty", "header", "width", "oversized", "bad_utf8",
                                     "2015-12-31", "2025-01-02", "20160308", "2016-02-31", "2016-03-08T00:00"])
def test_bad_local_inputs_fail_closed_without_disclosing_fields(tmp_path, capsys, problem):
    path, digest = save(tmp_path / "evidence.csv", quote(close="77.445566"))
    if problem == "hash":
        path.write_bytes(path.read_bytes() + b"\n")
    elif problem == "link":
        link = tmp_path / "linked.csv"
        link_or_skip(link, path)
        path = link
    elif problem == "empty":
        path, digest = save(path)
    elif problem in {"header", "width", "oversized", "bad_utf8"}:
        raw = path.read_bytes()
        path.write_bytes({"header": raw.replace(b"cusip", b"symbol"), "width": raw + b"2016-03-09,CCE\n",
                          "oversized": b"x" * 2_000_001, "bad_utf8": raw + b"\xff"}[problem])
        digest = sha256(path.read_bytes()).hexdigest()
    else:
        path, digest = save(path, quote(problem, close="77.445566"))
    with pytest.raises(SystemExit) as exc:
        prices.main(["--symbol", "CCE", "--csv", str(path), "--sha256", digest])
    output = capsys.readouterr()
    assert exc.value.code == 2 and not output.out and "Screen stopped" in output.err
    assert "77.445566" not in output.err and str(path) not in output.err


def test_declared_lock_is_checked_before_opening_input(monkeypatch):
    monkeypatch.setattr(prices, "load_declarations",
                        lambda _: SimpleNamespace(lock=SimpleNamespace(start=prices.h.END)))
    monkeypatch.setattr(prices, "read_bytes", lambda *args: pytest.fail("must not read the input"))
    with pytest.raises(prices.h.DataError, match="overlaps"):
        prices.screen(None, "BCR", "0" * 64)
