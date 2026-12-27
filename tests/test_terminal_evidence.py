"""Synthetic replay data only. No network, credentials, broker or price files."""
from copy import deepcopy

import pytest

from autotrader.data import alpaca_actions as ca
from autotrader.research.action_checkpoints import _cases
from autotrader.research.terminal_evidence import terminal_review


def event(symbol="BCR"):
    # Synthetic provider payloads. Values cross-check the separate public facts.
    if symbol == "BCR":
        old, close, new, received, shares, cash = "067383109", "2017-12-29", "BDX", "075887109", 0.5077, 222.93
    else:
        old, close, new, received, shares, cash = "19122T109", "2016-05-28", "CCE", "G25839104", 1, 14.50
    return {"type": "stock_and_cash_mergers", "date": close, "date_basis": "ex_or_effective_date",
            "terms": {"id": "fixture-" + symbol, "acquiree_symbol": symbol, "acquiree_cusip": old,
                      "acquirer_symbol": new, "acquirer_cusip": received, "currency": "USD",
                      "acquiree_rate": 1, "acquirer_rate": shares, "cash_rate": cash,
                      "effective_date": close, "process_date": close}}


def row(entries, symbol="BCR"):
    return next(r for r in terminal_review(entries)["rows"] if r["symbol"] == symbol)


def test_agreeing_fields_never_settle_or_suppress_warning():
    entries = [event(), event("CCE")]
    before = deepcopy(entries)
    result = terminal_review(entries)
    assert result["counts"] == {"literal_fields_agree_only": 2}
    assert result["status"] == "diagnostic_only_no_waiver" and before == entries
    assert result["rows"][1]["same_ticker_new_security"]
    details = []
    modeled, warnings, _ = ca.settle(entries, {"CCE", "BCR"}, {}, review_details=details)
    assert modeled == [] and len(warnings) == len(details) == 2
    cases = _cases("unmodeled", details)
    for case, record in zip(cases, result["rows"], strict=True):
        assert record["checks"][0]["event_sha256"] == case["provider_events"][0]["event_sha256"]


@pytest.mark.parametrize("field,bad", [
    ("acquiree_symbol", "OTHER"), ("acquirer_symbol", "CCEP"), ("acquiree_cusip", "G25839104"),
    ("acquirer_cusip", "19122T109"), ("acquiree_rate", True), ("acquirer_rate", 1.00000000001),
    ("cash_rate", 14.5000000001), ("cash_rate", "14.50"), ("currency", "EUR"),
])
def test_same_ticker_does_not_hide_changed_security_or_amount(field, bad):
    e = event("CCE")
    e["terms"][field] = bad
    out = row([e], "CCE")
    assert out["status"] == "differences_for_review"
    assert out["checks"][0]["conflicting"] == [field]


def test_suspension_is_not_legal_completion_or_a_bar():
    e = event("CCE")
    e["terms"]["effective_date"] = e["date"] = "2016-05-31"
    out = row([e], "CCE")
    assert out["legal_close"] == "2016-05-28" and out["suspended_at_open"] == "2016-05-31"
    assert out["checks"][0]["conflicting"] == ["effective_date"]
    assert out["checks"][0]["review_flags"] == ["event_date_differs_from_legal_close"]
    assert "last_date" not in out


def test_bard_halt_date_does_not_supply_missing_units_or_vwap():
    e = event()
    del e["terms"]["cash_rate"]
    out = row([e])
    assert out["status"] == "incomplete_fields" and out["suspended_at_open"] is None
    assert out["checks"][0]["missing"] == ["cash_rate"]
    assert "cash_rate" not in e["terms"]


def test_unknown_time_inverted_roles_and_split_legs_are_not_merged():
    e = event()
    e["terms"] = {"id": "fixture", "acquirer_symbol": "BCR", "process_date": "2017-12-28"}
    e.update(date="2017-12-28", date_basis="process_date_only", type="cash_mergers")
    check = row([e])["checks"][0]
    assert check["review_flags"] == ["action_type", "process_only"]
    assert check["conflicting"] == ["acquirer_symbol"] and "effective_date" in check["missing"]
    other = event()
    other["type"] = "stock_mergers"
    assert row([e, other])["status"] == "multiple_candidates"


def test_only_identical_valid_id_repeats_coalesce_across_the_entire_replay():
    e = event()
    out = row([e, deepcopy(e)])
    assert out["identical_repeats"] == 1 and out["status"] == "literal_fields_agree_only"
    other = event("CCE")
    other["terms"]["id"] = e["terms"]["id"]
    assert row([e, other])["checks"][0]["review_flags"] == ["event_identity"]
    del e["terms"]["id"]
    assert row([e, e])["status"] == "multiple_candidates"


def test_extra_movements_ex_date_and_different_ids_remain_visible():
    e = event()
    e["terms"].update(ex_date="2017-12-28", stock_movements=[{"symbol": "OTHER"}])
    e["date"] = "2017-12-28"
    out = row([e])
    assert out["status"] == "differences_for_review"
    flags = out["checks"][0]["review_flags"]
    assert "additional_stock_movements" in flags and "ex_date_differs_from_legal_close" in flags
    another = deepcopy(e)
    another["terms"]["id"] = "other-id"
    assert row([e, another])["status"] == "multiple_candidates"


def test_misclassified_cash_on_boundary_but_not_successor_dividend():
    unrelated = {"type": "cash_dividends", "date": "2017-01-03", "date_basis": "ex_or_effective_date",
                 "terms": {"symbol": "CCE", "cusip": "G25839104", "id": "other", "ex_date": "2017-01-03"}}
    assert row([unrelated], "CCE")["status"] == "no_candidate_identified"
    duplicate = deepcopy(unrelated)
    duplicate["terms"]["ex_date"] = duplicate["date"] = "2016-05-31"
    duplicate["terms"]["id"] = "cash"
    assert row([event("CCE"), duplicate], "CCE")["status"] == "multiple_candidates"
