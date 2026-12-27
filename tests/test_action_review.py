"""No market downloads, keys, prices from the study, or copied distribution data."""
from collections import defaultdict
from copy import deepcopy
import csv
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from autotrader.data import alpaca_history as h, spy_reference as spy
from autotrader.research import action_checkpoints as cp, action_evidence as evidence, action_review as cli
from tests.conftest import link_or_skip


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def fake_reference():
    dates = h.expected_sessions()
    days = pd.Series(dates, index=dates).groupby(dates.to_period("Q")).first()
    return [spy.Distribution(str(t.date()), str(t.date()), str(t.date() + timedelta(days=30)), f"5.{i:06d}", i + 2)
            for i, t in enumerate(days)]


def workbook(path, rows, *, formula=False, cap_gain="", cusip=spy.CUSIP):
    """Generate the shared-string layout in memory; the amount pin is set independently."""
    def us(text):
        return date.fromisoformat(text).strftime("%m/%d/%Y")

    strings = []
    data = [list(spy.HEADER)]
    data.extend([["Fixture", "SPY", cusip, us(x.ex), us(x.record), us(x.payable), x.cash, cap_gain, "", "Quarterly"]
                 for x in rows])
    # The importer must not interpret other funds or amounts outside its study.
    data.append(["Other", "NOTSPY", "FAKE", "01/02/2020", "", "", "not a distribution", "", "", ""])
    data.append(["Fixture", "SPY", cusip, "01/02/2025", "", "", "must not parse", "", "", ""])
    xml = []
    for num, row in enumerate(data, 1):
        cells = []
        for col, text in zip("ABCDEFGHIJ", row, strict=True):
            strings.append(f"<si><t>{text}</t></si>")
            f = "<f>2+3</f>" if formula and col == "G" and num == 2 else ""
            cells.append(f'<c r="{col}{num}" t="s">{f}<v>{len(strings)-1}</v></c>')
        xml.append(f'<row r="{num}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    with ZipFile(path, "w") as book:
        book.writestr("xl/workbook.xml", f'<workbook {ns}><sheets><sheet name="dividend"/></sheets></workbook>')
        book.writestr("xl/sharedStrings.xml", f'<sst {ns}>{"".join(strings)}</sst>')
        book.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData>{"".join(xml)}</sheetData></worksheet>')
    return path


@pytest.fixture
def issuer(tmp_path, monkeypatch):
    rows = fake_reference()
    monkeypatch.setattr(spy, "TERMS_SHA256", digest([[x.ex, x.record, x.payable, x.cash] for x in rows]))
    monkeypatch.setattr(spy, "CASH_SHA256", digest([[x.ex, x.cash] for x in rows]))
    return workbook(tmp_path / "fixture.xlsx", rows), rows


def test_source_projection_not_a_moving_workbook_hash(issuer, capsys):
    path, rows = issuer
    assert cli.main(["--spy-workbook", str(path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "issuer_reference_only"
    assert summary["spy_reference"]["verified_quarters"] == 36 and not summary["prices_read"]
    a, previous = spy.read_issuer(path)
    assert a == rows
    workbook(path, rows[::-1])
    b, current = spy.read_issuer(path)
    assert current["workbook_sha256"] != previous["workbook_sha256"]
    assert current["terms_sha256"] == previous["terms_sha256"]
    assert b[0].row == 37 and b[0].cash == rows[0].cash


@pytest.mark.parametrize("change", ["cash", "payable", "extra", "missing", "formula", "capital_gain", "cusip"])
def test_source_changes_rejected(issuer, change):
    from dataclasses import replace
    path, rows = issuer
    opts = {}
    if change == "cash":
        rows[0] = replace(rows[0], cash="5.000001")
    elif change == "payable":
        rows[0] = replace(rows[0], payable=rows[1].record)
    elif change == "extra":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "formula":
        opts["formula"] = True
    elif change == "capital_gain":
        opts["cap_gain"] = "0.000001"
    else:
        opts["cusip"] = "123456789"
    with pytest.raises(h.DataError):
        spy.read_issuer(workbook(path, rows, **opts))


@pytest.mark.parametrize("change", ["wrong_day", "cash", "sub_micro", "missing", "duplicate", "extra", "split"])
def test_exact_snapshot_not_just_quarter_count(issuer, change):
    _, rows = issuer
    actions = h.to_frame([[x.ex, "SPY", "dividend", float(x.cash)] for x in rows], h.ACT_COLS)
    assert spy.check_snapshot(actions)["verified_ex_dates_and_amounts"] == 36
    if change == "wrong_day":
        actions.at[0, "date"] = h.expected_sessions()[1]
    elif change == "cash":
        actions.at[0, "value"] += .000001
    elif change == "sub_micro":
        actions.at[0, "value"] += .0000001
    elif change == "missing":
        actions = actions.iloc[1:]
    elif change == "duplicate":
        actions.at[0, "date"] = actions.at[1, "date"]
    elif change == "extra":
        actions.loc[len(actions)] = [h.expected_sessions()[1], "SPY", "dividend", 1.0]
    else:
        actions.at[0, "kind"] = "split"
    with pytest.raises(h.DataError):
        spy.check_snapshot(actions)


def spy_event(row):
    terms = {"symbol": "SPY", "cusip": spy.CUSIP, "isin": spy.ISIN, "currency": "USD",
             "rate": float(row.cash), "id": f"fixture-{row.row}", "ex_date": row.ex, "record_date": row.record,
             "payable_date": row.payable, "process_date": row.ex}
    return {"type": "cash_dividends", "terms": terms, "date": row.ex, "date_basis": "ex_or_effective_date"}


def test_two_way_spy_join_preserves_ambiguity():
    rows = fake_reference()
    events = [spy_event(row) for row in rows]
    ok = evidence.spy_audit(events + events[:1], rows)
    assert ok["all_terms_agree"] and ok["counts"] == {"exact_terms": 36} and ok["identical_repeats"] == 1
    events[0]["terms"]["currency"] = None
    events[1]["terms"]["symbol"] = "MISMATCH"  # the CUSIP must surface this
    events[2]["terms"]["isin"] = "OTHER"
    events[3]["terms"]["rate"] *= .75  # must not gross up
    events[4]["terms"]["special"] = True
    events[5]["terms"]["sub_type"] = "unknown"
    events[6]["terms"]["id"] = events[7]["terms"]["id"]
    other = deepcopy(events[8])
    other["terms"]["id"] = "separate"
    extra = deepcopy(events[9])
    extra.update(date="2020-05-05", type="stock_dividends")
    extra["terms"].update(id="extra", ex_date=extra["date"])
    audit = evidence.spy_audit(events[:-1] + [other, extra], rows)
    assert not audit["all_terms_agree"]
    assert audit["counts"] == {"incomplete_terms": 1, "conflict": 7, "multiple_records": 1, "absent_in_cache": 1,
                               "exact_terms": 26}
    assert audit["dates_missing_in_cache"] == [rows[-1].ex] and audit["outside_reference_dates"] == [extra]
    assert audit["rows"][3]["provider"][0]["conflicting"] == ["rate"]


def create_stopped_build(root, reference):
    """Exercise the production checkpoint writer and stop at the real ambiguous-cash gate."""
    members, renames = root / "members.csv", root / "renames.csv"
    stable = ["FAKE"] + [f"S{i:03}" for i in range(478)]
    members.write_text("ticker,start_date,end_date\n" + "".join(f"{s},2016-01-01,\n" for s in stable) +
                       "OLD,2016-01-01,2023-12-31\nNEW,2024-01-01,\n", encoding="utf-8")
    renames.write_text("old_symbol,price_symbol,note\nOLD,NEW,fictional rename\n", encoding="utf-8")
    spy_terms = [spy_event(x)["terms"] for x in reference[1:-2]]
    when = "2022-03-10"
    stock = {"ex_date": when, "process_date": when, "symbol": "OLD", "cusip": "G00000001", "exchange": "XNYS",
             "record_date": "2022-03-11", "payable_date": "2022-03-21", "rate": .75, "foreign": True, "id": "u1"}

    def fake_get(route, params):
        syms = params["symbols"].split(",")
        if route == h.BARS:
            return {"bars": {s: [{"t": f"2023-12-{d}", "o": 100, "h": 100, "l": 100, "c": 100, "v": 1}
                                  for d in [27, 28, 29]] for s in syms if s in ("NEW", "OLD")}}
        assert route == h.ACTIONS and params["end"] <= "2024-12-31"
        groups = defaultdict(list)
        if "SPY" in syms:
            groups["cash_dividends"] += [x for x in spy_terms if params["start"] <= x["ex_date"] <= params["end"]]
        if "OLD" in syms and params["start"][:4] == "2022":
            groups["cash_dividends"].append(stock)
            groups["stock_dividends"].append({**stock, "id": "unmodeled"})
        if "FAKE" in syms and params["start"][:4] == "2022":
            groups["worthless_removals"].append({"symbol": "FAKE", "id": "nodate", "process_date": when})
        return {"corporate_actions": dict(groups)}

    with pytest.raises(h.DataError, match="need review"):
        h.build(fake_get, root / "study", members, renames)
    partial = root / "study.partial"
    # Remove bar inputs and add an unrelated malformed legacy file. Replay must read neither.
    requests = partial / "requests"
    for key in requests.glob("*.json"):
        if json.loads(key.read_bytes())["route"] == h.BARS:
            key.unlink()
    (requests / "legacy.json").write_text("do not parse me", encoding="utf-8")
    return partial, members, renames


@pytest.fixture
def stopped(tmp_path, issuer):
    workbook_path, rows = issuer
    partial, members, renames = create_stopped_build(tmp_path, rows)
    return ["--spy-workbook", str(workbook_path), "--partial", str(partial),
            "--membership", str(members), "--renames", str(renames)]


def files_under(path):
    return {f: h.digest(f) for f in path.rglob("*") if f.is_file()}


def test_cache_replay_never_downloads_or_changes_the_import(stopped, tmp_path, monkeypatch, capsys):
    partial = Path(stopped[3])
    previous = files_under(partial)
    monkeypatch.setattr(h, "open_market_data", lambda *_: pytest.fail("must not contact any provider"))
    monkeypatch.setattr(h, "checkpoint", lambda *_: pytest.fail("must not use the writing path"))
    out = tmp_path / "audit.json"
    assert cli.main(stopped + ["--out", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "blocked_review_only" and summary["corrections_applied"] == 0
    assert not summary["prices_read"] and not summary["backtest_run"] and not summary["snapshot_created"]
    assert summary["cache"]["blocked_groups"] == 1 and summary["cache"]["unmodeled_source_records"] == 2
    assert summary["cache"]["unmodeled_rows_including_aliases"] == 3
    assert summary["spy_reconciliation"]["counts"] == {"absent_in_cache": 3, "exact_terms": 33}
    assert summary["cache"]["action_checkpoints"] == 13 * 9
    assert "cases" not in summary["cache"]
    data = json.loads(out.read_bytes())
    assert summary["terminal_review"] == {"status": "diagnostic_only_no_waiver",
                                           "counts": {"no_candidate_identified": 2}}
    assert [r["symbol"] for r in data["terminal_review"]["rows"]] == ["BCR", "CCE"]
    assert len(data["cache"]["cases"]) == 3 and len(data["spy_reconciliation"]["rows"]) == 36
    if os.name == "posix":  # Windows has no owner/group/other bits; the folder's own rules apply
        assert out.stat().st_mode & 0o077 == 0
    old = h.digest(out)
    for bad_out in (out, partial / "other.json"):
        with pytest.raises(SystemExit) as err:
            cli.main(stopped + ["--out", str(bad_out)])
        assert err.value.code == 2
    assert files_under(partial) == previous and h.digest(out) == old
    assert not (tmp_path / "study").exists()


@pytest.mark.parametrize("problem", ["plan", "version", "removed", "stale", "receipt", "duplicate_key",
                                     "holdout", "unknown", "audit", "process_only"])
def test_replay_rejects_stale_missing_and_malformed_inputs(stopped, problem):
    partial, members, renames = map(Path, (stopped[3], stopped[5], stopped[7]))
    data = {}
    for path in (partial / "requests").glob("*.json"):
        if path.name == "legacy.json":
            continue
        data = json.loads(path.read_bytes())
        if any(e["terms"]["id"] == "u1" for e in data["normalized"]["events"]):
            break
    event = next(x for x in data["normalized"]["events"] if x["terms"]["id"] == "u1")
    if problem == "plan":
        members.write_text(members.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    elif problem == "removed":
        path.unlink()
    elif problem == "duplicate_key":
        path.write_text('{"version": 1, "version": 2}', encoding="utf-8")
    elif problem == "audit":
        path = partial / "validation.json"
        data = json.loads(path.read_bytes())
        data["action_reconciliation"]["unresolved_events"] = []
        h.write_json(path, data)
    else:
        if problem == "version":
            data["version"] = h.BAR_CHECKPOINT_SCHEMA
        elif problem == "receipt":
            data["utc"] = "changed"
        elif problem == "holdout":
            event["terms"]["ex_date"] = event["date"] = "2025-01-02"
        elif problem == "stale":
            event["terms"]["rate"] = 9.0
        elif problem == "unknown":
            event["terms"]["unrecognized_nested_object"] = {}
        else:
            event["date_basis"] = "process_date_only"
        h.write_json(path, data)
    with pytest.raises(h.DataError):
        cp.replay(partial, members, renames)


def sample_candidate(path):
    header = ("canonical_symbol historical_symbol cusip exchange action_type ex_date_candidate record_date "
              "payable_date amount_dollars_per_share currency_candidate issuer_confirmed_fields payable_basis "
              "ex_date_basis currency_basis status issuer_url identity_url cusip_url quarterly_crosscheck_url "
              "market_history_url market_crosscheck_url ex_rule_url").split()
    record = ["NEW", "OLD", "G00000001", "XNYS", "cash_dividends", "2022-03-10", "2022-03-11",
              "2022-03-21", "1.00", "USD", "amount_record_payable", "scheduled",
              "two_secondary_histories_and_nyse_rule_consistent",
              "issuer_dollar_notation_us_listing_not_provider_override", "diagnostic_only_no_waiver"]
    with path.open("w", newline="", encoding="utf-8") as fd:
        writer = csv.writer(fd)
        writer.writerow(header)
        writer.writerow(record + ["https://issuer.invalid/notice"] * 7)
    return path


def test_review_observations_are_not_overrides(stopped, tmp_path, capsys):
    candidate = sample_candidate(tmp_path / "candidate.csv")
    out = tmp_path / "first.json"
    assert cli.main(stopped + ["--out", str(out), "--candidates", str(candidate)]) == 0
    capsys.readouterr()
    report = json.loads(out.read_text(encoding="utf-8"))
    delta = report["stock_candidates"]["rows"][0]
    assert delta["status"] == "conflicting_fields" and delta["checks"][0]["conflicting"] == ["rate"]
    assert delta["checks"][0]["missing"] == ["currency"]
    note_path = tmp_path / "reviews.json"
    good = make_observations(report["cache"], tmp_path)
    h.write_json(note_path, good)
    out2 = tmp_path / "second.json"
    assert cli.main(stopped + ["--out", str(out2), "--reviews", str(note_path)]) == 0
    next_report = json.loads(out2.read_text(encoding="utf-8"))
    assert next_report["cache"] == report["cache"] and next_report["status"] == "blocked_review_only"
    assert next_report["corrections_applied"] == 0
    checked = next_report["reviews"]["observations"][0]
    assert checked["missing"] == ["currency"] and checked["conflicting"] == ["rate"]
    assert "reviewer" not in capsys.readouterr().out


def make_observations(audit, tmp_path):
    case = audit["cases"][0]
    event = case["provider_events"][0]
    artifact = tmp_path / "notice.txt"
    artifact.write_text("invented fixture", encoding="utf-8")
    return {"schema": evidence.REVIEW_SCHEMA, "scope_sha256": audit["scope_sha256"],
            "observations": [{"case_sha256": case["case_sha256"], "event_sha256": event["event_sha256"],
                              "reviewer": "reviewer-7", "reviewed_utc": "2024-12-31T23:59:59Z",
                              "source": {"authority": "issuer", "url": "https://issuer.invalid/notice",
                                         "artifact": artifact.name, "sha256": h.digest(artifact), "locator": "table 3"},
                              "fields": {"symbol": "OLD", "cusip": "G00000001", "currency": "USD", "rate": "1.00"}}]}


@pytest.fixture
def review_case(tmp_path):
    group = {"symbol": "NEW", "date": "2022-03-10", "reason": "fixture",
             "provider_events": [{"type": "cash_dividends", "terms": {"id": "test", "symbol": "OLD",
                 "ex_date": "2022-03-10", "exchange": "XNYS", "cusip": "G00000001", "currency": "USD",
                 "rate": 1.00, "record_date": "2022-03-11", "payable_date": "2022-03-21"}}]}
    audit = {"cases": cp._cases("blocked_group", [group]), "scope_sha256": digest(["local_fixture"])}
    return audit, make_observations(audit, tmp_path)


@pytest.mark.parametrize("problem", ["scope", "unknown_event", "wrong_case", "authority", "add_override", "stale",
                                     "traversal", "symlink", "url", "numeric", "empty", "duplicate", "timestamp"])
def test_observation_provenance_fails_closed(tmp_path, review_case, problem):
    audit, payload = review_case
    note = payload["observations"][0]
    source = note["source"]
    if problem == "scope":
        payload["scope_sha256"] = "wrong"
    elif problem == "unknown_event":
        note["event_sha256"] = "other"
    elif problem == "wrong_case":
        note["case_sha256"] = "other"
    elif problem == "authority":
        source["authority"] = "vendor-guess"
    elif problem == "add_override":
        note["approve"] = True
    elif problem == "stale":
        (tmp_path / "notice.txt").write_text("changed", encoding="utf-8")
    elif problem == "traversal":
        source["artifact"] = "../notice.txt"
    elif problem == "symlink":
        link_or_skip(tmp_path / "link.txt", tmp_path / "notice.txt")
        source["artifact"] = "link.txt"
    elif problem == "url":
        source["url"] = "https://issuer.invalid/private?token=fiction"
    elif problem == "numeric":
        note["fields"]["rate"] = 1.0
    elif problem == "empty":
        note["fields"] = {}
    elif problem == "duplicate":
        payload["observations"] *= 2
    else:
        note["reviewed_utc"] = "2100-12-31T23:59:59Z"
    path = tmp_path / "reviews.json"
    h.write_json(path, payload)
    with pytest.raises(h.DataError):
        evidence.observations(path, audit)


def test_candidates_do_not_merge_different_ids_or_assume_aliases(tmp_path, review_case):
    audit, _ = review_case
    path = sample_candidate(tmp_path / "candidate.csv")
    cases = audit["cases"]

    def result(aliases):
        return evidence.candidates(path, cases, aliases)["rows"][0]

    assert result({"OLD": "NEW"})["status"] == "candidate_fields_agree_only"
    assert result({})["status"] == "no_blocked_group"
    cases.append(deepcopy(cases[0]))
    cases[-1]["provider_events"][0]["terms"]["id"] = "different"
    assert result({"OLD": "NEW"})["status"] == "multiple_provider_records"
    cases[0]["provider_events"][0]["terms"]["cusip"] = "DIFFERENT"
    assert result({"OLD": "NEW"})["status"] == "conflicting_fields"
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw + raw.splitlines()[-1] + "\n", encoding="utf-8")
    with pytest.raises(h.DataError, match="Duplicate"):
        result({"OLD": "NEW"})
    path.write_text(raw.replace("diagnostic_only_no_waiver", "approved"), encoding="utf-8")
    with pytest.raises(h.DataError, match="authority"):
        result({"OLD": "NEW"})


def test_broken_workbook_and_stale_input_do_not_create_report(tmp_path, capsys):
    path = tmp_path / "broken.xlsx"
    path.write_bytes(b"not an issuer workbook")
    output = tmp_path / "out.json"
    with pytest.raises(SystemExit) as err:
        cli.main(["--spy-workbook", str(path), "--out", str(output)])
    assert err.value.code == 2 and not output.exists()
    io = capsys.readouterr()
    assert not io.out and "Review stopped" in io.err


def test_conflicting_attestations_when_vendor_is_silent(review_case, tmp_path):
    audit, payload = review_case
    note = payload["observations"][0]
    note["fields"]["special"] = True
    other = deepcopy(note)
    other["source"]["locator"] = "table 4"
    other["fields"]["special"] = False
    other["fields"]["rate"] = "1.0"  # same monetary value as 1.00
    payload["observations"].append(other)
    path = tmp_path / "review.json"
    h.write_json(path, payload)
    result = evidence.observations(path, audit)
    assert result["distinct_cases"] == 1 and len(result["observations"]) == 2
    assert [x["field"] for x in result["source_disagreements"]] == ["special"]
    assert all(x["missing"] == ["special"] for x in result["observations"])


def test_same_cusip_cannot_disguise_an_exchange_or_timing_conflict():
    rows = fake_reference()
    entries = [spy_event(x) for x in rows]
    entries[0]["terms"]["exchange"] = "NOT_ARCA"
    entries[1]["terms"]["effective_date"] = rows[0].ex
    found = evidence.spy_audit(entries, rows)
    assert not found["all_terms_agree"] and found["counts"] == {"exact_terms": 34, "conflict": 2}


def test_workbook_must_match_a_hardcoded_projection_without_test_fixture(tmp_path):
    path = workbook(tmp_path / "synthetic.xlsx", fake_reference())
    with pytest.raises(h.DataError, match="projection changed"):
        spy.read_issuer(path)
