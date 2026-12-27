"""Field-by-field evidence diagnostics. These functions neither settle nor exclude any event."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import io
import re
from urllib.parse import urlsplit

from autotrader.data import alpaca_actions as ca, alpaca_history as h
from autotrader.data.alpaca_history import demand
from autotrader.data.spy_reference import CUSIP, ISIN, fingerprint
from autotrader.research.action_checkpoints import read_bytes, strict_json

REVIEW_SCHEMA = "autotrader-source-observations-v1"
AMOUNTS = {k for k in ca.FIELDS if k.endswith("rate")} | {"price"}


def _diff(terms, expected):
    missing, conflict = [], []
    for k, value in expected.items():
        x = terms.get(k)
        if x in (None, ""):
            missing.append(k)
        elif k in AMOUNTS:
            if type(x) not in (int, float) or Decimal(str(x)) != Decimal(str(value)):
                conflict.append(k)
        elif type(x) is not type(value) or x != value:
            conflict.append(k)
    return {"missing": sorted(missing), "conflicting": sorted(conflict)}


def spy_audit(events, reference):
    """Cover *both* sides of the join. Only repeat delivery of the identical ID/terms is coalesced."""
    by_ex, by_id = defaultdict(list), defaultdict(set)
    seen = set()
    repeats = 0
    for e in events:
        terms, kind = e["terms"], e["type"]
        key = fingerprint(e)
        eid = terms.get("id")
        by_id[eid].add(key)
        role = ca.AFFECTED.get(kind, "symbol")
        if (terms.get(role) != "SPY" and terms.get(role.replace("symbol", "cusip")) != CUSIP
                and terms.get(role.replace("symbol", "isin")) != ISIN):
            continue
        if key in seen and isinstance(eid, str) and ca.ID.fullmatch(eid):
            repeats += 1
            continue
        seen.add(key)
        by_ex[e["date"]].append(e)

    rows, extra = [], []
    for item in reference:
        expected = {"symbol": "SPY", "cusip": CUSIP, "currency": "USD", "rate": item.cash,
                    "ex_date": item.ex, "record_date": item.record, "payable_date": item.payable}
        providers = []
        for event in by_ex.pop(item.ex, []):
            t = event["terms"]
            delta = _diff(t, expected)
            eid = t.get("id")
            if not isinstance(eid, str) or not ca.ID.fullmatch(eid) or len(by_id[eid]) != 1:
                delta["conflicting"].append("event_identity")
            if event["type"] != "cash_dividends" or event["date_basis"] != "ex_or_effective_date":
                delta["conflicting"].append("type_or_timing")
            for key, valid in (("isin", ISIN), ("exchange", "ARCX"), ("effective_date", item.ex)):
                if t.get(key) not in (None, "", valid):
                    delta["conflicting"].append(key)
            for key in ("foreign", "special"):
                if t.get(key) is not None and t[key] is not False:
                    delta["conflicting"].append(key)
            for key in ("sub_type", "due_bill_on_date", "due_bill_off_date", "due_bill_redemption_date"):
                if t.get(key) not in (None, ""):
                    delta["conflicting"].append(key)
            providers.append({"type": event["type"], "terms": t, **delta})
        if not providers:
            status = "absent_in_cache"
        elif len(providers) != 1:
            status = "multiple_records"
        elif providers[0]["conflicting"]:
            status = "conflict"
        elif providers[0]["missing"]:
            status = "incomplete_terms"
        else:
            status = "exact_terms"
        rows.append({"status": status, "issuer_row": item.row, "issuer": expected, "provider": providers})
    for when in sorted(by_ex):
        extra.extend(by_ex[when])
    counts = Counter(row["status"] for row in rows)
    return {"counts": dict(counts), "outside_reference_dates": extra, "identical_repeats": repeats,
            "dates_missing_in_cache": [row["issuer"]["ex_date"] for row in rows if row["status"] == "absent_in_cache"],
            "all_terms_agree": not extra and counts["exact_terms"] == len(rows) == 36, "rows": rows}


def _day(text):
    d = date.fromisoformat(text)
    demand(d.isoformat() == text, "Noncanonical date in evidence")
    return d


def _url(text):
    parts = urlsplit(text)
    demand(parts.scheme == "https" and parts.hostname and not parts.username and not parts.password and
           not parts.query and len(text) <= 2048 and not any(c.isspace() for c in text),
           "Use a public HTTPS source without credentials or query parameters")


def candidates(path, cases, aliases):
    """Read the earlier diagnostic CSV without treating its ex-date or currency as official."""
    raw = read_bytes(path)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    headers = ("canonical_symbol historical_symbol cusip exchange action_type ex_date_candidate record_date "
               "payable_date amount_dollars_per_share currency_candidate issuer_confirmed_fields payable_basis "
               "ex_date_basis currency_basis status issuer_url identity_url cusip_url quarterly_crosscheck_url "
               "market_history_url market_crosscheck_url ex_rule_url").split()
    demand(reader.fieldnames == headers, "Unexpected diagnostic candidate CSV schema")
    targets = defaultdict(list)
    for case in cases:
        if case["category"] == "blocked_group":
            for event in case["provider_events"]:
                t = event["terms"]
                if event["type"] == "cash_dividends":
                    symbol = t.get("symbol")
                    targets[aliases.get(symbol, symbol), t.get("ex_date")].append((case, event))
    rows, seen = [], set()
    for row in reader:
        demand(None not in row and all(row.values()) and row["action_type"] == "cash_dividends"
               and row["status"] == "diagnostic_only_no_waiver" and row["currency_candidate"] == "USD"
               and row["issuer_confirmed_fields"] in ("quarter_amount_only", "amount_record_payable")
               and row["payable_basis"] in ("scheduled", "on_or_before", "secondary_only")
               and row["ex_date_basis"] == "two_secondary_histories_and_nyse_rule_consistent"
               and row["currency_basis"] == "issuer_dollar_notation_us_listing_not_provider_override",
               "Unexpected evidence scope or authority in candidate CSV")
        for k, v in row.items():
            if k.endswith("_url"):
                _url(v)
        symbol, historical = row["canonical_symbol"], row["historical_symbol"]
        amount, ex = row["amount_dollars_per_share"], row["ex_date_candidate"]
        demand(ca.TICKER.fullmatch(symbol) and ca.TICKER.fullmatch(historical)
               and re.fullmatch("[A-Z0-9]{9}", row["cusip"]) and re.fullmatch("[A-Z]{4}", row["exchange"])
               and symbol != "SPY" and historical != "SPY" and row["cusip"] != CUSIP
               and re.fullmatch(r"[0-9]{1,8}(\.[0-9]{1,10})?", amount) and Decimal(amount) > 0,
               "Invalid stock identity or amount in candidate CSV")
        demand(h.START.date() <= _day(ex) <= h.END.date() and
               _day(ex) <= _day(row["record_date"]) <= _day(row["payable_date"]), "Invalid candidate dates")
        demand((symbol, ex) not in seen, "Duplicate or ambiguous stock candidate")
        seen.add((symbol, ex))
        expected = {"symbol": historical, "cusip": row["cusip"], "exchange": row["exchange"],
                    "ex_date": ex, "record_date": row["record_date"], "payable_date": row["payable_date"],
                    "currency": row["currency_candidate"], "rate": amount}
        checks = []
        for case, event in targets[symbol, ex]:
            terms = event["terms"]
            delta = _diff(terms, expected)
            if aliases.get(historical, historical) != symbol:
                delta["conflicting"].append("alias")
            checks.append({"case_sha256": case["case_sha256"], "event_sha256": event["event_sha256"], **delta})
        if not checks:
            status = "no_blocked_group"
        elif any(x["conflicting"] for x in checks):
            status = "conflicting_fields"
        elif len(checks) != 1:
            status = "multiple_provider_records"
        elif checks[0]["missing"]:
            status = "incomplete_provider_fields"
        else:
            status = "candidate_fields_agree_only"
        rows.append({"line": reader.line_num, "symbol": symbol, "ex_date_candidate": ex,
                     "issuer_confirmed_fields": row["issuer_confirmed_fields"], "payable_basis": row["payable_basis"],
                     "status": status, "checks": checks})
    demand(rows, "No candidate data")
    return {"csv_sha256": hashlib.sha256(raw).hexdigest(), "counts": dict(Counter(x["status"] for x in rows)),
            "status": "diagnostic_only_no_waiver", "rows": rows}


def observations(path, audit):
    """Validate provenance and compare attested fields, not the authenticity of a human assertion."""
    obj = strict_json(read_bytes(path))
    demand(set(obj) == {"schema", "scope_sha256", "observations"} and obj["schema"] == REVIEW_SCHEMA
           and obj["scope_sha256"] == audit["scope_sha256"], "Wrong evidence schema or stale checkpoint scope")
    targets = {(c["case_sha256"], e["event_sha256"]): e["terms"]
               for c in audit["cases"] for e in c["provider_events"]}
    notes = obj["observations"]
    demand(isinstance(notes, list) and 0 < len(notes) <= 10000, "Expected a nonempty observation list")
    results, seen, checked = [], set(), {}
    assertions = defaultdict(set)
    for note in notes:
        demand(set(note) == {"case_sha256", "event_sha256", "reviewer", "reviewed_utc", "source", "fields"},
               "Unexpected evidence fields or override")
        target = (note["case_sha256"], note["event_sha256"])
        demand(target in targets, "Unknown case or changed provider event")
        reviewer, stamp, source = note["reviewer"], note["reviewed_utc"], note["source"]
        demand(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", reviewer), "Use a reviewer identifier")
        ts = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        demand(ts.strftime("%Y-%m-%dT%H:%M:%SZ") == stamp and ts <= datetime.now(timezone.utc),
               "Invalid or future review timestamp")
        demand(set(source) == {"authority", "url", "locator", "artifact", "sha256"} and
               source["authority"] in {"issuer", "exchange", "regulator", "provider"} and
               0 < len(source["locator"].strip()) <= 240, "Supply a primary-source locator")
        _url(source["url"])
        name = source["artifact"]
        demand(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}\.(pdf|html|csv|xlsx|json|txt)", name),
               "Evidence must be a local sibling file, not a path")
        if name not in checked:
            checked[name] = hashlib.sha256(read_bytes(path.parent / name, 64_000_000)).hexdigest()
        demand(source["sha256"] == checked[name], "Evidence artifact hash differs")
        fields = note["fields"]
        demand(isinstance(fields, dict) and fields and set(fields) <= ca.FIELDS - {"id", "process_date"},
               "Use explicit provider field names, not decisions or substitutions")
        for k, val in fields.items():
            if k in ("special", "foreign"):
                demand(type(val) is bool, "Use JSON booleans for special and foreign")
            else:
                demand(isinstance(val, str) and 0 < len(val) <= 128 and val.strip() == val,
                       "Use strings for dates and exact amounts")
            if k.endswith("_date"):
                when = _day(val)
                if k in ("ex_date", "effective_date"):
                    demand(h.START.date() <= when <= h.END.date(), "Observation outside study")
            if k in AMOUNTS:
                demand(re.fullmatch(r"[0-9]{1,12}(\.[0-9]{1,15})?", val), "Invalid source amount")
            assertions[(*target, k)].add(Decimal(val) if k in AMOUNTS else val)
            link = (*target, source["sha256"], source["locator"], k)
            demand(link not in seen, "Repeated field from the same source and locator")
            seen.add(link)
        results.append({**note, **_diff(targets[target], fields)})
    # Two sources can disagree even when the provider is silent on that field.
    conflicts = [{"case_sha256": c, "event_sha256": e, "field": field}
                 for (c, e, field), values in sorted(assertions.items()) if len(values) > 1]
    return {"status": "recorded_assertions_not_approvals", "observations": results,
            "distinct_cases": len({x["case_sha256"] for x in results}), "source_disagreements": conflicts}
