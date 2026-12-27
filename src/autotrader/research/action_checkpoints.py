"""Reproduce a blocked v2 action audit from local requests. No price file or network fallback."""
from __future__ import annotations

from collections import Counter
import hashlib
import json

from autotrader.data import alpaca_actions as ca, alpaca_history as h
from autotrader.data.alpaca_history import DataError, demand
from autotrader.data.spy_reference import fingerprint


def strict_json(raw):
    def pairs(items):
        obj = dict(items)
        demand(len(items) == len(obj), "Repeated key in JSON evidence")
        return obj

    def invalid(_):
        raise DataError("Non-finite number in JSON evidence")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def read_bytes(path, cap=16_000_000):
    demand(path.is_file() and not path.is_symlink() and path.stat().st_size <= cap,
           "Missing, linked, or oversized evidence file")
    return path.read_bytes()


def _checkpoint(root, start, end, params):
    path = h.checkpoint_path(root, h.ACTIONS, params)
    demand(path.is_file(), f"Missing action checkpoint for {start.year} ({path.stem[:12]}); no download attempted")
    raw = read_bytes(path)
    obj = strict_json(raw)
    demand(obj["version"] == h.ACTION_CHECKPOINT_SCHEMA and obj["route"] == h.ACTIONS and obj["params"] == params,
           "Action checkpoint version or provenance mismatch")
    data = obj["normalized"]
    demand(isinstance(data["events"], list) and isinstance(data["counts"], dict)
           and all(type(n) is int and n >= 0 for n in data["counts"].values()), "Malformed action checkpoint")
    # Validate the retained provider key, event timing and whitelist using the original normalizer.
    # Never look at v1 action files or interpret excluded post-window records.
    count = Counter()
    for event in data["events"]:
        kind, terms = event["type"], event["terms"]
        replay = h.normalize_actions({kind: [terms]}, start, end)
        demand(fingerprint(replay["events"]) == fingerprint([event]), "Action terms or study dates differ")
        count.update(replay["counts"])
    demand({k: v for k, v in data["counts"].items() if k != "ex_date_outside_study"} == dict(count),
           "Action exclusion counts differ")
    receipt = {key: obj[key] for key in ("route", "params", "utc")}
    return data, receipt, [path.stem, hashlib.sha256(raw).hexdigest()]


def _cases(kind, entries):
    cases = []
    for entry in entries:
        base = {"category": kind, **entry}
        identity = fingerprint(base)
        terms = [{**e, "event_sha256": fingerprint(e)} for e in base["provider_events"]]
        cases.append({**base, "case_sha256": identity, "provider_events": terms})
    return cases


def replay(partial, membership, renames):
    """Verify all request identities, the old stop and the pinned universe; leave the stop in force."""
    root = partial / "requests"
    demand(not partial.is_symlink() and root.is_dir() and not root.is_symlink(), "Invalid partial directory")
    plan = strict_json(read_bytes(partial / "plan.json"))
    demand(plan == {"schema": h.BAR_CHECKPOINT_SCHEMA, "membership_sha256": h.digest(membership),
                    "renames_sha256": h.digest(renames)}, "Study plan differs from the membership or renames")
    previous = strict_json(read_bytes(partial / "validation.json", 64_000_000))
    demand(previous["status"] == "blocked" and previous["action_checkpoint_version"] == h.ACTION_CHECKPOINT_SCHEMA,
           "Expected a blocked v2 validation report, not a manifest or a v1 cache")
    iv, asof, aliases, _ = h.read_universe(membership, renames)
    demand(h.membership.member_counts(iv, h.expected_sessions()).between(480, 520).all(),
           "Invalid point-in-time universe")
    demand(previous["asof_by_symbol"] == {s: str(d.date()) for s, d in asof.items()} and
           "SPY" not in aliases and "SPY" not in aliases.values(), "Study universe or SPY identity differs")
    absent = previous["raw_tickers_without_bars"]
    demand(isinstance(absent, list) and set(absent) <= set(asof) and absent == sorted(set(absent)),
           "Malformed prior missing-symbol report")
    events, receipts, hashes, exclusions = [], [], [], Counter()
    for start, end, params in h.action_requests(asof):
        data, receipt, token = _checkpoint(root, start, end, params)
        events.extend(data["events"])
        exclusions.update(data["counts"])
        receipts.append(receipt)
        hashes.append(token)
    demand([x for x in previous["requests"] if x["route"] == h.ACTIONS] == receipts and
           len(events) == previous["raw_provider_action_rows"] and dict(exclusions) == previous["action_exclusions"],
           "Action requests, row counts or exclusions differ from the prior import")
    details = []
    _, flags, audit = ca.settle(events, set(asof), aliases, review_details=details)
    demand(fingerprint(audit) == fingerprint(previous["action_reconciliation"]),
           "Replayed action audit differs from the prior import; review the change before proceeding")
    scope = fingerprint({"plan": plan, "requests": hashes})
    cases = _cases("blocked_group", audit["unresolved_events"]) + _cases("unmodeled", details)
    result = {"scope_sha256": scope, "plan": plan, "action_checkpoints": len(hashes),
              "provider_rows": len(events), "exclusions": dict(exclusions), "counts": audit["counts"],
              "blocked_groups": len(audit["unresolved_events"]), "unmodeled_source_records": len(details),
              "unmodeled_rows_including_aliases": len(flags),
              "raw_tickers_without_bars_as_reported": absent,
              "aliases_not_rechecked_against_prices": aliases, "cases": cases}
    return result, events, aliases
