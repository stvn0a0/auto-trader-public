"""Conservative Alpaca market-data corporate-action reconciliation. No network calls.

An identical provider event ID and payload may be delivered again. Two different IDs
are never treated as one just because their amounts match. This module emits daily
cash and split inputs plus separate noncash review flags for the existing simulator.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import math
import re

# The affected/existing holding, not the security received or the deal counterparty.
AFFECTED = {
    "cash_dividends": "symbol", "capital_gains_distributions": "symbol", "stock_dividends": "symbol",
    "forward_splits": "symbol", "reverse_splits": "symbol", "unit_splits": "old_symbol",
    "cash_mergers": "acquiree_symbol", "stock_mergers": "acquiree_symbol",
    "stock_and_cash_mergers": "acquiree_symbol",
    "spin_offs": "source_symbol", "rights_distributions": "source_symbol",
    "reorganizations": "symbol", "redemptions": "symbol",
    "worthless_removals": "symbol", "partial_calls": "symbol", "name_changes": "old_symbol",
}
CASH = {"cash_dividends", "capital_gains_distributions"}
SPLIT = {"forward_splits", "reverse_splits"}
ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
TICKER = re.compile(r"[A-Z0-9][A-Z0-9.\-/]{0,15}\Z")
# Preserve provider terminology and identity. Extra nested/personal/account objects
# are not needed and never copied. All values retained here describe corporate actions.
FIELDS = {
    "id", "ex_date", "effective_date", "process_date", "record_date", "payable_date",
    "due_bill_on_date", "due_bill_off_date", "due_bill_redemption_date",
    "currency", "special", "sub_type", "foreign", "rate", "long_term_rate", "short_term_rate",
    "cash_rate", "symbol", "cusip", "isin", "exchange", "corporate_action_type",
    "expiration_date", "lottery_date", "lottery_type", "dividend_rate", "price", "results_publication_date",
} | {f"{side}_{field}" for side in ("old", "new", "source", "alternate", "acquiree", "acquirer")
     for field in ("symbol", "cusip", "isin", "rate")}


def safe_terms(row):
    """Retain original scalar terms for audit. Reject non-finite or structured terms."""
    def scalars(obj):
        return {k: v for k, v in obj.items()
                if k in FIELDS and (v is None or type(v) in (str, int, bool) or
                                   (type(v) is float and math.isfinite(v)))}
    out = scalars(row)
    if isinstance(row.get("stock_movements"), list):
        out["stock_movements"] = [scalars(x) for x in row["stock_movements"] if isinstance(x, dict)]
    return out


def amount(x, *, allow_zero=False):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (x == 0 and not allow_zero):
        raise ValueError("missing or invalid cash/split amount")
    return Decimal(str(x))


def payment(kind, terms):
    """Return amount, documented entitlement category, and capital-gain leg identifiers."""
    if kind == "cash_dividends":
        value = amount(terms.get("rate"))
        subtype = terms.get("sub_type")
        if subtype:
            # A reclassification isn't, by itself, sufficient evidence of a second payout.
            return value, None, set()
        special = terms.get("special")
        return value, ("special_dividend" if special else "ordinary_dividend") if type(special) is bool else None, set()
    legs = {name for name in ("long_term_rate", "short_term_rate") if terms.get(name) is not None
            and amount(terms[name], allow_zero=True) > 0}
    if not legs:
        raise ValueError("missing or invalid capital-gains distribution")
    return sum((amount(terms[x]) for x in legs), Decimal(0)), "capital_gain_distribution", legs


def terms_for_issue(records):
    return [{"type": r["type"], "terms": r["terms"]} for r in records]


def settle(events, symbols, aliases, *, review_details=None, cash_rule=None):
    """Reconcile globally across pages/batches, after verified price aliasing.

    Return modeled action rows, review rows, and a redacted analytic audit. Unsupported
    noncash terms are never priced and can only trigger exposure review.

    cash_rule(terms, symbol, date) -> (amount or None, reason) replaces the single-source cash
    checks when a second source is available (see second_source.py). None keeps the day blocked.
    """
    seen, grouped, review, issues, combined, ruled = {}, defaultdict(list), [], [], [], []
    stats = Counter()

    def issue(reason, entries, **extra):
        issues.append({"reason": reason, **extra, "provider_events": terms_for_issue(entries)})

    def flag(entry, canonical):
        kind = entry["type"]
        review.append([entry["date"], canonical, kind, entry["date_basis"]])
        stats[f"unmodeled_review:{kind}"] += 1
        if review_details is not None:
            # One original record, before alias expansion. No invented terms or proceeds.
            review_details.append({"symbol": canonical, "date": entry["date"], "date_basis": entry["date_basis"],
                                   "reason": "unmodeled:" + kind, "provider_events": terms_for_issue([entry])})

    for entry in events:
        t, kind = entry["terms"], entry["type"]
        stats["provider_records_seen"] += 1
        eid = t.get("id")
        if not isinstance(eid, str) or not ID.fullmatch(eid):
            issue("missing_or_invalid_event_id", [entry])
            continue
        if eid in seen:
            old = seen[eid]
            if entry == old:
                stats["identical_event_id_repeats_ignored"] += 1
            else:
                issue("one_event_id_has_conflicting_terms", [old, entry])
            continue
        seen[eid] = entry
        role = AFFECTED.get(kind)
        symbol = t.get(role) if role else None
        if not isinstance(symbol, str) or not TICKER.fullmatch(symbol):
            issue("unknown_affected_symbol_or_event_type", [entry], expected_symbol_field=role)
            continue
        if symbol not in symbols:
            stats[f"affected_symbol_outside_universe:{kind}"] += 1
            continue
        canonical = aliases.get(symbol, symbol)
        date, basis = entry["date"], entry["date_basis"]
        if kind in CASH | SPLIT:
            if basis != "ex_or_effective_date":
                issue("modeled_event_missing_ex_or_effective_date", [entry], symbol=symbol)
                continue
            grouped[canonical, date].append(entry)
        elif kind == "name_changes":
            successor = t.get("new_symbol")
            if not (isinstance(successor, str) and successor in symbols
                    and aliases.get(symbol) == aliases.get(successor, successor)):
                flag(entry, canonical)
            else:
                stats["verified_name_change"] += 1
        else:
            flag(entry, canonical)

    result = []
    for (symbol, date), records in sorted(grouped.items()):
        splits = [event for event in records if event["type"] in SPLIT]
        cash = [event for event in records if event["type"] in CASH]
        if len(splits) > 1 or (splits and cash):
            issue("multiple_splits_or_cash_split_order_unverified", records, symbol=symbol, date=date)
            continue
        if splits:
            t = splits[0]["terms"]
            try:
                result.append([date, symbol, "split", float(amount(t.get("new_rate")) / amount(t.get("old_rate")))])
            except ValueError as e:
                issue(str(e), records, symbol=symbol, date=date)
            continue
        try:
            payments = [payment(e["type"], e["terms"]) for e in cash]
        except ValueError as e:
            issue(str(e), records, symbol=symbol, date=date)
            continue
        if cash_rule is not None:
            value, basis = cash_rule([e["terms"] for e in cash], symbol, date)
            stats[f"cash:{basis}"] += 1
            if value is None:
                issue(basis, records, symbol=symbol, date=date)
                continue
            if basis not in ("confirmed", "single_source"):
                ruled.append({"symbol": symbol, "date": date, "rates": [float(p[0]) for p in payments],
                              "used": value, "basis": basis})
            result.append([date, symbol, "dividend", value])
            continue
        if any(e["terms"].get("currency") not in (None, "", "USD") or
               (e["terms"].get("foreign") is True and e["terms"].get("currency") != "USD") for e in cash):
            issue("non_USD_cash_distribution", records, symbol=symbol, date=date)
            continue
        if len(cash) > 1:
            # Same security and denomination, a verifiable category for every payout,
            # and no duplicate regular/special or overlapping capital-gain leg.
            terms = [x["terms"] for x in cash]
            cusips, records_, paid = ([x.get(k) for x in terms] for k in ("cusip", "record_date", "payable_date"))
            classes = [p[1] for p in payments]
            legsets = [p[2] for p in payments]
            compatible = (all(isinstance(g[0], str) and g[0] and all(v == g[0] for v in g)
                              for g in (cusips, records_, paid))
                          and all(x.get("currency") == "USD" for x in terms)
                          and None not in classes
                          and classes.count("ordinary_dividend") <= 1 and classes.count("special_dividend") <= 1
                          and sum(len(x) for x in legsets) == len(set().union(*legsets)))
            if not compatible:
                issue("distinct_ids_do_not_prove_distinct_payment_entitlements", records, symbol=symbol, date=date)
                continue
            combined.append({"symbol": symbol, "date": date, "provider_events": terms_for_issue(cash),
                             "payment_categories": classes, "combined_cash": float(sum(x[0] for x in payments))})
        result.append([date, symbol, "dividend", float(sum(x[0] for x in payments))])

    def expand(rows):
        for row in rows:
            yield row
            for alias, canonical in aliases.items():
                if row[1] == canonical:
                    yield [row[0], alias, *row[2:]]

    return list(expand(result)), list(expand(review)), {
        "counts": dict(stats), "combined_cash_events": combined, "unresolved_events": issues,
        "second_source_cash": ruled,
    }
