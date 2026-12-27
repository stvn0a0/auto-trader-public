"""Two mixed-consideration mergers: read-only screens on *original* study events.

These are transcribed public facts, not reviewed observations, substitutions, price
sources or an executable settlement rule. See walkthrough 10 for field locators.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from autotrader.data import alpaca_actions as ca
from autotrader.data.spy_reference import fingerprint
from autotrader.research.action_evidence import _diff


@dataclass(frozen=True)
class Merger:
    old_symbol: str
    old_cusip: str
    legal_close: str
    received_symbol: str
    received_cusip: str
    shares_per_old: str
    usd_per_old: str
    sources: tuple[str, ...]
    suspended_at_open: str | None = None

    def one_share_fields(self):
        # Deliberately literal: no unit conversion, exchange-date substitution or
        # assertion that a provider's effective date equals the legal closing date.
        return {"acquiree_symbol": self.old_symbol, "acquiree_cusip": self.old_cusip,
                "acquirer_symbol": self.received_symbol, "acquirer_cusip": self.received_cusip,
                "effective_date": self.legal_close, "currency": "USD", "cash_rate": self.usd_per_old,
                "acquiree_rate": "1", "acquirer_rate": self.shares_per_old}


EDGAR = "https://www.sec.gov/Archives/edgar/data/"
LIST = "https://www.sec.gov/divisions/investment/13f/"
REFERENCES = (
    Merger("BCR", "067383109", "2017-12-29", "BDX", "075887109", "0.5077", "222.93", (
        EDGAR + "9892/000119312517383532/d489045d8k.htm",
        EDGAR + "9892/000119312517133511/d346289dex21.htm",
        EDGAR + "9892/000119312517240708/d431924dex21.htm",
        "https://investors.bd.com/sec-filings/all-sec-filings/content/0001193125-17-383523/d517273dex991.htm",
        LIST + "13flist2017q4.pdf",
    )),
    # Same ticker, different legal equity. 28 May was a Saturday; the old shares
    # were suspended at the 31 May open. Neither date establishes a last bar.
    Merger("CCE", "19122T109", "2016-05-28", "CCE", "G25839104", "1", "14.50", (
        EDGAR + "1491675/000119312516610069/d201852d8k.htm",
        EDGAR + "1650107/000165010717000030/a2016ccepannualfinancialre.htm",
        EDGAR + "1491675/000149167516000082/a20160524cceform8-kex991.htm",
        LIST + "13flist2016q2.pdf",
    ), suspended_at_open="2016-05-31"),
)


def _candidate(event, ref):
    # Search the whole replay, not just a particular date or the unmodeled cases.
    # Wrong roles and classifications should be visible, not silently inverted.
    terms = event["terms"]
    # Examine all merger dates. For other actions, screen only the documented
    # boundary dates. A later CCE name change need not involve the old shares.
    if (event["type"] not in {"cash_mergers", "stock_mergers", "stock_and_cash_mergers"}
            and event["date"] not in (ref.legal_close, ref.suspended_at_open)):
        return False
    return any(terms.get(side + "cusip") == ref.old_cusip or terms.get(side + "symbol") == ref.old_symbol
               for side in ("acquiree_", "acquirer_", "old_", "new_", "source_", "alternate_", ""))


def _compare(event, expected, collisions):
    terms, kind = event["terms"], event["type"]
    delta = _diff(terms, expected)
    flags = []
    eid = terms.get("id")
    if not isinstance(eid, str) or not ca.ID.fullmatch(eid) or eid in collisions:
        flags.append("event_identity")
    if kind != "stock_and_cash_mergers":
        flags.append("action_type")
    if event["date_basis"] != "ex_or_effective_date":
        flags.append("process_only")
    elif event["date"] != expected["effective_date"]:
        flags.append("event_date_differs_from_legal_close")
    if terms.get("ex_date") not in (None, "", expected["effective_date"]):
        flags.append("ex_date_differs_from_legal_close")
    if terms.get("stock_movements"):
        flags.append("additional_stock_movements")
    # Match the case auditor's provider event fingerprint, not a synthetic ID.
    return {"event_sha256": fingerprint({"type": kind, "terms": terms}),
            "type": kind, "date": event["date"], "date_basis": event["date_basis"],
            "terms": terms, "review_flags": flags, **delta}


def terminal_review(events):
    """Cross-check literal one-old-share fields, including when no row can be identified."""
    candidates = defaultdict(list)
    identities, collisions = {}, set()
    for event in events:
        eid = event["terms"].get("id")
        if isinstance(eid, str) and ca.ID.fullmatch(eid):
            if eid not in identities:
                identities[eid] = event
            elif fingerprint(identities[eid]) != fingerprint(event):
                collisions.add(eid)
        for ref in REFERENCES:
            if _candidate(event, ref):
                candidates[ref].append(event)

    rows = []
    for ref in REFERENCES:
        expected = ref.one_share_fields()
        seen, checks, repeats = set(), [], 0
        for event in candidates[ref]:
            check = _compare(event, expected, collisions)
            key = fingerprint(event)
            if key in seen and "event_identity" not in check["review_flags"]:
                repeats += 1
                continue
            seen.add(key)
            checks.append(check)
        if not checks:
            status = "no_candidate_identified"
        elif len(checks) != 1:
            status = "multiple_candidates"
        elif checks[0]["review_flags"] or checks[0]["conflicting"]:
            status = "differences_for_review"
        elif checks[0]["missing"]:
            status = "incomplete_fields"
        else:
            status = "literal_fields_agree_only"
        rows.append({"symbol": ref.old_symbol, "status": status, "one_share_reference": expected,
                     "legal_close": ref.legal_close, "suspended_at_open": ref.suspended_at_open,
                     "same_ticker_new_security": ref.old_symbol == ref.received_symbol,
                     "primary_sources": list(ref.sources), "identical_repeats": repeats, "checks": checks})
    return {"status": "diagnostic_only_no_waiver", "counts": dict(Counter(r["status"] for r in rows)),
            "rows": rows}
