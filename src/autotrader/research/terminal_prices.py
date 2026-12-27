"""Screen a private, study-only BCR or CCE daily export. Never import, splice or fill prices."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re

from autotrader.config import REPO_ROOT
from autotrader.data import alpaca_history as h
from autotrader.declarations import load_declarations
from autotrader.research.action_checkpoints import read_bytes
from autotrader.research.terminal_evidence import EDGAR, REFERENCES

SECURITIES = {ref.old_symbol: ref for ref in REFERENCES}
HEADER = "date symbol cusip listing_mic currency feed adjustment open high low close volume".split()
# Contemporaneous old-share closing quotes, NOT the implied deal values or acquirer prices.
# See walkthrough 10 for locators. They never enter a bar, portfolio or trading rule.
BARD_PROXY = EDGAR + "9892/000119312517220263/d420627ddefm14a.htm"
CLOSE_CHECKS = {
    "067383109": {
        "2017-04-21": ("253.07", BARD_PROXY),
        "2017-06-29": ("314.89", BARD_PROXY),
    },
    "19122T109": {
        "2016-03-08": ("48.96", EDGAR + "1650107/000119312516503704/d42920df4a.htm"),
        "2016-03-31": ("50.74", EDGAR + "1650107/000119312516537212/d42920d424b3.htm"),
    },
}
PRICE = re.compile(r"[0-9]{1,12}(?:\.[0-9]{1,18})?")


def _rows(raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    h.demand(next(reader, None) == HEADER, "Unexpected daily evidence CSV header")
    by_date = defaultdict(list)
    for fields in reader:
        h.demand(reader.line_num <= 10_001 and len(fields) == len(HEADER), "Malformed or oversized CSV")
        row = dict(zip(HEADER, fields, strict=True))
        try:
            day = date.fromisoformat(row["date"])
        except ValueError:
            raise h.DataError("Expected canonical study dates only") from None
        h.demand(day.isoformat() == row["date"] and h.START.date() <= day <= h.END.date(),
                 "Expected canonical study dates only")
        by_date[row["date"]].append((reader.line_num, row))
    h.demand(by_date, "No daily evidence rows")
    return by_date


def _issues(row, ref, sessions, duplicate):
    flags = []
    if duplicate:
        flags.append("duplicate_date")
    if row["symbol"] != ref.old_symbol:
        flags.append("wrong_symbol")
    if row["cusip"] == ref.received_cusip:
        flags.append("received_security_not_old_share")
    elif row["cusip"] != ref.old_cusip:
        flags.append("wrong_or_missing_cusip")
    day = row["date"]
    if day not in sessions:
        flags.append("not_a_session")
    if ref.suspended_at_open and day >= ref.suspended_at_open:
        flags.append("at_or_after_suspension")
    elif day == ref.legal_close:
        flags.append("closing_day_needs_trade_evidence")
    elif day > ref.legal_close:
        flags.append("after_legal_close")

    for field, value in (("listing_mic", "XNYS"), ("currency", "USD"), ("feed", "sip"), ("adjustment", "raw")):
        if row[field] != value:
            flags.append("check_" + field)
    # A carry-forward close is not a traded bar. Do not infer a trade from OHLC alone.
    if not re.fullmatch(r"[1-9][0-9]{0,17}", row["volume"]):
        flags.append("no_positive_share_volume")
    if not all(PRICE.fullmatch(row[p]) and Decimal(row[p]) > 0 for p in h.PRICES):
        flags.append("missing_or_invalid_price")
    else:
        opening, high, low, close = (Decimal(row[p]) for p in h.PRICES)
        if not low <= min(opening, close) <= max(opening, close) <= high:
            flags.append("inconsistent_ohlc")
    return flags


def screen(path, symbol, sha256, *, details=False):
    """Audit one claimed old security; even full agreement grants no permission to score it."""
    h.demand(symbol in SECURITIES and re.fullmatch("[a-f0-9]{64}", sha256),
             "Specify an old security and the saved lowercase SHA-256 of its export")
    h.demand(load_declarations(REPO_ROOT / "declarations.toml").lock.start > h.END,
             "Study overlaps the declared holdout")
    raw = read_bytes(path, 2_000_000)
    h.demand(hashlib.sha256(raw).hexdigest() == sha256, "Daily evidence file hash differs")
    by_date = _rows(raw)
    ref = SECURITIES[symbol]
    sessions = {d.date().isoformat() for d in h.expected_sessions()}
    # This is a search grid, NOT an assertion of listing, membership or a last trade.
    grid = {d for d in sessions if d < ref.legal_close}
    ordinal = {day: n for n, day in enumerate(sorted(grid))}
    quotes = CLOSE_CHECKS[ref.old_cusip]
    checks = {day: {"source": url, "status": "absent_in_export"} for day, (_, url) in quotes.items()}
    issues, flagged, unflagged = [], Counter(), set()
    previous = None
    for day, group in sorted(by_date.items()):
        for line, row in group:
            flags = _issues(row, ref, sessions, len(group) > 1)
            if not flags:
                # Flag a possible carried record, not just a repeated close. Never
                # conclude there was no trade; a genuine repeat is also possible.
                ohlcv = tuple(Decimal(row[k]) for k in (*h.PRICES, "volume"))
                if previous == (ordinal[day] - 1, ohlcv):
                    flags.append("same_ohlcv_as_previous_session")
                previous = (ordinal[day], ohlcv)
            if day in quotes:
                if flags:
                    checks[day]["status"] = "not_comparable"
                elif Decimal(row["close"]) != Decimal(quotes[day][0]):
                    checks[day]["status"] = "differs_for_review"
                    flags.append("filing_close_differs")
                else:
                    checks[day]["status"] = "close_agrees_only"
            if flags:
                issues.append({"line": line, "date": day, "flags": flags})
                flagged.update(flags)
            else:
                unflagged.add(day)

    missing = sorted(grid - by_date.keys())
    report = {
        "schema": "autotrader-terminal-price-screen-v1", "status": "diagnostic_only_no_waiver",
        "symbol": symbol, "old_cusip": ref.old_cusip, "csv_sha256": sha256,
        "legal_close": ref.legal_close, "suspended_at_open": ref.suspended_at_open,
        "comparison_sessions": len(grid), "absent_sessions": len(missing),
        "flagged_sessions_in_grid": len(grid.intersection(by_date) - unflagged),
        "unflagged_sessions": len(unflagged), "rows_outside_grid": sum(
            len(group) for day, group in by_date.items() if day not in grid),
        "flagged_rows": len(issues), "row_flag_counts": dict(flagged),
        "filing_checks": checks, "corrections_applied": 0, "snapshot_created": False, "backtest_run": False,
    }
    if details:
        report.update(issues=issues, absent_dates=missing)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--symbol", required=True, choices=sorted(SECURITIES), help="old US security only")
    p.add_argument("--csv", type=Path, required=True, help="private 2016–24 export; see walkthrough 10")
    p.add_argument("--sha256", required=True, help="previously recorded SHA-256 of that export")
    p.add_argument("--details", action="store_true", help="show missing dates and flagged line numbers, never prices")
    args = p.parse_args(argv)
    try:
        report = screen(args.csv, args.symbol, args.sha256, details=args.details)
    except h.DataError as exc:
        p.exit(2, f"Screen stopped: {exc}\n")
    except (OSError, ValueError, KeyError, TypeError, csv.Error, OverflowError):
        p.exit(2, "Screen stopped: invalid local CSV or study configuration.\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0  # Diagnostic ran, not permission to import or trade.


if __name__ == "__main__":
    raise SystemExit(main())
