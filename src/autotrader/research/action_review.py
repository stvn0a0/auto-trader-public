"""Verify a State Street SPY reference and optionally audit a blocked local action cache. Offline only."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import zlib

from autotrader.data import alpaca_history as h, spy_reference
from autotrader.declarations import load_declarations
from autotrader.config import REPO_ROOT
from autotrader.research import action_checkpoints, action_evidence, terminal_evidence

SCHEMA = "autotrader-evidence-audit-v1"


def audit(args):
    h.demand(load_declarations(REPO_ROOT / "declarations.toml").lock.start > h.END,
             "Study overlaps the declared holdout")
    reference, source = spy_reference.read_issuer(args.spy_workbook)
    report = {"schema": SCHEMA, "status": "issuer_reference_only", "study_end": str(h.END.date()),
              "spy_reference": source, "corrections_applied": 0, "snapshot_created": False,
              "prices_read": False, "backtest_run": False}
    summary = dict(report)
    if args.partial:
        cache, events, aliases = action_checkpoints.replay(args.partial, args.membership, args.renames)
        spy = action_evidence.spy_audit(events, reference)
        report.update(status="blocked_review_only", cache=cache, spy_reconciliation=spy)
        summary.update(status=report["status"], cache={k: v for k, v in cache.items() if k in (
            "scope_sha256", "action_checkpoints", "provider_rows", "blocked_groups", "unmodeled_source_records",
            "unmodeled_rows_including_aliases", "raw_tickers_without_bars_as_reported")},
            spy_reconciliation={"counts": spy["counts"], "dates_missing_in_cache": spy["dates_missing_in_cache"],
                                "extra_rows": len(spy["outside_reference_dates"]),
                                "all_terms_agree": spy["all_terms_agree"]})
        terminal = terminal_evidence.terminal_review(events)
        report["terminal_review"] = terminal
        summary["terminal_review"] = {"status": terminal["status"], "counts": terminal["counts"]}
        if args.candidates:
            candidates = action_evidence.candidates(args.candidates, cache["cases"], aliases)
            report["stock_candidates"] = candidates
            summary["stock_candidates"] = {"status": candidates["status"], "counts": candidates["counts"]}
        if args.reviews:
            notes = action_evidence.observations(args.reviews, cache)
            report["reviews"] = notes
            summary["reviews"] = {"status": notes["status"], "observations": len(notes["observations"]),
                                  "distinct_cases": notes["distinct_cases"],
                                  "source_disagreements": len(notes["source_disagreements"])}
    return report, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--spy-workbook", required=True, type=Path, help="unmodified State Street US distribution XLSX")
    p.add_argument("--partial", type=Path, help="existing blocked v2 .partial directory; opened read-only")
    p.add_argument("--membership", type=Path, help="original pinned membership CSV")
    p.add_argument("--renames", type=Path, help="original pinned renames.csv")
    p.add_argument("--candidates", type=Path, help="optional diagnostic stock evidence CSV (never an override)")
    p.add_argument("--reviews", type=Path, help="optional field-level source observations JSON")
    p.add_argument("--out", type=Path, help="new private detailed JSON report outside the cache; never overwrite")
    a = p.parse_args(argv)
    if (a.partial and not (a.membership and a.renames)) or (
            not a.partial and any([a.membership, a.renames, a.candidates, a.reviews])):
        p.error("For a provider audit supply --partial, --membership and --renames together")
    try:
        report, summary = audit(a)
        if a.out:
            h.demand(not a.partial or not a.out.resolve().is_relative_to(a.partial.resolve()),
                     "Keep the review report outside the original cache")
            data = json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n"
            with os.fdopen(os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
                f.write(data)
        print(json.dumps(summary, indent=2, allow_nan=False, sort_keys=True))
    except h.DataError as exc:
        p.exit(2, f"Review stopped: {exc}\n")
    except FileExistsError:
        p.exit(2, "Review stopped: choose a new report file; nothing was overwritten.\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, csv.Error, zlib.error,
            RecursionError, EOFError):
        p.exit(2, "Review stopped: invalid evidence, malformed cache, or report I/O failure.\n")
    return 0  # Completion of an audit does NOT approve or create a snapshot.


if __name__ == "__main__":
    raise SystemExit(main())
