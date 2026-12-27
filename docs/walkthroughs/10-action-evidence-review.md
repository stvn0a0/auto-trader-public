# 10 · Checking the SPY benchmark and reviewing a stopped import

This is a read-only diagnostic for the 2016–24 study. It is separate from the importer and
the comparison. It does not download anything, need credentials, read price checkpoints,
modify the cache, approve a source, or create a ready snapshot. A successful audit is not
permission to run a backtest.

Its tests need no download:

    python -m pytest tests/test_action_review.py tests/test_alpaca_history.py tests/test_exdate_execution.py

Keep input files, source documents and reports outside Git.

## Check the reference, then the cache

Obtain the unmodified **US** [State Street historical distributions workbook](https://www.ssga.com/library-content/products/fund-data/etfs/us/spdr-etf-historical-distributions.xlsx)
from its [distribution page](https://www.ssga.com/us/en/individual/resources/documents/etf-dividend-distributions).
Do not substitute a foreign listing, a price series, a current schedule or another ticker.
The workbook is not included. First check its study projection alone:

    python -m autotrader.research.action_review --spy-workbook /path/to/spdr-etf-historical-distributions.xlsx

Expect `issuer_reference_only` and 36 verified quarters. For a provider match, use the **same**
membership and rename files that produced the blocked v2 import. No new download is necessary:

    python -m autotrader.research.action_review \
      --spy-workbook /path/to/spdr-etf-historical-distributions.xlsx \
      --partial /path/to/alpaca-study.partial \
      --membership /path/to/sp500_ticker_start_end.csv --renames renames.csv \
      --out /path/outside-the-checkout/action-review.json

For a stock cross-check, add `--candidates /path/to/candidates.csv` (the columns are in `research/action_evidence.py`).
The optional detailed report contains provider terms. Keep it local; choose a new filename
for each run. Without `--out` only a summary is printed. Exit 0 means the diagnostic completed,
including when the status is `blocked_review_only`. Exit 2 means the inputs or output failed
validation. Do not edit a checkpoint to make a check pass.

- **SPY:** The report checks both directions. Every reference date has a result; extra
  provider dates stay visible. Missing terms, other security identifiers, multiple IDs,
  conflicting dates, rates and other actions require review. An exact repeat of the same
  valid ID and retained payload counts once. An absent row is absent **in this cache**;
  that does not establish the provider never reported it. The audit does not fill it.
- **Stocks:** All blocked groups and unmodeled actions are retained, even for unheld
  symbols. Source records are counted separately from expanded aliases. The stock CSV
  links candidates by canonical ticker and ex-date, then checks each historical ticker,
  CUSIP, exchange, dates, currency and exact amount. A missing field is not a match.
  A candidate match is not issuer proof of its ex-date, currency or payout basis. Never
  infer withholding from a ratio, add a second payment from a new ID, or change a rate here.
- **Scope:** The audit checks the membership and rename hashes, complete v2 action request
  plan, receipts, normalization, prior counts and original stop. It neither rereads nor
  certifies any prices or alias overlaps. A prior reported no-bar list is not a coverage
  check. All price gaps, rank effects, distributions and delistings still need review.
  The old cache was not signed. A replay establishes consistency, not protection from
  coordinated edits or proof that upstream data was complete.

## Attach a field observation, never an override

Optionally add `--reviews /path/to/observations.json` and choose a **new** report name.
Use the previous report's `cache.scope_sha256`, a specific `cache.cases[].case_sha256`
and a matching `provider_events[].event_sha256`. Scope binds the original plan and every
action checkpoint, not just a ticker and date. An example template with invented values:

```json
{
  "schema": "autotrader-source-observations-v1",
  "scope_sha256": "<scope>",
  "observations": [{
    "case_sha256": "<case>",
    "event_sha256": "<event>",
    "reviewer": "analyst-1",
    "reviewed_utc": "2024-11-05T15:00:00Z",
    "source": {
      "authority": "issuer",
      "url": "https://issuer.invalid/release",
      "locator": "page 2, dividend table, row 1",
      "artifact": "release.pdf",
      "sha256": "<SHA-256 of the saved source bytes>"
    },
    "fields": {"currency": "USD", "rate": "1.00"}
  }]
}
```

Store the local source file next to the JSON. Use `shasum -a 256 release.pdf` on macOS.
Use a plain filename and a public HTTPS link without credentials or query parameters.
Allowed source types are issuer, exchange, regulator and provider. Include only fields
explicitly supported by that source. Monetary amounts are strings, not JSON floats.
Unknown cases, changed artifacts, duplicate fields from the same locator and override
keys stop validation. The checker reports missing fields and conflicts with the provider
or between sources. It does not fetch URLs, authenticate the reviewer, or assess the
truth of an assertion. Nothing in a review file can waive an importer gate.

## What the comparison now checks

The original 36-quarter test in the importer is necessary but insufficient. Even with
a ready manifest and recomputed checksums, `autotrader.research.alpaca_slots` now refuses
to score a snapshot unless the 36 SPY ex-dates and USD amounts exactly match the pinned
issuer projection, without rounding, extra actions, or unmodeled SPY events. No workbook
is needed at comparison time. This gate checks the normalized economic series only; the
separate audit is necessary to inspect the original IDs and source terms. Unmodeled
actions and missing member prices require review even when no held position was flagged,
since an unheld stock can change rankings.

Source check on 2026-12-17 UTC: the US workbook SHA-256 was
`c56e0dcbac53b66153aa7271113c39b9c65ee29ff2a46028706dfc8eca41ad92`.
The workbook changes over time. Two independent readers agreed on the 36 in-window
records. They are sorted by ex-date and hashed as compact JSON arrays of ISO ex-date,
record date, payable date and six-decimal cash strings, and separately as ex-date/cash
pairs. See `data/spy_reference.py` for both pins. A post-window payable date is retained
only as metadata on an in-window distribution, never as a later price or strategy signal.
Only the ex-date determines inclusion. A changed projection requires fresh source review.

Sources: [SPY US ticker, CUSIP, ISIN and exchange](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-sp-500-etf-trust-spy),
[NYSE Arca MIC](https://www.nyse.com/publicdocs/nyse/NYSE_Pillar_Gateway_Binary_Protocol_Specification.pdf#page=62)
and [Alpaca corporate actions](https://docs.alpaca.markets/us/reference/corporateactions-1).

## Read the BCR and CCE merger screen

The same blocked-cache command now also writes `terminal_review` under the existing
report's scope. The console shows counts only. Review each detailed row against the
linked filings. These are manually transcribed public terms for an eligible old common
share, not downloaded source artifacts or signed observations. They are **not** prices,
payable dates, approvals, settlement instructions, or a reason to add a ticker alias.

- **BCR → BDX.** The [Bard 8-K](https://www.sec.gov/Archives/edgar/data/9892/000119312517383532/d489045d8k.htm)
  (introductory note; Item 3.01) confirms the 2017-12-29 closing, $222.93 plus 0.5077 BD
  share, and a trading halt. See [BD's release](https://investors.bd.com/sec-filings/all-sec-filings/content/0001193125-17-383523/d517273dex991.htm)
  for tickers and the [2017 Q4 SEC list](https://www.sec.gov/divisions/investment/13f/13flist2017q4.pdf)
  (printed pages 74, 82) for common CUSIPs 067383109 and 075887109. The
  [agreement](https://www.sec.gov/Archives/edgar/data/9892/000119312517133511/d346289dex21.htm)
  §§1.02 and 2.07 specifies USD and cash in lieu of fractions. Fractional interests
  aggregate by record holder, with three-decimal calculations. Cash uses the mean of
  ten daily NYSE VWAPs through the last full session before closing, rounded down to
  cents on the cash amount. [Amendment 1](https://www.sec.gov/Archives/edgar/data/9892/000119312517240708/d431924dex21.htm)
  changes employee incentives, not this formula. Do not substitute one close, retain
  fractional shares, or infer the last usable trading session from the filing date.
- **CCE → CCE.** The [old ticker](https://www.sec.gov/Archives/edgar/data/1491675/000149167516000082/a20160524cceform8-kex991.htm)
  reappears on a different security. The [closing 8-K](https://www.sec.gov/Archives/edgar/data/1491675/000119312516610069/d201852d8k.htm)
  (Items 2.01, 3.01) separates legal completion on 2016-05-28 from the old shares'
  NYSE suspension at the 2016-05-31 open. The
  [successor 20-F](https://www.sec.gov/Archives/edgar/data/1650107/000165010717000030/a2016ccepannualfinancialre.htm)
  (Note 2; Nature of trading market) confirms USD 14.50 plus one new ordinary share
  and the new CCE identity. The [2016 Q2 SEC list](https://www.sec.gov/divisions/investment/13f/13flist2016q2.pdf)
  (printed pages 123, 5) deletes 19122T109 and adds G25839104. Do not splice the
  series by ticker or treat the cash component as an additional dividend.

The screen searches all replayed merger dates for an old ticker or CUSIP in a retained
top-level role, plus other action types on the documented boundary dates. A related row
is a candidate, not a verified event. An empty result means no candidate identified by
this screen. Same-ID conflicting payloads, additional candidates, missing fields and
differences stay visible. `literal_fields_agree_only` means exact comparisons of the
listed fields to a one-old-share representation only. A vendor may use different units
or a trading convention for the effective date; the checker does not translate them.
The filings do not establish historical bars, handling by a record holder or actual
payment times. The original stop, receipt checks and all unmodeled flags remain intact.

    python -m pytest tests/test_terminal_evidence.py tests/test_action_review.py

## Screen a separate old-share price export (optional, offline)

The action audit above still reads **no prices**. This separate command reads one
private, study-only CSV, not a provider cache. Run it only on an export you have
permission to use. It writes nothing, downloads nothing and cannot authorize an
import or a comparison. Do not pass credentials, post-2024 data, mixed-history
archives, or a current ticker's history as a proxy for a missing old security.

1. Retain the original vendor artifact, license, provenance and conversion notes
   outside Git. Produce one CSV per claimed **old** security, preserving any
   suspicious rows and original CUSIPs as text. Use this exact UTF-8 header:

       date,symbol,cusip,listing_mic,currency,feed,adjustment,open,high,low,close,volume

   Use the exchange session date (`YYYY-MM-DD`), study dates only, US listing
   MIC `XNYS`, `USD`, consolidated `sip`, `raw`, unadjusted decimal OHLC and integer
   shares. Never fill a blank from a ticker, another listing or the filing below.
   Keep missing values empty and unsupported labels distinct; they trigger flags.
   Do **not** relabel an exchange-only export as consolidated.
2. Record the export's SHA-256 when preparing it (`shasum -a 256 old-cce.csv`).
   Use that saved digest to verify the exact bytes later. Example for old CCE:

       python -m autotrader.research.terminal_prices \
         --symbol CCE --csv /private/old-cce.csv --sha256 "$SAVED_SHA256" --details

   For Bard use `--symbol BCR` with its own export and digest. Exit 2 means invalid
   input or configuration. Exit 0 only means the screen ran. Even with zero flags
   its status is `diagnostic_only_no_waiver`. A hash does not authenticate a source.
3. Check absent sessions, present-but-flagged sessions, and rows outside the grid
   separately. The comparison grid covers US sessions from the start of 2016
   strictly before legal completion (102 for CCE, 502 for BCR). It does not infer
   membership or a last trade. Bard's closing day remains unresolved. CCE's old
   and new securities are never combined, even when both say CCE. Every duplicate
   date is flagged on **all** its rows. Zero volume and a missing open are not
   evidence of a traded bar. Identical OHLC **and** volume on consecutive sessions
   are flagged for review, not proof of a stale print. `--details` gives line
   numbers, reasons and absent dates without printing private prices.

For otherwise comparable rows, the command tests old-share closes without rounding:

- **BCR, 067383109:** [Bard proxy, pp. 41–42](https://www.sec.gov/Archives/edgar/data/9892/000119312517220263/d420627ddefm14a.htm)
  gives $253.07 on 2017-04-21 and $314.89 on 2017-06-29. The BD and implied
  consideration columns are not Bard's close.
- **CCE, 19122T109:** Note 6 of the pro forma financial information identifies
  $48.96 on [2016-03-08, F-4/A pp. 167–168](https://www.sec.gov/Archives/edgar/data/1650107/000119312516503704/d42920df4a.htm)
  and $50.74 on [2016-03-31, prospectus pp. 168–169](https://www.sec.gov/Archives/edgar/data/1650107/000119312516537212/d42920d424b3.htm).
  The dated closes are inputs to estimates, not settlement prices. Do not reverse
  the later EUR accounting adjustment or subtract merger cash to reconstruct bars.

Agreement checks one field on one date. Differences, including a different close
convention, need review. The screen cannot establish data rights, completeness,
venue equivalence or truthful source labels. The [NYSE Closing Prices spec, pp. 4–6](https://www.nyse.com/publicdocs/nyse/data/TAQ_Closing_Prices_Client_Spec_v2.2.pdf)
describes an entitlement-based archive with CUSIPs; its venue volume and possible
carried prices do not establish consolidated daily bars. Verify historical file
definitions rather than projecting today's layout backward.

    python -m pytest tests/test_terminal_prices.py tests/test_terminal_evidence.py tests/test_action_review.py
