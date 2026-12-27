# 11 · Finishing the Alpaca import

The download stopped on 561 dividend records that failed its checks.
This step resolves them offline, with the December 13 Yahoo snapshot as a second opinion and Alpaca's own
opening prices as a third.

    python -m autotrader.data.alpaca_finish --partial <download>/alpaca-study.partial \
      --membership <download>/inputs/sp500_ticker_start_end.csv --renames renames.csv \
      --second data --out data/alpaca-study
    python -m autotrader.research.alpaca_slots --snapshot data/alpaca-study

It needs no keys and has no network code. The download is never changed. Every decision is in the new
snapshot's `manifest.json` under `second_source` and `action_reconciliation`.

## What was wrong, and the rule for each

| Problem | How it showed | Rule |
|---|---|---|
| "Foreign" dividends | 499 records; 401 match Yahoo's dollar amounts | Dollars. Alpaca has no currency field; the flag means registered abroad |
| Amounts after foreign tax | 77 records at exactly 75% or 85% of Yahoo, from April 2023 | Restore the full amount only when Yahoo confirms it |
| One payment filed twice | Same amount under an old and a new CUSIP | One payment |
| Two payments on one day | Regular plus special or variable | The sum, when Yahoo or a company filing confirms it |
| Missing dividends | 188, mostly under a ticker the company no longer uses | Add Yahoo's, unless they belonged to the ticker's previous owner |
| Missing or misfiled spin-offs | YUM opened 28% down with no record; EQT's was filed as a 0.8 split | Use the ratio that fits the opening price |
| One ticker, two companies | DOW, DD, FOX, FOXA, IR | `ticker_owners.csv` splits them |
| Dead tickers reused later | MON (Monsanto) has 2021-22 prices | Drop prices that start after the company left the index |
| Stocks that stop trading | 86 of them | A written reason in `delistings.csv`, or the step refuses to finish |

The last one matters most: with an empty `delistings.csv`, every takeover counts as a total loss and the
25-stock result drops from 12.0% to 7.1% a year.

## How the result was checked

- Closing prices match Yahoo's within 0.5% on 99.86% of the 1.01 million member-days both have.
- Total returns match within one point in 99.4% of 4,088 stock-years, with no average bias (+0.001 points).
  The largest differences are Yahoo errors: a false 50-to-1 split for PARA, Tyco's prices under JCI, and
  CoreSite's dividends under COR.
- SPY's 36 dividends reproduce the fingerprint of State Street's list in `spy_reference.py` exactly.

## Limits

- No prices for BCR (Bard) in 2017, or for a few tickers that changed in 2017-18. At a full 4% weight all year,
  Bard would have added about 2% once, or 0.2 points a year.
- A spin-off counts as sold at the open and put back into the parent.
- A takeover ends at the last price, not the deal price; the difference is usually well under 1%.
- History starts in January 2016, so 2016 is used up by the 12-month signals.
