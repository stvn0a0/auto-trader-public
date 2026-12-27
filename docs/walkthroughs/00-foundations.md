# 0 · Foundations: where the data comes from and how it is kept honest

## The problem this part solves
A backtest is only as honest as its data. Two quiet ways data cheats: it can contain information
from the future (today's version of a past number), and it can be missing everything that died
(a list of today's companies has no bankruptcies in it). This phase builds the data layer so both
are visible and controlled.

## How it works, from zero
1. **Who was in the index, and when.** `data/membership.py` reads an open dataset of S&P 500 members
   with start and end dates. For any past date it answers "who was a member *then*", not "who is now".
2. **Prices as they really traded.** Yahoo serves prices already adjusted for every later split
   (Apple's 2020 price shows as ~$125, but it traded at ~$499). `data/yahoo.py` undoes every split
   dated after each row, so the stored price is the one people actually saw that day.
3. **Snapshots that never change.** `data/store.py` writes each download as a dated Parquet file and
   refuses to overwrite one, so the data behind a past run can always be read again.
4. **Checks on every load.** `data/quality.py` stops the run on impossible data (prices of zero, the
   index having 300 members), lists suspicious moves, and counts members with no prices. In the
   first download (December 2026), 72% of 2015's members had prices, rising to 99% for 2026, because
   Yahoo deletes dead companies.
   That gap is why every result from this stage is labelled **provisional**.
5. **One calendar.** `calendar.py` answers "what is the next trading day", "the last session of this
   week" (Thursday in a Good Friday week), using real trading days, never a weekday rule.

## Files to read first
`src/autotrader/data/yahoo.py` (the unsplit trick), `src/autotrader/data/quality.py`, and `results/data/quality.md`, which `autotrader data update` writes.

## Try it
`autotrader data check` prints the quality report. Look at the coverage table and the missing list.

## Notes to remember
- Store raw, as-traded prices; adjust later, and only up to the date being decided.
- A snapshot is written once and never edited.
- Survivor bias is measured and printed, not hidden.
