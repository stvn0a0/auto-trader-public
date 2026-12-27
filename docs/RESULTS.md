# Results

Every verdict, newest at the bottom. Free-data results are provisional.

The 13 December runs used the first Yahoo snapshot, before renamed tickers were corrected: 86.2% of member-days had
prices, and BBT carried another company's prices. Only rung 2 has been re-run since, on the Alpaca data. The reason
shown for rule 3 is standard wording for a failed double-cost test; rungs 1, 1b and 3 also trail equal-holding at
normal costs.

## 2026-12-13 · Rung 1: FAIL (provisional)

The existing 20-day score, as written, technical part only. Why: rule 1: the data rules out a useful signal; rule 3: it only works with unrealistically cheap trading; rule 4: it trades too often. Return +6.91% a year against +13.74% for equal-holding. Details: results/rungs/1.md (run 20261213T210221-1-1).

## 2026-12-13 · Rung 1b: FAIL (provisional)

The same seven ingredient scores, each ranked across stocks and averaged equally. Why: rule 1: the data rules out a useful signal; rule 3: it only works with unrealistically cheap trading; rule 4: it trades too often. Return +6.67% a year against +13.74% for equal-holding. Details: results/rungs/1b.md (run 20261213T210341-1b-2).

## 2026-12-13 · Rung 2: CANNOT TELL YET (provisional)

Plain average of the three trend signals. Starts in charge. Why: rule 1: cannot tell; rule 2: not met. Return +14.00% a year against +13.74% for equal-holding. Details: results/rungs/2.md (run 20261213T210418-2-3).

## 2026-12-13 · Rung 3: FAIL (provisional)

Learned weights over the declared signals, predicting the 21-session forward rank. Why: rule 3: it only works with unrealistically cheap trading; rule 4: it trades too often. Return +11.29% a year against +14.68% for equal-holding. Details: results/rungs/3.md (run 20261213T211510-3-9).

## 2026-12-13 · Ladder: rung 3 vs rung 2: no detectable improvement: the simpler rung stays in charge (provisional)

Ranking score difference +0.0246 per period, t = 0.52 (needs 2.0); return after costs -4.05% a year (needs not lower).

## 2026-12-13 · Rung 4b: NOT TESTABLE YET

No news archive with reliable timestamps going back before the date-limited models' cutoffs is in hand (Alpaca's archive is said to start in 2015 but needs the practice keys to check).

## 2026-12-21 · Rung 2 at 25 and 50 holdings against SPY, on data with the dead companies: BEHIND SPY

First result on the Alpaca data (98.6-99.99% of index member-days priced each year; Yahoo has 88.6% overall). January 2017 to December 2024, 417 weekly decisions, 5 bps a trade, dividends included.

| | Return a year | $5,000 became | Worst drop |
|---|---|---|---|
| SPY | 14.51% | $14,747 | -33.8% |
| 25 holdings | 12.02% | $12,371 | -41.4% |
| 50 holdings | 11.26% | $11,724 | -38.2% |

- Every eligible stock held equally earned 11.66% a year, so the ranking added about 0.4 points and equal weighting cost about 2.9.
- 50 holdings were not better: a smaller worst drop, a lower return. The gap between the two (0.75 points a year) is too small to tell from noise (t 0.4; the input to that test is not saved in the repository).
- The gap to SPY does not prove that the ranking is bad (25 holdings: t -0.6, give or take 8 points a year), but nothing here shows an edge.
- The Yahoo data had flattered this strategy: 13.90% a year on the same dates. The dead companies and the corrected tickers cost it 1.9 points.
- This spends one new trial (the 50-slot variant) on 2017-2024, counted here and not in `results/experiments.jsonl`. The 25-slot run repeats rung 2 on better data. 2025-2026 stays closed.

Still missing: 2,264 member-days from 2017 on (0.2%), mostly CA, MON, WYND, BCR and APTV in 2017-18. The one open flag, LM, left the index in 2016. Details: results/alpaca/comparison.json, docs/walkthroughs/11-finishing-the-import.md.

## 2026-12-22 · Rung 4b: NOT TESTABLE YET

No news archive that goes back before the date-limited models' cutoffs is in hand. Checked on 22 December 2026: the practice account can read Alpaca's news back to 29 April 2026, not to 2015 as hoped.
