# 2 · The portfolio bench: from a ranking to a verdict

## The problem this part solves
A good-looking ranking can still lose money once trading costs are paid. The bench turns a ranking
into a realistic portfolio and judges it against simple alternatives.

## How it works, from zero
1. **The slot rule** (`bench/portfolio.py`), the same for every rung and for the live loop: 25 slots;
   a held stock stays while it ranks in the top third; an empty slot goes to the best stock not held,
   only from the top tenth; otherwise the slot stays in cash. The gap between "enter at top 10%" and
   "leave below top 33%" is what keeps trading low.
2. **The simulator** (`bench/simulator.py`). Decide on Friday's close, trade at Monday's open, sells
   first, each new stock gets 1/25 of the account, 0.05% cost each way, skip any trade more than 15%
   from yesterday's close and retry the next day. A property test checks that the live version of the
   slot rule and the fast bench version always agree.
3. **Yardsticks** (`bench/yardsticks.py`): SPY, SPMO (a momentum fund), every eligible stock held
   equally, and 1,000 random 25-stock portfolios built by the same rule.
4. **The rule sheet** (`research/rules.py`), with its thresholds in `declarations.toml`. Rule 1 asks whether the
   ranking predicts (t of at least 2.5 to pass; fail only if the data rules out a useful signal;
   otherwise "cannot tell yet"). Rules 2-4 ask whether it beats equal-holding and random portfolios,
   survives double costs, and trades under 30% a month. Rule 5 waits for the locked years.
5. **The experiment log** counts every rung run, because the more variants are tried, the less a winner means.

## What the first verdicts said (provisional, 2016-2024)
| Rung | Verdict | Return a year | Equal-holding | Turnover a month |
|---|---|---|---|---|
| 1 · the earlier script's 20-day score | Fail | +6.9% | +13.7% | 183% |
| 1b · its ingredients, equal weights | Fail | +6.7% | +13.7% | 147% |
| 2 · plain momentum average | Cannot tell yet | +14.0% | +13.7% | 14% |

Rung 2 beat 78% of random portfolios (the bar is 80%) and trailed SPY by 1.2 points a year. Rung 1
traded the whole portfolio almost twice a month. Doubling the assumed costs widens its gap to equal-holding
from 6.8 to 9.1 points a year, so costs explain about a third of the 6.8.

## Running it again on the same prices
Skip `data update` and set `AUTOTRADER_DATA` to a folder with an existing snapshot (`bars/`, `actions/`,
`membership/` and `calendar/`). The random portfolios are cached by their inputs, so corrected prices or
eligibility force a rebuild even when the dates and the number of tickers match. `numbers.random_portfolios.cache_key`
in a rung's JSON report matches `randoms_cache_key` in the experiment log. It identifies the benchmark's inputs, not
the full snapshot.

## Notes to remember
- Trading slowly is a design choice, not an accident: enter high, leave low.
- "Beat equal-holding" is the test; "beat the index" is never claimed from a backtest.
- Most honest verdicts on eight years of data will be "cannot tell yet".
