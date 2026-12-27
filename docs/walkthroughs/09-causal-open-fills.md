# 9 · Opening trades must not know the close

This changes how the offline comparison fills its trades, and nothing else: no data, no orders, no locked years.
The tests use invented prices:

    python -m pytest tests/test_exdate_execution.py tests/test_alpaca_history.py tests/test_slot_comparison.py tests/test_simulator.py

## What changed

At an ex-date, the previous execution price was proportional to
`open * (1 + dividend / close)`. With a prior close of $100, an opening
print of $84 and a $1 dividend, a later close of $80 made the modeled gap
pass 15%, while $100 made it fail. Both should skip the same trade.

* Keep closing total returns for the Rung 2 ranking. Use only the split-scaled
  opening print for the gap, fills and sale fees. Continue using the last
  session of each week for decisions and the next session's open for fills.
* Capture the prior holder's distribution before opening trades. Include it
  once in NAV, but never in same-open buying power. Retained holdings reinvest
  at that close without a fee; an exited holding receives modeled cash at
  that close. An ex-date buyer gets no distribution. A skipped sale is a hold.
* This is an **ex-date total-return model**, not a broker settlement ledger.
  Payable dates are absent from the normalized snapshot. Actual cash and DRIP
  availability may be later. Reported dividend totals are credits already
  reflected in equity, not amounts to add to performance.
* SPY buys at the common first raw open and pays one entry fee. Chain total
  returns only after the first close; assume no terminal liquidation.
* Stop on invalid prices, missing action-day prices after the series begins,
  invalid amounts, or a same-day split plus dividend of unresolved share basis.
  The original validation, holdout, exposure and delisting reviews still apply.
  In particular, this does not establish the completeness of dividend
  coverage or resolve rank effects of noncash events.

Expected calendar: 252 warmup sessions in 2016, starting cash on Jan 6 2017,
first trade session Jan 9 2017, 417 weekly decisions, 2,009 common equity
points, and a final mark on Dec 31 2024. No 2025–26 prices are required.
Other historical simulator call sites using embedded total-return inputs
are unchanged, not certified by these tests.

Sources: [SEC ex-date explanation](https://www.investor.gov/introduction-investing/investing-basics/glossary/ex-dividend-dates-when-are-you-entitled-stock-and)
and [Alpaca raw bars](https://docs.alpaca.markets/us/reference/stockbars).
