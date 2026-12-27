# 1 · First answers: signals, the time machine and report cards

## The problem this part solves
"Does RSI predict anything?" needs a fair test: each day, use only what was known that day, and
compare the signal's ranking with what happened next.

## How it works, from zero
1. **Total-return index** (`panel.py`). One dollar invested on a stock's first day, dividends
   reinvested, split-proof. Built forward, so a split in 2024 never rewrites 2019. It matches
   prices adjusted the way Yahoo does it to within 0.01% a day (a test checks this).
2. **Signals** (`signals/`). An earlier script's seven indicators and its 20-day score are reproduced
   *exactly*: a test runs the original code on made-up prices with a split and dividends, and requires the same
   number to 9 decimal places. Even its quirk (it only ever downloaded 46 days, so its averages start
   fresh each time) is kept. Added: momentum, 52-week high, volatility, beta, short-term reversal.
3. **Ranks, not raw values.** Each day every signal becomes a percentile among the eligible stocks
   (1.0 = best). Ranking is what makes different signals comparable and combinable.
4. **The no-peeking test.** For every signal, the test rebuilds everything from data cut off at a
   random date and requires every value up to that date to be identical. Any signal that uses
   a later date fails it.
5. **Report cards** (`research/report_card.py`). For each signal and horizon (1, 5, 21, 63 days), the
   "IC" is how well the ranking's order matched the order of later returns (-1 to +1; a good stock
   signal scores 0.03 to 0.05). Dates are spaced one horizon apart, so the return windows do not overlap.

## What the first report cards said (provisional)
Every IC is tiny. The script's moving-average and MACD ingredients point the *wrong* way over three months
(t about -2.3 and -2.6), short-term "bounce" signals point the right way, and momentum is close to
zero on this sample. See `results/report_cards.md`.

## Notes to remember
- Compare stocks with each other on the same day; never predict one stock alone.
- Tests check every signal and adjusted price for use of later dates. They cannot catch same-day timing errors,
  such as a fill at the open whose price already includes that day's close on an ex-dividend date.
- Report cards explain; they may not be used to pick which signals go into a rung.
