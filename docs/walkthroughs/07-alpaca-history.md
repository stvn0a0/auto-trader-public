# 7 · Prices with the dead companies: the Alpaca download and the comparison with SPY

## The problem this part solves
Yahoo deletes most companies that stop trading, so a backtest on its prices only ever buys survivors.
Alpaca's history still has them. Two commands turn it into a study: one downloads and checks 2016 to 2024,
the other compares 25 and 50 holdings with SPY. Neither can reach an account, an order, or prices from 2025 on.

## How it works, from zero
1. **Get the member list.** Download the historical S&P 500 list from
   [fja05680/sp500](https://github.com/fja05680/sp500) (`S&P 500 Ticker Intervals.csv`, MIT licence) and keep that
   copy: the importer records its hash. A list of today's members will not do. The study used the file as it was
   in mid-December 2026, when it was still called `sp500_ticker_start_end.csv`.
2. **Download.** With an Alpaca key pair in the environment (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`):

       python -m autotrader.data.alpaca_history --membership sp500_ticker_start_end.csv --renames renames.csv --out alpaca-study

   Every finished request is saved in `alpaca-study.partial`, so the same command picks up where it stopped. The
   prices are Alpaca's consolidated SIP feed, not the IEX feed.
   ([bars](https://docs.alpaca.markets/us/reference/stockbars),
   [corporate actions](https://docs.alpaca.markets/us/reference/corporateactions-1))
3. **Check.** The snapshot is written only if every SPY session is there, at least 90% of member-days have a price in
   each year, all 36 quarterly SPY dividends are found, and Apple's and NVIDIA's known splits are right. A renamed
   company's two tickers are joined only where their prices agree. Anything unclear stops the import, and
   `alpaca-study.partial/validation.json` says why.
4. **Compare**, offline:

       python -m autotrader.research.alpaca_slots --snapshot alpaca-study

   Every file's hash is checked first. 2016 only warms up the indicators, and all three lines run from January 2017
   to December 2024. 25 slots get 4% of equity each and 50 slots get 2%, with the same ranking, costs and next-open
   fills. SPY starts at the same open, pays the same cost and reinvests its dividends.

## What happened
The real download stopped at step 3 on 561 dividend records. Parts 8 to 10 are the checks that followed,
[part 11](11-finishing-the-import.md) settled the records with a second source, and the result is in
[RESULTS.md](../RESULTS.md).

## Notes to remember
- Data that only has survivors flatters a strategy: here by 1.9 points a year.
- When a check fails, stop and say why. Never fill the gap with a guess.
- Practise on invented data first: `python -m autotrader.research.slot_comparison` needs no download.
