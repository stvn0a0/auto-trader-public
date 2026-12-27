# auto-trader

A Python system that ranks the S&P 500 once a week, holds the best 25 stocks, and can trade them by itself in an
Alpaca practice account. It is **practice money only**: no real-money account or key exists for this project.

The interesting part is the checking. Tests cut off future prices to catch look-ahead, every ladder run is logged with a
hash of its settings, and the trading loop stops itself when its plan, data or holdings look wrong.

**In this repository:** the test bench and simulator, the signals, the data checks and the trading loop.
**Off the shelf:** pandas and DuckDB for data, scikit-learn and LightGBM for the learning models, Alpaca's practice
account for orders, and Alpaca and Yahoo for prices.

**[Case study, with figures](https://stvn0a0.dev/work/auto-trader/)** · [Run it on made-up prices, no keys needed](#run-it)

## The result: no edge found

From January 2017 to December 2024, after a cost of 0.05% a trade and with dividends, the strategy earned **12.0% a
year and SPY, an S&P 500 index fund, earned 14.5%**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/result-dark.svg">
  <img src="docs/images/result-light.svg" alt="Line chart, January 2017 to December 2024: $5,000 became $14,747 in SPY and $12,371 in the 25-stock strategy.">
</picture>

| 2017 to 2024 | Return a year | $5,000 became | Worst drop |
|---|---|---|---|
| SPY | 14.5% | $14,747 | -33.8% |
| Strategy, 25 stocks | 12.0% | $12,371 | -41.4% |
| Strategy, 50 stocks | 11.3% | $11,724 | -38.2% |

- Holding every eligible stock equally earned 11.7%, so the ranking added about 0.4 points a year. No saved test shows
  that this is more than luck.
- The gap to SPY is uncertain by about 8 points a year either way, so it does not prove the ranking is bad. The study is
  marked provisional: 0.2% of the index's company-days since 2017 have no price.
- Free Yahoo prices had made the strategy look better, at 13.9%, because they leave out companies that no longer
  trade. The table uses prices that include them.
- A machine-learning ranker (ridge regression and LightGBM) did not beat the plain average of three momentum signals.
  That test ran on the Yahoo prices.

Every verdict, including the failures: [docs/RESULTS.md](docs/RESULTS.md).

**Status:** the trading loop is built and tested. There are no practice-trading results to report yet.

## Run it

You need Python 3.12 or newer and about 1 GB of disk space for the packages, but no GPU. The tests and the demo use
invented prices, so they need no keys and no price downloads. Last run from a fresh copy on 27 December 2026, on
Windows 11 (Python 3.14) and Ubuntu 24.04 (Python 3.12).

```bash
python3 -m venv .venv                         # Windows: py -m venv .venv
.venv/bin/pip install -e ".[dev,news]"        # Windows: .venv\Scripts\ instead of .venv/bin/
.venv/bin/pytest                              # 730 tests; 1.5 minutes on GitHub's Linux machine
.venv/bin/python -m autotrader.research.slot_comparison    # the test bench on 500 made-up stocks
.venv/bin/autotrader scoreboard build         # the saved results as a page: open site/index.html
```

The demo prints a report in which the 25-stock portfolio's `net_return` is 0.379. The prices are random, so that says
nothing about real markets.

With real prices, still without keys:

```bash
.venv/bin/autotrader data update              # S&P 500 members and Yahoo prices since 2015; takes a few minutes
.venv/bin/autotrader research rung --id 2     # one strategy through the test bench (1, 1b, 2 or 3)
```

The 2017 to 2024 result above needs Alpaca's price history, which is not in this repository:
[how it was downloaded and checked](docs/walkthroughs/07-alpaca-history.md). The commands of the trading loop are in
[its walkthrough](docs/walkthroughs/03-trading-loop.md#commands).

## How it is designed

Backtests are easy to fool yourself with, and unattended trading code fails in boring ways. Most of the code is there
to prevent one or the other.

**A ladder of ideas.** Each idea is a rung: an older 20-day indicator score, its seven ingredients, an average of three
momentum signals, a machine-learning ranker, then earnings dates and news. Every rung goes through the same test bench
and gets a written verdict: pass, fail, or cannot tell yet. A rung replaces the one below it only if it is measurably
better on the same dates.

**No peeking at the future.** For every signal and adjusted price, a test cuts the data off at random dates, computes
everything again, and requires the same values up to that date. That cannot catch a mistake within one day, and there
was one: on ex-dividend dates, the opening price used for trades already contained that day's close. The 2017 to 2024
study uses [corrected opening prices](docs/walkthroughs/09-causal-open-fills.md), with tests for exactly this. The
earlier runs on Yahoo prices still have it.

**Frozen rules.** The universe, costs, signals and pass marks are in [`declarations.toml`](declarations.toml). Every
rung run is logged in [`results/experiments.jsonl`](results/experiments.jsonl) with a hash of the research settings,
so a changed setting counts as a new try. The hash is the same in every logged run and in the 2017 to 2024 study. The
comparison of 25 and 50 stocks is not in that log; it is reported in [docs/RESULTS.md](docs/RESULTS.md).

**Locked years.** The research code refuses to score 2025 and 2026. They can be opened once, for all rungs together,
and only by a person typing a confirmation at a terminal. They are still closed.

**Order guards.** Sending is a dry run unless `--send` is given. Before the first order, the program checks that

- the account can neither borrow nor sell short, and nobody has pulled the emergency stop;
- there is a plan for exactly today, made from the last session's closes, and the market is in its sending window;
- the holdings at the broker match the local records.

A stock without a price from today, or with one over 15% away from the last close, is skipped. Three or more of those
stop the whole run, because that points to bad data.
A purchase may not be above 8% of the account, and purchases stop for the day once 60% of it has been traded. Each
order gets its own id, written down before it is sent, so that a crash or a second run does not buy the same thing
twice. Keys for real-money accounts are refused.

**Tests.** The Alpaca adapter runs against an offline stand-in for its web service, and the tests go through lost
answers, refused orders, stock splits, takeovers, power cuts and two sends at the same moment.

## Where things are

| Path | What it does |
|---|---|
| `declarations.toml` | Every frozen value: universe, costs, locked years, pass marks, signals, rungs |
| `src/autotrader/data/` | Downloads, dated snapshots (Parquet and DuckDB), quality checks |
| `src/autotrader/panel.py` | Prices as traded, and adjustments that never look ahead |
| `src/autotrader/signals/`, `models/` | The indicators, the momentum and risk signals, the machine-learning ranker |
| `src/autotrader/bench/` | Portfolio rule, simulator, yardsticks, random portfolios |
| `src/autotrader/research/` | Locked years, experiment log, pass rules, reports, the 2017 to 2024 study |
| `src/autotrader/events/`, `news/` | Earnings dates from SEC filings, news log and labels |
| `src/autotrader/live/` | Planner, order sender, guards, reconciliation with the broker, pause rule |
| `src/autotrader/scoreboard/` | The results page |
| `scripts/windows/` | The scheduled evening and morning jobs, and releases, for an always-on PC |
| `results/` | Reports, experiment log, pause level |
| `docs/walkthroughs/` | How each part works, starting from zero |
| `*.csv` | Corrections to the price data, each with its reason: new tickers, takeovers, dividends, index changes |

## Background

The project started on 13 December 2026. Its first rung is the score of an older stock-analysis script (2023, extended
in 2025), kept as the baseline to beat. This repository is a cleaned copy of a private one, so its commit history
starts later than the work.

## Data and credits

- The dates on which companies joined and left the S&P 500 come from
  [fja05680/sp500](https://github.com/fja05680/sp500) (MIT License, Copyright (c) 2019-2020 Farrell J. Aultman). The
  program downloads the list; there is no copy of it here.
- Prices come from [Alpaca](https://alpaca.markets) and, through [yfinance](https://github.com/ranaroussi/yfinance),
  from Yahoo Finance. No downloaded price files are in this repository, and the prices in the tests are made up.

## Licence

[MIT](LICENSE). This is research software, not financial advice.
