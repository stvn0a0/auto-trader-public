# 5 · News and events: rungs 4a and 4b

## The problem this part solves
Fresh news is priced in within seconds, so the useful roles are slower: a safety filter and a
logged ingredient that can be tested fairly later.

## 4a · The earnings filter (`events/`)
- Earnings dates come from SEC filings (8-K Item 2.02, timestamped, free). The SEC requires a name and
  email on automated requests, read from `AUTOTRADER_SEC_USER_AGENT`.
- The next date is estimated only from earlier dates (last date plus the typical gap), the same
  guess the live loop has to make.
- It blocks new buys in the 5 sessions before an expected report and never forces a sale.
- Judged as a risk rule: adopted only if it shrinks the worst days and costs at most half a point a year.

## 4b · News labels (`news/`)
- Every evening the raw news is saved with timestamps (history is the scarce thing).
- With labelling switched on, Claude Haiku 5.5 (pinned) labels each item: event type, good or bad,
  hard numbers or soft story, strength 1 to 5. It only labels; it never trades.
- A modern model may already know what happened after old news, so old news cannot test it fairly.
  The honest options are a forward log (years before a verdict) or small date-limited models. Today
  4b is **not testable yet**, and the report says exactly what is missing.

## Notes to remember
- Never race the news; use it slowly or as a filter.
- An AI labels; rules decide.
- Test a language model only on text it could not have seen.
