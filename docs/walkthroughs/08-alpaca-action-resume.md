# 8 · Resuming after the duplicate corporate-action stop

The earlier importer correctly stopped rather than assuming that same-day distributions
were duplicates. Some are separate payments: [Ford confirmed its 2023 regular $0.15
and $0.65 supplemental cash dividends](https://shareholder.ford.com/files/doc_financials/2022/q4/2.2.23-People-Plan-Products-Position-Ford-Well-for-%27Pivotal%27-2023-Despite-Effect-of-Volume-Shortfall-on-Q4-Full-Year-2022-Results.pdf#page=2).

## Resume

1. Leave the `alpaca-study.partial` directory alone and run the same importer command again, with the same
   member list, renames and `--out` path. The saved price requests are reused. Only the corporate actions are
   fetched again, under new keys, and the old ones stay.
2. If it stops again, look in `alpaca-study.partial/validation.json` under `action_reconciliation`,
   `unresolved_events`: the symbol and date, the reason, and the provider's event ids, types and amounts. No
   amount is guessed. Do not edit a checkpoint or remove the check.
3. Run the comparison only when the import has written a ready manifest.

## What reconciles automatically

- An exact repeat of the same Alpaca ID and retained terms is one event. Conflicting
  terms under one ID stay unresolved.
- Different IDs alone do not establish separate payouts. When the official fields show
  ordinary plus special cash payments (or disjoint documented capital-gain payment
  legs) on the same USD security and dates, add them for that day's cash return. A
  duplicate-looking pair of IDs with the same category remains unresolved, even if
  the amounts are different. When currency, affected security, event identity or
  entitlement timing is missing, ask for issuer/provider confirmation instead of
  inferring it from the amount.
- Cash and split events on the same day require share-unit evidence; the importer
  does not guess ordering or per-share basis. Multiple split IDs also stop.
- A merger maps to the acquiree and a spin-off to the source company. The existing
  simulator cannot correctly settle most noncash or terminal events; applicable
  records become named exposure warnings, never invented proceeds. When only a
  processing date is known, the comparison flags any holding of the affected
  security during the study. Affected symbols outside the study are counted separately.

[Alpaca Market Data corporate-action schema](https://docs.alpaca.markets/us/reference/corporateactions-1)
