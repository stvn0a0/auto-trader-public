# 6 · 25 or 50 holdings: a rehearsal on invented prices

Run the synthetic comparison from an installed checkout:

    python -m autotrader.research.slot_comparison

It prints JSON only. It reads no price snapshots, uses no account or network, and never opens the
2025–26 holdout. It doesn't change the declarations, the live planner or the experiment log.
The numbers are testing output from invented prices, not market evidence.

Both runs use the same 500 invented symbols, Rung 2 scores and eligibility, weekly decisions,
next-open execution, starting cash, transaction costs, gap guard, and minimum order dollars.
The current 25-slot portfolio is unchanged. The 50-slot variant uses the same one-slot share
of equity for new names: 2% instead of 4%. Held weights still drift as in the existing simulator.

Entry remains in the top tenth and retention in the top third for both sizes. Doubling the
percentile cutoffs would change what qualifies, not just the slot cap, so that isn't part of this
comparison. Even a 50-slot portfolio can hold fewer names when candidates, cash, or fills run
short. A pending exit can temporarily leave held names above the target count. Read target
capacity, actual holdings, average cash, and skipped trades along with returns and drawdown.

Turnover is the project's sell-side measure: sales in a month divided by that month's mean
equity. The equal-weight comparison uses the same dates and costs on the same invented
universe. SPY isn't included because these aren't market prices.
