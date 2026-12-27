# 4 · Rung 3: machine learning, tested fairly

## The problem this part solves
"Use AI to predict" in the form the research supports: learn how to weight the 12 declared signals
to rank stocks for the next 21 sessions, and prove it beats the plain average on data it never saw.

## How it works, from zero
1. **Walk-forward** (`models/rung3.py`): to predict 2019, train on 2016-2018; for 2020, train on
   2016-2019; and so on. The model never sees the year it is tested on.
2. **The gap:** training rows stop early enough that their 21-session answers, plus 22 more sessions,
   end before the test year. Without it, answers would bleed across the boundary.
3. **Choosing settings without cheating:** five configurations were declared in advance (three
   ridge regressions, two LightGBM tree models). Each year, the choice is made on the last training
   year only. It picked LightGBM in most years. All five count as trials.
4. **The ladder test:** rung 3 against rung 2 on identical dates, needing a ranking that is
   measurably better (t of at least 2) and a return that is not lower.

## What happened (provisional, 2019-2024)
Rung 3 failed: +11.3% a year against +14.7% for equal-holding, 83% turnover a month, a 56% worst
drop. Its ranking was a bit better than rung 2's but far from measurable (t = 0.52), and its return
was 4 points a year lower. This is what the research predicted for price-only inputs: machine
learning adds least there and trades most. The fairer test (with company financials dated by
publication) needs data this project does not have yet.

## Notes to remember
- Train on the past, test on the future, leave a gap between them.
- Choose settings on training data only, and count every setting tried.
- A model that trades a lot must clear the cost hurdle first.
