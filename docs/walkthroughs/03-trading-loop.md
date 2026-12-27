# 3 · The trading loop: how orders go out safely

## The problem this part solves
Unattended trading code fails in boring ways: a job runs twice, runs late, trades on stale data,
or keeps going after something broke. The loop is built around those failures.

## How it works, from zero
1. **Evening** (`live/jobs.py: evening`): refresh data, check it runs through today's close, plan
   the next session's 25 targets with the *same* code the bench uses (a test checks the live lists equal
   the bench's), write a plain-language summary, ping the heartbeat.
   - Run it twice for the same day and the plan is the same; miss a week's last evening and the next run
     makes up for it from that day's closes.
   - One or two chosen stocks without a price keep their slots for up to five sessions, since the download
     may be at fault. More than two means bad data: no plan, never a sale.
   - If Alpaca no longer trades the stock either (a takeover, a new name), it leaves at the next ranking,
     as it does in the test bench. Practice accounts never pay out a takeover, so that money stays stuck:
     the page keeps the stock at its last price, and its replacement gets whatever cash is left.
2. **Morning** (`live/executor.py: run_send`), dry run unless `--send`:
   - every guard first: no borrowing and no shorting on the account; no kill-switch file; a ready
     plan for exactly today; inside 9:45 to 30 minutes before the close (New York time, from the
     broker's clock, so half days work); data from the last completed session; holdings that match
     the records (the broker is the record of truth; splits and recorded fills explain differences);
   - a price check on every planned order; three that are not from today
     or are more than 15% off stop everything (bad data);
   - cancel leftovers; send sells and wait; size buys from the cash the broker reports; send buys;
   - trouble with one stock (refused, no recent price, no longer traded) is skipped, written down and
     reported once; the others still go out.
3. **Order ids** are built from account, rung, date, stock, side and attempt, and written down
   before sending; after a crash the loop looks the id up at the broker before resending.
4. **Stopping it:** `live stop` writes the kill-switch file (checked before every order), suspends
   trading at the broker and cancels open orders. From a phone, cancel on Alpaca's website.
5. **The pause:** if the account falls further behind SPY over 63 sessions than the backtest's worst
   5% (frozen at -9.2%), new buys stop until `live resume` is run; exits still go out. Both sides count
   price changes only, because practice accounts pay no dividends, and the account is valued at each close
   from our own record of fills. After a resume the rule waits 21 sessions before it may act again.
6. **Alerts live off the PC** (a hosted heartbeat), so a PC that is asleep or has crashed still raises an alert.
7. **Releases:** the scheduler runs a tagged copy that passed its tests, never the folder being edited.

## Commands
They need practice-account keys, kept in the system keychain (`autotrader live store-keys --account paper-run`).
On the PC, Windows runs the daily ones by itself (`scripts/windows/run_job.ps1`).

```bash
.venv/bin/autotrader live setup-account --account paper-run   # no borrowing, no short selling
.venv/bin/autotrader live plan                                # evening: plan tomorrow from today's closes
.venv/bin/autotrader live plan-ready                          # is there a plan for today?
.venv/bin/autotrader live send                                # morning: DRY RUN unless --send
.venv/bin/autotrader live backup                              # a dated copy of the records
.venv/bin/autotrader live status
.venv/bin/autotrader live stop --reason "..."                 # kill switch + broker-side suspend + cancel all
.venv/bin/autotrader live unstop                              # and back again
.venv/bin/autotrader live resume --reason "..."               # buy again after the pause rule stopped new buys
.venv/bin/autotrader live accept-holdings --reason "..."      # the account is right and the records are not
.venv/bin/autotrader live drill --account paper-run           # set off every safety check once, without orders
```

Every command ends with 0 when it did its job. `live plan` and `live send` end with 3 when a check said no; the job
monitor has been told by then, except by `live plan --will-retry`. Anything else is a crash.

## Notes to remember
- Dry run is the default; sending needs `--send`.
- The broker is the record of truth; the local records explain differences or stop the run.
- The real safety is that no real-money account exists.
