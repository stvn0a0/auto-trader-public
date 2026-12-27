"""Signal report cards: does a high rank go with higher later returns, and at what cost in trading?

For each horizon h (in sessions) the card samples decision dates every h sessions, so the
forward windows do not overlap. Report cards are for understanding; they may not be used to
change which signals go into a rung.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from autotrader.calendar import TradingCalendar
from autotrader.research.lock import Lock
from autotrader.research.returns import forward_open_returns
from autotrader.signals.registry import FeatureContext

FOOTER = ("Results from the free-data stage are provisional: the price source is missing many companies "
          "that no longer trade. This is research software, not financial advice.")


def rank_ic(ranks: pd.DataFrame, fwd: pd.DataFrame, dates) -> pd.Series:
    """Spearman correlation across stocks, one value per date (stocks with both values only)."""
    out = {}
    for d in pd.DatetimeIndex(dates):
        r, f = ranks.loc[d], fwd.loc[d]
        ok = r.notna() & f.notna()
        if ok.sum() < 10:
            continue
        out[d] = r[ok].rank().corr(f[ok].rank())
    return pd.Series(out, dtype=float)


def summarize_ic(ic: pd.Series) -> dict:
    n = int(ic.notna().sum())
    mean = float(ic.mean()) if n else float("nan")
    sd = float(ic.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean_ic": mean, "sd_ic": sd, "se": se, "t": mean / se if se and se > 0 else float("nan")}


def _sample_dates(ctx: FeatureContext, lock: Lock, cal: TradingCalendar, h: int, start, end) -> pd.DatetimeIndex:
    dates = cal.every(h, start, end)
    last_ok = len(cal.sessions) - 2 - h
    dates = dates[[cal.sessions.get_loc(d) <= last_ok for d in dates]]
    return lock.before(dates, h, cal)  # a card never scores the locked years, opened or not


def report_card(ctx: FeatureContext, name: str, lock: Lock, cal: TradingCalendar, start, end,
                horizons=(1, 5, 21, 63)) -> dict:
    card: dict = {"signal": name, "horizons": {}}
    last = None
    for h in horizons:
        dates = _sample_dates(ctx, lock, cal, h, start, end)
        fwd = forward_open_returns(ctx.tr_open, h).reindex(dates)
        ic = rank_ic(ctx.rank(name, dates), fwd, dates)
        card["horizons"][str(h)] = summarize_ic(ic)
        if len(dates):
            last = max(last, dates.max()) if last is not None else dates.max()
    # trading cost proxies on the 21-session grid
    d21 = _sample_dates(ctx, lock, cal, 21, start, end)
    ranks = ctx.rank(name, d21)
    top = ranks >= 0.9
    churn, auto = [], []
    for a, b in zip(d21[:-1], d21[1:]):
        prev, cur = set(top.columns[top.loc[a]]), set(top.columns[top.loc[b]])
        if cur:
            churn.append(1 - len(prev & cur) / len(cur))
        ok = ranks.loc[a].notna() & ranks.loc[b].notna()
        if ok.sum() >= 10:
            auto.append(ranks.loc[a][ok].corr(ranks.loc[b][ok]))
    card["top_decile_turnover_21"] = float(np.mean(churn)) if churn else float("nan")
    card["rank_autocorr_21"] = float(np.mean(auto)) if auto else float("nan")
    card["last_decision"] = str(last.date()) if last is not None else None
    return card


def correlation_matrix(ctx: FeatureContext, names, dates) -> pd.DataFrame:
    ranks = {n: ctx.rank(n, dates) for n in names}
    m = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            vals = []
            for d in dates:
                x, y = ranks[a].loc[d], ranks[b].loc[d]
                ok = x.notna() & y.notna()
                if ok.sum() >= 10:
                    vals.append(x[ok].corr(y[ok]))
            m.loc[a, b] = np.mean(vals) if vals else np.nan
    return m


def write_report_cards(ctx: FeatureContext, lock: Lock, cal: TradingCalendar, out_dir: Path, names,
                       start, end, horizons=(1, 5, 21, 63)) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = [report_card(ctx, n, lock, cal, start, end, horizons) for n in names]
    d21 = _sample_dates(ctx, lock, cal, 21, start, end)
    corr = correlation_matrix(ctx, list(names), d21)

    lines = ["# Signal report cards (provisional)", "",
             "How to read this: for each signal and each horizon, the **mean IC** is the average, over dates, of how "
             "well the order of the signal's ranking matched the order of the stocks' later returns (from -1 to +1; "
             "0 means no link; a good stock signal scores only about 0.03 to 0.05). **t** is the mean divided by its "
             "margin of error; dates are spaced one horizon apart so the windows do not overlap. Locked years "
             "(2025 and 2026) are not scored.", ""]
    hs = [str(h) for h in horizons]
    lines.append("| Signal | " + " | ".join(f"IC {h}d (t)" for h in hs) + " | Top-tenth turnover per 21d | Rank autocorr 21d |")
    lines.append("|---|" + "---|" * (len(hs) + 2))
    for c in cards:
        cells = []
        for h in hs:
            v = c["horizons"][h]
            cells.append(f"{v['mean_ic']:+.3f} ({v['t']:+.1f})" if v["n"] else "n/a")
        lines.append(f"| {c['signal']} | " + " | ".join(cells)
                     + f" | {c['top_decile_turnover_21']:.0%} | {c['rank_autocorr_21']:.2f} |")
    lines += ["", "## How much the signals overlap (average correlation of their rankings)", "",
              "| | " + " | ".join(corr.columns) + " |", "|---|" + "---|" * len(corr.columns)]
    for a, row in corr.iterrows():
        lines.append(f"| {a} | " + " | ".join(f"{v:.2f}" for v in row.to_numpy()) + " |")
    lines += ["", f"Last decision scored: {max((c['last_decision'] or '') for c in cards)}", "", FOOTER, ""]
    path = out_dir / "report_cards.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "report_cards.json").write_text(json.dumps(
        {"cards": cards, "correlation": corr.round(4).to_dict()}, indent=2, default=str), encoding="utf-8")
    return path
