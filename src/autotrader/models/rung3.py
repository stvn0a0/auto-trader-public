"""Rung 3: learned weights over the declared signals, predicting each stock's rank over the next
21 sessions.

Walk-forward: for each test year, train on every earlier year (at least three). Training rows
are sampled every 5 sessions and stop early enough that their 21-session labels, plus a 22-session
gap, end before the test year starts. Which of the five declared configurations to use is chosen
on an inner validation year carved from the training years only; the test year is never seen
until the chosen model predicts it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from autotrader.bench.splits import walk_forward_years
from autotrader.calendar import TradingCalendar
from autotrader.declarations import Declarations
from autotrader.research.lock import Lock
from autotrader.research.returns import forward_open_returns
from autotrader.signals.registry import FeatureContext

STEP = 5


def _last_allowed(cal: TradingCalendar, before, horizon: int, gap: int) -> pd.Timestamp:
    first = cal.sessions[cal.sessions >= pd.Timestamp(before)][0]
    pos = cal.sessions.get_loc(first)
    return cal.sessions[pos - (1 + horizon + gap) - 1]


def training_dates(cal: TradingCalendar, train_start, test_start, horizon: int, gap: int, step: int = STEP):
    """Every `step` sessions from train_start, ending so that label window + gap ends before test_start."""
    return cal.every(step, train_start, _last_allowed(cal, test_start, horizon, gap))


def inner_split(cal: TradingCalendar, train_start, test_start, horizon: int, gap: int, step: int = STEP):
    """Inner validation = the last calendar year before the test year; inner training = everything before it."""
    val_start = pd.Timestamp(year=pd.Timestamp(test_start).year - 1, month=1, day=1)
    inner_val = training_dates(cal, val_start, test_start, horizon, gap, step)
    inner_train = training_dates(cal, train_start, val_start, horizon, gap, step)
    return inner_train, inner_val


def build_frame(ctx: FeatureContext, dates, features: list[str], horizon: int | None) -> pd.DataFrame:
    """Long frame: one row per (date, symbol) with the feature ranks and, if horizon is given, the target."""
    dates = pd.DatetimeIndex(dates)
    cols = {f: ctx.rank(f, dates).stack() for f in features}
    df = pd.DataFrame(cols)
    if horizon is not None:
        fwd = forward_open_returns(ctx.tr_open, horizon).reindex(dates)
        target = ctx.percentile_rank(fwd).stack()
        df["target"] = target.reindex(df.index)
    df.index.names = ["date", "symbol"]
    return df.reset_index()


def _model(cfg: dict):
    if cfg["model"] == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=cfg["alpha"])
    if cfg["model"] == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(n_estimators=cfg["n_estimators"], num_leaves=cfg["num_leaves"],
                             learning_rate=cfg["learning_rate"], min_child_samples=cfg["min_child_samples"],
                             subsample=cfg["subsample"], subsample_freq=1, colsample_bytree=cfg["colsample_bytree"],
                             random_state=0, n_jobs=4, verbose=-1)
    raise ValueError(f"unknown model: {cfg['model']}")


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], cfg: dict) -> pd.Series:
    tr = train.dropna(subset=features + ["target"])
    model = _model(cfg)
    model.fit(tr[features].to_numpy() - 0.5, tr["target"].to_numpy())
    ok = test[features].notna().all(axis=1)
    out = pd.Series(np.nan, index=test.index)
    if ok.any():
        out[ok] = model.predict(test.loc[ok, features].to_numpy() - 0.5)
    return out


def _mean_ic(frame: pd.DataFrame, pred: pd.Series) -> float:
    d = frame.assign(pred=pred).dropna(subset=["pred", "target"])
    return float(d.groupby("date").apply(lambda g: g["pred"].rank().corr(g["target"].rank()),
                                         include_groups=False).mean())


def rung3_scores(ctx: FeatureContext, cal: TradingCalendar, decl: Declarations, lock: Lock,
                 log=None, stamp: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Percentile-rank scores for every session of every walk-forward test year, and what was chosen."""
    horizon, gap = decl.rules.horizon_sessions, decl.splits.gap_sessions
    features = list(decl.rungs["3"].signals)
    start = pd.Timestamp(decl.data.first_decision)
    end = cal.sessions[-1] if lock.is_open() else cal.previous(decl.lock.start)
    folds = walk_forward_years(start, end, decl.splits.min_train_years)
    pieces, chosen, inner = [], {}, {}
    for fold in folds:
        tr_dates = training_dates(cal, fold.train_start, fold.test_start, horizon, gap)
        in_tr, in_val = inner_split(cal, fold.train_start, fold.test_start, horizon, gap)
        lock.check(tr_dates, horizon, cal)
        frame = build_frame(ctx, tr_dates.union(in_tr).union(in_val), features, horizon)
        f_in_tr = frame[frame["date"].isin(in_tr)]
        f_in_val = frame[frame["date"].isin(in_val)]
        scores = {c["name"]: _mean_ic(f_in_val, fit_predict(f_in_tr, f_in_val, features, c))
                  for c in decl.rung3_configs}
        best = max(scores, key=scores.get)
        chosen[fold.test_year], inner[fold.test_year] = best, scores
        cfg = next(c for c in decl.rung3_configs if c["name"] == best)
        test_dates = cal.between(fold.test_start, fold.test_end)
        test_frame = build_frame(ctx, test_dates, features, None)
        pred = fit_predict(frame[frame["date"].isin(tr_dates)], test_frame, features, cfg)
        wide = test_frame.assign(pred=pred).pivot(index="date", columns="symbol", values="pred")
        pieces.append(wide)
    raw = pd.concat(pieces).reindex(columns=ctx.raw.symbols)
    ranked = ctx.percentile_rank(raw)
    if log is not None and stamp is not None:
        for c in decl.rung3_configs:
            log.record({"rung": "3", "config": {"inner_validation": c["name"]}, "declarations_hash": decl.hash,
                        "inner_ic_by_year": {y: inner[y][c["name"]] for y in inner}}, stamp)
    info = {"first_test_day": ranked.index.min(), "chosen": {"selected_by_year": chosen},
            "inner_ic": inner}
    return ranked, info
