"""Rung 1: the old tool's 20-day score, reproduced exactly, and its seven ingredients (rung 1b).

The old tool (stock-market-analysis-tool/stock_analysis.py) downloaded only the last 46 calendar
days before the as-of date and computed its indicators on that short window, so its moving
averages and exponential averages start fresh each time. That quirk is part of "as written", so
this module recomputes every indicator on the same window for each date: sessions from 45 days
before t through t. Prices are split-adjusted up to each date (a split is not a crash), which
the score cannot tell apart from the old tool's Yahoo prices because every term is a ratio.
The financial-statement part (up to 40 of 100 points) is left out: it would need dated data.

Formulas copied from the old tool, including its unusual ADX (it uses low.diff() as the minus
move) and its simple-mean RSI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from autotrader.panel import Panel

WINDOW_DAYS = 45
LOOKBACK = 20
COLUMNS = ["score_20", "ind_rsi", "ind_macd", "ind_boll", "ind_sma", "ind_atr", "ind_adx", "ind_obv"]


def components_at(adj: Panel, t) -> pd.DataFrame:
    """Score and ingredients for every symbol at session t (index: symbols, columns: COLUMNS)."""
    t = pd.Timestamp(t)
    lo = t - pd.Timedelta(days=WINDOW_DAYS)
    o, h, l, c, v = (getattr(adj, f).loc[lo:t] for f in ("open", "high", "low", "close", "volume"))
    if len(c) == 0 or c.index[-1] != t:
        return pd.DataFrame(np.nan, index=adj.symbols, columns=COLUMNS)

    sma_s = c.rolling(10).mean()
    sma_l = c.rolling(20).mean()
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    bb_upper, bb_lower = mid + 2 * sd, mid - 2 * sd

    prev_c = c.shift()
    tr = np.fmax(np.fmax(h - l, (h - prev_c).abs()), (l - prev_c).abs())
    atr = tr.rolling(20).mean()

    high_diff, low_diff = h.diff(), l.diff()
    plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0.0)
    minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(span=20, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(span=20, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.ewm(span=20, adjust=False).mean()

    delta = c.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / loss))

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    obv = (np.sign(c.diff().fillna(0)) * v).cumsum()

    last = c.iloc[-1]
    out = pd.DataFrame(index=c.columns)

    rsi_mean = rsi.tail(LOOKBACK).mean()
    out["ind_rsi"] = 1 - (rsi_mean - 50).abs() / 50

    hist = macd - macd_signal
    n_hist = hist.notna().sum()
    avg_hist = hist.abs().rolling(LOOKBACK).mean().ffill().iloc[-1]
    ok = (n_hist >= LOOKBACK) & avg_hist.notna() & (avg_hist != 0)
    out["ind_macd"] = (hist.iloc[-1] / avg_hist).where(ok)

    bu, bl = bb_upper.iloc[-1], bb_lower.iloc[-1]
    ok = bu.notna() & bl.notna() & (bu > bl)
    out["ind_boll"] = (1 - ((last - bl) / (bu - bl)).clip(0.0, 1.0)).where(ok)

    s_s, s_l = sma_s.iloc[-1], sma_l.iloc[-1]
    sma_part = ((last / s_s) - 1).fillna(0.0) + ((last / s_l) - 1).fillna(0.0)
    cross = np.where(s_s > s_l, 1.0, -1.0)
    sma_part = sma_part + pd.Series(cross, index=c.columns).where(s_s.notna() & s_l.notna(), 0.0)
    out["ind_sma"] = sma_part.where(s_s.notna() & s_l.notna())

    a = atr.iloc[-1]
    ok = a.notna() & (a > 0)
    out["ind_atr"] = ((0.04 - a / last) / 0.02).clip(0.0, 1.0).where(ok)

    ad = adx.iloc[-1]
    out["ind_adx"] = (ad.clip(upper=50) / 50).where(ad.notna())

    if len(obv) >= 2:
        o_t, o_p = obv.iloc[-1], obv.iloc[-2]
        out["ind_obv"] = (o_t > o_p).astype(float).where(o_t.notna() & o_p.notna())
    else:
        out["ind_obv"] = np.nan

    # the score adds each part only when the old tool could compute it, exactly as it did
    score = (15 * out["ind_rsi"].fillna(0) + 20 * out["ind_macd"].fillna(0) + 10 * out["ind_boll"].fillna(0)
             + 5 * sma_part + 5 * out["ind_atr"].fillna(0) + 5 * out["ind_adx"].fillna(0)
             + 5 * out["ind_obv"].fillna(0))
    out["score_20"] = score.clip(0, 100).where(last.notna())
    return out[COLUMNS].reindex(adj.symbols)


def frames(adj: Panel, dates) -> dict[str, pd.DataFrame]:
    """Each column of components_at, as a dates x symbols frame."""
    dates = pd.DatetimeIndex(dates)
    rows = {d: components_at(adj, d) for d in dates}
    out = {}
    for col in COLUMNS:
        out[col] = pd.DataFrame({d: rows[d][col] for d in dates}).T.reindex(index=dates, columns=adj.symbols)
    return out
