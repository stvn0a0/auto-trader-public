"""Reference copy of the old tool's scoring code (stock-market-analysis-tool/stock_analysis.py, June 2025).

Copied verbatim (only the yfinance download and fundamentals fetch are left out) so the tests can
check that rung 1 reproduces it exactly. Do not edit.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def calculate_indicators(
    df: pd.DataFrame,
    sma_short: int,
    sma_long: int,
    bb_window: int,
    rsi_window: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
) -> pd.DataFrame:
    df = df.copy()

    # Moving averages
    df["SMA_short"] = df["Close"].rolling(window=sma_short).mean()
    df["SMA_long"]  = df["Close"].rolling(window=sma_long).mean()

    # Bollinger Bands
    m = df["Close"].rolling(window=bb_window).mean()
    s = df["Close"].rolling(window=bb_window).std()
    df["BB_upper"] = m + 2 * s
    df["BB_lower"] = m - 2 * s

    # ATR
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(window=bb_window).mean()

    # ADX
    high_diff = df["High"].diff()
    low_diff  = df["Low"].diff()
    plus_dm   = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0.0)
    minus_dm  = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0.0)

    atr = df["ATR"]
    plus_di  = 100 * plus_dm.ewm(span=bb_window, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(span=bb_window, adjust=False).mean() / atr
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)

    adx = dx.ewm(span=bb_window, adjust=False).mean()
    # if it's ever a 1-col DataFrame, pull out that column
    if isinstance(adx, pd.DataFrame):
        adx = adx.iloc[:, 0]
    df["ADX"] = adx

    # RSI
    delta = df["Close"].diff()
    gain  = delta.where(delta > 0, 0).rolling(window=rsi_window).mean()
    loss  = -delta.where(delta < 0, 0).rolling(window=rsi_window).mean()
    df["RSI"] = 100 - (100 / (1 + gain / loss))

    # MACD
    fast = df["Close"].ewm(span=macd_fast, adjust=False).mean()
    slow = df["Close"].ewm(span=macd_slow, adjust=False).mean()
    df["MACD"]        = fast - slow
    df["MACD_signal"] = df["MACD"].ewm(span=macd_signal, adjust=False).mean()

    # OBV
    df["OBV"] = (np.sign(df["Close"].diff().fillna(0)) * df["Volume"]).cumsum()

    return df


def compute_score(
    df: pd.DataFrame,
    fundamentals: Dict[str, float],
    lookback_days: int
) -> float:
    score = 0.0
    '''
    latest = df.iloc[-1]
    window = df.iloc[-lookback_days:]
    '''

    # RSI: mean over lookback
    rsi_series = df["RSI"].tail(lookback_days).dropna()
    if not rsi_series.empty:
        rsi_mean = rsi_series.mean()
        score   += 15 * (1 - abs(rsi_mean - 50) / 50)

    # MACD histogram
    hist = (df["MACD"] - df["MACD_signal"]).dropna()
    if len(hist) >= lookback_days:
        hist_latest = hist.iloc[-1]
        roll_mean   = hist.abs().rolling(window=lookback_days).mean().dropna()
        if not roll_mean.empty:
            avg_hist = roll_mean.iloc[-1]
            if avg_hist != 0:
                score += 20 * (hist_latest / avg_hist)

    # Bollinger position
    c  = df["Close"].iat[-1]
    bu = df["BB_upper"].iat[-1]
    bl = df["BB_lower"].iat[-1]
    if (not np.isnan(bu)) and (not np.isnan(bl)) and (bu > bl):
        frac = (c - bl) / (bu - bl)
        frac = min(max(frac, 0.0), 1.0)
        score += 10 * (1 - frac)

    # SMA cross & position
    sma_s = df["SMA_short"].iat[-1]
    sma_l = df["SMA_long"].iat[-1]
    # now sma_s and sma_l are numpy floats, so no more ambiguous truth
    if not np.isnan(sma_s):
        score += 5 * ((c / sma_s) - 1)
    if not np.isnan(sma_l):
        score += 5 * ((c / sma_l) - 1)
    if (not np.isnan(sma_s)) and (not np.isnan(sma_l)):
        score += 5 if sma_s > sma_l else -5

    # ATR volatility
    atr = df["ATR"].iat[-1]
    if (not np.isnan(atr)) and atr > 0:
        ratio = atr / c
        raw   = (0.04 - ratio) / 0.02
        score += max(0.0, min(1.0, raw)) * 5

    # ADX trend strength
    adx = df["ADX"].iat[-1]
    if not np.isnan(adx):
        score += (min(adx, 50) / 50) * 5

    # OBV confirmation
    if len(df) >= 2:
        obv_latest = df["OBV"].iat[-1]
        obv_prev   = df["OBV"].iat[-2]
        if obv_latest > obv_prev:
            score += 5

    # Fundamentals (interpolated + decayed)
    fs = 0.0
    pe  = fundamentals.get("trailingPE")
    eg  = fundamentals.get("earningsQuarterlyGrowth")
    de  = fundamentals.get("debtToEquity")
    rg  = fundamentals.get("revenueQuarterlyGrowth")

    if pe  is not None: fs += np.interp(pe,  [5,15,25,50], [10,10, 5, 0])
    if eg  is not None: fs += np.interp(eg,  [0,0.1,0.2,1],  [0, 5,15,15])
    if de  is not None: fs += np.interp(de,  [0,50,100,300],[5, 5,2.5,0])
    if rg  is not None: fs += np.interp(rg,  [0,0.1,0.5],   [0,10,10])

    decay = min(lookback_days / 20, 1.0)
    score += fs * decay

    return float(np.clip(score, 0, 100))

