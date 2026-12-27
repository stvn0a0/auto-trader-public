"""Which stocks can be ranked and bought on each date."""

from __future__ import annotations

import pandas as pd

from autotrader.declarations import UniverseDecl
from autotrader.panel import Panel


def eligible(raw: Panel, member_mask: pd.DataFrame, u: UniverseDecl,
             min_dollar_volume: float | None = None) -> pd.DataFrame:
    """Member of the index that day, traded that day, raw close >= $5, and a median daily
    dollar volume (raw close x raw volume) over the last 60 sessions of at least $10 million."""
    close = raw.close
    dollar_volume = close * raw.volume
    w = u.dollar_volume_window
    median_dv = dollar_volume.rolling(w, min_periods=w).median()
    floor = u.min_median_dollar_volume if min_dollar_volume is None else min_dollar_volume
    mask = member_mask.reindex(index=close.index, columns=close.columns, fill_value=False).astype(bool)
    return mask & close.notna() & (close >= u.min_price) & (median_dv >= floor)
