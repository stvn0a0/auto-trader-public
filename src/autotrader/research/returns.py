"""Forward returns used to judge signals: from the next session's open, h sessions on."""

from __future__ import annotations

import pandas as pd


def forward_open_returns(tr_open: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Aligned at decision date d: tr_open[d + 1 + h] / tr_open[d + 1] - 1 (total return, next-open fills)."""
    start = tr_open.shift(-1)
    end = tr_open.shift(-(1 + horizon))
    return end / start - 1.0
