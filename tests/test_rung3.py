import numpy as np
import pandas as pd
import pytest

from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.models import rung3


def test_learns_planted_signal():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2016-01-01", periods=120)
    rows = []
    for d in dates:
        f = rng.uniform(size=(80, 3))
        target = pd.Series(f[:, 0] + rng.normal(0, 0.3, 80)).rank(pct=True).to_numpy()
        for i in range(80):
            rows.append((d, f"S{i}", *f[i], target[i]))
    df = pd.DataFrame(rows, columns=["date", "symbol", "a", "b", "c", "target"])
    train, test = df[df.date < dates[80]], df[df.date >= dates[90]]
    for cfg in load_declarations().rung3_configs:
        pred = rung3.fit_predict(train, test, ["a", "b", "c"], cfg)
        ic = pd.Series(pred.values, index=test.index).groupby(test["date"]).corr(test["target"]).mean()
        assert ic > 0.3, cfg["name"]


def test_no_training_label_crosses_gap():
    cal = TradingCalendar(pd.bdate_range("2016-01-01", "2020-12-31"))
    test_start = pd.Timestamp("2019-01-01")
    dates = rung3.training_dates(cal, pd.Timestamp("2016-01-04"), test_start, horizon=21, gap=22, step=5)
    last = dates.max()
    assert cal.offset(last, 1 + 21 + 22) < test_start
    assert cal.offset(last, 1 + 21 + 22 + 5) >= test_start  # and not needlessly early


def test_selection_never_sees_test_year():
    cal = TradingCalendar(pd.bdate_range("2016-01-01", "2020-12-31"))
    inner_train, inner_val = rung3.inner_split(cal, pd.Timestamp("2016-01-04"), pd.Timestamp("2019-01-01"),
                                               horizon=21, gap=22, step=5)
    assert inner_val.min().year == 2018 and inner_val.max() < pd.Timestamp("2019-01-01")
    assert cal.offset(inner_val.max(), 1 + 21 + 22) < pd.Timestamp("2019-01-01")
    assert cal.offset(inner_train.max(), 1 + 21 + 22) < inner_val.min()
