import numpy as np
import pandas as pd
import pytest

from autotrader.data import yahoo
from autotrader.panel import Panel, build_panel
from tests import made_up_prices


@pytest.fixture(scope="session")
def traded_sample() -> dict[str, pd.DataFrame]:
    return made_up_prices.as_traded()


@pytest.fixture(scope="session")
def yahoo_sample(traded_sample) -> pd.DataFrame:
    return made_up_prices.as_yahoo(traded_sample)


@pytest.fixture(scope="session")
def sample_panel(yahoo_sample) -> Panel:
    bars, actions = yahoo.to_raw(*yahoo.frame_to_long(yahoo_sample))
    sessions = pd.DatetimeIndex(sorted(bars["date"].unique()))
    return build_panel(bars, actions, sessions)


def synthetic_panel(n_days=600, n_stocks=40, seed=0, start="2015-01-02", with_actions=True) -> Panel:
    """Random-walk prices with a few splits and dividends; some stocks start late or stop early."""
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(start, periods=n_days)
    symbols = [f"S{i:03d}" for i in range(n_stocks)]
    rets = rng.normal(0.0004, 0.02, size=(n_days, n_stocks))
    close = 50 * np.exp(np.cumsum(rets, axis=0))
    split = np.ones_like(close)
    div = np.zeros_like(close)
    if with_actions:
        for j in range(0, n_stocks, 7):
            t = rng.integers(50, n_days - 50)
            split[t, j] = 2.0
            close[t:, j] /= 2.0
        for j in range(0, n_stocks, 3):
            for t in range(60, n_days, 63):
                div[t, j] = 0.005 * close[t - 1, j]
    opens = close * np.exp(rng.normal(0, 0.005, size=close.shape))
    high = np.maximum(opens, close) * 1.01
    low = np.minimum(opens, close) * 0.99
    vol = rng.uniform(2e5, 2e6, size=close.shape)
    frames = {k: pd.DataFrame(v, index=sessions, columns=symbols)
              for k, v in dict(open=opens, high=high, low=low, close=close, volume=vol).items()}
    # a late starter and an early stopper
    for k in frames:
        frames[k].iloc[:120, 1] = np.nan
        frames[k].iloc[-150:, 2] = np.nan
    return Panel(
        open=frames["open"], high=frames["high"], low=frames["low"], close=frames["close"],
        volume=frames["volume"],
        split=pd.DataFrame(split, index=sessions, columns=symbols),
        dividend=pd.DataFrame(div, index=sessions, columns=symbols),
    )


@pytest.fixture
def synth() -> Panel:
    return synthetic_panel()


def link_or_skip(link, target):
    """Windows lets only administrators (or Developer Mode) make links; skip only for that refusal."""
    try:
        link.symlink_to(target)
    except OSError as e:
        if getattr(e, "winerror", None) != 1314:
            raise
        pytest.skip("this Windows account may not create links")
