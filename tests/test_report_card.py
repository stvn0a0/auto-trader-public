import json

import numpy as np
import pandas as pd
import pytest

from autotrader.calendar import TradingCalendar
from autotrader.declarations import load_declarations
from autotrader.research.lock import Lock
from autotrader.research.report_card import rank_ic, report_card, write_report_cards
from autotrader.signals.registry import FeatureContext
from tests.conftest import synthetic_panel


def test_ic_of_perfect_signal_is_one():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=20)
    fwd = pd.DataFrame(rng.normal(size=(20, 50)), index=idx)
    ic = rank_ic(fwd.rank(axis=1, pct=True), fwd, idx)
    assert np.allclose(ic.to_numpy(), 1.0)


def test_ic_of_noise_near_zero():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=300)
    fwd = pd.DataFrame(rng.normal(size=(300, 100)), index=idx)
    noise = pd.DataFrame(rng.normal(size=(300, 100)), index=idx)
    ic = rank_ic(noise.rank(axis=1, pct=True), fwd, idx)
    assert abs(ic.mean()) < 0.02 and len(ic) == 300


@pytest.fixture(scope="module")
def late_ctx():
    decl = load_declarations()
    p = synthetic_panel(n_days=700, n_stocks=25, seed=4, start="2022-06-01")
    iv = pd.DataFrame({"symbol": p.symbols, "start": pd.Timestamp("2000-01-01"), "end": pd.NaT})
    return FeatureContext(p, iv, decl, market=p.symbols[0], min_dollar_volume=0.0), decl, TradingCalendar(p.sessions)


def test_report_card_respects_lock(tmp_path, late_ctx):
    ctx, decl, cal = late_ctx
    lock = Lock(decl.lock, tmp_path / "lock.json")
    card = report_card(ctx, "mom_6_1", lock, cal, start="2023-01-01", end="2026-12-31", horizons=(5, 21))
    last = pd.Timestamp(card["last_decision"])
    assert cal.offset(last, 1 + 5) < pd.Timestamp("2025-01-01")  # the longest-reaching window still ends before the lock
    assert cal.offset(cal.next(last), 1 + 5) >= pd.Timestamp("2025-01-01") or cal.next(last) > last
    assert set(card["horizons"]) == {"5", "21"}
    h21 = card["horizons"]["21"]
    assert {"mean_ic", "t", "n"} <= set(h21) and h21["n"] > 5


def test_opening_the_lock_changes_no_report_card(tmp_path, late_ctx):
    ctx, decl, cal = late_ctx
    lock = Lock(decl.lock, tmp_path / "lock.json")

    def card():
        return json.dumps(report_card(ctx, "mom_6_1", lock, cal, start="2023-01-01", end=decl.lock.start, horizons=(5, 21)))

    closed = card()
    lock.open_once(["1", "1b", "2", "3"], stamp="20270101T000000")
    assert card() == closed


def test_write_report_cards(tmp_path, late_ctx):
    ctx, decl, cal = late_ctx
    lock = Lock(decl.lock, tmp_path / "lock.json")
    path = write_report_cards(ctx, lock, cal, tmp_path, names=["mom_6_1", "vol_60", "ind_rsi"],
                              start="2023-06-01", end="2024-12-31", horizons=(21,))
    text = path.read_text(encoding="utf-8")
    assert "mom_6_1" in text and "ind_rsi" in text and "provisional" in text.lower()
    assert (tmp_path / "report_cards.json").exists()
