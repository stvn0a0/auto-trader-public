import shutil
from pathlib import Path

import pandas as pd

from autotrader.declarations import declarations_hash, load_declarations


def test_frozen_values_match_spec():
    d = load_declarations()
    assert d.portfolio.slots == 25
    assert d.portfolio.enter_top_fraction == 0.10
    assert abs(d.portfolio.exit_outside_top_fraction - 1 / 3) < 1e-9
    assert d.portfolio.min_trade_dollars == 20
    assert d.costs.one_way_bps == 5
    assert d.costs.stress_multiplier == 2
    assert d.costs.max_gap_from_prev_close == 0.15
    assert d.universe.min_price == 5.0
    assert d.universe.min_median_dollar_volume == 10_000_000
    assert d.universe.dollar_volume_window == 60
    assert d.lock.start == pd.Timestamp("2025-01-01")
    assert d.lock.end == pd.Timestamp("2026-12-31")
    assert d.splits.min_train_years == 3
    assert d.splits.gap_sessions == 22
    r = d.rules
    assert (r.horizon_sessions, r.pass_t, r.fail_ci_hi) == (21, 2.5, 0.02)
    assert (r.subperiods, r.random_top_fraction, r.max_monthly_turnover) == (3, 0.20, 0.30)
    assert (r.lock_max_shortfall_pp, r.ladder_t) == (5.0, 2.0)
    assert d.random.count == 1000
    assert d.delisting.unknown_loss == 1.0 and d.delisting.alt_unknown_loss == 0.55


def test_signal_list_is_the_design_list():
    d = load_declarations()
    names = {s.name for s in d.signals}
    assert names == {
        "mom_12_1", "mom_6_1", "high_52w", "vol_60", "beta_252", "ret_5", "ret_21",
        "ind_rsi", "ind_macd", "ind_boll", "ind_sma", "ind_atr", "ind_adx", "ind_obv",
    }
    by = {s.name: s for s in d.signals}
    assert by["vol_60"].direction == -1 and by["beta_252"].direction == -1
    assert by["ret_5"].direction == -1 and by["mom_12_1"].direction == 1
    assert all(s.why for s in d.signals)


def test_rung_members():
    d = load_declarations()
    assert d.rungs["2"].signals == ("mom_12_1", "mom_6_1", "high_52w")
    assert len(d.rungs["1b"].signals) == 7
    assert set(d.rungs["3"].signals) == {
        "mom_12_1", "mom_6_1", "high_52w", "vol_60", "beta_252",
        "ind_rsi", "ind_macd", "ind_boll", "ind_sma", "ind_atr", "ind_adx", "ind_obv",
    }
    assert len(d.rung3_configs) == 5


def test_hash_changes_when_file_changes(tmp_path: Path):
    src = Path(__file__).resolve().parents[1] / "declarations.toml"
    copy = tmp_path / "declarations.toml"
    shutil.copy(src, copy)
    h1 = declarations_hash(copy)
    copy.write_text(copy.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    assert declarations_hash(copy) != h1
    assert declarations_hash(src) == declarations_hash(src)


def test_research_hash_ignores_live_settings(tmp_path: Path):
    from autotrader.declarations import research_hash

    src = Path(__file__).resolve().parents[1] / "declarations.toml"
    copy = tmp_path / "declarations.toml"
    text = src.read_text(encoding="utf-8")
    copy.write_text(text, encoding="utf-8")
    base = research_hash(copy)
    copy.write_text(text.replace("max_orders_per_day = 60", "max_orders_per_day = 61"), encoding="utf-8")
    assert research_hash(copy) == base
    copy.write_text(text.replace("pass_t = 2.5", "pass_t = 2.4"), encoding="utf-8")
    assert research_hash(copy) != base
    assert load_declarations(copy).hash == research_hash(copy)
