"""Load the frozen declarations (declarations.toml) into read-only objects."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import pandas as pd

from autotrader import config


@dataclass(frozen=True)
class DataDecl:
    start: pd.Timestamp
    first_decision: pd.Timestamp
    benchmarks: tuple[str, ...]
    market: str


@dataclass(frozen=True)
class UniverseDecl:
    index: str
    min_price: float
    min_median_dollar_volume: float
    dollar_volume_window: int


@dataclass(frozen=True)
class PortfolioDecl:
    slots: int
    enter_top_fraction: float
    exit_outside_top_fraction: float
    min_trade_dollars: float
    new_holding_fraction: float


@dataclass(frozen=True)
class CostDecl:
    one_way_bps: float
    stress_multiplier: float
    max_gap_from_prev_close: float


@dataclass(frozen=True)
class DelistingDecl:
    unknown_loss: float
    alt_unknown_loss: float


@dataclass(frozen=True)
class LockDecl:
    start: pd.Timestamp
    end: pd.Timestamp


@dataclass(frozen=True)
class SplitsDecl:
    min_train_years: int
    gap_sessions: int


@dataclass(frozen=True)
class RulesDecl:
    horizon_sessions: int
    pass_t: float
    fail_ci_hi: float
    subperiods: int
    random_top_fraction: float
    max_monthly_turnover: float
    lock_max_shortfall_pp: float
    ladder_t: float
    power_z: float


@dataclass(frozen=True)
class RandomDecl:
    count: int
    persistence: float
    seed: int


@dataclass(frozen=True)
class EarningsDecl:
    window_sessions: int
    max_return_cost_pp: float


@dataclass(frozen=True)
class LiveDecl:
    paper_equity: float
    send_window_start: str
    send_latest_minutes_before_close: int
    fill_timeout_seconds: int
    poll_seconds: int
    cash_buffer: float
    max_order_fraction: float
    max_daily_fraction: float
    max_orders_per_day: int
    gap_halt_count: int
    reconcile_tolerance_dollars: float
    pause_window_sessions: int
    pause_percentile: float
    paper_base_url: str


@dataclass(frozen=True)
class SignalDecl:
    name: str
    group: str
    horizon: str
    direction: int
    formula: str
    why: str


@dataclass(frozen=True)
class RungDecl:
    id: str
    kind: str
    signals: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class Declarations:
    data: DataDecl
    universe: UniverseDecl
    portfolio: PortfolioDecl
    costs: CostDecl
    delisting: DelistingDecl
    lock: LockDecl
    splits: SplitsDecl
    rules: RulesDecl
    random: RandomDecl
    earnings_filter: EarningsDecl
    live: LiveDecl
    signals: tuple[SignalDecl, ...]
    rungs: dict[str, RungDecl]
    rung3_configs: tuple[dict[str, Any], ...]
    hash: str

    def signal(self, name: str) -> SignalDecl:
        for s in self.signals:
            if s.name == name:
                return s
        raise KeyError(f"undeclared signal: {name}")


def _build(cls, raw: dict[str, Any]):
    kwargs = {}
    for f in fields(cls):
        value = raw[f.name]
        if f.type in ("pd.Timestamp",):
            value = pd.Timestamp(value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[f.name] = value
    return cls(**kwargs)


def declarations_hash(path: Path | None = None) -> str:
    path = Path(path) if path else config.declarations_path()
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


RESEARCH_SECTIONS = ("data", "universe", "portfolio", "costs", "delisting", "lock", "splits", "rules",
                     "random_portfolios", "earnings_filter", "signals", "rungs", "rung3_configs")


def research_hash(path: Path | None = None) -> str:
    """Fingerprint of the settings that can change a research result (the [live] section is left out),
    recorded with every experiment so a changed setting counts as a new trial."""
    import json

    path = Path(path) if path else config.declarations_path()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    research = {k: raw[k] for k in RESEARCH_SECTIONS if k in raw}
    return hashlib.sha256(json.dumps(research, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_declarations(path: Path | None = None) -> Declarations:
    path = Path(path) if path else config.declarations_path()
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    rungs = {
        str(key): RungDecl(
            id=str(key),
            kind=value["kind"],
            signals=tuple(value["signals"]),
            description=value["description"],
        )
        for key, value in raw["rungs"].items()
    }
    return Declarations(
        data=_build(DataDecl, raw["data"]),
        universe=_build(UniverseDecl, raw["universe"]),
        portfolio=_build(PortfolioDecl, raw["portfolio"]),
        costs=_build(CostDecl, raw["costs"]),
        delisting=_build(DelistingDecl, raw["delisting"]),
        lock=_build(LockDecl, raw["lock"]),
        splits=_build(SplitsDecl, raw["splits"]),
        rules=_build(RulesDecl, raw["rules"]),
        random=_build(RandomDecl, raw["random_portfolios"]),
        earnings_filter=_build(EarningsDecl, raw["earnings_filter"]),
        live=_build(LiveDecl, raw["live"]),
        signals=tuple(_build(SignalDecl, s) for s in raw["signals"]),
        rungs=rungs,
        rung3_configs=tuple(dict(c) for c in raw["rung3_configs"]),
        hash=research_hash(path),
    )
