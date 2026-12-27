"""Load the latest data snapshot into a FeatureContext for research or planning."""

from __future__ import annotations

from autotrader import config
from autotrader.calendar import TradingCalendar
from autotrader.data import update
from autotrader.data.store import SnapshotStore
from autotrader.declarations import Declarations
from autotrader.research.explog import ExperimentLog
from autotrader.research.lock import Lock
from autotrader.signals.registry import FeatureContext


def load_context(store: SnapshotStore, decl: Declarations) -> tuple[FeatureContext, TradingCalendar]:
    panel, intervals, cal = update.load(store)
    return FeatureContext(panel, intervals, decl), cal


def lock_for(decl: Declarations) -> Lock:
    return Lock(decl.lock, config.results_dir() / "lock.json")


def log() -> ExperimentLog:
    return ExperimentLog(config.results_dir() / "experiments.jsonl")
