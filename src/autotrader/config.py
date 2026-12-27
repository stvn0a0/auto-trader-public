"""Where things live on disk. Every path can be moved with an environment variable."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _path(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser() if value else default


def declarations_path() -> Path:
    return _path("AUTOTRADER_DECLARATIONS", REPO_ROOT / "declarations.toml")


def data_dir() -> Path:
    """Downloaded snapshots. Never committed."""
    return _path("AUTOTRADER_DATA", REPO_ROOT / "data")


def results_dir() -> Path:
    """Reports, the experiment log and the lock state."""
    return _path("AUTOTRADER_RESULTS", REPO_ROOT / "results")


def verdicts_dir() -> Path:
    """The research results as committed. The page reads them here: they travel with the code, while the PC's own
    results folder was filled once, at set-up."""
    return REPO_ROOT / "results"


def site_dir() -> Path:
    """The generated scoreboard page."""
    return _path("AUTOTRADER_SITE", REPO_ROOT / "site")


def state_path() -> Path:
    """The live loop's SQLite records. Kept per machine, outside git."""
    return _path("AUTOTRADER_STATE", Path.home() / ".autotrader" / "state.sqlite")


def backups_dir() -> Path:
    """Dated copies of those records, next to them."""
    return state_path().parent / "backups"


def pause_level_path() -> Path:
    """The frozen pause level. It travels with the code, so a release always runs with its own."""
    return verdicts_dir() / "pause_levels.json"


def kill_switch_path() -> Path:
    """If this file exists, no order is sent."""
    return _path("AUTOTRADER_KILL_SWITCH", Path.home() / ".autotrader" / "STOP")
