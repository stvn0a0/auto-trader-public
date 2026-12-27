"""The experiment log: every test run, appended as one JSON line. Nothing is ever removed.

The trial count is the number of distinct (rung, settings, declarations) combinations tried,
because the more variants are tried, the less a good-looking result means.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from autotrader.config import REPO_ROOT


def code_version() -> str:
    """The newest tag, how far past it the code is, and whether it has changes that are not committed."""
    def git(*words) -> str:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO_ROOT), *words], capture_output=True,
                              text=True, encoding="utf-8", timeout=5, check=True).stdout.strip()

    try:  # not `describe --dirty`: that writes to git's index, and leaves a lock behind if it is stopped halfway
        return git("describe", "--always") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "uncommitted"


class ExperimentLog:
    def __init__(self, path: Path):
        self.path = Path(path)

    def record(self, entry: dict, stamp: str) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        run_id = f"{stamp}-{entry.get('rung', 'x')}-{len(self.entries()) + 1}"
        row = {"run_id": run_id, "stamp": stamp, "code_version": code_version(), **entry}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str, sort_keys=True) + "\n")
        return run_id

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _trial_key(e: dict) -> str:
        return json.dumps([e.get("rung"), e.get("config", {}), e.get("declarations_hash")], sort_keys=True,
                          default=str)

    def trials(self, rung: str | None = None) -> int:
        es = [e for e in self.entries() if rung is None or e.get("rung") == rung]
        return len({self._trial_key(e) for e in es})
