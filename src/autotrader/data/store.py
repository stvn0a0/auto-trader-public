"""Dated snapshots on disk. A snapshot is written once and never edited.

Layout: <root>/<dataset>/<stamp>.parquet, where stamp sorts by time (e.g. 20261213T183000).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


class SnapshotStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _dir(self, dataset: str) -> Path:
        return self.root / dataset

    def write(self, dataset: str, df: pd.DataFrame, stamp: str) -> Path:
        path = self._dir(dataset) / f"{stamp}.parquet"
        if path.exists():
            raise FileExistsError(f"snapshot already exists and is never overwritten: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(path)
        return path

    def stamps(self, dataset: str) -> list[str]:
        d = self._dir(dataset)
        if not d.exists():
            return []
        return sorted(p.stem for p in d.glob("*.parquet"))

    def latest_path(self, dataset: str) -> Path:
        stamps = self.stamps(dataset)
        if not stamps:
            raise FileNotFoundError(f"no snapshots for dataset '{dataset}' under {self.root}")
        return self._dir(dataset) / f"{stamps[-1]}.parquet"

    def read_latest(self, dataset: str) -> pd.DataFrame:
        return pd.read_parquet(self.latest_path(dataset))

    def query(self, sql: str) -> pd.DataFrame:
        """Run SQL with every dataset's latest snapshot visible as a table of the same name."""
        con = duckdb.connect()
        try:
            if self.root.exists():
                for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
                    if self.stamps(d.name):
                        path = str(self.latest_path(d.name)).replace("'", "''")
                        con.execute(f"create view \"{d.name}\" as select * from read_parquet('{path}')")
            return con.execute(sql).df()
        finally:
            con.close()
