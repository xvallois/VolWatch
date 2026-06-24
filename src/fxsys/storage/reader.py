"""Historical reader.

Reads partitioned parquet back into schema-enforced DataFrames, with optional
filtering by pair, a date range, and — crucially for point-in-time discipline —
a strict ``before`` timestamp. Returns an empty, correctly-typed frame when
nothing matches.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from fxsys.core.logging_setup import get_logger
from fxsys.core.time_utils import to_utc
from fxsys.storage.schemas import SCHEMAS, enforce_schema


def _empty_frame(dataset: str) -> pd.DataFrame:
    schema = SCHEMAS[dataset]
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in schema.items()})


class HistoricalReader:
    """Reads immutable snapshots from the parquet lake."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._log = get_logger(__name__)

    def read(
        self,
        dataset: str,
        pair: str | None = None,
        start: str | date | None = None,
        end: str | date | None = None,
        *,
        before: str | date | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Read a dataset, optionally filtered by ``pair`` and ``[start, end]``.

        ``before`` (a UTC timestamp) applies a **strict** ``ts < before`` filter
        at row granularity — the point-in-time guarantee that callers see only
        information available *before* a decision time, never the current or any
        future observation. Date-partition pruning is intersected with
        ``before`` so future partitions are never even read.
        """
        if dataset not in SCHEMAS:
            raise ValueError(f"Unknown dataset {dataset!r}; known={list(SCHEMAS)}")

        ds_root = self._root / dataset
        if not ds_root.exists():
            return _empty_frame(dataset)

        before_ts = to_utc(before) if before is not None else None
        start_d = to_utc(start).date() if start is not None else None
        end_d = to_utc(end).date() if end is not None else None
        if before_ts is not None:
            # Never read partitions strictly after the decision date.
            cutoff = before_ts.date()
            end_d = cutoff if end_d is None else min(end_d, cutoff)

        files: list[Path] = []
        for dt_dir in sorted(ds_root.glob("dt=*")):
            dt_val = date.fromisoformat(dt_dir.name.removeprefix("dt="))
            if start_d and dt_val < start_d:
                continue
            if end_d and dt_val > end_d:
                continue
            pair_glob = f"pair={pair}" if pair else "pair=*"
            files.extend(sorted(dt_dir.glob(f"{pair_glob}/*.parquet")))

        if not files:
            return _empty_frame(dataset)

        frames = [pd.read_parquet(f) for f in files]
        df = pd.concat(frames, ignore_index=True)
        df = enforce_schema(df, dataset)
        if before_ts is not None:
            df = df[df["ts"] < before_ts]
        self._log.info(
            "read dataset=%s files=%d rows=%d before=%s",
            dataset,
            len(files),
            len(df),
            before_ts.isoformat() if before_ts is not None else "-",
        )
        return df.sort_values("ts").reset_index(drop=True)

    def read_history(
        self,
        dataset: str,
        pair: str,
        before: str | date | pd.Timestamp,
        lookback_days: int,
    ) -> pd.DataFrame:
        """Strictly-prior history for ``pair``: ``[before - lookback, before)``.

        The canonical point-in-time accessor for signals/backtests: the row at
        exactly ``before`` (and anything after) is excluded.
        """
        before_ts = to_utc(before)
        start = (before_ts - pd.Timedelta(days=lookback_days)).date()
        return self.read(dataset, pair, start=start, before=before_ts)
