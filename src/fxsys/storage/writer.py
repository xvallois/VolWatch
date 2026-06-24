"""Append-only historical writer.

Layout (Hive-style partitions)::

    <root>/<dataset>/dt=YYYY-MM-DD/pair=XXXYYY/<snapshot_id>.parquet

Contract:
* **append-only / immutable** — existing snapshot files are never overwritten;
* **idempotent** — writing the same ``snapshot_id`` again is a no-op;
* **integrity** — empty frames are rejected; writes are retried on transient IO.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.core.time_utils import partition_date
from fxsys.storage.schemas import (
    SNAPSHOT_DATASETS,
    calibrations_to_frame,
    note_to_frame,
    signals_to_frame,
    snapshot_to_frames,
)


class HistoricalWriter:
    """Writes immutable, partitioned parquet snapshots to the lake."""

    def __init__(
        self,
        root: str | Path,
        compression: str = "snappy",
        max_retries: int = 3,
        retry_delay_s: float = 0.2,
    ) -> None:
        self._root = Path(root)
        self._compression = compression
        self._max_retries = max_retries
        self._retry_delay_s = retry_delay_s
        self._log = get_logger(__name__)

    def _partition_dir(self, dataset: str, dt: str, pair: str) -> Path:
        return self._root / dataset / f"dt={dt}" / f"pair={pair}"

    def write_snapshot(self, snapshot: MarketSnapshot) -> dict[str, Path]:
        """Persist all datasets of ``snapshot``. Returns dataset -> file path.

        Idempotent: if the snapshot's files already exist they are left intact
        and their paths are returned without rewriting.
        """
        dt = partition_date(snapshot.ts)
        pair = snapshot.pair.value
        sid = snapshot.snapshot_id
        log = get_logger(__name__, pair=pair, ts=snapshot.ts.isoformat())

        frames = snapshot_to_frames(snapshot)
        written: dict[str, Path] = {}

        for dataset in SNAPSHOT_DATASETS:
            df = frames[dataset]
            if df.empty:
                raise ValueError(f"Integrity check failed: {dataset} frame is empty")

            target_dir = self._partition_dir(dataset, dt, pair)
            target_file = target_dir / f"{sid}.parquet"

            if target_file.exists():
                log.info("idempotent skip dataset=%s id=%s", dataset, sid)
                written[dataset] = target_file
                continue

            self._write_parquet(df, target_file)
            written[dataset] = target_file
            log.info("wrote dataset=%s rows=%d -> %s", dataset, len(df), target_file)

        return written

    def _write_dataset(
        self,
        snapshot: MarketSnapshot,
        dataset: str,
        df: pd.DataFrame,
        allow_empty: bool = False,
    ) -> Path | None:
        """Write one analytics frame for ``snapshot`` (idempotent by snapshot_id)."""
        log = get_logger(__name__, pair=snapshot.pair.value, ts=snapshot.ts.isoformat())
        if df.empty:
            if not allow_empty:
                raise ValueError(f"Integrity check failed: {dataset} frame is empty")
            log.info("skip empty dataset=%s id=%s", dataset, snapshot.snapshot_id)
            return None
        dt = partition_date(snapshot.ts)
        target_file = (
            self._partition_dir(dataset, dt, snapshot.pair.value)
            / f"{snapshot.snapshot_id}.parquet"
        )
        if target_file.exists():
            log.info("idempotent skip dataset=%s id=%s", dataset, snapshot.snapshot_id)
            return target_file
        self._write_parquet(df, target_file)
        log.info("wrote dataset=%s rows=%d -> %s", dataset, len(df), target_file)
        return target_file

    def write_calibrations(
        self, snapshot: MarketSnapshot, results_by_model: object
    ) -> Path | None:
        """Persist SABR/SSVI calibration results (long format)."""
        df = calibrations_to_frame(snapshot, results_by_model)  # type: ignore[arg-type]
        return self._write_dataset(snapshot, "calibrations", df)

    def write_signals(self, snapshot: MarketSnapshot, signals: object) -> Path | None:
        """Persist ranked signal results (empty result set is a no-op)."""
        df = signals_to_frame(snapshot, signals)  # type: ignore[arg-type]
        return self._write_dataset(snapshot, "signals", df, allow_empty=True)

    def write_note(self, snapshot: MarketSnapshot, note: str) -> Path | None:
        """Persist a desk note for the snapshot."""
        df = note_to_frame(snapshot, note)
        return self._write_dataset(snapshot, "notes", df)

    def _write_parquet(self, df: pd.DataFrame, target_file: Path) -> None:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(df, preserve_index=False)

        last_err: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                # Atomic-ish: write to a temp file then move into place.
                tmp = target_file.with_suffix(".parquet.tmp")
                pq.write_table(table, tmp, compression=self._compression)
                tmp.replace(target_file)
                return
            except OSError as err:  # transient network-share / disk hiccups
                last_err = err
                self._log.warning(
                    "write attempt %d/%d failed for %s: %s",
                    attempt,
                    self._max_retries,
                    target_file,
                    err,
                )
                time.sleep(self._retry_delay_s * attempt)
        assert last_err is not None
        raise last_err
