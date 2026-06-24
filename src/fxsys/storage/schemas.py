"""Explicit dataset schemas + snapshot→frame flattening.

A :class:`MarketSnapshot` is decomposed into four tabular datasets, each with a
fixed column order and pandas dtype. Pinning dtypes here is what prevents schema
drift across appends. Each row carries ``snapshot_id`` (idempotency key),
``pair``, and a UTC ``ts``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import pandas as pd

from fxsys.core.models import MarketSnapshot

if TYPE_CHECKING:  # avoid runtime coupling storage -> analytics/signals
    from fxsys.pricing.interfaces import CalibrationResult
    from fxsys.signals import SignalResult

# Snapshot datasets are flattened directly from a MarketSnapshot.
SNAPSHOT_DATASETS = ("spot", "fwd_points", "rates", "vol_surface")
# Analytics datasets are produced by the Stage 3 pipeline.
ANALYTICS_DATASETS = ("calibrations", "signals", "notes")
# All known datasets (used for reader validation / empty-frame typing).
DATASETS = SNAPSHOT_DATASETS + ANALYTICS_DATASETS

# Partition columns shared by all datasets.
PARTITION_COLS = ["dt", "pair"]


def spot_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "bid": "float64",
        "ask": "float64",
        "mid": "float64",
    }


def fwd_points_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "tenor": "string",
        "points": "float64",
        "scale": "float64",
    }


def rates_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "currency": "string",
        "tenor": "string",
        "rate": "float64",
        "day_count": "string",
    }


def vol_surface_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "tenor": "string",
        "atm": "float64",
        "rr25": "float64",
        "bf25": "float64",
        "rr10": "float64",
        "bf10": "float64",
        "delta_convention": "string",
        "smile_type": "string",
    }


def calibrations_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "model": "string",
        "tenor": "string",
        "param": "string",
        "value": "float64",
        "rmse": "float64",
        "converged": "bool",
    }


def signals_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "name": "string",
        "direction": "string",
        "score": "float64",
        "rationale": "string",
        "metadata_json": "string",
    }


def notes_schema() -> dict[str, str]:
    return {
        "snapshot_id": "string",
        "pair": "string",
        "ts": "datetime64[ns, UTC]",
        "note": "string",
    }


SCHEMAS: dict[str, dict[str, str]] = {
    "spot": spot_schema(),
    "fwd_points": fwd_points_schema(),
    "rates": rates_schema(),
    "vol_surface": vol_surface_schema(),
    "calibrations": calibrations_schema(),
    "signals": signals_schema(),
    "notes": notes_schema(),
}


def enforce_schema(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Reorder columns and cast to the canonical dtypes for ``dataset``."""
    schema = SCHEMAS[dataset]
    if len(df.columns) == 0:  # empty (e.g. no signals) -> typed empty frame
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in schema.items()})
    missing = set(schema) - set(df.columns)
    if missing:
        raise ValueError(f"{dataset}: missing columns {sorted(missing)}")
    df = df[list(schema.keys())].copy()
    return df.astype(schema)


def snapshot_to_frames(snapshot: MarketSnapshot) -> dict[str, pd.DataFrame]:
    """Flatten a snapshot into one DataFrame per dataset (schema-enforced)."""
    sid = snapshot.snapshot_id
    pair = snapshot.pair.value
    ts = snapshot.ts

    spot_df = pd.DataFrame(
        [
            {
                "snapshot_id": sid,
                "pair": pair,
                "ts": ts,
                "bid": snapshot.spot.bid,
                "ask": snapshot.spot.ask,
                "mid": snapshot.spot.mid,
            }
        ]
    )

    fwd_df = pd.DataFrame(
        [
            {
                "snapshot_id": sid,
                "pair": pair,
                "ts": ts,
                "tenor": fp.tenor.value,
                "points": fp.points,
                "scale": fp.scale,
            }
            for fp in snapshot.fwd_points
        ]
    )

    rates_df = pd.DataFrame(
        [
            {
                "snapshot_id": sid,
                "pair": pair,
                "ts": ts,
                "currency": r.currency.value,
                "tenor": r.tenor.value,
                "rate": r.rate,
                "day_count": r.day_count,
            }
            for r in snapshot.rates
        ]
    )

    vol_df = pd.DataFrame(
        [
            {
                "snapshot_id": sid,
                "pair": pair,
                "ts": ts,
                "tenor": p.tenor.value,
                "atm": p.atm,
                "rr25": p.rr25,
                "bf25": p.bf25,
                "rr10": p.rr10,
                "bf10": p.bf10,
                "delta_convention": p.delta_convention.value,
                "smile_type": p.smile_type.value,
            }
            for p in snapshot.surface.points
        ]
    )

    return {
        "spot": enforce_schema(spot_df, "spot"),
        "fwd_points": enforce_schema(fwd_df, "fwd_points"),
        "rates": enforce_schema(rates_df, "rates"),
        "vol_surface": enforce_schema(vol_df, "vol_surface"),
    }


def calibrations_to_frame(
    snapshot: MarketSnapshot,
    results_by_model: Mapping[str, Sequence[CalibrationResult]],
) -> pd.DataFrame:
    """Flatten calibration results (long format: one row per param) for storage."""
    sid = snapshot.snapshot_id
    pair = snapshot.pair.value
    ts = snapshot.ts
    rows = [
        {
            "snapshot_id": sid,
            "pair": pair,
            "ts": ts,
            "model": model,
            "tenor": r.tenor.value,
            "param": param,
            "value": float(value),
            "rmse": float(r.rmse),
            "converged": bool(r.converged),
        }
        for model, results in results_by_model.items()
        for r in results
        for param, value in r.params.items()
    ]
    return enforce_schema(pd.DataFrame(rows), "calibrations")


def signals_to_frame(
    snapshot: MarketSnapshot, signals: Sequence[SignalResult]
) -> pd.DataFrame:
    """Flatten ranked signal results for storage (metadata as a JSON string)."""
    rows = [
        {
            "snapshot_id": snapshot.snapshot_id,
            "pair": s.pair.value,
            "ts": snapshot.ts,
            "name": s.name,
            "direction": s.direction,
            "score": float(s.score),
            "rationale": s.rationale,
            "metadata_json": json.dumps(s.metadata, sort_keys=True),
        }
        for s in signals
    ]
    return enforce_schema(pd.DataFrame(rows), "signals")


def note_to_frame(snapshot: MarketSnapshot, note: str) -> pd.DataFrame:
    """Wrap a desk note as a single-row frame for storage."""
    df = pd.DataFrame(
        [
            {
                "snapshot_id": snapshot.snapshot_id,
                "pair": snapshot.pair.value,
                "ts": snapshot.ts,
                "note": note,
            }
        ]
    )
    return enforce_schema(df, "notes")
