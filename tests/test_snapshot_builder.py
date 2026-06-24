"""Tests for SnapshotBuilder shapes, UTC handling and idempotent ids."""

from __future__ import annotations

import pandas as pd
import pytest

from fxsys.core.instruments import Currency, Pair, Tenor
from fxsys.core.models import InvalidSnapshotError, MarketSnapshot, SpotQuote, validate_snapshot
from fxsys.data.snapshot_builder import SnapshotBuilder


def test_build_returns_snapshot(builder: SnapshotBuilder, pair: Pair, ts: str) -> None:
    snap = builder.build(pair, ts)
    assert isinstance(snap, MarketSnapshot)
    assert snap.pair == pair


def test_surface_and_fwd_shapes(builder: SnapshotBuilder, pair: Pair, ts: str) -> None:
    snap = builder.build(pair, ts)
    expected = (Tenor.M1, Tenor.M3, Tenor.Y1)
    assert snap.surface.tenors == expected
    assert tuple(fp.tenor for fp in snap.fwd_points) == expected


def test_rates_cover_both_legs(builder: SnapshotBuilder, pair: Pair, ts: str) -> None:
    snap = builder.build(pair, ts)
    ccys = {r.currency for r in snap.rates}
    assert Currency.EUR in ccys and Currency.USD in ccys


def test_timestamps_utc(builder: SnapshotBuilder, pair: Pair, ts: str) -> None:
    snap = builder.build(pair, ts)
    assert str(snap.ts.tz) == "UTC"
    assert str(snap.spot.ts.tz) == "UTC"


def test_snapshot_id_is_deterministic(
    builder: SnapshotBuilder, pair: Pair, ts: str
) -> None:
    assert builder.build(pair, ts).snapshot_id == builder.build(pair, ts).snapshot_id


def test_snapshot_is_frozen(builder: SnapshotBuilder, pair: Pair, ts: str) -> None:
    snap = builder.build(pair, ts)
    with pytest.raises(Exception):
        snap.pair = Pair.GBPUSD  # type: ignore[misc]


def test_validate_snapshot_rejects_stale_timestamp(snapshot: MarketSnapshot) -> None:
    stale_now = snapshot.ts + pd.Timedelta(minutes=6)
    with pytest.raises(InvalidSnapshotError, match="stale snapshot"):
        validate_snapshot(snapshot, now_ts=stale_now, enforce_freshness=True)


def test_validate_snapshot_rejects_invalid_spread(snapshot: MarketSnapshot) -> None:
    bad_spot = SpotQuote(
        pair=snapshot.pair,
        ts=snapshot.ts,
        bid=snapshot.spot.ask,
        ask=snapshot.spot.bid,
    )
    bad = snapshot.model_copy(update={"spot": bad_spot})
    with pytest.raises(InvalidSnapshotError, match="invalid spot spread"):
        validate_snapshot(bad, enforce_freshness=False)


def test_validate_snapshot_rejects_atm_out_of_bounds(snapshot: MarketSnapshot) -> None:
    first = snapshot.surface.points[0]
    bad_smile = first.model_copy(update={"atm": 2.5})
    bad_surface = snapshot.surface.model_copy(
        update={"points": (bad_smile, *snapshot.surface.points[1:])}
    )
    bad = snapshot.model_copy(update={"surface": bad_surface})
    with pytest.raises(InvalidSnapshotError, match="ATM vol out of bounds"):
        validate_snapshot(bad, enforce_freshness=False)


def test_validate_snapshot_rejects_non_finite_numeric(snapshot: MarketSnapshot) -> None:
    bad_spot = SpotQuote(
        pair=snapshot.pair,
        ts=snapshot.ts,
        bid=float("nan"),
        ask=snapshot.spot.ask,
    )
    bad = snapshot.model_copy(update={"spot": bad_spot})
    with pytest.raises(InvalidSnapshotError, match="non-finite numeric value"):
        validate_snapshot(bad, enforce_freshness=False)
