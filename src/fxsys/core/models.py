"""Core domain models.

Implemented with **pydantic v2** ``BaseModel``. Rationale:

* declarative validation at the system boundary (provider output is untrusted);
* free, stable (de)serialization to dict/JSON for storage and the AI layer;
* immutability via ``frozen=True`` enforces the append-only / snapshot contract;
* typed fields give editors and ``mypy`` real leverage.

``pandas.Timestamp`` is an arbitrary type for pydantic, so models enable
``arbitrary_types_allowed`` and validate timestamps through ``core.time_utils``.
"""

from __future__ import annotations

import hashlib
import math

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from fxsys.core.instruments import Currency, DeltaConvention, Pair, Tenor, VolSmileType
from fxsys.core.time_utils import now_utc, to_utc

_BASE_CONFIG = ConfigDict(
    frozen=True,
    arbitrary_types_allowed=True,
    extra="forbid",
)


class InvalidSnapshotError(ValueError):
    """Raised when a market snapshot fails mandatory data-quality checks."""


class _Model(BaseModel):
    """Common config + UTC timestamp coercion for every domain model."""

    model_config = _BASE_CONFIG

    @field_validator("ts", check_fields=False, mode="before")
    @classmethod
    def _coerce_ts(cls, v: object) -> pd.Timestamp:
        return to_utc(v)  # type: ignore[arg-type]


class SpotQuote(_Model):
    """A single FX spot observation."""

    pair: Pair
    ts: pd.Timestamp
    bid: float
    ask: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


class FwdPointsQuote(_Model):
    """Forward points for one tenor. ``points`` are in pips; ``scale`` converts
    pips to an outright adjustment (e.g. 10_000 for most pairs, 100 for JPY)."""

    pair: Pair
    ts: pd.Timestamp
    tenor: Tenor
    points: float
    scale: float = 10_000.0

    def outright(self, spot_mid: float) -> float:
        """Outright forward = spot + points / scale."""
        return spot_mid + self.points / self.scale


class RateQuote(_Model):
    """A deposit / OIS rate for one currency and tenor (decimal, e.g. 0.0425)."""

    currency: Currency
    ts: pd.Timestamp
    tenor: Tenor
    rate: float
    day_count: str = "ACT/360"


class VolSmilePoint(_Model):
    """Broker smile for one tenor: ATM plus 25Δ/10Δ risk-reversals & butterflies.

    Vols are decimals (e.g. 0.082 == 8.2%). RR/BF are vol differences in decimal.
    """

    pair: Pair
    ts: pd.Timestamp
    tenor: Tenor
    atm: float
    rr25: float
    bf25: float
    rr10: float
    bf10: float
    delta_convention: DeltaConvention = DeltaConvention.SPOT
    smile_type: VolSmileType = VolSmileType.ATM_RR_BF

    def call_put_25d(self) -> tuple[float, float]:
        """Reconstruct 25Δ call/put vols from ATM/RR/BF (market convention)."""
        call = self.atm + self.bf25 + self.rr25 / 2.0
        put = self.atm + self.bf25 - self.rr25 / 2.0
        return call, put

    def call_put_10d(self) -> tuple[float, float]:
        """Reconstruct 10Δ call/put vols from ATM/RR/BF."""
        call = self.atm + self.bf10 + self.rr10 / 2.0
        put = self.atm + self.bf10 - self.rr10 / 2.0
        return call, put


class VolSurface(_Model):
    """An ordered collection of smile points spanning the term structure."""

    pair: Pair
    ts: pd.Timestamp
    points: tuple[VolSmilePoint, ...] = Field(default_factory=tuple)

    @field_validator("points")
    @classmethod
    def _check_consistency(cls, v: tuple[VolSmilePoint, ...]) -> tuple[VolSmilePoint, ...]:
        if not v:
            raise ValueError("VolSurface must contain at least one smile point")
        tenors = [p.tenor for p in v]
        if len(set(tenors)) != len(tenors):
            raise ValueError("Duplicate tenors in VolSurface")
        return v

    @property
    def tenors(self) -> tuple[Tenor, ...]:
        return tuple(p.tenor for p in self.points)

    def smile(self, tenor: Tenor) -> VolSmilePoint:
        for p in self.points:
            if p.tenor == tenor:
                return p
        raise KeyError(f"Tenor {tenor} not present in surface")


class MarketSnapshot(_Model):
    """Immutable, fully-composed view of the market for one pair at one instant.

    ``snapshot_id`` is a deterministic content hash used as the storage
    idempotency key: re-building the same (pair, ts) yields the same id.
    """

    pair: Pair
    ts: pd.Timestamp
    spot: SpotQuote
    fwd_points: tuple[FwdPointsQuote, ...]
    rates: tuple[RateQuote, ...]
    surface: VolSurface

    @computed_field  # type: ignore[prop-decorator]
    @property
    def snapshot_id(self) -> str:
        key = f"{self.pair.value}|{to_utc(self.ts).isoformat()}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _iter_numeric_fields(snapshot: MarketSnapshot) -> list[tuple[str, float]]:
    """Flatten numeric snapshot fields as ``(name, value)`` pairs for QA checks."""
    values: list[tuple[str, float]] = [
        ("spot.bid", snapshot.spot.bid),
        ("spot.ask", snapshot.spot.ask),
    ]
    values.extend(
        (
            f"fwd_points[{fp.tenor.value}].points",
            fp.points,
        )
        for fp in snapshot.fwd_points
    )
    values.extend(
        (
            f"fwd_points[{fp.tenor.value}].scale",
            fp.scale,
        )
        for fp in snapshot.fwd_points
    )
    values.extend(
        (
            f"rates[{rq.currency.value}/{rq.tenor.value}].rate",
            rq.rate,
        )
        for rq in snapshot.rates
    )
    for smile in snapshot.surface.points:
        values.extend(
            [
                (f"surface[{smile.tenor.value}].atm", smile.atm),
                (f"surface[{smile.tenor.value}].rr25", smile.rr25),
                (f"surface[{smile.tenor.value}].bf25", smile.bf25),
                (f"surface[{smile.tenor.value}].rr10", smile.rr10),
                (f"surface[{smile.tenor.value}].bf10", smile.bf10),
            ]
        )
    return values


def validate_snapshot(
    snapshot: MarketSnapshot,
    *,
    now_ts: pd.Timestamp | None = None,
    max_age: pd.Timedelta = pd.Timedelta(minutes=5),
    enforce_freshness: bool = True,
) -> None:
    """Validate snapshot integrity and fail fast on malformed market data.

    Checks performed:
    * timestamp freshness: ``now - snapshot.ts < 5m`` (when ``enforce_freshness``);
    * coherent spot spread: ``bid < ask``;
    * ATM bounds for every tenor: ``0.001 <= atm <= 2.0``;
    * finite numerics only (no NaN / +/-inf) across all quote fields.
    """
    snap_ts = to_utc(snapshot.ts)
    ref_now = to_utc(now_ts) if now_ts is not None else now_utc()

    if enforce_freshness:
        age = ref_now - snap_ts
        if age < pd.Timedelta(0):
            raise InvalidSnapshotError(
                f"snapshot timestamp {snap_ts.isoformat()} is in the future"
            )
        if age >= max_age:
            raise InvalidSnapshotError(
                f"stale snapshot: age={age} >= max_age={max_age}"
            )

    for name, value in _iter_numeric_fields(snapshot):
        if not math.isfinite(value):
            raise InvalidSnapshotError(f"non-finite numeric value at {name}: {value!r}")

    if not snapshot.spot.bid < snapshot.spot.ask:
        raise InvalidSnapshotError(
            f"invalid spot spread: bid={snapshot.spot.bid} must be < ask={snapshot.spot.ask}"
        )

    for smile in snapshot.surface.points:
        if smile.atm < 0.001 or smile.atm > 2.0:
            raise InvalidSnapshotError(
                f"ATM vol out of bounds at tenor {smile.tenor.value}: {smile.atm}"
            )
