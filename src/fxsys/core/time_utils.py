"""Time utilities. UTC everywhere.

The whole system stores and reasons about timezone-aware ``pandas.Timestamp``
objects in UTC. These helpers are the single place where coercion happens.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

UTC = "UTC"


def to_utc(value: str | datetime | date | pd.Timestamp) -> pd.Timestamp:
    """Coerce a value into a timezone-aware UTC ``pandas.Timestamp``.

    Naive inputs are assumed to already be in UTC (and localized as such);
    tz-aware inputs are converted to UTC. Plain ``date`` becomes midnight UTC.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize(UTC)
    return ts.tz_convert(UTC)


def now_utc() -> pd.Timestamp:
    """Current wall-clock time as a UTC ``pandas.Timestamp``."""
    return pd.Timestamp.now(tz=UTC)


def trading_day(ts: pd.Timestamp) -> date:
    """Trading-day boundary for partitioning.

    Stage 1 uses the UTC calendar date. Stage 2 will plug in real FX session
    boundaries (e.g. NY 17:00 rollover) via the calendar module.
    """
    return to_utc(ts).date()


def partition_date(ts: pd.Timestamp) -> str:
    """Return the ``YYYY-MM-DD`` string used in the ``dt=`` partition key."""
    return trading_day(ts).isoformat()
