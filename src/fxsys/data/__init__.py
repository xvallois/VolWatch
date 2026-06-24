"""Market data layer.

* provider interface (granular) + Mock (default) and quarantined blpapi adapter;
* the **canonical tidy data contract** — the integration seam for real data
  (xbbg/BQL emit tidy/long frames; :func:`tidy_to_snapshot` pivots to domain);
* the snapshot builder that composes a canonical ``MarketSnapshot``.
"""

from fxsys.data.contract import (
    FIELDS,
    as_pandas,
    snapshot_to_tidy,
    tidy_to_snapshot,
    validate_contract,
)
from fxsys.data.mock_provider import MockBloombergProvider, MockProvider
from fxsys.data.provider import MarketDataProvider
from fxsys.data.providers.bbg_fields import (
    bbg_tidy_to_snapshot,
    bql_to_tidy,
    raw_to_snapshot,
    validate_tidy_contract,
    wide_to_tidy,
)
from fxsys.data.providers.replay import ReplayProvider
from fxsys.data.providers.xbbg_bql import XbbgBqlProvider
from fxsys.data.snapshot_builder import SnapshotBuilder

__all__ = [
    "MarketDataProvider",
    "MockProvider",
    "MockBloombergProvider",
    "SnapshotBuilder",
    "XbbgBqlProvider",
    "ReplayProvider",
    "as_pandas",
    "tidy_to_snapshot",
    "snapshot_to_tidy",
    "validate_contract",
    "FIELDS",
    # Bloomberg (xbbg/BQL) ingestion adapter
    "wide_to_tidy",
    "bql_to_tidy",
    "validate_tidy_contract",
    "bbg_tidy_to_snapshot",
    "raw_to_snapshot",
]
