"""Concrete data-source adapters.

* :mod:`fxsys.data.providers.bbg_fields` — Bloomberg (xbbg/BQL) ingestion adapter:
  reshape (wide/BQL-long), unit conversion, validation, bridge to the canonical
  contract. All desk-specific assumptions live here, marked as placeholders.
* :mod:`fxsys.data.providers.xbbg_bql` — the intended production path (the
  ``tidy/BQL`` integration seam; live fetch is injected, mapping path is tested).
* :mod:`fxsys.data.providers.replay` — fixture-backed offline provider that
  replays golden Bloomberg-like fixtures through the same pipeline.
* :mod:`fxsys.data.providers.bloomberg` — EXPERIMENTAL/quarantined raw ``blpapi``.

Importing this package does **not** import ``xbbg`` or ``blpapi``.
"""

from fxsys.data.providers.bbg_fields import (
    BBG_TIDY_COLUMNS,
    DEFAULT_REQUIRED_PILLARS,
    MARKETS,
    QUOTES,
    VOL_PILLARS,
    BbgIngestionError,
    InvalidPillarError,
    InvalidQuoteError,
    InvalidTenorError,
    MissingColumnsError,
    MissingPillarError,
    bbg_tidy_to_contract,
    bbg_tidy_to_snapshot,
    bql_to_tidy,
    pip_scale_for,
    rate_pct_to_decimal,
    raw_to_snapshot,
    validate_tidy_contract,
    vol_pct_to_decimal,
    wide_to_tidy,
)
from fxsys.data.providers.replay import ReplayProvider
from fxsys.data.providers.xbbg_bql import XbbgBqlProvider

__all__ = [
    "XbbgBqlProvider",
    "ReplayProvider",
    "BBG_TIDY_COLUMNS",
    "MARKETS",
    "QUOTES",
    "VOL_PILLARS",
    "DEFAULT_REQUIRED_PILLARS",
    "BbgIngestionError",
    "MissingColumnsError",
    "InvalidQuoteError",
    "InvalidTenorError",
    "InvalidPillarError",
    "MissingPillarError",
    "wide_to_tidy",
    "bql_to_tidy",
    "validate_tidy_contract",
    "bbg_tidy_to_contract",
    "bbg_tidy_to_snapshot",
    "raw_to_snapshot",
    "vol_pct_to_decimal",
    "rate_pct_to_decimal",
    "pip_scale_for",
]
