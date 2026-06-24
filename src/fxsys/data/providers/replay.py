"""Fixture-backed replay provider — deterministic, offline, no Bloomberg.

``ReplayProvider`` reads a *golden* Bloomberg-like fixture (a wide CSV or a
BQL-long CSV/JSON) and runs it through the **exact same** normalisation pipeline
as the live xbbg/BQL seam (:mod:`fxsys.data.providers.bbg_fields`), producing a
typed :class:`~fxsys.core.models.MarketSnapshot`.

It exists so the whole ingestion path — reshape, unit conversion, validation,
pivot to snapshot — can be exercised end-to-end in tests and locally **without a
terminal, without ``xbbg``/``blpapi`` installed, and without a network**. The
fixtures it reads are currently *synthetic placeholders* (see
``tests/fixtures/bbg/README.md``); swapping in a real captured BQL/narwhals dump
that has the same columns requires no code change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fxsys.core.instruments import Pair, Tenor
from fxsys.core.logging_setup import get_logger
from fxsys.core.models import MarketSnapshot
from fxsys.data.providers.bbg_fields import (
    DEFAULT_REQUIRED_PILLARS,
    bbg_tidy_to_snapshot,
    bql_to_tidy,
    validate_tidy_contract,
    wide_to_tidy,
)


class ReplayProvider:
    """Replays a golden Bloomberg-like fixture through the canonical pipeline.

    Parameters
    ----------
    fixture_path:
        Path to a ``.csv`` or ``.json`` fixture.
    layout:
        ``"wide"`` (one column per quote side) or ``"bql"`` (long records). When
        ``None`` it is inferred from the filename (``*_wide`` / ``*_bql``) and
        then from the columns.
    quote:
        Quote side to select for vol/fwd/rate (spot always keeps bid & ask).
    """

    name = "replay"

    def __init__(
        self,
        fixture_path: str | Path,
        *,
        layout: str | None = None,
        quote: str = "mid",
        require_pillars: frozenset[str] = DEFAULT_REQUIRED_PILLARS,
        allow_missing_pillars: frozenset[str] = frozenset(),
    ) -> None:
        self._path = Path(fixture_path)
        if not self._path.exists():
            raise FileNotFoundError(f"replay fixture not found: {self._path}")
        self._layout = layout or self._infer_layout(self._path)
        self._quote = quote
        self._require_pillars = require_pillars
        self._allow_missing_pillars = allow_missing_pillars
        self._log = get_logger(__name__)

    @classmethod
    def from_dir(
        cls, dir_path: str | Path, pair: Pair | str, *, layout: str = "wide", **kwargs: object
    ) -> ReplayProvider:
        """Build from a directory using the ``<PAIR>_<layout>.csv`` convention."""
        code = pair.value if isinstance(pair, Pair) else str(pair).upper()
        return cls(Path(dir_path) / f"{code}_{layout}.csv", layout=layout, **kwargs)  # type: ignore[arg-type]

    # -- loading ------------------------------------------------------------

    @staticmethod
    def _infer_layout(path: Path) -> str:
        stem = path.stem.lower()
        if stem.endswith("_bql"):
            return "bql"
        if stem.endswith("_wide"):
            return "wide"
        return "wide"

    def load_raw(self) -> pd.DataFrame:
        """Load the fixture file deterministically into a pandas DataFrame."""
        if self._path.suffix == ".json":
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            return pd.DataFrame(payload)
        # CSV: keep textual id columns as strings; let numeric columns infer.
        return pd.read_csv(self._path)

    def bbg_tidy(self) -> pd.DataFrame:
        """Return the validated BBG tidy frame for this fixture."""
        raw = self.load_raw()
        tidy = wide_to_tidy(raw) if self._layout == "wide" else bql_to_tidy(raw)
        return validate_tidy_contract(
            tidy,
            require_pillars=self._require_pillars,
            allow_missing_pillars=self._allow_missing_pillars,
        )

    def as_of(self) -> pd.Timestamp:
        """The single timestamp in the fixture (errors if it carries several)."""
        stamps = sorted(self.bbg_tidy()["ts"].unique())
        if len(stamps) != 1:
            raise ValueError(
                f"fixture {self._path.name} has {len(stamps)} timestamps; "
                "pass ts=... explicitly to snapshot()"
            )
        return pd.Timestamp(stamps[0])

    # -- provider API -------------------------------------------------------

    def snapshot(
        self,
        pair: Pair,
        tenors: list[Tenor] | None = None,
        ts: pd.Timestamp | None = None,
    ) -> MarketSnapshot:
        """Build a :class:`MarketSnapshot` for ``pair`` at ``ts`` from the fixture.

        ``ts`` defaults to the fixture's single timestamp. ``tenors`` is advisory
        (the surface is built from whatever tenors the fixture provides for the
        pair) and is accepted only for interface symmetry with the live seam.
        """
        tidy = self.bbg_tidy()
        as_of = pd.Timestamp(ts) if ts is not None else self.as_of()
        self._log.info(
            "replaying fixture=%s pair=%s ts=%s layout=%s",
            self._path.name, pair.value, as_of.isoformat(), self._layout,
        )
        return bbg_tidy_to_snapshot(
            tidy,
            pair,
            as_of,
            quote=self._quote,
            require_pillars=self._require_pillars,
            allow_missing_pillars=self._allow_missing_pillars,
        )
