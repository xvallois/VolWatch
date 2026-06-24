"""Data-driven instrument value objects for FX (options).

Replaces the previous *closed* enums. ``Currency``, ``Pair`` and ``Tenor`` are
now lightweight, immutable, validated value objects constructed from strings, so
**adding a pair or tenor requires no code change** — ``Pair("USDMXN")`` and
``Tenor("18M")`` just work and route cleanly through pricing, storage and
backtests.

For readability and backward compatibility the common instruments are also
exposed as class attributes (``Pair.EURUSD``, ``Tenor.M1``, ``Currency.USD``);
these are *conveniences over an open set*, not an exhaustive enumeration.

``DeltaConvention`` and ``VolSmileType`` remain ``Enum`` — they are genuinely
closed sets.
"""

from __future__ import annotations

import re
from enum import Enum
from functools import total_ordering
from typing import Any

# --- pydantic integration ----------------------------------------------------
# These value objects double as pydantic field types: a model field typed
# ``pair: Pair`` accepts either a ``Pair`` instance or a canonical string.
try:  # pydantic is a hard dependency, but keep import-safe for pure-stdlib tools
    from pydantic import GetCoreSchemaHandler
    from pydantic_core import core_schema

    _PYDANTIC = True
except Exception:  # pragma: no cover
    _PYDANTIC = False


class _Symbol:
    """Immutable, validated, hashable string value object."""

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        object.__setattr__(self, "value", self._normalize(value))

    # subclasses implement normalization + validation
    @staticmethod
    def _normalize(raw: str) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def __setattr__(self, *_: Any) -> None:  # frozen
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.value!r})"

    def __str__(self) -> str:
        return self.value

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.value == other.value  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.value))

    # -- pydantic v2 ---------------------------------------------------------
    if _PYDANTIC:

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler
        ) -> Any:
            return core_schema.no_info_plain_validator_function(
                cls._pyd_validate,
                serialization=core_schema.plain_serializer_function_ser_schema(
                    lambda v: v.value, return_schema=core_schema.str_schema()
                ),
            )

        @classmethod
        def _pyd_validate(cls, v: Any) -> _Symbol:
            if isinstance(v, cls):
                return v
            if isinstance(v, str):
                return cls(v)
            raise TypeError(f"{cls.__name__} expects a str or {cls.__name__}, got {type(v)}")


class Currency(_Symbol):
    """An ISO-4217 currency code (3 letters). Open set: any valid code works."""

    __slots__ = ()
    _RE = re.compile(r"^[A-Z]{3}$")

    @staticmethod
    def _normalize(raw: str) -> str:
        code = str(raw).strip().upper()
        if not Currency._RE.match(code):
            raise ValueError(f"invalid currency code {raw!r}; expected 3 letters")
        return code

    @property
    def code(self) -> str:
        return self.value


@total_ordering
class Pair(_Symbol):
    """An FX pair in market convention ``BASEQUOTE`` (e.g. ``EURUSD``)."""

    __slots__ = ()
    _RE = re.compile(r"^[A-Z]{6}$")

    @staticmethod
    def _normalize(raw: str) -> str:
        code = str(raw).strip().upper().replace("/", "")
        if not Pair._RE.match(code):
            raise ValueError(f"invalid pair {raw!r}; expected 6 letters like 'EURUSD'")
        return code

    @property
    def base(self) -> Currency:
        return Currency(self.value[:3])

    @property
    def quote(self) -> Currency:
        return Currency(self.value[3:])

    @property
    def pip_scale(self) -> float:
        """Pips-per-unit scale for forward points: 100 for JPY-quoted, else 10_000."""
        return 100.0 if self.value[3:] == "JPY" else 10_000.0

    def __lt__(self, other: Pair) -> bool:
        return self.value < other.value


# Canonical year fractions for the standard quoted pillars (ACT/365-style),
# preserved exactly so calibration/pricing behaviour is unchanged for them.
_TENOR_YEARS_OVERRIDE: dict[str, float] = {
    "ON": 1 / 365,
    "TN": 2 / 365,
    "SN": 3 / 365,
    "1W": 7 / 365,
    "2W": 14 / 365,
    "3W": 21 / 365,
    "1M": 30 / 365,
    "2M": 60 / 365,
    "3M": 91 / 365,
    "6M": 182 / 365,
    "9M": 273 / 365,
    "1Y": 365 / 365,
    "2Y": 730 / 365,
}
# Aliases normalised to canonical tenor codes.
_TENOR_ALIASES: dict[str, str] = {"SW": "1W", "TW": "2W"}
_UNIT_DAYS: dict[str, float] = {"D": 1.0, "W": 7.0, "M": 30.0, "Y": 365.0}


@total_ordering
class Tenor(_Symbol):
    """An option tenor. Open set: ``ON``/``TN``/``SN`` or ``<n><D|W|M|Y>``.

    ``years`` uses ACT/365-style fractions; the standard quoted pillars keep
    their exact conventional fractions, anything else is parsed generically.
    """

    __slots__ = ()
    _RE = re.compile(r"^(?:ON|TN|SN|\d+[DWMY])$")

    @staticmethod
    def _normalize(raw: str) -> str:
        code = str(raw).strip().upper()
        code = _TENOR_ALIASES.get(code, code)
        if not Tenor._RE.match(code):
            raise ValueError(
                f"invalid tenor {raw!r}; expected 'ON'/'TN'/'SN' or '<n><D|W|M|Y>' (e.g. '1M', '18M')"
            )
        return code

    @property
    def years(self) -> float:
        if self.value in _TENOR_YEARS_OVERRIDE:
            return _TENOR_YEARS_OVERRIDE[self.value]
        n = int(self.value[:-1])
        unit = self.value[-1]
        return n * _UNIT_DAYS[unit] / 365.0

    def __lt__(self, other: Tenor) -> bool:
        return self.years < other.years


class DeltaConvention(str, Enum):
    """Delta convention used to anchor smile strikes (closed set)."""

    SPOT = "spot"
    FORWARD = "forward"
    SPOT_PA = "spot_pa"
    FORWARD_PA = "forward_pa"


class VolSmileType(str, Enum):
    """How a smile is represented for a given tenor (closed set)."""

    ATM_RR_BF = "atm_rr_bf"
    DELTA_VOL = "delta_vol"
    STRIKE_VOL = "strike_vol"


# --- convenience constants over the open sets --------------------------------
# These are ergonomic aliases for the common instruments, not an exhaustive
# enumeration: any valid string still constructs a new instrument directly.
# ISO codes the platform recognises out of the box. Currencies are a far more
# closed set than pairs; CLIs/universes use this for friendly validation, while
# ``Currency("XXX")`` still constructs any structurally-valid code.
KNOWN_CURRENCIES: frozenset[str] = frozenset(
    {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "MXN"}
)

for _c in KNOWN_CURRENCIES:
    setattr(Currency, _c, Currency(_c))

for _p in ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "USDMXN"):
    setattr(Pair, _p, Pair(_p))

for _name, _val in (
    ("ON", "ON"), ("SW", "1W"), ("TW", "2W"),
    ("M1", "1M"), ("M2", "2M"), ("M3", "3M"), ("M6", "6M"), ("M9", "9M"),
    ("Y1", "1Y"), ("Y2", "2Y"),
):
    setattr(Tenor, _name, Tenor(_val))

del _c, _p, _name, _val

__all__ = [
    "Currency",
    "Pair",
    "Tenor",
    "DeltaConvention",
    "VolSmileType",
    "KNOWN_CURRENCIES",
]
