"""Human-friendly duration parsing/formatting (single source of truth).

Shared by config validation and the live-session loop so the grammar is defined
exactly once.
"""

from __future__ import annotations

import re
from datetime import timedelta

_DURATION_RE = re.compile(r"(?P<value>\d+)\s*(?P<unit>[smhd])", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> timedelta:
    """Parse ``"30s"`` / ``"15m"`` / ``"2h"`` / ``"1h30m"`` into a ``timedelta``.

    One or more ``<int><unit>`` tokens (``s``/``m``/``h``/``d``); whitespace
    ignored. Raises ``ValueError`` on empty/zero/garbage input so callers fail
    fast at the boundary.
    """
    if text is None:
        raise ValueError("duration is required")
    raw = str(text).strip().lower()
    if not raw:
        raise ValueError("duration is required")
    matches = list(_DURATION_RE.finditer(raw))
    consumed = "".join(m.group(0).replace(" ", "") for m in matches)
    if not matches or consumed != raw.replace(" ", ""):
        raise ValueError(
            f"invalid duration {text!r}; use forms like '30s', '15m', '2h', '1h30m'"
        )
    seconds = sum(int(m.group("value")) * _UNIT_SECONDS[m.group("unit")] for m in matches)
    if seconds <= 0:
        raise ValueError(f"duration {text!r} must be strictly positive")
    return timedelta(seconds=seconds)


def format_duration(delta: timedelta) -> str:
    """Render a ``timedelta`` back into a compact ``"2h"`` / ``"1h30m"`` string."""
    total = int(round(delta.total_seconds()))
    if total <= 0:
        return "0s"
    parts: list[str] = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        qty, total = divmod(total, size)
        if qty:
            parts.append(f"{qty}{unit}")
    return "".join(parts)
