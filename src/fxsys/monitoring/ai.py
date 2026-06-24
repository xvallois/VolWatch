"""AI idea-writer interface (no LLM calls in Stage 1).

Defines the contract for turning ranked signals into a human-readable desk note.
The Stage 1 implementation is a deterministic template writer so the pipeline is
end-to-end runnable; a real LLM-backed writer can drop in behind ``IdeaWriter``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from fxsys.signals import SignalResult


@runtime_checkable
class IdeaWriter(Protocol):
    """Renders ranked signals into a narrative trade idea."""

    def write(self, results: list[SignalResult]) -> str: ...


class TemplateIdeaWriter:
    """Deterministic, dependency-free idea writer (placeholder for the LLM)."""

    def write(self, results: list[SignalResult]) -> str:
        if not results:
            return "No actionable FX vol signals at this snapshot."
        lines = ["FX Volatility Desk — Idea Summary", "=" * 36]
        for i, r in enumerate(results, start=1):
            lines.append(
                f"{i}. [{r.direction.upper()}] {r.pair.value} via {r.name} "
                f"(score={r.score:+.2f}) — {r.rationale}"
            )
        return "\n".join(lines)
