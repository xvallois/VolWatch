"""Transaction-cost models for the backtester.

Costs are charged on *turnover* — the absolute change in position — so a static
book pays nothing and a thrashing one pays a lot. The default unit is vol points
(the traded instrument is implied vol), but the model is asset-agnostic: it just
multiplies turnover by a per-unit cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CostModel:
    """Linear cost on position turnover.

    ``cost_per_turn`` is charged per unit of ``|Δposition|`` (e.g. 0.0005 == a
    5 vol-bp half-spread per unit of vol position established/unwound).
    """

    cost_per_turn: float = 0.0005

    def turnover(self, position_target: pd.Series) -> pd.Series:
        """Per-step turnover ``|position_t - position_{t-1}|`` (first step from flat)."""
        return position_target.diff().abs().fillna(position_target.abs())

    def charge(self, position_target: pd.Series) -> pd.Series:
        """Cost incurred establishing each step's position (same index as input)."""
        return self.cost_per_turn * self.turnover(position_target)
