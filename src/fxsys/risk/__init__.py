"""Risk layer: scenario / stress grids (and, later, book Greek aggregation)."""

from fxsys.risk.scenario import Shock, apply_shock, scenario_grid, straddle_value

__all__ = ["Shock", "apply_shock", "scenario_grid", "straddle_value"]
