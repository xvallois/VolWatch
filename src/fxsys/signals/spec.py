"""Pre-registration of research signals, with kill-bars.

A :class:`SignalSpec` is an *immutable, dated record* of a hypothesis: what the
signal is, its parameters, the day it was registered, the forward horizon it is
judged on, and the **kill-bars** — pre-committed conditions that retire it
(e.g. "deactivate if 12-month IC < 0"). Registering writes the spec to a
manifest and refuses to overwrite, so the registration cannot be quietly
rewritten after seeing results. This is the discipline that guards against
hindsight tuning / overfitting.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

_OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@dataclass(frozen=True)
class KillBar:
    """A pre-committed deactivation rule on an evaluation metric."""

    metric: str
    op: str
    threshold: float
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.op not in _OPS:
            raise ValueError(f"kill-bar op {self.op!r} must be one of {sorted(_OPS)}")

    def breached(self, metrics: Mapping[str, float]) -> bool:
        """True if the (known) metric trips this kill-bar.

        A metric that is absent or non-finite is treated as *not breached* — a
        kill-bar can only retire a signal on evidence, never on missing data.
        """
        if self.metric not in metrics:
            return False
        value = metrics[self.metric]
        try:
            return bool(_OPS[self.op](float(value), self.threshold))
        except (TypeError, ValueError):
            return False

    def to_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "op": self.op, "threshold": self.threshold, "rationale": self.rationale}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KillBar:
        return cls(metric=d["metric"], op=d["op"], threshold=float(d["threshold"]), rationale=d.get("rationale", ""))


@dataclass(frozen=True)
class SignalSpec:
    """An immutable, pre-registered signal hypothesis."""

    name: str
    family: str
    description: str
    registered_at: date
    forward_horizon: int = 5
    params: dict[str, Any] = field(default_factory=dict)
    kill_bars: tuple[KillBar, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("SignalSpec.name must be non-empty")
        if self.forward_horizon <= 0:
            raise ValueError("SignalSpec.forward_horizon must be > 0")

    def killed_by(self, metrics: Mapping[str, float]) -> tuple[KillBar, ...]:
        """Kill-bars breached by ``metrics`` (empty == still live)."""
        return tuple(kb for kb in self.kill_bars if kb.breached(metrics))

    def is_live(self, metrics: Mapping[str, float]) -> bool:
        return not self.killed_by(metrics)

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "description": self.description,
            "registered_at": self.registered_at.isoformat(),
            "forward_horizon": self.forward_horizon,
            "params": self.params,
            "kill_bars": [kb.to_dict() for kb in self.kill_bars],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SignalSpec:
        return cls(
            name=d["name"],
            family=d["family"],
            description=d.get("description", ""),
            registered_at=date.fromisoformat(d["registered_at"]),
            forward_horizon=int(d.get("forward_horizon", 5)),
            params=dict(d.get("params", {})),
            kill_bars=tuple(KillBar.from_dict(k) for k in d.get("kill_bars", [])),
        )


def register(spec: SignalSpec, manifest_dir: str | Path, *, overwrite: bool = False) -> Path:
    """Persist ``spec`` to ``manifest_dir/<name>.json``.

    Refuses to overwrite an existing registration unless ``overwrite=True`` — a
    pre-registration is meant to be immutable once recorded.
    """
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    path = manifest_dir / f"{spec.name}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"signal {spec.name!r} already pre-registered at {path}; refusing to overwrite "
            f"(pass overwrite=True only to deliberately amend the record)"
        )
    path.write_text(json.dumps(spec.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_spec(path: str | Path) -> SignalSpec:
    return SignalSpec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_manifests(manifest_dir: str | Path) -> list[SignalSpec]:
    manifest_dir = Path(manifest_dir)
    if not manifest_dir.exists():
        return []
    return [load_spec(p) for p in sorted(manifest_dir.glob("*.json"))]
