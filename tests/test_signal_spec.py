"""Pre-registration + kill-bar discipline."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from fxsys.signals.spec import (
    KillBar,
    SignalSpec,
    load_manifests,
    load_spec,
    register,
)

_CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "signals"


def _spec(**kw) -> SignalSpec:
    base = dict(
        name="demo",
        family="vol_risk_premium",
        description="d",
        registered_at=date(2026, 1, 1),
        forward_horizon=5,
        kill_bars=(KillBar("ic", "<", 0.0, "no edge"),),
    )
    base.update(kw)
    return SignalSpec(**base)


def test_killbar_breach_semantics() -> None:
    kb = KillBar("ic", "<", 0.0)
    assert kb.breached({"ic": -0.1})
    assert not kb.breached({"ic": 0.1})
    assert not kb.breached({})  # absent metric -> cannot retire on no evidence


def test_killbar_rejects_bad_op() -> None:
    with pytest.raises(ValueError, match="op"):
        KillBar("ic", "≈", 0.0)


def test_spec_killed_by_and_live() -> None:
    spec = _spec()
    assert spec.killed_by({"ic": -0.2})  # tripped
    assert not spec.is_live({"ic": -0.2})
    assert spec.is_live({"ic": 0.2})


def test_registration_is_immutable(tmp_path: Path) -> None:
    spec = _spec()
    path = register(spec, tmp_path)
    assert path.exists()
    with pytest.raises(FileExistsError):
        register(spec, tmp_path)  # cannot silently rewrite a pre-registration
    register(spec, tmp_path, overwrite=True)  # explicit amend allowed


def test_spec_roundtrip(tmp_path: Path) -> None:
    spec = _spec()
    path = register(spec, tmp_path)
    loaded = load_spec(path)
    assert loaded == spec


def test_shipped_manifest_loads() -> None:
    specs = {s.name: s for s in load_manifests(_CONFIGS)}
    assert "atm_vol_zscore" in specs
    spec = specs["atm_vol_zscore"]
    assert spec.family == "vol_risk_premium"
    assert any(kb.metric == "ic" for kb in spec.kill_bars)
