"""End-to-end config loading: local + prod load, env-resolution, fail-loud."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from fxsys.core.config import load_config

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_local_config_loads() -> None:
    cfg = load_config(_CONFIGS, env="local")
    assert cfg.marketdata.provider == "mock"
    assert "EURUSD" in cfg.marketdata.pairs
    assert "USDMXN" in cfg.marketdata.pairs  # EM is first-class now


def test_prod_config_loads() -> None:
    # The original repo crashed here (string port, ${VAR} unresolved). It must
    # now load cleanly and resolve connectivity from the environment.
    cfg = load_config(_CONFIGS, env="prod")
    assert cfg.app.env == "prod"
    assert isinstance(cfg.bloomberg.port, int)


def test_env_var_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLOOMBERG_HOST", "bbg.example.com")
    monkeypatch.setenv("BLOOMBERG_PORT", "9999")
    cfg = load_config(_CONFIGS, env="prod")
    assert cfg.bloomberg.host == "bbg.example.com"
    assert cfg.bloomberg.port == 9999


def test_env_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BLOOMBERG_PORT", raising=False)
    cfg = load_config(_CONFIGS, env="prod")
    assert cfg.bloomberg.port == 8194  # ${BLOOMBERG_PORT:-8194}


def test_unknown_key_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / "env").mkdir()
    (tmp_path / "base.yaml").write_text("app:\n  env: local\n  typo_key: 1\n")
    with pytest.raises(ValidationError):
        load_config(tmp_path, env="local")


def test_unresolved_env_var_raises(tmp_path: Path) -> None:
    (tmp_path / "env").mkdir()
    (tmp_path / "base.yaml").write_text("storage:\n  root: ${DEFINITELY_UNSET_VAR_XYZ}\n")
    with pytest.raises(ValueError, match="undefined environment variable"):
        load_config(tmp_path, env="local")
