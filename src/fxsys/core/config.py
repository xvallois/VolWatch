"""Configuration loading.

YAML is loaded **once** into an immutable, strictly-validated ``Config`` object.
``configs/base.yaml`` provides defaults; ``configs/env/<APP_ENV>.yaml`` overlays
them (deep-merged). ``APP_ENV`` defaults to ``local``.

Two deliberate properties:

* **Environment-aware, secret-free** — string values may reference environment
  variables via ``${VAR}`` or ``${VAR:-default}``, resolved before validation,
  so hosts/ports/paths come from the environment and never the repo.
* **Fail loud** — every model forbids unknown keys (``extra="forbid"``), so a
  mistyped or misplaced config key raises instead of being silently ignored.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fxsys.core.durations import parse_duration as _parse_duration

# ${VAR} or ${VAR:-default}
_ENV_RE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}")

_STRICT = ConfigDict(frozen=True, extra="forbid")


def _resolve_env_in_str(value: str) -> str:
    def repl(m: re.Match[str]) -> str:
        name = m.group("name")
        default = m.group("default")
        env_val = os.environ.get(name)
        if env_val is not None:
            return env_val
        if default is not None:
            return default
        raise ValueError(
            f"config references undefined environment variable ${{{name}}} "
            f"(and no ${{{name}:-default}} fallback was given)"
        )
    return _ENV_RE.sub(repl, value)


def _resolve_env(obj: Any) -> Any:
    """Recursively resolve ``${VAR}`` references in all string leaves."""
    if isinstance(obj, str):
        return _resolve_env_in_str(obj)
    if isinstance(obj, dict):
        return {k: _resolve_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_env(v) for v in obj]
    return obj


class AppConfig(BaseModel):
    model_config = _STRICT
    name: str = "fxsys"
    env: str = "local"
    timezone: str = "UTC"


class StorageConfig(BaseModel):
    model_config = _STRICT
    root: str = "./data/lake"
    compression: str = "snappy"

    @field_validator("root")
    @classmethod
    def _validate_root(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("storage.root must not be empty")
        return value


class LoggingConfig(BaseModel):
    model_config = _STRICT
    config_file: str = "./logging.yaml"


class MockConfig(BaseModel):
    model_config = _STRICT
    seed: int = 20240101


class MarketDataConfig(BaseModel):
    model_config = _STRICT
    provider: str = "mock"
    mock: MockConfig = Field(default_factory=MockConfig)
    # The instrument universe is data-driven: pairs/tenors/deltas are plain
    # strings/ints validated into value objects by fxsys.core.universe.
    tenors: list[str] = Field(default_factory=list)
    deltas: list[int] = Field(default_factory=lambda: [10, 25])
    pairs: list[str] = Field(default_factory=list)


class BloombergConfig(BaseModel):
    model_config = _STRICT
    host: str = "127.0.0.1"
    port: int = 8194
    ticker_map: dict[str, Any] = Field(default_factory=dict)


class SessionConfig(BaseModel):
    """Defaults + guardrails for the live (no-daemon) monitoring sessions."""

    model_config = _STRICT
    default_interval: str = "15m"
    default_duration: str = "2h"
    max_duration: str = "24h"
    max_ticks: int = 256
    alert_score_threshold: float = 2.0

    @field_validator("max_ticks")
    @classmethod
    def _validate_max_ticks(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("session.max_ticks must be > 0")
        return value

    @field_validator("default_interval", "default_duration", "max_duration")
    @classmethod
    def _validate_duration(cls, value: str) -> str:
        _parse_duration(value)  # raises on garbage / non-positive
        return value


class SignalsConfig(BaseModel):
    """Research signal framework defaults (see fxsys.signals)."""

    model_config = _STRICT
    # Where pre-registered signal manifests live (kill-bars, registration dates).
    manifest_dir: str = "./configs/signals"
    # Minimum trailing observations before a standardised signal is emitted.
    min_history: int = 20
    # Forward horizon (in observation steps) used by PIT signal evaluation.
    forward_horizon: int = 5


class BacktestConfig(BaseModel):
    """Minimal walk-forward backtest defaults (see fxsys.backtest)."""

    model_config = _STRICT
    # Transaction cost charged per unit of position turnover, in vol points
    # (e.g. 0.0005 == 5 vol-bp on the traded vol per unit of position change).
    cost_per_turn: float = 0.0005
    # Absolute cap on the mapped position (|position| <= max_position).
    max_position: float = 1.0


class Config(BaseModel):
    model_config = _STRICT
    app: AppConfig = Field(default_factory=AppConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    marketdata: MarketDataConfig = Field(default_factory=MarketDataConfig)
    bloomberg: BloombergConfig = Field(default_factory=BloombergConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in overlay.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(
    config_dir: str | Path = "configs",
    env: str | None = None,
) -> Config:
    """Load, env-resolve and deep-merge base + environment config into ``Config``.

    Raises ``pydantic.ValidationError`` on unknown/mistyped keys and ``ValueError``
    on unresolved ``${VAR}`` references — config problems fail at startup, loudly.
    """
    env = env or os.environ.get("APP_ENV", "local")
    config_dir = Path(config_dir)
    base = _read_yaml(config_dir / "base.yaml")
    overlay = _read_yaml(config_dir / "env" / f"{env}.yaml")
    merged = _deep_merge(base, overlay)
    merged = _resolve_env(merged)
    return Config.model_validate(merged)
