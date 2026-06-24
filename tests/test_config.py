"""Tests for config model validation guardrails."""

from __future__ import annotations

import pytest

from fxsys.core.config import SessionConfig, StorageConfig


def test_storage_root_must_not_be_empty() -> None:
    with pytest.raises(ValueError, match="storage.root must not be empty"):
        StorageConfig(root="   ")


def test_session_max_ticks_must_be_positive() -> None:
    with pytest.raises(ValueError, match="session.max_ticks must be > 0"):
        SessionConfig(max_ticks=0)


def test_session_max_duration_must_parse_and_be_positive() -> None:
    with pytest.raises(ValueError, match="invalid duration"):
        SessionConfig(max_duration="2x")
    with pytest.raises(ValueError, match="strictly positive"):
        SessionConfig(max_duration="0m")


def test_session_max_duration_accepts_valid_text() -> None:
    cfg = SessionConfig(max_duration="1h30m")
    assert cfg.max_duration == "1h30m"
