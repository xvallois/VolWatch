"""Logging bootstrap.

Loads ``logging.yaml`` once, ensures the log directory exists, and exposes a
helper to attach contextual fields (pair, tenor, ts) to module loggers.
"""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Any

import yaml

_CONFIGURED = False


class ContextDefaultsFilter(logging.Filter):
    """Guarantees ``pair``/``tenor``/``ts`` attributes exist on every record so
    the contextual formatter never raises ``KeyError`` for unstructured logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        for field in ("pair", "tenor", "ts"):
            if not hasattr(record, field):
                setattr(record, field, "-")
        return True


def setup_logging(config_file: str | Path = "logging.yaml") -> None:
    """Configure logging from YAML. Idempotent across repeated calls."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    path = Path(config_file)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        # Ensure file-handler directories exist before handlers are built.
        for handler in cfg.get("handlers", {}).values():
            filename = handler.get("filename")
            if filename:
                Path(filename).parent.mkdir(parents=True, exist_ok=True)
        logging.config.dictConfig(cfg)
    else:
        logging.basicConfig(level=logging.INFO)
    _CONFIGURED = True


def get_logger(name: str, **context: Any) -> logging.LoggerAdapter:
    """Return a ``LoggerAdapter`` pre-bound with contextual fields.

    Example::

        log = get_logger(__name__, pair="EURUSD", tenor="1M")
        log.info("built smile")
    """
    base = logging.getLogger(name)
    defaults = {"pair": "-", "tenor": "-", "ts": "-"}
    defaults.update({k: v for k, v in context.items() if v is not None})
    return logging.LoggerAdapter(base, defaults)
