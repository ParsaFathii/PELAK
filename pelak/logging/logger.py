"""Logging subsystem.

Rules:
* one configured logger per name, shared process-wide;
* never log secrets, tokens, or user file contents — only paths and metadata;
* optional file sink and rich console formatting when available.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOGGER_CACHE: dict[str, logging.Logger] = {}

_CONFIGURED = False


def configure_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    rich_console: bool = True,
) -> None:
    """Configure the root `pelak` logger. Safe to call repeatedly."""
    global _CONFIGURED
    root = logging.getLogger("pelak")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    if rich_console:
        try:
            from rich.logging import RichHandler

            console_handler = RichHandler(rich_tracebacks=True, show_path=False, markup=False)
            console_handler.setFormatter(logging.Formatter(fmt="%(message)s", datefmt="[%X]"))
            root.addHandler(console_handler)
        except ImportError:  # pragma: no cover - rich is a core dep
            _add_stream_handler(root, formatter)
    else:
        _add_stream_handler(root, formatter)

    if log_file is not None:
        target = Path(log_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    root.propagate = False
    _CONFIGURED = True


def _add_stream_handler(logger: logging.Logger, formatter: logging.Formatter) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def get_logger(name: str = "pelak") -> logging.Logger:
    """Return a namespaced logger, configuring defaults on first use."""
    if not name.startswith("pelak"):
        name = f"pelak.{name}"
    if name not in _LOGGER_CACHE:
        if not _CONFIGURED:
            configure_logging()
        _LOGGER_CACHE[name] = logging.getLogger(name)
    return _LOGGER_CACHE[name]
