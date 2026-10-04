"""Pelak — Iranian license plate recognition (detection, OCR, parsing, tracking).

Public entry point: :class:`pelak.inference.predictor.PelakEngine`.

The heavy engine import is lazy so that `import pelak` stays cheap for
version/normalisation-only use cases (CLI startup, API health checks).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pelak.version import __version__, get_version

if TYPE_CHECKING:  # pragma: no cover
    from pelak.inference.predictor import PelakEngine

__all__ = ["PelakEngine", "__version__", "get_version"]


def __getattr__(name: str) -> Any:
    if name == "PelakEngine":
        from pelak.inference.predictor import PelakEngine

        return PelakEngine
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
