"""Typed error hierarchy for Pelak.

Every failure mode that the library can produce intentionally has its own
exception class so that callers (CLI, API, UI) can map errors to actionable
messages instead of surfacing raw trace traces.
"""

from __future__ import annotations


class PelakError(Exception):
    """Base class for all Pelak errors."""

    default_hint: str = ""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint or self.default_hint


class ConfigurationError(PelakError):
    """Raised when a configuration file or value is invalid."""

    default_hint = "Check the YAML config against configs/default.yaml."


class ModelNotAvailableError(PelakError):
    """Raised when a required model asset is missing or unusable."""

    default_hint = "Run `pelak models list` and `pelak models download <name>`."


class ModelChecksumError(PelakError):
    """Raised when a downloaded model asset does not match its checksum."""

    default_hint = "Delete the cached file and download the model again."


class UnsupportedSourceError(PelakError):
    """Raised for unreadable/unsupported image or video input."""


class CameraAccessError(PelakError):
    """Raised when a webcam or stream source cannot be opened."""


class OCRBackendError(PelakError):
    """Raised when an OCR backend is unavailable or fails."""

    default_hint = "Run `pelak doctor` to inspect available OCR backends."


class ParsingError(PelakError):
    """Raised when the plate parser encounters structurally invalid input."""


class ExportError(PelakError):
    """Raised when exporting results fails (permissions, invalid path...)."""


class SecurityError(PelakError):
    """Raised when an input is rejected on safety grounds (size, type...)."""
