"""Domain enums.

These enumerations are the vocabulary of the whole system. Values are chosen
to be stable serialization keys (JSON/CSV) and must not be renamed without a
schema-version bump.
"""

from __future__ import annotations

from enum import Enum


class StrEnum(str, Enum):
    """A str-backed enum that serialises to its plain value."""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return str(self.value)


class PlateType(StrEnum):
    """Iranian plate categories.

    Classification is only *claimed* when the recognition path for a category
    actually exists; unknown or ambiguous plates stay UNKNOWN.
    """

    PRIVATE = "private"
    TAXI = "taxi"
    PUBLIC = "public"
    GOVERNMENT = "government"
    DIPLOMATIC = "diplomatic"
    POLICE = "police"
    MILITARY = "military"
    AGRICULTURAL = "agricultural"
    TEMPORARY = "temporary"
    DISABLED = "disabled"
    MOTORCYCLE = "motorcycle"
    UNKNOWN = "unknown"


class ValidationState(StrEnum):
    """Outcome of validating an OCR result against the Iranian plate grammar."""

    VALID = "valid"
    INVALID = "invalid"
    UNCERTAIN = "uncertain"


class DetectorKind(StrEnum):
    """Available detector backends."""

    CLASSICAL = "classical"
    YOLO = "yolo"


class OCRBackendKind(StrEnum):
    """Available OCR backends."""

    TEMPLATE = "template"
    TESSERACT = "tesseract"


class PerformanceMode(StrEnum):
    """Performance/quality presets that tune several knobs at once."""

    QUALITY = "quality"
    BALANCED = "balanced"
    SPEED = "speed"


class DeviceKind(StrEnum):
    """Inference device selection."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
