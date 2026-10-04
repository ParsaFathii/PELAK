"""Detector abstraction (protocol + registry)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pelak.config.schemas import DetectorConfig
from pelak.domain.enums import DetectorKind
from pelak.domain.models import Detection
from pelak.exceptions import ConfigurationError

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

    Array = NDArray  # BGR image


@runtime_checkable
class PlateDetector(Protocol):
    """Interface every detector backend implements.

    Dependency inversion: pipelines depend on this protocol, never on a
    concrete backend.
    """

    kind: DetectorKind

    def detect(self, image: Array) -> list[Detection]:
        """Return plate detections sorted by descending confidence."""
        ...  # pragma: no cover

    def warmup(self) -> None:  # pragma: no cover
        """Optional one-time initialisation (model load, template build)."""


def build_detector(config: DetectorConfig) -> PlateDetector:
    """Factory: create the configured detector backend."""
    if config.backend is DetectorKind.CLASSICAL:
        from pelak.detection.classical import ClassicalDetector

        return ClassicalDetector(config)

    if config.backend is DetectorKind.YOLO:
        from pelak.detection.yolo import YoloDetector

        return YoloDetector(config)

    msg = f"Unknown detector backend: {config.backend}"
    raise ConfigurationError(msg)
