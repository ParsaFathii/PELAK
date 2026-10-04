"""OCR backend abstraction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pelak.config.schemas import OCRConfig
from pelak.domain.enums import OCRBackendKind

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

    Array = NDArray


@runtime_checkable
class OCRBackend(Protocol):
    """Interface every OCR engine implements.

    Input is a rectified plate crop; output is a raw reading with
    per-character confidences and zone tags when available.
    """

    kind: OCRBackendKind

    def read(self, plate_image: Array) -> object:  # OCRResult
        """Read one plate crop."""
        ...  # pragma: no cover


def build_ocr(config: OCRConfig) -> OCRBackend:
    """Factory for the configured OCR backend."""
    if config.backend is OCRBackendKind.TEMPLATE:
        from pelak.ocr.template_engine import TemplateEngine

        return TemplateEngine(config)
    if config.backend is OCRBackendKind.TESSERACT:
        from pelak.ocr.tesseract_engine import TesseractEngine

        return TesseractEngine(config)
    from pelak.exceptions import ConfigurationError

    msg = f"Unknown OCR backend: {config.backend}"
    raise ConfigurationError(msg)
