"""Tesseract OCR adapter (optional dependency).

Generic OCR is a *fallback* backend for Iranian plates: Tesseract has no
native understanding of the plate grammar and needs `fas` (Persian)
language data installed. It is useful as a second opinion and for debugging.

The adapter maps Tesseract's word confidences onto the same OCRResult
contract as the template engine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pelak.config.schemas import OCRConfig
from pelak.domain.enums import OCRBackendKind
from pelak.domain.models import OCRCharacter, OCRResult
from pelak.exceptions import OCRBackendError
from pelak.normalization import normalize_letter, normalize_plate_text

if TYPE_CHECKING:  # pragma: no cover
    Array = np.ndarray


class TesseractEngine:
    """Adapter over `pytesseract` for plate reading."""

    kind = OCRBackendKind.TESSERACT

    def __init__(self, config: OCRConfig) -> None:
        try:
            import pytesseract  # noqa: F401 - import probe
        except ImportError as exc:
            msg = "pytesseract is not installed."
            raise OCRBackendError(
                msg,
                hint=(
                    "Install the optional extra (`pip install 'pelak[ocr-tesseract]'`) "
                    "plus the Tesseract binary with Persian (`fas`) language data."
                ),
            ) from exc
        self._config = config

    def read(self, plate_image: Array) -> OCRResult:
        import pytesseract
        from PIL import Image

        data = pytesseract.image_to_data(
            Image.fromarray(plate_image),
            config=self._config.tesseract_config,
            output_type=pytesseract.Output.DICT,
        )

        characters: list[OCRCharacter] = []
        raw_parts: list[str] = []
        for text, conf in zip(data["text"], data["conf"], strict=False):
            if not text or not str(text).strip():
                continue
            try:
                confidence = float(conf) / 100.0
            except (TypeError, ValueError):
                confidence = 0.0
            if confidence <= 0:
                continue
            clean = normalize_plate_text(str(text))
            if not clean:
                continue
            raw_parts.append(str(text))
            for ch in clean:
                characters.append(
                    OCRCharacter(
                        char=normalize_letter(ch),
                        confidence=round(confidence, 4),
                        zone="main",
                    )
                )

        raw = "".join(raw_parts)
        overall = (
            round(sum(c.confidence for c in characters) / len(characters), 4) if characters else 0.0
        )
        return OCRResult(
            raw_text=raw,
            normalized_text=normalize_plate_text(raw),
            characters=characters,
            confidence=overall,
            backend=self.kind.value,
        )
