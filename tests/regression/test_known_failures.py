"""Regression tests for known failure cases (spec §33, §77).

Each test documents a failure mode that once produced wrong behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from pelak import PelakEngine
from pelak.domain.models import BBox
from pelak.ocr.template_engine import TemplateEngine
from pelak.parsing import IranianPlateParser


@pytest.fixture(scope="module")
def parser() -> IranianPlateParser:
    return IranianPlateParser()


class TestParserRegressions:
    def test_garbage_never_crashes(self, parser: IranianPlateParser) -> None:
        """REG-0001: arbitrary OCR noise must not raise."""
        for noise in ["!!؟..", "12", "۱۲۳۴۵۶۷۸۹", "\x00\x01", "بببببب", "999999999"]:
            outcome = parser.parse_text(noise)
            assert outcome.validation.value in {"valid", "invalid", "uncertain"}

    def test_persian_arabic_digit_mix(self, parser: IranianPlateParser) -> None:
        """REG-0002: mixed digit systems normalise before parsing."""
        outcome = parser.parse_text("۲۲ب3۸4۱۱")
        assert outcome.canonical == "22ب384-11"

    def test_diplomatic_latin_letters(self, parser: IranianPlateParser) -> None:
        """REG-0003: D/S survive normalisation (diplomatic plates)."""
        outcome = parser.parse_text("12D34556")
        assert outcome.components.letter == "D"
        assert outcome.plate_type.value == "diplomatic"

    def test_two_digit_group_cannot_be_three(self, parser: IranianPlateParser) -> None:
        """REG-0004: 3-digit first group must not parse as 2-digit."""
        outcome = parser.parse_text("222ب38411")
        assert outcome.validation.value != "valid"


class TestGeometryRegressions:
    def test_corner_ordering_after_rotation(self) -> None:
        """REG-0005: shuffled corner input must order correctly (this bug once
        produced twisted quads and rejected every warp)."""
        from pelak.preprocessing.perspective import order_corners

        pts = np.array([[639, 432], [10, 284], [639, 284], [10, 432]], dtype=np.float32)
        ordered = order_corners(pts)
        assert tuple(ordered[0]) == (10, 284)  # TL
        assert tuple(ordered[1]) == (639, 284)  # TR
        assert tuple(ordered[2]) == (639, 432)  # BR
        assert tuple(ordered[3]) == (10, 432)  # BL


class TestOCERegressions:
    def test_blank_crop_returns_empty(self) -> None:
        """REG-0006: uniform crops must return empty readings, not garbage."""
        from pelak.config.schemas import OCRConfig

        engine = TemplateEngine(OCRConfig())
        blank = np.full((96, 451), 200, dtype=np.uint8)
        result = engine.read(blank)
        assert result.raw_text == ""
        assert result.confidence == 0.0

    def test_invalid_confidence_detection(self) -> None:
        """REG-0007: Detection confidence must be bounded."""
        from pelak.domain.models import Detection

        with pytest.raises(ValueError, match="confidence"):
            Detection(bbox=BBox(0, 0, 5, 5), confidence=7)


class TestEngineRegressions:
    def test_corrupt_like_input_no_crash(self, engine: PelakEngine) -> None:
        """REG-0008: random noise frames must not crash the pipeline."""
        rng = np.random.default_rng(3)
        for _ in range(3):
            frame = rng.integers(0, 256, (180, 240, 3), dtype=np.uint8)
            engine.predict_array(np.ascontiguousarray(frame), source="noise")

    def test_oversized_input_downscaled(self, engine: PelakEngine) -> None:
        """REG-0009: very large inputs are handled without memory blowup."""
        huge = np.full((2000, 2600, 3), 120, dtype=np.uint8)
        result = engine.predict_array(huge, source="huge")
        assert result.results == []
