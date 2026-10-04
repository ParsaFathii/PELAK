"""Domain model tests: geometry, serialisation, confidence, quality."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pelak.domain.enums import PlateType, ValidationState
from pelak.domain.models import (
    BBox,
    ConfidenceBreakdown,
    Detection,
    FrameResult,
    ImageQuality,
    InferenceMetadata,
    Quadrilateral,
)
from pelak.parsing.schema import PlateComponents
from pelak.recognition.confidence import aggregate
from pelak.recognition.quality import assess_quality


class TestBBox:
    def test_geometry(self) -> None:
        box = BBox(10, 20, 110, 60)
        assert box.width == 100
        assert box.height == 40
        assert box.aspect_ratio == 2.5

    def test_iou_identical(self) -> None:
        box = BBox(0, 0, 10, 10)
        assert box.iou(BBox(0, 0, 10, 10)) == 1.0

    def test_iou_disjoint(self) -> None:
        assert BBox(0, 0, 10, 10).iou(BBox(20, 20, 30, 30)) == 0.0

    def test_iou_partial(self) -> None:
        box = BBox(0, 0, 10, 10)
        assert 0.25 < box.iou(BBox(5, 0, 15, 10)) < 0.5


class TestQuadrilateral:
    def test_requires_four_points(self) -> None:
        with pytest.raises(ValueError, match="4 points"):
            Quadrilateral(points=((0, 0), (1, 1), (2, 2)))

    def test_to_bbox(self) -> None:
        quad = Quadrilateral(points=((5, 5), (15, 5), (15, 20), (5, 20)))
        bbox = quad.to_bbox()
        assert (bbox.x1, bbox.y1, bbox.x2, bbox.y2) == (5, 5, 15, 20)


class TestDetectionContract:
    def test_confidence_bounds(self) -> None:
        with pytest.raises(ValueError, match="confidence"):
            Detection(bbox=BBox(0, 0, 5, 5), confidence=1.5)


class TestSerialisation:
    def _frame(self) -> FrameResult:
        quality = ImageQuality(
            sharpness=0.5,
            brightness=0.55,
            contrast=0.6,
            resolution_ok=True,
            min_plate_height_px=40,
            angle_degrees=2.0,
            clipping_ratio=0.01,
        )
        confidence = ConfidenceBreakdown(
            detection=0.8,
            ocr=0.7,
            parsing=1.0,
            quality_factor=0.9,
            final=0.75,
        )
        from pelak.domain.models import PlateResult

        plate = PlateResult(
            plate=PlateComponents(
                two_digit="22", letter="ب", three_digit="384", province_code="11"
            ),
            type=PlateType.PRIVATE,
            validation=ValidationState.VALID,
            confidence=confidence,
            quality=quality,
            geometry={"bbox": [1, 2, 3, 4]},
        )
        return FrameResult(
            source="test.jpg",
            metadata=InferenceMetadata(
                engine_version="0.1.0",
                detector="classical",
                ocr_backend="template",
                device="cpu",
            ),
            results=[plate],
        )

    def test_json_round_trip_preserves_persian(self) -> None:
        frame = self._frame()
        payload = json.loads(json.dumps(frame.model_dump(mode="json"), ensure_ascii=False))
        assert payload["results"][0]["plate"]["letter"] == "ب"

    def test_persian_display(self) -> None:
        components = PlateComponents(
            two_digit="22", letter="ب", three_digit="384", province_code="11"
        )
        assert components.to_persian() == "۲۲ب۳۸۴-۱۱"
        assert components.canonical() == "22ب384-11"


class TestConfidenceAggregation:
    def test_perfect_components(self) -> None:
        breakdown = aggregate(detection=1.0, ocr=1.0, parsing=1.0, quality=1.0)
        assert breakdown.final == 1.0

    def test_zero_everything(self) -> None:
        breakdown = aggregate(detection=0, ocr=0, parsing=0)
        assert breakdown.final == 0.0

    def test_quality_only_caps_not_inflates(self) -> None:
        good = aggregate(1, 1, 1, quality=1.0)
        bad = aggregate(1, 1, 1, quality=0.0)
        assert good.final > bad.final >= 0.75 * 1.0

    def test_temporal_boost_bounded(self) -> None:
        no_temporal = aggregate(0.5, 0.5, 0.5)
        temporal = aggregate(0.5, 0.5, 0.5, temporal=1.0)
        assert temporal.final > no_temporal.final
        assert temporal.final <= 1.0

    def test_inputs_are_clamped(self) -> None:
        breakdown = aggregate(detection=2.0, ocr=-1, parsing=99)
        assert 0.0 <= breakdown.final <= 1.0


class TestQualityAssessment:
    def _image(self, sharpness: float, brightness: float) -> np.ndarray:
        rng = np.random.default_rng(0)
        base = np.full((64, 128), brightness, dtype=np.uint8)
        if sharpness:
            base[16:48, 20:100] = max(0, brightness - 90)
            base += rng.normal(0, 8 * sharpness, base.shape).astype(np.uint8) // 2
        return base

    def test_sharp_beats_blurry(self) -> None:
        sharp = assess_quality(self._image(sharpness=0.2, brightness=200))
        blurry = assess_quality(self._image(sharpness=0.0, brightness=200))
        assert sharp.sharpness > blurry.sharpness

    def test_brightness_range(self) -> None:
        dark = assess_quality(np.zeros((32, 64), dtype=np.uint8))
        bright = assess_quality(np.full((32, 64), 255, dtype=np.uint8))
        assert dark.brightness == 0.0
        assert bright.brightness == 1.0

    def test_resolution_flag(self) -> None:
        tiny = assess_quality(np.zeros((10, 40), dtype=np.uint8))
        assert tiny.resolution_ok is False


class TestPersianUnicodeSafety:
    def test_canonical_keys_stable(self) -> None:
        assert PlateType.PRIVATE.value == "private"
        assert ValidationState.UNCERTAIN.value == "uncertain"
