"""Single-image inference pipeline: the canonical stage order.

    detect -> crop -> rectify -> quality -> preprocess -> OCR
           -> normalise -> parse -> validate -> aggregate confidence

The class is deliberately dumb about *where* components come from (they are
injected) — orchestration and construction are separate concerns, which is
what keeps the engine testable end to end.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol

from pelak.domain.models import (
    Detection,
    FrameResult,
    InferenceMetadata,
    PlateResult,
)
from pelak.parsing.iranian_plate import IranianPlateParser, ParseOutcome
from pelak.recognition.confidence import aggregate
from pelak.recognition.quality import assess_quality

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

    Array = np.ndarray

from pelak.config.schemas import PreprocessingConfig
from pelak.domain.models import OCRResult
from pelak.preprocessing.perspective import crop_bbox, rectify, rotation_angle_deg
from pelak.preprocessing.pipeline import process_plate_crop


class _DetectorLike(Protocol):
    def detect(self, image: Array) -> list[Detection]: ...


class _OCRLike(Protocol):
    def read(self, plate_image: Array) -> OCRResult: ...


class ImagePipeline:
    """Runs the full recognition stack over one frame."""

    def __init__(
        self,
        detector: _DetectorLike,
        ocr: _OCRLike,
        parser: IranianPlateParser,
        *,
        detector_name: str,
        ocr_name: str,
        device: str,
        engine_version: str,
        rectify_plates: bool = True,
        preprocessing_config: PreprocessingConfig | None = None,
        min_plate_height_px: int = 24,
    ) -> None:
        self._detector = detector
        self._ocr = ocr
        self._parser = parser
        self._detector_name = detector_name
        self._ocr_name = ocr_name
        self._device = device
        self._engine_version = engine_version
        self._rectify = rectify_plates
        self._preprocessing = preprocessing_config
        self._min_plate_height_px = min_plate_height_px

    # ------------------------------------------------------------------

    def process(
        self,
        image: Array,
        source: str = "",
        extra_observations: dict[int, list[tuple[str, float]]] | None = None,
        detections_override: list[Detection] | None = None,
    ) -> FrameResult:
        """Recognise every plate in one frame.

        Args:
            image: BGR frame.
            source: Label for provenance (path, camera id...).
            extra_observations: Optional per-detection-index temporal
                readings ``(text, confidence)`` from the tracker, used to
                boost the final confidence via temporal agreement.
            detections_override: Skip detection (video re-detection skip)
                by supplying tracked boxes directly.

        Returns:
            FrameResult with all plates found, plus timing.
        """
        t_start = time.perf_counter()

        if detections_override is not None:
            detections = detections_override
            detection_ms = 0.0
        else:
            t0 = time.perf_counter()
            detections = self._detector.detect(image)
            detection_ms = (time.perf_counter() - t0) * 1000.0

        results: list[PlateResult] = []
        ocr_ms_total = 0.0
        parse_ms_total = 0.0

        for index, detection in enumerate(detections):
            ocr_ms, parse_ms, plate = self._process_one(image, detection)
            ocr_ms_total += ocr_ms
            parse_ms_total += parse_ms

            if extra_observations and index in extra_observations:
                plate = self._apply_temporal(plate, extra_observations[index])
            results.append(plate)

        total_ms = (time.perf_counter() - t_start) * 1000.0

        # Rank: grammar-valid readings first, then by confidence — a
        # complete valid plate outranks structureless false positives.
        validation_rank = {"valid": 0, "uncertain": 1, "invalid": 2}
        results.sort(
            key=lambda r: (validation_rank.get(r.validation.value, 3), -r.confidence.final)
        )

        return FrameResult(
            source=source,
            metadata=InferenceMetadata(
                engine_version=self._engine_version,
                detector=self._detector_name,
                ocr_backend=self._ocr_name,
                device=self._device,
                image_size=(int(image.shape[1]), int(image.shape[0])),
            ),
            results=results,
            timing_ms={
                "detection_ms": round(detection_ms, 3),
                "ocr_ms": round(ocr_ms_total, 3),
                "parsing_ms": round(parse_ms_total, 3),
                "total_ms": round(total_ms, 3),
            },
        )

    # ------------------------------------------------------------------

    def _process_one(self, image: Array, detection: Detection) -> tuple[float, float, PlateResult]:
        # --- crop & rectify -------------------------------------------------
        angle = 0.0
        if detection.geometry is not None:
            angle = detection.geometry.angle_degrees

        if self._rectify and detection.geometry is not None and detection.geometry.quad is not None:
            crop = rectify(image, detection.geometry.quad)
        else:
            crop = crop_bbox(image, detection.bbox)
            if detection.geometry is not None and detection.geometry.quad is not None:
                angle = rotation_angle_deg(detection.geometry.quad)

        # --- quality ---------------------------------------------------------
        quality = assess_quality(crop, angle_degrees=angle, min_height_px=self._min_plate_height_px)

        # --- preprocess + OCR -------------------------------------------------
        t_ocr = time.perf_counter()
        prepared = process_plate_crop(crop, self._preprocessing) if self._preprocessing else crop
        ocr_result = self._ocr.read(prepared)
        ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

        # --- parse ------------------------------------------------------------
        t_parse = time.perf_counter()
        outcome = self._parse_ocr(ocr_result)
        parse_ms = (time.perf_counter() - t_parse) * 1000.0

        # --- confidence ---------------------------------------------------------
        temporal = None  # image mode has no temporal evidence
        breakdown = aggregate(
            detection=detection.confidence,
            ocr=ocr_result.confidence,
            parsing=outcome.parser_confidence,
            quality=quality.overall,
            temporal=temporal,
        )

        plate = PlateResult(
            plate=outcome.components,
            type=outcome.plate_type,
            type_inferred=outcome.type_inferred,
            validation=outcome.validation,
            confidence=breakdown,
            quality=quality,
            geometry={
                "bbox": detection.bbox.to_list(),
                "angle_degrees": round(angle, 2),
                "aspect_ratio": round(detection.bbox.aspect_ratio, 3),
            },
            ocr={
                "backend": ocr_result.backend,
                "raw_text": ocr_result.raw_text,
                "characters": [
                    {
                        "char": c.char,
                        "confidence": c.confidence,
                        "zone": c.zone,
                        "x_center": c.x_center,
                    }
                    for c in ocr_result.characters
                ],
            },
            timing_ms={"ocr_ms": round(ocr_ms, 3), "parsing_ms": round(parse_ms, 3)},
        )
        return ocr_ms, parse_ms, plate

    def _parse_ocr(self, ocr_result: OCRResult) -> ParseOutcome:
        """Parse + classify + validate (the parser runs the full cycle)."""
        if ocr_result.characters:
            return self._parser.parse_characters(list(ocr_result.characters))
        return self._parser.parse_text(ocr_result.normalized_text or ocr_result.raw_text)

    @staticmethod
    def _apply_temporal(plate: PlateResult, observations: list[tuple[str, float]]) -> PlateResult:
        """Re-aggregate confidence including temporal agreement."""
        from collections import Counter

        if not observations:
            return plate
        scores: Counter[str] = Counter()
        total = 0.0
        for text, confidence in observations:
            scores[text] += confidence
            total += confidence
        _winner, weight = scores.most_common(1)[0]
        agreement = weight / total if total > 0 else 0.0

        breakdown = aggregate(
            detection=plate.confidence.detection,
            ocr=plate.confidence.ocr,
            parsing=plate.confidence.parsing,
            quality_factor=plate.confidence.quality_factor,
            temporal=agreement,
        )
        plate.confidence = breakdown
        return plate
