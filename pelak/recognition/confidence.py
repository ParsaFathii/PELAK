"""Explainable confidence aggregation.

Final confidence is NOT an arbitrary number — it is a documented weighted
combination of independently measured components:

    base   = 0.20 * detection + 0.45 * ocr + 0.35 * parsing
    final  = clamp(base * quality_factor * temporal_factor)

* ``detection`` — detector score (heuristic or model).
* ``ocr``       — mean per-character match confidence.
* ``parsing``   — structural completeness (see parser).
* ``quality_factor`` — linear in `ImageQuality.overall`, mapped from
  [0,1] onto [0.75,1.0]. Poor crops cap the ceiling, good crops do not
  inflate the score.
* ``temporal_factor`` — for video: agreement of repeated observations,
  mapped from [0,1] onto [0.8,1.05] (consistently re-observed plates may
  recover up to +5% over their single-frame score, capped at 1.0).

Weights were chosen so that OCR dominates (it is the stage that actually
reads the plate), parsing is a strong secondary signal, and detection only
gates. They are constants in code so results are reproducible.
"""

from __future__ import annotations

from pelak.domain.models import ConfidenceBreakdown

WEIGHT_DETECTION = 0.20
WEIGHT_OCR = 0.45
WEIGHT_PARSING = 0.35

QUALITY_FLOOR = 0.75
TEMPORAL_FLOOR = 0.80
TEMPORAL_CEILING = 1.05


def aggregate(
    detection: float,
    ocr: float,
    parsing: float,
    quality: float | None = None,
    temporal: float | None = None,
    *,
    quality_factor: float | None = None,
) -> ConfidenceBreakdown:
    """Combine component confidences into the final score.

    All inputs are clamped to [0, 1]; the result is likewise clamped.
    Pass an explicit ``quality_factor`` to re-aggregate while preserving a
    previously computed quality penalty (used by temporal re-aggregation).
    """
    detection = _clamp(detection)
    ocr = _clamp(ocr)
    parsing = _clamp(parsing)

    base = WEIGHT_DETECTION * detection + WEIGHT_OCR * ocr + WEIGHT_PARSING * parsing

    if quality_factor is None:
        quality_factor = QUALITY_FLOOR
        if quality is not None:
            quality_factor = QUALITY_FLOOR + (1.0 - QUALITY_FLOOR) * _clamp(quality)
    quality_factor = _clamp(quality_factor)

    temporal_factor = 1.0
    if temporal is not None:
        temporal_factor = TEMPORAL_FLOOR + (TEMPORAL_CEILING - TEMPORAL_FLOOR) * _clamp(temporal)

    final = _clamp(base * quality_factor * temporal_factor)

    return ConfidenceBreakdown(
        detection=round(detection, 4),
        ocr=round(ocr, 4),
        parsing=round(parsing, 4),
        quality_factor=round(quality_factor, 4),
        temporal=round(temporal, 4) if temporal is not None else None,
        final=round(final, 4),
    )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
