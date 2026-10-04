"""Typed domain objects shared across the pipeline.

The system deliberately avoids passing raw dictionaries between stages.
Every stage produces/consumes one of these models so that the final result
schema is stable, typed, and serialisable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from pelak.domain.enums import PlateType, ValidationState

if TYPE_CHECKING:  # pragma: no cover
    from pelak.parsing.schema import PlateComponents


def utc_now_iso() -> str:
    """Current UTC time in ISO-8601, second precision."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Geometry primitives
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class BBox:
    """Axis-aligned bounding box in absolute pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def aspect_ratio(self) -> float:
        """Width / height; ``inf`` when degenerate."""
        h = self.height
        return self.width / h if h > 0 else float("inf")

    def iou(self, other: BBox) -> float:
        """Intersection-over-union with another box, in ``[0, 1]``."""
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(slots=True, frozen=True)
class Quadrilateral:
    """Four corner points of a plate, clockwise from top-left."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if len(self.points) != 4:
            msg = f"Quadrilateral needs 4 points, got {len(self.points)}"
            raise ValueError(msg)

    def to_bbox(self) -> BBox:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return BBox(min(xs), min(ys), max(xs), max(ys))


@dataclass(slots=True)
class PlateGeometry:
    """Geometric description of a detected plate."""

    bbox: BBox
    quad: Quadrilateral | None = None
    """Estimated plate corners, when available (better than bbox for warping)."""

    angle_degrees: float = 0.0
    """In-plane rotation estimate in degrees, positive = clockwise."""

    @property
    def width(self) -> float:
        return self.bbox.width

    @property
    def height(self) -> float:
        return self.bbox.height

    @property
    def aspect_ratio(self) -> float:
        return self.bbox.aspect_ratio


# ---------------------------------------------------------------------------
# Detection / OCR value objects
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Detection:
    """One plate detection produced by a detector backend."""

    bbox: BBox
    confidence: float
    geometry: PlateGeometry | None = None
    source: str = "unknown"

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            msg = f"detection confidence out of range: {self.confidence}"
            raise ValueError(msg)


@dataclass(slots=True)
class OCRCharacter:
    """A single recognised character with its own confidence and position."""

    char: str
    confidence: float
    x_center: float = 0.0
    """Normalised horizontal centre (0 = left edge, 1 = right edge)."""

    zone: str = "main"
    """`main` plate body or `province` side panel."""


@dataclass(slots=True)
class OCRResult:
    """Raw output of one OCR backend invocation."""

    raw_text: str
    normalized_text: str
    characters: list[OCRCharacter] = field(default_factory=list)
    confidence: float = 0.0
    backend: str = "unknown"

    @property
    def has_character_confidences(self) -> bool:
        return bool(self.characters)


# ---------------------------------------------------------------------------
# Quality / confidence value objects
# ---------------------------------------------------------------------------


class ImageQuality(BaseModel):
    """Measured plate-crop quality metrics.

    All scores are normalised to ``[0, 1]`` where 1 is best. The exact
    definitions are documented in `docs/architecture/quality.md`.
    """

    model_config = ConfigDict(extra="forbid")

    sharpness: float = Field(ge=0, le=1, description="1/variance-of-Laplacian based")
    brightness: float = Field(ge=0, le=1, description="Mean luminance 0=dark 1=bright")
    contrast: float = Field(ge=0, le=1, description="Normalised std-dev of luminance")
    resolution_ok: bool = Field(description="Crop large enough for OCR")
    min_plate_height_px: int = Field(ge=0)
    angle_degrees: float = Field(ge=-180, le=180)
    clipping_ratio: float = Field(ge=0, le=1, description="Share of clipped pixels")

    @property
    def overall(self) -> float:
        """Simple explainable aggregate (mean of sharpness/brightness-fit/contrast)."""
        brightness_fit = 1.0 - min(abs(self.brightness - 0.55) / 0.55, 1.0)
        return round((self.sharpness + brightness_fit + self.contrast) / 3.0, 4)


class ConfidenceBreakdown(BaseModel):
    """Explainable confidence decomposition.

    Final confidence is a documented weighted combination — see
    `pelak/recognition/confidence.py`.
    """

    model_config = ConfigDict(extra="forbid")

    detection: float = Field(ge=0, le=1)
    ocr: float = Field(ge=0, le=1)
    parsing: float = Field(ge=0, le=1)
    quality_factor: float = Field(default=1.0, ge=0, le=1)
    temporal: float | None = Field(default=None, ge=0, le=1)
    final: float = Field(ge=0, le=1)


# ---------------------------------------------------------------------------
# High-level results
# ---------------------------------------------------------------------------


class PlateResult(BaseModel):
    """Complete structured result for one recognised plate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    plate: PlateComponents
    type: PlateType = PlateType.UNKNOWN
    type_inferred: bool = Field(
        default=False, description="Type guessed from colour/letter hints, not verified."
    )
    validation: ValidationState = ValidationState.UNCERTAIN
    confidence: ConfidenceBreakdown
    quality: ImageQuality | None = None
    geometry: dict[str, Any] = Field(default_factory=dict)
    ocr: dict[str, Any] = Field(default_factory=dict, description="Raw OCR diagnostics.")
    timing_ms: dict[str, float] = Field(default_factory=dict)


class InferenceMetadata(BaseModel):
    """Run-level context attached to results."""

    model_config = ConfigDict(extra="forbid")

    engine_version: str
    detector: str
    ocr_backend: str
    device: str
    image_size: tuple[int, int] = (0, 0)
    created_at: str = Field(default_factory=utc_now_iso)


class FrameResult(BaseModel):
    """All plates recognised in one frame/image."""

    model_config = ConfigDict(extra="forbid")

    source: str = ""
    metadata: InferenceMetadata
    results: list[PlateResult] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)
    error: str | None = None

    @property
    def plates(self) -> list[PlateResult]:
        return self.results


class TrackObservation(BaseModel):
    """A single OCR observation of a tracked plate in one frame."""

    model_config = ConfigDict(extra="forbid")

    frame_index: int
    normalized_text: str
    confidence: float
    valid: bool


class TrackedPlate(BaseModel):
    """Temporal aggregation of a plate observed across video frames."""

    model_config = ConfigDict(extra="forbid")

    track_id: int
    first_frame: int
    last_frame: int
    observation_count: int = 1
    best_result: PlateResult | None = None
    final_text: str = ""
    temporal_confidence: float = 0.0
    observations: list[TrackObservation] = Field(default_factory=list)


class VideoResult(BaseModel):
    """Aggregated outcome of processing a video (or stream segment)."""

    model_config = ConfigDict(extra="forbid")

    source: str = ""
    metadata: InferenceMetadata
    frames_total: int = 0
    frames_processed: int = 0
    frames_with_detections: int = 0
    tracks: list[TrackedPlate] = Field(default_factory=list)
    timeline: list[FrameResult] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)

    @property
    def fps_achieved(self) -> float:
        if self.timing_ms.get("total_ms", 0) > 0 and self.frames_processed > 0:
            return self.frames_processed / (self.timing_ms["total_ms"] / 1000.0)
        return 0.0


# ---------------------------------------------------------------------------
# Numpy-adjacent value objects (not pydantic — kept as dataclasses)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PlateCrop:
    """A cropped, rectified plate image ready for OCR."""

    image: np.ndarray
    detection: Detection
    rectified: bool = False
    """Whether perspective correction was applied."""


def _rebuild_plate_result() -> None:
    """Resolve the `PlateComponents` forward reference.

    Imported locally to keep the domain layer free of a hard top-level
    dependency on the parsing subsystem.
    """
    from pelak.parsing.schema import PlateComponents

    PlateResult.model_rebuild(_types_namespace={"PlateComponents": PlateComponents})


_rebuild_plate_result()
