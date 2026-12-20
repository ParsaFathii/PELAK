"""Configuration schemas (typed, pydantic v2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pelak.domain.enums import DetectorKind, OCRBackendKind, PerformanceMode


class BaseConfig(BaseModel):
    """Shared behaviour for all config models."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


class DetectorConfig(BaseConfig):
    """Plate detector settings.

    Backend-agnostic keys are honoured by every detector; YOLO-specific ones
    are ignored by the classical backend.
    """

    backend: DetectorKind = DetectorKind.CLASSICAL
    weights_path: str | None = Field(default=None, description="Local model weights file.")
    weights_sha256: str | None = Field(
        default=None, description="Optional integrity checksum for the weights file."
    )
    confidence_threshold: float = Field(default=0.30, ge=0, le=1)
    iou_threshold: float = Field(default=0.45, ge=0, le=1)
    image_size: int = Field(default=960, ge=160, description="Inference input size (px).")
    max_detections: int = Field(default=16, ge=1)
    device: str = Field(default="auto")
    half_precision: bool = Field(default=False, description="FP16 inference (GPU only).")

    # Classical backend tuning (documented in docs/architecture.md)
    min_plate_height_px: int = Field(default=18, ge=4)
    aspect_ratio_range: tuple[float, float] = Field(default=(2.2, 6.5))


class PreprocessingConfig(BaseConfig):
    """Plate-crop preprocessing stages.

    Each stage can be switched individually; stages are applied in the order
    defined by `pelak.preprocessing.pipeline.STAGE_ORDER`.
    """

    grayscale: bool = True
    # NOTE: illumination correction divides by a morphological background
    # estimate which flattens glyph strokes — measured to hurt template
    # OCR, so it ships OFF by default (see docs/architecture.md).
    illumination_correction: bool = False
    denoise: bool = False
    sharpen: bool = False
    resize_height_px: int = Field(default=96, ge=32, le=512)
    perspective_correction: bool = True
    max_geometry_angle_deg: float = Field(default=45.0, ge=5, le=85)


class OCRConfig(BaseConfig):
    """OCR backend selection and thresholds."""

    backend: OCRBackendKind = OCRBackendKind.TEMPLATE
    character_confidence_floor: float = Field(
        default=0.35, ge=0, le=1, description="Chars below this are dropped/marked uncertain."
    )
    min_characters: int = Field(default=4, ge=1)
    max_characters: int = Field(default=12, ge=1)
    tesseract_config: str = Field(default="--psm 7", description="Tesseract page-segmentation.")


class TrackingConfig(BaseConfig):
    """Video tracking / temporal aggregation settings."""

    enabled: bool = True
    iou_match_threshold: float = Field(default=0.30, ge=0, le=1)
    max_lost_frames: int = Field(default=15, ge=1)
    min_observations: int = Field(default=2, ge=1, description="Frames needed to confirm a track.")
    keep_history: bool = Field(default=False, description="Retain per-frame observations.")
    vote: Literal["per-frame", "track"] = Field(
        default="track",
        description=(
            "Temporal vote over a track's reads: position-wise weighted "
            "majority (track, default) or the best single frame read (per-frame)."
        ),
    )


class VideoConfig(BaseConfig):
    """Video/stream processing knobs."""

    sample_stride: int = Field(default=2, ge=1, description="Process every Nth frame.")
    redetect_interval: int = Field(
        default=8, ge=1, description="Force full re-detection after N tracked frames."
    )
    max_frames: int = Field(default=0, ge=0, description="0 = no limit.")
    output_annotated: bool = Field(default=False)
    max_side_px: int = Field(default=1280, ge=320, description="Downscale frames above this.")


class LoggingConfig(BaseConfig):
    """Logging subsystem settings."""

    level: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    file_path: str | None = Field(default=None)
    rich_console: bool = Field(default=True)


class PerformanceModeConfig(BaseConfig):
    """Preset applied on top of explicit settings (explicit wins)."""

    mode: PerformanceMode = PerformanceMode.BALANCED


class PelakSettings(BaseConfig):
    """Root configuration object for the whole engine."""

    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    performance: PerformanceModeConfig = Field(default_factory=PerformanceModeConfig)
    schema_version: str = "1.0"
