"""Configuration subsystem: typed settings + YAML loading."""

from pelak.config.schemas import (
    DetectorConfig,
    OCRConfig,
    PelakSettings,
    PreprocessingConfig,
    TrackingConfig,
    VideoConfig,
)
from pelak.config.settings import apply_performance_mode, bundled_configs, load_settings

__all__ = [
    "DetectorConfig",
    "OCRConfig",
    "PelakSettings",
    "PreprocessingConfig",
    "TrackingConfig",
    "VideoConfig",
    "apply_performance_mode",
    "bundled_configs",
    "load_settings",
]
