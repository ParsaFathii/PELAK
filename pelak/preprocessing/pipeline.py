"""Configurable plate-crop preprocessing pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pelak.config.schemas import PreprocessingConfig
from pelak.logging import get_logger
from pelak.preprocessing import ops

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

logger = get_logger("preprocessing")


def process_plate_crop(image: np.ndarray, config: PreprocessingConfig) -> np.ndarray:
    """Apply the configured preprocessing stages to one plate crop.

    Stages intentionally ordered cheapest-first; each stage is individually
    toggleable and the defaults favour "do no harm" (see docs/architecture).
    """
    out = image
    if config.grayscale and getattr(out, "ndim", 3) == 3:
        out = ops.to_grayscale(out)
    if config.illumination_correction:
        out = ops.correct_illumination(out)
    if config.denoise:
        out = ops.denoise(out)
    if config.sharpen:
        out = ops.sharpen(out)
    out = ops.resize_to_height(out, config.resize_height_px)
    return ops.clean_borders(out)
