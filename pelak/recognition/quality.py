"""Image quality assessment for plate crops.

Every metric is documented with its exact meaning so that numbers in the
output schema are interpretable:

* ``sharpness``   — 1/(1+norm_laplacian_variance_score); 1 = razor sharp,
                    0 = complete blur. Computed from the variance of the
                    Laplacian, a standard no-reference blur proxy.
* ``brightness``  — mean luminance / 255. 0 = black, 1 = white.
* ``contrast``    — (std of luminance / 64), clipped to [0, 1]. 64 grey levels
                    of spread is already high contrast for a plate crop.
* ``resolution_ok`` — crop height at least `MIN_HEIGHT_PX` (default 24).
* ``angle_degrees`` — estimated in-plane rotation of the plate.
* ``clipping_ratio`` — share of pure-black or pure-white pixels.

`overall` (defined on the model) is the mean of sharpness,
brightness-suitability and contrast — deliberately simple and explainable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from pelak.domain.models import ImageQuality

if TYPE_CHECKING:  # pragma: no cover
    Array = np.ndarray

MIN_HEIGHT_PX = 24
TARGET_BRIGHTNESS = 0.55


def assess_quality(
    crop: Array,
    angle_degrees: float = 0.0,
    min_height_px: int = MIN_HEIGHT_PX,
) -> ImageQuality:
    """Measure quality metrics on a plate crop (grayscale or BGR)."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Map variance to [0,1]: variance 400+ is crisp for plate crops.
    sharpness = float(np.clip(laplacian_var / 400.0, 0.0, 1.0))

    brightness = float(gray.mean() / 255.0)
    contrast = float(np.clip(gray.std() / 64.0, 0.0, 1.0))

    clipped = int(np.count_nonzero(gray <= 2) + np.count_nonzero(gray >= 253))
    clipping_ratio = clipped / max(1, h * w)

    return ImageQuality(
        sharpness=round(sharpness, 4),
        brightness=round(brightness, 4),
        contrast=round(contrast, 4),
        resolution_ok=h >= min_height_px,
        min_plate_height_px=int(h),
        angle_degrees=round(float(angle_degrees), 2),
        clipping_ratio=round(clipping_ratio, 4),
    )
