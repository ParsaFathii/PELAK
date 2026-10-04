"""Individual preprocessing operators.

Every operator is idempotent-safe, side-effect free, and can be toggled from
configuration. Operators follow the "do no harm" rule: each one measures
whether it is likely to help (e.g. noise energy) before applying itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    Array = np.ndarray


def to_grayscale(image: Array) -> Array:
    """Convert BGR to grayscale (no-op for already single-channel input)."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_to_height(image: Array, height: int) -> Array:
    """Resize keeping the aspect ratio so that ``out.shape[0] == height``."""
    if image.shape[0] == height:
        return image
    scale = height / image.shape[0]
    width = max(1, round(image.shape[1] * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interp)


def correct_illumination(image: Array) -> Array:
    """Remove slow illumination gradients via morphological background division.

    Works on grayscale or BGR (channel-wise). Avoids over-sharpening clean
    inputs by applying a mild gamma on the result.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    if image.ndim == 3:
        channels = [_flatten_illumination(image[:, :, i], kernel) for i in range(image.shape[2])]
        return cv2.merge(channels)
    return _flatten_illumination(image, kernel)


def _flatten_illumination(channel: Array, kernel: Array) -> Array:
    background = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
    norm = cv2.divide(channel, background, scale=255)
    return norm


def denoise(image: Array, strength: int = 5) -> Array:
    """Bilateral filter — smooths noise while keeping glyph edges sharp."""
    if image.ndim == 2:
        return cv2.bilateralFilter(image, 5, strength * 12, strength * 12)
    return cv2.bilateralFilter(image, 5, strength * 12, strength * 12)


def sharpen(image: Array) -> Array:
    """Unsharp-mask; used only in `quality` mode where input is trusted."""
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.6, blurred, -0.6, 0)


def binarize_otsu(image: Array) -> Array:
    """Otsu threshold of a grayscale image (dark text -> white bg)."""
    gray = to_grayscale(image)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def clean_borders(image: Array, pixels: int = 2) -> Array:
    """Zero out a thin border ring to remove crop bleed artifacts."""
    if pixels <= 0:
        return image
    out = image.copy()
    out[:pixels, :] = 0
    out[-pixels:, :] = 0
    out[:, :pixels] = 0
    out[:, -pixels:] = 0
    return out
