"""Perspective rectification of plate crops.

Given a detection (rotated rect / quadrilateral), produce a frontal,
aspect-normalised crop suitable for OCR.

The canonical Iranian car plate has an aspect ratio of roughly 4.7:1
(approximately 520x110 mm in commonly cited sources; the exact physical
dimensions are not authoritatively verified, so the module uses a tolerant
ratio window instead of an exact constant).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from pelak.domain.models import BBox, Quadrilateral
from pelak.preprocessing.ops import resize_to_height

if TYPE_CHECKING:  # pragma: no cover
    Array = np.ndarray

PLATE_ASPECT = 4.7
"""Nominal width/height of an Iranian car plate."""
ASPECT_TOLERANCE = 1.8
"""How far a quad's aspect may deviate before being rejected."""
CANONICAL_HEIGHT = 128
"""Output height of a rectified plate crop."""


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left].

    Robust against rotations up to ~45 degrees: sums/differences of
    coordinates identify the corners regardless of in-plane rotation.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x per point

    ordered = np.empty((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]  # top-left: min x+y
    ordered[2] = pts[np.argmax(s)]  # bottom-right: max x+y
    ordered[1] = pts[np.argmin(d)]  # top-right: min (y - x)
    ordered[3] = pts[np.argmax(d)]  # bottom-left: max (y - x)
    return ordered


def estimate_quad_from_bbox(bbox: BBox) -> Quadrilateral:
    """Fallback: treat the axis-aligned box as the plate quad."""
    return Quadrilateral(
        points=(
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y1),
            (bbox.x2, bbox.y2),
            (bbox.x1, bbox.y2),
        )
    )


def rectify(
    image: Array,
    quad: Quadrilateral,
    output_height: int = CANONICAL_HEIGHT,
) -> Array:
    """Warp the plate quad into a frontal, aspect-corrected crop.

    Args:
        image: Full source frame.
        quad: Plate corners (any order).
        output_height: Canonical output height.

    Returns:
        Rectified crop. If the geometry is degenerate the original bbox crop
        is returned unscaled (never raises for geometry reasons).
    """
    corners = order_corners(np.array(quad.points))
    width_top = np.linalg.norm(corners[1] - corners[0])
    width_bottom = np.linalg.norm(corners[2] - corners[3])
    height_left = np.linalg.norm(corners[3] - corners[0])
    height_right = np.linalg.norm(corners[2] - corners[1])
    width = max(width_top, width_bottom)
    height = max(height_left, height_right)

    if width < 4 or height < 4:
        # Degenerate geometry: fall back to the bounding box crop.
        x1, y1 = np.min(corners, axis=0)
        x2, y2 = np.max(corners, axis=0)
        return _crop_safe(image, int(x1), int(y1), int(x2), int(y2), output_height)

    aspect = width / height
    if abs(aspect - PLATE_ASPECT) > ASPECT_TOLERANCE:
        # Implausible geometry — likely a misdetection. Crop without warp.
        x1, y1 = np.min(corners, axis=0)
        x2, y2 = np.max(corners, axis=0)
        return _crop_safe(image, int(x1), int(y1), int(x2), int(y2), output_height)

    out_w = round(output_height * PLATE_ASPECT)
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, output_height - 1], [0, output_height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (out_w, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def crop_bbox(image: Array, bbox: BBox, output_height: int = CANONICAL_HEIGHT) -> Array:
    """Crop an axis-aligned box and resize to canonical height."""
    return _crop_safe(image, int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2), output_height)


def _crop_safe(image: Array, x1: int, y1: int, x2: int, y2: int, output_height: int) -> Array:
    h, w = image.shape[:2]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
    crop = image[y1:y2, x1:x2]
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        crop = np.zeros((8, 40, 3), dtype=np.uint8)
    return resize_to_height(crop, output_height)


def rotation_angle_deg(quad: Quadrilateral) -> float:
    """In-plane rotation estimate from the ordered corners."""
    corners = order_corners(np.array(quad.points))
    top_edge = corners[1] - corners[0]
    angle = np.degrees(np.arctan2(top_edge[1], top_edge[0]))
    return float(angle)
