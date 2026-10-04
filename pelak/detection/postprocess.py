"""Detection post-processing: NMS and geometry estimation."""

from __future__ import annotations

import cv2
import numpy as np

from pelak.domain.models import Detection, PlateGeometry, Quadrilateral
from pelak.preprocessing.perspective import rotation_angle_deg


def non_max_suppression(
    detections: list[Detection], iou_threshold: float = 0.45
) -> list[Detection]:
    """Greedy NMS keeping highest-confidence boxes.

    The greedy variant is chosen over Hungarian assignment deliberately:
    it is the standard for detection, deterministic, and O(n^2) on tiny
    candidate lists (<50) which is negligible.
    """
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        if all(candidate.bbox.iou(kept_box.bbox) < iou_threshold for kept_box in kept):
            kept.append(candidate)
    return kept


def attach_geometry(
    detection: Detection,
    mask: np.ndarray | None = None,
    edge_image: np.ndarray | None = None,
) -> Detection:
    """Estimate plate quad + rotation for a detection.

    When a binary mask of the plate region is available the minimum-area
    rectangle of its contour gives a far better rectification source than
    the axis-aligned box; otherwise the bbox corners are used as fallback.
    """
    if mask is not None and mask.size and np.count_nonzero(mask) >= 8:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(contour)
            box = np.asarray(cv2.boxPoints(rect), dtype=np.float64).reshape(-1, 2)
            quad = Quadrilateral(points=tuple((float(x), float(y)) for x, y in box))
            detection.geometry = PlateGeometry(
                bbox=detection.bbox,
                quad=quad,
                angle_degrees=rotation_angle_deg(quad),
            )
            return detection

    if edge_image is not None and edge_image.size:
        patch = edge_image[
            int(detection.bbox.y1) : int(detection.bbox.y2),
            int(detection.bbox.x1) : int(detection.bbox.x2),
        ]
        if patch.size:
            contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                rect = cv2.minAreaRect(contour)
                rect_box = np.asarray(cv2.boxPoints(rect), dtype=np.float64).reshape(-1, 2)
                offset = np.array([detection.bbox.x1, detection.bbox.y1], dtype=np.float32)
                points = rect_box + offset
                quad = Quadrilateral(points=tuple((float(x), float(y)) for x, y in points))
                detection.geometry = PlateGeometry(
                    bbox=detection.bbox,
                    quad=quad,
                    angle_degrees=rotation_angle_deg(quad),
                )
                return detection

    detection.geometry = PlateGeometry(
        bbox=detection.bbox,
        quad=Quadrilateral(
            points=(
                (detection.bbox.x1, detection.bbox.y1),
                (detection.bbox.x2, detection.bbox.y1),
                (detection.bbox.x2, detection.bbox.y2),
                (detection.bbox.x1, detection.bbox.y2),
            )
        ),
    )
    return detection
