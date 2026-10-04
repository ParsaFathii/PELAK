"""Zero-dependency classical plate detector.

Two complementary candidate paths are combined:

1. **Edge-density path** — text glyphs create dense edge energy inside a
   small, wide region. A gradient-magnitude image is closed with a wide
   horizontal kernel so the glyphs of one plate merge into one blob.
   Works for plates of any colour (white, yellow, red, green, ...).

2. **Colour-uniformity path** — Iranian plates have a high-luminance, low
   saturation-variance background (white and yellow categories) with dark
   glyphs. Binarising "bright & uniform" regions recovers plates the edge
   path merges with clutter.

Candidates are filtered by plate-like geometry, scored with explainable
components (edge density, background uniformity, contrast, aspect fit,
text structure), reduced with NMS, then *snugged* — tightened onto the
bright plate body via row/column ink runs — and finally widened with
documented margins for the low-contrast blue identity strip (left) and
province-box border (right).

This backend trades accuracy for zero external dependencies and instant
startup. It is the honest default: no weights ship with the project. For
higher accuracy, configure the YOLO backend with your own weights (see
docs/architecture.md).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from pelak.config.schemas import DetectorConfig
from pelak.detection.postprocess import attach_geometry, non_max_suppression
from pelak.domain.enums import DetectorKind
from pelak.domain.models import BBox, Detection, Quadrilateral
from pelak.preprocessing.perspective import PLATE_ASPECT

if TYPE_CHECKING:  # pragma: no cover
    Array = np.ndarray

_MAX_SIDE = 1280
_CLOSE_KERNEL = (19, 5)
_MIN_CANDIDATE_AREA = 600


class ClassicalDetector:
    """Heuristic CV detector — see module docstring for the algorithm."""

    kind = DetectorKind.CLASSICAL

    _LEFT_MARGIN = 0.13
    """Expected blue-strip share of the plate width."""
    _RIGHT_MARGIN = 0.05
    """Province-box border margin."""

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config

    def warmup(self) -> None:  # pragma: no cover - nothing to load
        """No-op: the classical backend is stateless."""

    def detect(self, image: Array) -> list[Detection]:
        h, w = image.shape[:2]
        scale = 1.0
        working = image
        if max(h, w) > _MAX_SIDE:
            scale = _MAX_SIDE / max(h, w)
            working = cv2.resize(
                image,
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY) if working.ndim == 3 else working
        edge_map = self._gradient_magnitude(gray)
        plate_mask = self._plate_colour_mask(working)

        candidates = self._edge_path(edge_map) + self._color_path(working)

        detections = [
            scored
            for box in candidates
            if self._plausible_geometry(box, scale)
            if (scored := self._score_candidate(gray, edge_map, plate_mask, box)) is not None
        ]
        detections = non_max_suppression(detections, self._config.iou_threshold)

        # Tighten onto the plate body, then widen for strip/border.
        detections = [self._snug_box(d, plate_mask) for d in detections]
        detections = [self._expand_for_plate(d, gray, edge_map) for d in detections]
        detections.sort(key=lambda d: d.confidence, reverse=True)

        if scale != 1.0 and detections:
            detections = [self._rescale(d, 1.0 / scale) for d in detections]

        return detections[: self._config.max_detections]

    # -- candidate generation ---------------------------------------------------

    @staticmethod
    def _gradient_magnitude(gray: Array) -> Array:
        """Blended Sobel gradient magnitude map of the whole frame."""
        grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        return cv2.convertScaleAbs(
            cv2.addWeighted(cv2.convertScaleAbs(grad_x), 0.5, cv2.convertScaleAbs(grad_y), 0.5, 0)
        )

    def _edge_path(self, edge_map: Array) -> list[tuple[int, int, int, int]]:
        """Blob candidates from glyph edge energy."""
        _, strong = cv2.threshold(edge_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, _CLOSE_KERNEL)
        closed = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, kernel)
        # vertical 2x1 open: drops single-row noise, keeps thin plate blobs
        closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((2, 1), dtype=np.uint8))
        return self._boxes_from_mask(closed)

    @staticmethod
    def _plate_colour_mask(image: Array) -> Array:
        """Pixels that look like plate background (white or yellow)."""
        if image.ndim == 2:
            return cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        white = ((sat < 60) & (val > 170)).astype(np.uint8) * 255
        yellow = ((hue >= 18) & (hue <= 38) & (sat > 90) & (val > 140)).astype(np.uint8) * 255
        return cv2.bitwise_or(white, yellow)

    def _color_path(self, image: Array) -> list[tuple[int, int, int, int]]:
        """Bright/uniform-region candidates (white & yellow plates)."""
        if image.ndim == 2:
            return []
        mask = self._plate_colour_mask(image)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.array((5, 5), dtype=np.uint8))
        return self._boxes_from_mask(mask)

    @staticmethod
    def _boxes_from_mask(mask: Array) -> list[tuple[int, int, int, int]]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h >= _MIN_CANDIDATE_AREA and w >= 8 and h >= 6:
                boxes.append((x, y, w, h))
        return boxes

    # -- geometry filtering ---------------------------------------------------

    def _plausible_geometry(self, box: tuple[int, int, int, int], scale: float) -> bool:
        _, _, w, h = box
        min_h = self._config.min_plate_height_px * scale
        if h < max(8, min_h * 0.8):
            return False
        aspect = w / h
        low, high = self._config.aspect_ratio_range
        return low <= aspect <= high

    # -- scoring ---------------------------------------------------------------

    def _score_candidate(
        self,
        gray: Array,
        edge_map: Array,
        plate_mask: Array,
        box: tuple[int, int, int, int],
    ) -> Detection | None:
        x, y, w, h = box
        x1, y1, x2, y2 = x, y, x + w, y + h
        crop = gray[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # 1. Edge density: text-rich interior
        edges = cv2.Canny(crop, 60, 160)
        edge_density = float(np.count_nonzero(edges)) / edges.size

        # 2. Background uniformity on the crop border ring
        border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]]).astype(
            np.float32
        )
        border_uniformity = 1.0 - min(border.std() / 80.0, 1.0)

        # 3. Interior contrast
        contrast = min(float(crop.std()) / 70.0, 1.0)

        # 4. Aspect fit (gaussian around nominal plate ratio)
        aspect = w / h
        aspect_fit = float(np.exp(-(((aspect - PLATE_ASPECT) / 1.6) ** 2)))

        # 5. Text structure: binarised crops of real plates have a balanced
        #    minority class (dark glyphs on bright background). Solid bars,
        #    lines and plain patches binarise to (nearly) one class — they
        #    cannot be plates, so this factor is multiplicative.
        _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark_ratio = float(np.count_nonzero(binary == 0)) / binary.size
        text_structure = 1.0 if 0.06 <= dark_ratio <= 0.55 else 0.30

        # 6. Plate-colour coverage (white/yellow body fill)
        mask_crop = plate_mask[y1:y2, x1:x2]
        colour_coverage = float(np.count_nonzero(mask_crop)) / max(1, mask_crop.size)

        score = (
            0.30 * min(edge_density / 0.10, 1.0)
            + 0.18 * border_uniformity
            + 0.18 * contrast
            + 0.16 * aspect_fit
            + 0.18 * min(colour_coverage / 0.6, 1.0)
        ) * text_structure
        score = float(np.clip(score, 0.0, 1.0))

        if score < self._config.confidence_threshold:
            return None

        return Detection(
            bbox=BBox(float(x1), float(y1), float(x2), float(y2)),
            confidence=round(score, 4),
            source="classical",
        )

    # -- box refinement ----------------------------------------------------------

    @staticmethod
    def _snug_box(detection: Detection, plate_mask: Array) -> Detection:
        """Tighten a box onto the plate body via its rotated rectangle.

        Merged background edges inflate candidate boxes. The largest
        plate-coloured contour inside the box gives the plate extent even
        under rotation; its minimum-area rectangle becomes both the new bbox
        and the rectification quad.
        """
        h, w = plate_mask.shape[:2]
        box = detection.bbox
        x1 = max(0, int(box.x1))
        y1 = max(0, int(box.y1))
        x2 = min(w, int(box.x2))
        y2 = min(h, int(box.y2))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return detection

        region = plate_mask[y1:y2, x1:x2]
        if np.count_nonzero(region) < 40:
            return detection

        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return detection
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) < 0.25 * float(region.size):
            return detection

        (cx, cy), (rw, rh), angle = cv2.minAreaRect(biggest)
        if rh > rw:
            rw, rh = rh, rw
            angle = (angle + 90.0) % 180.0
        aspect = rw / max(1.0, rh)
        if not 1.9 <= aspect <= 7.5:
            return detection  # snug result implausible — keep the original

        rect_points = cv2.boxPoints(((cx, cy), (rw, rh), angle))
        offset = np.array([x1, y1], dtype=np.float32)
        points = rect_points + offset
        xs = [float(v) for v in points[:, 0]]
        ys = [float(v) for v in points[:, 1]]

        detection.bbox = BBox(min(xs), min(ys), max(xs), max(ys))
        from pelak.domain.models import PlateGeometry
        from pelak.preprocessing.perspective import order_corners, rotation_angle_deg

        # canonical [TL, TR, BR, BL] ordering so downstream widening can
        # address the left/right corners by index
        ordered = order_corners(points)
        quad = Quadrilateral(points=tuple((float(px), float(py)) for px, py in ordered))
        detection.geometry = PlateGeometry(
            bbox=detection.bbox, quad=quad, angle_degrees=rotation_angle_deg(quad)
        )
        return detection

    @staticmethod
    def _expand_for_plate(detection: Detection, gray: Array, edge_map: Array) -> Detection:
        """Widen a text-blob box to the expected full plate extent."""
        w = gray.shape[1]
        box = detection.bbox
        left_pad = box.width * ClassicalDetector._LEFT_MARGIN
        right_pad = box.width * ClassicalDetector._RIGHT_MARGIN
        x1 = max(0.0, box.x1 - left_pad)
        x2 = min(float(w), box.x2 + right_pad)
        detection.bbox = BBox(x1, box.y1, x2, box.y2)
        if detection.geometry is not None and detection.geometry.quad is not None:
            # keep the snug quad: it already covers the plate body; widen it
            # horizontally with the same margins so the strip/border survive
            quad = detection.geometry.quad
            left = 0.0 if x1 <= 0 else left_pad
            right = 0.0 if x2 >= w else right_pad
            detection.geometry.quad = Quadrilateral(
                points=tuple(
                    (px - left, py) if i in (0, 3) else (px + right, py)
                    for i, (px, py) in enumerate(quad.points)
                )
            )
            return detection
        detection.geometry = None
        return attach_geometry(detection, edge_image=edge_map)

    @staticmethod
    def _rescale(detection: Detection, factor: float) -> Detection:
        b = detection.bbox
        detection.bbox = BBox(b.x1 * factor, b.y1 * factor, b.x2 * factor, b.y2 * factor)
        if detection.geometry is not None:
            g = detection.geometry
            quad = g.quad
            if quad is not None:
                detection.geometry.quad = Quadrilateral(
                    points=tuple((px * factor, py * factor) for px, py in quad.points)
                )
        return detection


def _longest_run_above(profile: np.ndarray, threshold: float) -> tuple[int | None, int | None]:
    """Longest contiguous run of profile values above ``threshold``.

    Returns half-open [start, end) indices.
    """
    best = (None, None)
    best_len = 0
    start = None
    for index, value in enumerate(profile):
        if value >= threshold:
            if start is None:
                start = index
        elif start is not None:
            if index - start > best_len:
                best_len, best = index - start, (start, index)
            start = None
    if start is not None and len(profile) - start > best_len:
        best = (start, len(profile))
    return best
