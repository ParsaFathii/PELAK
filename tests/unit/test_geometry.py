"""Perspective rectification and corner ordering tests (spec §11)."""

from __future__ import annotations

import cv2
import numpy as np

from pelak.domain.models import BBox, Quadrilateral
from pelak.preprocessing.perspective import (
    PLATE_ASPECT,
    crop_bbox,
    order_corners,
    rectify,
    rotation_angle_deg,
)


class TestOrderCorners:
    def test_axis_aligned(self) -> None:
        pts = np.array([[10, 284], [640, 284], [640, 432], [10, 432]], dtype=np.float32)
        ordered = order_corners(pts)
        assert list(map(tuple, ordered)) == [(10, 284), (640, 284), (640, 432), (10, 432)]

    def test_shuffled_input(self) -> None:
        pts = np.array([[640, 432], [10, 284], [640, 284], [10, 432]], dtype=np.float32)
        ordered = order_corners(pts)
        assert list(map(tuple, ordered)) == [(10, 284), (640, 284), (640, 432), (10, 432)]

    def test_rotated_plate(self) -> None:
        # plate rotated by ~7 degrees
        angle = np.deg2rad(7)
        cos, sin = np.cos(angle), np.sin(angle)
        center = np.array([320, 240])
        base = np.array([[100, 200], [500, 200], [500, 330], [100, 330]], dtype=np.float64)
        rotated = (base - center) @ np.array([[cos, sin], [-sin, cos]]) + center
        ordered = order_corners(rotated.astype(np.float32))
        # TL must be the leftmost-top point, TR rightmost-top, etc.
        assert ordered[0][0] < ordered[1][0]  # TL.x < TR.x
        assert ordered[0][1] < ordered[3][1]  # TL.y < BL.y
        assert abs(rotation_angle_deg(Quadrilateral(points=tuple(map(tuple, ordered))))) < 15


class TestRectify:
    def test_identity_warp(self) -> None:
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        quad = Quadrilateral(points=((100, 200), (500, 200), (500, 330), (100, 330)))
        out = rectify(image, quad)
        assert out.shape[0] == 128
        assert out.shape[1] == round(128 * PLATE_ASPECT)

    def test_rotated_plate_rectifies(self) -> None:
        angle = np.deg2rad(-6)
        cos, sin = np.cos(angle), np.sin(angle)
        center = np.array([320, 240])
        base = np.array([[100, 200], [500, 200], [500, 330], [100, 330]], dtype=np.float64)
        rotated = (base - center) @ np.array([[cos, sin], [-sin, cos]]) + center
        quad = Quadrilateral(points=tuple(map(tuple, rotated.astype(np.float32))))
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        # paint a white plate region
        pts = rotated.astype(np.int32)
        cv2.fillPoly(image, [pts], (240, 240, 240))
        out = rectify(image, quad)
        # the plate body should now fill most of the crop with white
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        assert (gray > 200).mean() > 0.6

    def test_degenerate_geometry_falls_back(self) -> None:
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        quad = Quadrilateral(points=((10, 10), (12, 10), (12, 12), (10, 12)))
        out = rectify(image, quad)
        assert out.size > 0

    def test_implausible_aspect_falls_back_to_crop(self) -> None:
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        # a square quad — not plate-like
        quad = Quadrilateral(points=((100, 100), (200, 100), (200, 200), (100, 200)))
        out = rectify(image, quad)
        assert out.size > 0


class TestCropBBox:
    def test_crop_and_resize(self) -> None:
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        out = crop_bbox(image, BBox(0, 0, 470, 100), output_height=128)
        assert out.shape[0] == 128

    def test_out_of_bounds_is_safe(self) -> None:
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        out = crop_bbox(image, BBox(-50, -50, 700, 600))
        assert out.size > 0
