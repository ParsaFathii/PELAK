"""Visual annotation of frames with recognition results.

Persian text on images goes through PIL + Vazirmatn (OpenCV `putText`
cannot shape Arabic-script glyphs) with `arabic_reshaper` + `bidi` for
correct RTL rendering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import arabic_reshaper
import cv2
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:  # pragma: no cover
    from pelak.domain.models import FrameResult

    Array = np.ndarray

from pelak.utils.paths import font_path

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}

_COLOR_BOX = (0, 200, 80)
_COLOR_TEXT_BG = (0, 0, 0)
_COLOR_TEXT = (255, 255, 255)


def _font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = ImageFont.truetype(str(font_path(bold=True)), size)
    return _FONT_CACHE[size]


def shape_persian(text: str) -> str:
    """Apply Arabic letter-shaping + BiDi for correct RTL display."""
    return get_display(arabic_reshaper.reshape(text))


def annotate_frame(frame: Array, result: FrameResult) -> Array:
    """Draw detections, recognised text and confidence on a copy of a frame."""
    annotated = frame.copy()
    if not result.results:
        return annotated

    plate_height_px = max(
        (r.geometry.get("bbox", [0, 0, 0, 0])[3] - r.geometry.get("bbox", [0, 0, 0, 0])[1])
        for r in result.results
    )
    font_size = int(np.clip(plate_height_px * 0.42, 16, 42))

    for plate in result.results:
        x1, y1, x2, y2 = (int(v) for v in plate.geometry.get("bbox", [0, 0, 0, 0]))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), _COLOR_BOX, 2)

        label = f"{shape_persian(plate.plate.to_persian())}  {plate.confidence.final:.0%}"
        if plate.validation.value != "valid":
            label += f"  [{plate.validation.value}]"

        _draw_label(annotated, label, x1, y1, font_size)

    return annotated


def _draw_label(image: Array, label: str, x: int, y: int, font_size: int) -> None:
    font = _font(font_size)
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    text_w = draw.textlength(label, font=font)
    ascent, descent = font.getmetrics()
    box_h = ascent + descent + 6
    box_w = int(text_w) + 12
    top = max(0, y - box_h)
    draw.rectangle([x, top, x + box_w, top + box_h], fill=_COLOR_TEXT_BG)
    draw.text((x + 6, top + 3), label, font=font, fill=_COLOR_TEXT)

    image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
