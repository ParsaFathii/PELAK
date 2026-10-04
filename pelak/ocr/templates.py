"""Template rendering and caching for the custom OCR engine.

The closed alphabet of Iranian plates (10 Persian digits + ~25 letters)
makes template matching a credible, dependency-free OCR strategy:

* templates are rendered deterministically from the bundled Vazirmatn font
  (SIL OFL 1.1) in two weights;
* both template and observed glyph are normalised onto a fixed canvas with
  aspect preserved, so scale/translation differences cancel out;
* similarity is `TM_CCOEFF_NORMED` (normalised cross-correlation), a value
  with a clear meaning: 1 = identical binary shapes.

Known trade-off (documented in docs/architecture/ocr.md): the real plate
glyph font differs from Vazirmatn, so absolute scores on photographs are
lower than on synthetic renders. The engine therefore reports per-character
scores rather than pretending to calibrated probabilities.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pelak.utils.paths import font_path

CANVAS_W, CANVAS_H = 48, 64
INNER_W, INNER_H = 38, 54


def _render_glyph(char: str, font: ImageFont.FreeTypeFont) -> np.ndarray:
    """Render one character centred on the canvas, scaled to fill the inner box.

    The font is re-instantiated at the scaled size (never a clipped draw),
    so even tiny glyphs like the Persian zero dot occupy the full inner box.
    """
    probe = ImageDraw.Draw(Image.new("L", (8, 8), 255))
    bbox = probe.textbbox((0, 0), char, font=font)
    glyph_w, glyph_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if glyph_w <= 0 or glyph_h <= 0:
        return np.full((CANVAS_H, CANVAS_W), 255, dtype=np.uint8)

    scale = min(INNER_W / glyph_w, INNER_H / glyph_h)
    scaled_font = ImageFont.truetype(font.path, max(6, round(font.size * scale)))

    canvas = Image.new("L", (CANVAS_W, CANVAS_H), 255)
    draw = ImageDraw.Draw(canvas)
    scaled_bbox = draw.textbbox((0, 0), char, font=scaled_font)
    sw, sh = scaled_bbox[2] - scaled_bbox[0], scaled_bbox[3] - scaled_bbox[1]
    x = (CANVAS_W - sw) / 2 - scaled_bbox[0]
    y = (CANVAS_H - sh) / 2 - scaled_bbox[1]
    draw.text((x, y), char, font=scaled_font, fill=0)
    return np.asarray(canvas, dtype=np.uint8)


@lru_cache(maxsize=256)
def glyph_template(char: str, bold: bool) -> np.ndarray:
    """Binary glyph template (white glyph on black) for matching."""
    font = ImageFont.truetype(str(font_path(bold=bold)), size=56)
    rendered = _render_glyph(char, font)
    # Binarise: glyph pixels -> 255 (white on black), background -> 0
    binary = (rendered < 128).astype(np.uint8) * 255
    return binary


@lru_cache(maxsize=8)
def template_bank(alphabet: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
    """Templates for an alphabet: char -> [regular, bold]."""
    bank: dict[str, list[np.ndarray]] = {}
    for char in alphabet:
        bank[char] = [glyph_template(char, bold=False), glyph_template(char, bold=True)]
    return bank


def match_glyph(patch: np.ndarray, bank: dict[str, list[np.ndarray]]) -> tuple[str, float]:
    """Best-matching character for a normalised glyph patch.

    Matching is done on **distance transforms** of the binary shapes
    (chamfer matching): both patch and template are converted to a distance
    field, then correlated with `TM_CCOEFF_NORMED`. Distance fields make the
    comparison tolerant to stroke-width differences and small boundary
    misalignments — the classic failure mode of raw binary template
    matching between differently-rendered fonts.
    """
    patch_bin = _as_binary(patch)
    patch_dt = cv2.distanceTransform(255 - patch_bin, cv2.DIST_L2, 3).astype(np.float32)

    best_char, best_score = "?", -1.0
    for char, templates in bank.items():
        for template in templates:
            if template.shape != patch_dt.shape:
                template = cv2.resize(template, (patch_dt.shape[1], patch_dt.shape[0]))
            tmpl_dt = cv2.distanceTransform(255 - template, cv2.DIST_L2, 3).astype(np.float32)
            score = float(cv2.matchTemplate(patch_dt, tmpl_dt, cv2.TM_CCOEFF_NORMED).max())
            if score > best_score:
                best_score = score
                best_char = char

    if best_score != best_score:  # NaN guard (uniform patch)
        return "?", 0.0
    return best_char, float(np.clip(best_score, 0.0, 1.0))


def _as_binary(patch: np.ndarray) -> np.ndarray:
    """Coerce a patch to 0/255 uint8 binary (glyph pixels = 255)."""
    if patch.max() <= 1:
        return (patch.astype(np.uint8)) * 255
    return patch
