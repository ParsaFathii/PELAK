"""Custom plate OCR engine: contour segmentation + template matching.

Pipeline (documented in docs/architecture/ocr.md):

    rectified crop
      -> Otsu binarisation (glyph pixels white)
      -> contour segmentation (leaf contours only: skips box borders)
      -> geometry filtering (glyph height/aspect windows)
      -> zone classification (main body / province panel / strip)
      -> per-glyph template matching against the closed alphabet
      -> OCRResult with per-character confidences

Zone layout of an Iranian car plate (proportions after rectification)::

    |<-- ~12% -->|<------------- ~68% ------------->|<--- ~20% -->|
       blue strip      2 digits + letter + 3 digits      province box
     (flag, IRAN)         zone = "main"                  zone = "province"

The proportions are tolerant heuristics, not claims about exact physical
geometry — see the perspective module for the aspect-ratio discussion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from pelak.config.schemas import OCRConfig
from pelak.domain.enums import OCRBackendKind
from pelak.domain.models import OCRCharacter, OCRResult
from pelak.normalization import normalize_plate_text
from pelak.ocr.templates import match_glyph, template_bank
from pelak.recognition.characters import recognition_alphabet

if TYPE_CHECKING:  # pragma: no cover
    Array = np.ndarray

STRIP_CUT_FRACTION = 0.06
"""Glyphs left of this fraction are blue-strip content (flag / I.R.IRAN)."""
MAIN_ZONE_END = 0.75
"""Fallback main/province boundary as a fraction of crop width."""
_BOUNDARY_INK_MAX = 0.06
"""Column ink below this fraction of crop height counts as empty."""
_BOUNDARY_MIN_WIDTH = 0.03
"""Minimum low-ink band width (fraction of crop width) for a boundary."""
_VALLEY_INK_RATIO = 0.18
"""Valley threshold for splitting merged glyphs (share of max column ink)."""
_SPLIT_ASPECT = 0.90
"""Blobs wider than this multiple of their height are split candidates."""

_MIN_HEIGHT_RATIO = 0.20
_MAX_HEIGHT_RATIO = 0.98
_MIN_ASPECT = 0.12
_MAX_ASPECT = 1.10
_CONTAINER_RATIO = 0.70
"""Parents taller than this are containers (box ring), not letter holes."""
_DOT_MIN_RATIO = 0.04
_DOT_MAX_RATIO = 0.34
_DOT_MIN_FILL = 0.55


class TemplateEngine:
    """Domain-specific OCR for the constrained Iranian plate alphabet."""

    kind = OCRBackendKind.TEMPLATE

    def __init__(self, config: OCRConfig) -> None:
        self._config = config
        self._bank = template_bank(recognition_alphabet(persian_digits=True))
        self._digit_bank = template_bank(tuple("۰۱۲۳۴۵۶۷۸۹"))
        self._letter_bank = template_bank(
            tuple(c for c in recognition_alphabet(persian_digits=True) if c not in "۰۱۲۳۴۵۶۷۸۹")
        )
        self._zero_bank = template_bank(("۰",))

    def warmup(self) -> None:  # pragma: no cover - bank is eager
        """Templates are built eagerly in __init__."""

    def read(self, plate_image: Array) -> OCRResult:
        gray = (
            plate_image if plate_image.ndim == 2 else cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        )
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        # Close small gaps inside broken glyphs before contouring.
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, (3, 3))

        # Remove the province-box frame (long thin lines) so its border
        # cannot merge with adjacent digits — see docs/architecture/ocr.md.
        binary = self._remove_frame_lines(binary)

        glyphs = self._segment(binary)
        if not glyphs:
            return OCRResult(
                raw_text="",
                normalized_text="",
                characters=[],
                confidence=0.0,
                backend=self.kind.value,
            )

        crop_h = float(binary.shape[0])
        tallest = max((g[3] for g in glyphs), default=crop_h)
        characters: list[OCRCharacter] = []
        dropped = 0
        for glyph in glyphs:
            x, y, w, h, zone = glyph[0], glyph[1], glyph[2], glyph[3], glyph[4]
            if len(glyph) >= 8:
                char, score = glyph[6], glyph[7]
            else:
                patch = self._normalise_patch(binary[y : y + h, x : x + w])
                # A dot is small relative to the TALLEST glyph on this plate
                # (province digits are legitimately shorter than main digits).
                is_dot = h <= 0.45 * tallest
                bank = (
                    self._zero_bank
                    if is_dot
                    else (self._digit_bank if zone == "province" else self._bank)
                )
                char, score = match_glyph(patch, bank)
                if is_dot and score < max(self._config.character_confidence_floor, 0.55):
                    dropped += 1
                    continue
            if score < self._config.character_confidence_floor:
                dropped += 1
                continue
            characters.append(
                OCRCharacter(
                    char=char,
                    confidence=round(score, 4),
                    x_center=round((x + w / 2) / binary.shape[1], 4),
                    zone=zone,
                )
            )

        characters.sort(key=lambda c: (c.zone, c.x_center))
        raw = self._compose_raw(characters)
        confidence = (
            round(sum(c.confidence for c in characters) / len(characters), 4) if characters else 0.0
        )
        return OCRResult(
            raw_text=raw,
            normalized_text=normalize_plate_text(raw),
            characters=characters,
            confidence=confidence,
            backend=self.kind.value,
        )

    # -- segmentation ---------------------------------------------------------

    def _segment(self, binary: Array) -> list[tuple[int, int, int, int, str]]:
        """Adaptive glyph segmentation of a rectified plate crop.

        1. `RETR_TREE` contours; holes inside glyph-sized parents are
           skipped, children of large containers (province box) kept;
        2. merged blobs split at low-ink valleys (vertical projection);
        3. main/province boundary = the longest low-ink column band in the
           right half (the structural gap before the province box), with a
           fixed-fraction fallback;
        4. small solid blobs are re-examined as Persian-zero dots.
        """
        height, width = binary.shape
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None or not contours:
            return []

        glyph_boxes: list[tuple[int, int, int, int]] = []
        dot_boxes: list[tuple[int, int, int, int]] = []

        for index, contour in enumerate(contours):
            bx, by, bw, bh = cv2.boundingRect(contour)
            if bw < 2 or bh < 2:
                continue
            if bx / width < STRIP_CUT_FRACTION:
                continue  # blue identity strip content
            if bh > _MAX_HEIGHT_RATIO * height:
                continue

            # A hole inside a glyph-sized parent is letter interior — skip.
            parent = int(hierarchy[0][index][3])
            if parent != -1:
                pbx, pby, pbw, pbh = cv2.boundingRect(contours[parent])
                if pbh <= _CONTAINER_RATIO * height and self._contains(
                    (pbx, pby, pbw, pbh), (bx, by, bw, bh)
                ):
                    continue

            if bh < _MIN_HEIGHT_RATIO * height:
                if self._looks_like_zero_dot(contour, bw, bh, height):
                    dot_boxes.append((bx, by, bw, bh))
                continue

            glyph_boxes.append((bx, by, bw, bh))

        # split merged blobs at low-ink valleys, then filter
        split: list[tuple[int, int, int, int]] = []
        for bx, by, bw, bh in glyph_boxes:
            patch = binary[by : by + bh, bx : bx + bw]
            if bw <= _SPLIT_ASPECT * bh:
                # single-glyph width — never split (protects descender
                # letters like ل whose stem/bowl connect through thin ink)
                split.append((bx, by, bw, bh))
            else:
                split.extend(self._split_by_projection(patch, bx, by))
        split = [b for b in split if self._glyph_plausible(b, height)]
        split = self._merge_overlapping(split)

        boundary = self._zone_boundary(binary, split)

        glyphs: list[tuple[int, int, int, int, str]] = []
        for box in split:
            glyphs.append((*box, "province" if box[0] + box[2] / 2 >= boundary else "main"))
        for box in dot_boxes:
            glyphs.append((*box, "province" if box[0] + box[2] / 2 >= boundary else "main"))

        # The province box shows "ایران" above the digits — keep only the
        # two bottom-most glyphs of that zone.
        province_glyphs = [g for g in glyphs if g[4] == "province"]
        if len(province_glyphs) > 2:
            keep = set(sorted(province_glyphs, key=lambda g: g[1] + g[3], reverse=True)[:2])
            glyphs = [g for g in glyphs if g[4] != "province" or g in keep]

        glyphs.sort(key=lambda g: g[0])

        return self._grammar_rerank(glyphs, binary)

    @staticmethod
    def _merge_overlapping(
        boxes: list[tuple[int, int, int, int]],
    ) -> list[tuple[int, int, int, int]]:
        """Merge boxes that overlap horizontally — e.g. a Persian ۱ whose
        top flag disconnects from its stem in binarisation."""
        if len(boxes) < 2:
            return boxes
        boxes = sorted(boxes)
        merged: list[tuple[int, int, int, int]] = []
        for box in boxes:
            if not merged:
                merged.append(box)
                continue
            last = merged[-1]
            overlap = min(last[0] + last[2], box[0] + box[2]) - max(last[0], box[0])
            narrower = min(last[2], box[2])
            if overlap > 0.6 * narrower:
                x1 = min(last[0], box[0])
                y1 = min(last[1], box[1])
                x2 = max(last[0] + last[2], box[0] + box[2])
                y2 = max(last[1] + last[3], box[1] + box[3])
                merged[-1] = (x1, y1, x2 - x1, y2 - y1)
            else:
                merged.append(box)
        return merged

    def _grammar_rerank(
        self, glyphs: list[tuple[int, int, int, int, str]], binary: Array
    ) -> list[tuple[int, int, int, int, str]]:
        """Second-pass, grammar-constrained matching for 6-glyph main bodies.

        The Iranian grammar fixes WHERE digits and the letter appear. A
        glyph matched into a wrong-class slot (a letter at a digit slot or
        vice versa) is re-matched against the class-constrained bank and the
        better score wins. This is pure post-processing of scores — no
        hallucinated characters are ever inserted."""
        from pelak.ocr.templates import match_glyph

        main = [g for g in glyphs if g[4] == "main"]
        if len(main) != 6:
            return glyphs

        digits = set("۰۱۲۳۴۵۶۷۸۹")
        reranked = list(glyphs)
        for slot, glyph in enumerate(main):
            x, y, w, h, _ = glyph
            patch = self._normalise_patch(binary[y : y + h, x : x + w])
            current_char, current_score = glyph[5] if len(glyph) > 5 else ("", 0.0)
            # first pass already stored? re-match from scratch:
            ch_full, sc_full = match_glyph(patch, self._bank)
            current_char, current_score = ch_full, sc_full
            want_letter = slot == 2
            is_letter = current_char not in digits
            if want_letter == is_letter:
                continue  # slot class already consistent
            bank = self._letter_bank if want_letter else self._digit_bank
            ch_alt, sc_alt = match_glyph(patch, bank)
            if sc_alt >= current_score * 0.80:
                # prefer the grammar-consistent alternative
                new_glyph = (x, y, w, h, glyph[4], ch_alt, sc_alt)
            else:
                new_glyph = (x, y, w, h, glyph[4], current_char, current_score)
            idx = reranked.index(glyph)
            reranked[idx] = (*new_glyph[:5], False, new_glyph[5], new_glyph[6])
        return reranked

    @staticmethod
    def _zone_boundary(binary: Array, boxes: list[tuple[int, int, int, int]]) -> float:
        """Main/province boundary from the structural low-ink column band.

        The plate body and the province box are separated by a background
        gap — the longest run of nearly-empty columns in the right half.
        """
        height, width = binary.shape
        col_ink = (binary > 0).sum(axis=0)
        low = col_ink < _BOUNDARY_INK_MAX * height

        best_len, best_x = 0, None
        run_start = None
        for x in range(int(width * 0.62), width):
            if low[x]:
                if run_start is None:
                    run_start = x
            elif run_start is not None:
                if x - run_start > best_len:
                    best_len, best_x = x - run_start, float(run_start)
                run_start = None
        if run_start is not None and width - run_start > best_len:
            best_len, best_x = width - run_start, float(run_start)

        if best_x is not None and best_len >= _BOUNDARY_MIN_WIDTH * width:
            return best_x
        return width * MAIN_ZONE_END

    @staticmethod
    def _contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
        ox, oy, ow, oh = outer
        ix, iy, iw, ih = inner
        return ox <= ix and oy <= iy and ox + ow >= ix + iw and oy + oh >= iy + ih

    @staticmethod
    def _glyph_plausible(box: tuple[int, int, int, int], height: int) -> bool:
        _, _, bw, bh = box
        if bh < _MIN_HEIGHT_RATIO * height or bh > _MAX_HEIGHT_RATIO * height:
            return False
        if bw < 2 or bh < 2:
            return False
        return not (bw < _MIN_ASPECT * bh or bw > _MAX_ASPECT * bh)

    @staticmethod
    def _looks_like_zero_dot(contour: Array, bw: int, bh: int, height: int) -> bool:
        """Persian zero renders as a small solid dot — candidate check."""
        if bh < _DOT_MIN_RATIO * height or bh > _DOT_MAX_RATIO * height:
            return False
        if not 0.55 <= bw / max(1, bh) <= 1.9:
            return False
        fill = cv2.contourArea(contour) / float(bw * bh)
        return fill >= _DOT_MIN_FILL

    @staticmethod
    def _zone_of(
        box: tuple[int, int, int, int],
        boundary: float,
    ) -> str:
        """`main` or `province` relative to the adaptive boundary."""
        x, _, w, _ = box
        return "province" if x + w / 2 >= boundary else "main"

    @staticmethod
    def _split_by_projection(patch: Array, bx: int, by: int) -> list[tuple[int, int, int, int]]:
        """Split a merged glyph blob at low-ink column valleys.

        A valley is a column whose ink is below
        `_VALLEY_INK_RATIO × max(column ink)` — tolerant to blur-induced
        thin connections between adjacent glyphs.
        """
        if patch.size == 0:
            return []
        col_ink = (patch > 0).sum(axis=0).astype(np.float32)
        threshold = _VALLEY_INK_RATIO * float(col_ink.max(initial=1.0))

        runs: list[tuple[int, int]] = []
        start: int | None = None
        for index, ink in enumerate(col_ink):
            if ink > threshold and start is None:
                start = index
            elif ink <= threshold and start is not None:
                runs.append((start, index - start))
                start = None
        if start is not None:
            runs.append((start, len(col_ink) - start))

        if len(runs) <= 1:
            return [(bx, by, patch.shape[1], patch.shape[0])]

        # per-run vertical trim (absolute coordinates)
        boxes: list[tuple[int, int, int, int]] = []
        for rx, rw in runs:
            if rw < 2:
                continue
            sub = patch[:, rx : rx + rw]
            rows = np.nonzero((sub > 0).any(axis=1))[0]
            if rows.size == 0:
                continue
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            boxes.append((bx + rx, by + y0, rw, y1 - y0))
        return boxes or [(bx, by, patch.shape[1], patch.shape[0])]

    @staticmethod
    def _remove_frame_lines(binary: Array) -> Array:
        """Subtract long thin frame lines (province box border).

        Classic opening (erode -> dilate) isolates full-length thin lines;
        subtracting them removes the border completely. Kernels are sized
        relative to the crop so glyph strokes never survive the erosion.
        """
        h, w = binary.shape
        horiz_kernel = np.ones((1, max(8, int(w * 0.15))), np.uint8)
        vert_kernel = np.ones((max(8, int(h * 0.70)), 1), np.uint8)
        lines = cv2.bitwise_or(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel),
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel),
        )
        return cv2.subtract(binary, lines)

    @staticmethod
    def _normalise_patch(patch: Array) -> np.ndarray:
        """Scale a glyph patch onto the template canvas, aspect preserved."""
        from pelak.ocr.templates import CANVAS_H, CANVAS_W

        canvas = np.zeros((CANVAS_H, CANVAS_W), dtype=np.uint8)
        if patch.size == 0:
            return canvas
        scale = min(CANVAS_W / patch.shape[1], CANVAS_H / patch.shape[0])
        new_w = max(1, round(patch.shape[1] * scale))
        new_h = max(1, round(patch.shape[0] * scale))
        resized = cv2.resize(patch, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        y0 = (CANVAS_H - new_h) // 2
        x0 = (CANVAS_W - new_w) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
        return canvas

    @staticmethod
    def _compose_raw(characters: list[OCRCharacter]) -> str:
        main = "".join(c.char for c in characters if c.zone == "main")
        province = "".join(c.char for c in characters if c.zone == "province")
        return f"{main} {province}".strip()
