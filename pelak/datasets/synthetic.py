"""Deterministic synthetic Iranian plate generator.

Renders realistic *approximations* of Iranian car plates and composites them
onto varied backgrounds with configurable degradations.

Honesty notes (also in docs/dataset.md):

* plate geometry follows the documented national layout — blue identity strip
  (flag + I.R.IRAN), 2-digit + letter + 3-digit body, province code box —
  but is NOT a pixel-exact replica of the official government design;
* the glyph font is Vazirmatn (SIL OFL 1.1), not the official plate font, so
  absolute OCR scores measured on synthetic data are optimistic relative to
  photographs;
* the generator powers tests, benchmarks and demos — it is explicitly NOT a
  substitute for a real-world benchmark dataset.

Every sample is fully determined by (seed, index): the same inputs always
produce byte-identical images, which makes regression testing reliable.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import arabic_reshaper
import cv2
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from pelak.utils.paths import font_path

# Layout proportions of the rendered plate (fractions of plate width).
STRIP_W = 0.12
PROVINCE_BOX_W = 0.22
PROVINCE_GAP = 0.03

PLATE_ASPECT = 4.7
RENDER_W = 940
RENDER_H = 200

# Verified palette (see pelak/parsing/data/plate_types.yaml).
BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    "private": (242, 242, 242),
    "taxi": (232, 198, 44),
    "public": (232, 198, 44),
    "agricultural": (232, 198, 44),
    "government": (172, 52, 48),
    "police": (72, 122, 88),
    "disabled": (242, 242, 242),
}
TEXT_LIGHT = (250, 250, 250)
TEXT_DARK = (24, 24, 24)

LETTER_BY_TYPE: dict[str, str] = {
    "taxi": "ت",
    "public": "ع",
    "agricultural": "ک",
    "government": "ا",
    "police": "پ",
}
PRIVATE_LETTERS = "بجسطقلمنوهیدص"


@dataclass(slots=True)
class GroundTruth:
    """Ground truth for one generated sample."""

    two_digit: str
    letter: str
    three_digit: str
    province_code: str
    plate_type: str
    quad: list[list[float]]
    """Plate corners in scene pixel coords, clockwise from top-left."""

    @property
    def canonical(self) -> str:
        return f"{self.two_digit}{self.letter}{self.three_digit}-{self.province_code}"


@dataclass(slots=True)
class GenerationConfig:
    """Controls the degradation mix of generated samples."""

    scene_size: tuple[int, int] = (640, 480)
    perspective: bool = True
    max_perspective: float = 0.28
    rotation_max_deg: float = 7.0
    blur: bool = True
    max_blur_px: float = 2.2
    noise: bool = True
    noise_sigma: float = 6.0
    brightness_jitter: float = 0.25
    contrast_jitter: float = 0.2
    compression: bool = True
    compression_quality: int = 72
    night_probability: float = 0.0
    shadow_probability: float = 0.25
    dirt_probability: float = 0.15
    plate_scale_range: tuple[float, float] = (0.12, 0.35)
    categories: tuple[str, ...] = ("private", "taxi", "government")
    province_codes: tuple[str, ...] = ("11", "22", "33", "44", "55", "66", "77", "88", "99", "10")
    keep_plate_size_px: int = 0
    """When > 0, plate height is exactly this many pixels (deterministic)."""
    motion_blur_max: float = 0.0
    """Max motion-blur kernel length in px, applied to the plate polygon only.

    Photometric: the quad is untouched. 0 disables it and consumes no
    randomness, so existing configurations keep their exact random stream."""
    skew_max: float = 0.0
    """Max perspective skew (slant + tilt) as a controlled homography.

    Geometric: the quad tracks the warp exactly. When > 0 it *replaces* the
    random perspective warp, so a condition block measures a single
    degradation. 0 disables it and consumes no randomness."""


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(bold=bold)), size)


def _shape(text: str) -> str:
    """Reshape Persian text for correct glyph joining + RTL."""
    return get_display(arabic_reshaper.reshape(text))


def persian_number(value: str) -> str:
    """ASCII digits -> Persian digits."""
    return value.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))


class SyntheticPlateGenerator:
    """Deterministic plate + scene renderer (seeded)."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self._config = config or GenerationConfig()

    @property
    def config(self) -> GenerationConfig:
        return self._config

    # ------------------------------------------------------------------ plate

    def render_plate(
        self,
        two_digit: str,
        letter: str,
        three_digit: str,
        province_code: str,
        plate_type: str = "private",
    ) -> Image.Image:
        """Render the flat (frontal) plate image at native resolution."""
        background = BACKGROUNDS.get(plate_type, BACKGROUNDS["private"])
        dark_text = plate_type not in {"government", "police"}
        text_color = TEXT_DARK if dark_text else TEXT_LIGHT

        image = Image.new("RGB", (RENDER_W, RENDER_H), background)
        draw = ImageDraw.Draw(image)

        # --- blue identity strip ------------------------------------------------
        strip_w = int(RENDER_W * STRIP_W)
        draw.rectangle([0, 0, strip_w, RENDER_H], fill=(34, 60, 165))

        # Flag approximation: horizontal green/white/red bands (honest simplification)
        band_h = RENDER_H // 8
        for i, color in enumerate([(24, 96, 48), (240, 240, 240), (178, 34, 30)]):
            top = RENDER_H // 2 - band_h * 3 // 2 + i * band_h
            draw.rectangle([strip_w // 2 - 36, top, strip_w // 2 + 36, top + band_h], fill=color)

        latin_font = _font(22, bold=False)
        label = "I.R.IRAN"
        text_w = draw.textlength(label, font=latin_font)
        draw.text(
            ((strip_w - text_w) / 2, RENDER_H - 46), label, font=latin_font, fill=(240, 240, 240)
        )

        # --- province box ---------------------------------------------------------
        box_w = int(RENDER_W * PROVINCE_BOX_W)
        box_x1 = RENDER_W - box_w
        draw.rectangle([box_x1, 4, RENDER_W - 4, RENDER_H - 4], outline=(60, 60, 200), width=5)

        iran_font = _font(34, bold=False)
        iran = _shape("ایران")
        iran_w = draw.textlength(iran, font=iran_font)
        draw.text(((box_x1 + (box_w - iran_w) / 2), 16), iran, font=iran_font, fill=text_color)

        code_font = _font(88)
        code = _shape(persian_number(province_code))
        code_w = draw.textlength(code, font=code_font)
        draw.text(((box_x1 + (box_w - code_w) / 2), 82), code, font=code_font, fill=text_color)

        # --- main body ---------------------------------------------------------
        main_x1 = strip_w + int(RENDER_W * PROVINCE_GAP)
        main_x2 = box_x1 - int(RENDER_W * PROVINCE_GAP)
        body_font = _font(118)
        baseline_y = (RENDER_H - 150) // 2 + 14

        td = persian_number(two_digit)
        th = persian_number(three_digit)
        w_td = draw.textlength(_shape(td), font=body_font)
        w_lt = draw.textlength(letter, font=body_font)
        w_th = draw.textlength(_shape(th), font=body_font)

        # Realistic spacing: group separation slightly wider than the
        # letter-to-digit rhythm, but clearly narrower than the structural
        # gap before the province box.
        n_slots = 6  # edge | group | gap | letter | gap | group | edge
        free = main_x2 - main_x1 - (w_td + w_lt + w_th)
        unit = free / n_slots
        x = main_x1 + unit
        draw.text((x, baseline_y), _shape(td), font=body_font, fill=text_color)
        x += w_td + unit
        draw.text((x, baseline_y), letter, font=body_font, fill=text_color)
        x += w_lt + unit
        draw.text((x, baseline_y), _shape(th), font=body_font, fill=text_color)

        return image

    # ------------------------------------------------------------------ scenes

    def generate(self, seed: int, index: int = 0) -> tuple[np.ndarray, GroundTruth]:
        """Render one deterministic sample (scene BGR + ground truth)."""
        cfg = self._config
        rng = random.Random(hash((seed, index)) & 0xFFFFFFFF)

        components = self._random_components(rng)
        plate_type = rng.choice(cfg.categories)
        plate = self.render_plate(
            components["two_digit"],
            components["letter"],
            components["three_digit"],
            components["province_code"],
            plate_type,
        )

        scene_w, scene_h = cfg.scene_size

        # plate scale
        if cfg.keep_plate_size_px > 0:
            target_h = cfg.keep_plate_size_px
        else:
            target_h = int(scene_h * rng.uniform(*cfg.plate_scale_range))
        target_w = int(target_h * PLATE_ASPECT)
        if target_w >= scene_w - 20:
            target_w = scene_w - 20
            target_h = max(12, int(target_w / PLATE_ASPECT))
        plate = plate.resize((target_w, target_h), Image.Resampling.LANCZOS)

        # perspective — a controlled skew takes precedence over the random
        # warp: a block that enables skew must measure exactly one geometric
        # degradation, so the random jitter path (and its rng draws) is skipped.
        if cfg.skew_max > 0:
            plate, quad_local = self._skew_plate(plate, rng)
        elif cfg.perspective and rng.random() < 0.85:
            plate, quad_local = self._warp_plate(plate, rng)
        else:
            quad_local = [
                (0, 0),
                (plate.width - 1, 0),
                (plate.width - 1, plate.height - 1),
                (0, plate.height - 1),
            ]

        # scene background
        scene = self._make_background(rng, scene_w, scene_h)

        # placement — keep a rotation/degradation margin so the plate never
        # clips out of the scene (clipped plates are unreadable by design)
        slack_x, slack_y = scene_w - plate.width, scene_h - plate.height
        margin_x = min(int(plate.width * 0.10) + 6, slack_x // 2)
        margin_y = min(int(plate.height * 0.20) + 6, slack_y // 2)
        x_low, x_high = margin_x, max(margin_x, slack_x - margin_x)
        y_low, y_high = margin_y, max(margin_y, slack_y - margin_y)
        x_off = rng.randint(x_low, x_high)
        y_off = rng.randint(y_low, y_high)

        plate_bgr = cv2.cvtColor(np.asarray(plate.convert("RGB")), cv2.COLOR_RGB2BGR)
        scene[y_off : y_off + plate.height, x_off : x_off + plate.width] = plate_bgr

        quad = [(x + x_off, y + y_off) for x, y in quad_local]

        # Scene rotation is geometric — it must also move the ground-truth
        # quad, otherwise labels would describe a pre-rotation plate.
        if cfg.rotation_max_deg > 0:
            angle = rng.uniform(-cfg.rotation_max_deg, cfg.rotation_max_deg)
            scene, quad = self._rotate_scene(scene, quad, angle)

        # Directional motion blur is photometric — it leaves the quad alone,
        # the label keeps describing the same plate corners.
        scene = self._motion_blur_plate(scene, quad, rng)

        # photometric degradations (labels unchanged by construction)
        scene = self._degrade(scene, rng, include_rotation=False)

        truth = GroundTruth(
            two_digit=components["two_digit"],
            letter=components["letter"],
            three_digit=components["three_digit"],
            province_code=components["province_code"],
            plate_type=plate_type,
            quad=[[float(px), float(py)] for px, py in quad],
        )
        return scene, truth

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _random_components(rng: random.Random) -> dict[str, str]:
        two = f"{rng.randint(10, 99):02d}"
        three = f"{rng.randint(0, 999):03d}"
        letter = rng.choice(PRIVATE_LETTERS)
        return {
            "two_digit": two,
            "letter": letter,
            "three_digit": three,
            "province_code": "11",
        }

    def _warp_plate(
        self, plate: Image.Image, rng: random.Random
    ) -> tuple[Image.Image, list[tuple[float, float]]]:
        """Random projective distortion of the plate image."""
        w, h = plate.size
        strength = self._config.max_perspective * rng.random()

        def jittered() -> tuple[float, float]:
            return (
                (rng.random() - 0.5) * 2 * strength * w,
                (rng.random() - 0.5) * 2 * strength * h,
            )

        corners = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
        dst = [
            (x + dx, y + dy)
            for (x, y), (dx, dy) in zip(corners, (jittered() for _ in range(4)), strict=True)
        ]

        src_np = np.float32(corners)
        dst_np = np.float32(dst)
        matrix = cv2.getPerspectiveTransform(src_np, dst_np)
        warped = cv2.warpPerspective(
            cv2.cvtColor(np.asarray(plate.convert("RGB")), cv2.COLOR_RGB2BGR),
            matrix,
            (w, h),
            borderValue=(0, 0, 0),
        )
        # clip transparent border by re-masking: keep black background as scene blend
        quad = [(float(x), float(y)) for x, y in dst]
        return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)), quad

    def _skew_plate(
        self, plate: Image.Image, rng: random.Random
    ) -> tuple[Image.Image, list[tuple[float, float]]]:
        """Controlled slant/tilt homography with an exactly tracked quad.

        The top edge is narrowed (tilt) and shifted sideways (slant) while the
        bottom edge keeps its width, so the severity is readable off the quad.
        The plate is warped into a canvas wide enough that no corner clips —
        the ground truth describes the plate and only the plate.

        rng note: called only when ``skew_max > 0``; a disabled knob draws
        nothing, so legacy configurations keep their exact random stream.
        """
        cfg = self._config
        w, h = plate.size
        slant = rng.uniform(0.4, 1.0) * cfg.skew_max * w
        tilt = rng.uniform(0.3, 0.8) * cfg.skew_max
        inset = w * tilt / 2.0

        pad = math.ceil(slant / 2) + 2
        corners = [
            (0.0, 0.0),
            (float(w - 1), 0.0),
            (float(w - 1), float(h - 1)),
            (0.0, float(h - 1)),
        ]
        dst = [
            (pad + inset + slant / 2, 0.0),
            (pad + w - 1.0 - inset + slant / 2, 0.0),
            (pad + w - 1.0 - slant / 2, float(h - 1)),
            (pad - slant / 2, float(h - 1)),
        ]
        matrix = cv2.getPerspectiveTransform(np.float32(corners), np.float32(dst))
        warped = cv2.warpPerspective(
            cv2.cvtColor(np.asarray(plate.convert("RGB")), cv2.COLOR_RGB2BGR),
            matrix,
            (w + 2 * pad, h),
            borderValue=(0, 0, 0),
        )
        image = Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
        if image.width >= cfg.scene_size[0] - 20:
            # keep the placement margins meaningful on small scenes: scale the
            # whole canvas (and the quad with it) instead of clipping corners
            old_w, old_h = image.size
            new_w = cfg.scene_size[0] - 20
            new_h = max(12, int(old_h * new_w / old_w))
            image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
            dst = [(x * new_w / old_w, y * new_h / old_h) for x, y in dst]
        return image, dst

    def _motion_blur_plate(
        self,
        scene: np.ndarray,
        quad: list[list[float]] | list[tuple[float, float]],
        rng: random.Random,
    ) -> np.ndarray:
        """Directional blur restricted to the plate polygon (photometric).

        Kernel length scales with ``motion_blur_max`` and the direction rolls
        a few degrees per sample. Everything outside the plate polygon stays
        sharp, so the detector background is untouched and the quad is
        unaffected. A disabled knob returns the scene untouched without
        consuming any randomness, keeping legacy output byte-identical.
        """
        cfg = self._config
        if cfg.motion_blur_max <= 0:
            return scene
        length = max(3, round(rng.uniform(0.5, 1.0) * cfg.motion_blur_max))
        angle_deg = rng.uniform(-15.0, 15.0)

        kernel = np.zeros((length, length), dtype=np.float32)
        cv2.line(kernel, (0, length // 2), (length - 1, length // 2), 1.0, 1)
        rot = cv2.getRotationMatrix2D(((length - 1) / 2.0, (length - 1) / 2.0), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (length, length))
        total = float(kernel.sum())
        if total <= 0:
            return scene
        kernel /= total

        pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
        x0, y0 = np.floor(pts.min(axis=0)).astype(int)
        x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1 = min(int(x1) + 1, scene.shape[1])
        y1 = min(int(y1) + 1, scene.shape[0])
        if x1 - x0 < 2 or y1 - y0 < 2:
            return scene

        roi = scene[y0:y1, x0:x1]
        blurred = cv2.filter2D(roi, -1, kernel, borderType=cv2.BORDER_REPLICATE)

        mask = np.zeros(scene.shape[:2], dtype=np.float32)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1.0)
        soft = cv2.GaussianBlur(mask, (0, 0), 1.5)[y0:y1, x0:x1, None]

        scene[y0:y1, x0:x1] = (
            blurred.astype(np.float32) * soft + roi.astype(np.float32) * (1.0 - soft)
        ).astype(np.uint8)
        return scene

    def _make_background(self, rng: random.Random, width: int, height: int) -> np.ndarray:
        """Structured, non-uniform scene backgrounds (not plain color)."""
        base = np.zeros((height, width, 3), dtype=np.float32)
        choice = rng.random()
        if choice < 0.45:
            # gradient sky/road-ish
            for row in range(height):
                t = row / height
                base[row, :] = (30 + 60 * t, 40 + 70 * t, 50 + 90 * t)
        elif choice < 0.8:
            # speckled asphalt-like
            base[:] = rng.randint(38, 70)
            noise = np.random.default_rng(rng.randint(0, 2**30)).normal(0, 8, (height, width, 1))
            base += noise
        else:
            # wall-like blocks
            base[:] = rng.randint(60, 110)
            for _ in range(rng.randint(3, 8)):
                x0 = rng.randint(0, width - 1)
                y0 = rng.randint(0, height - 1)
                w = rng.randint(30, width // 2)
                h = rng.randint(20, height // 2)
                shade = rng.randint(30, 90)
                base[y0 : min(height, y0 + h), x0 : min(width, x0 + w)] = shade
        base = np.clip(base, 0, 255).astype(np.uint8)
        # distractor edges (text-like high frequency blocks)
        if rng.random() < 0.5:
            n = rng.randint(2, 6)
            gen = np.random.default_rng(rng.randint(0, 2**30))
            ys = gen.integers(0, height - 8, n)
            xs = gen.integers(0, max(1, width - 60), n)
            for x, y in zip(xs, ys, strict=False):
                block = np.full((6, rng.randint(20, 70), 3), rng.randint(150, 205), dtype=np.uint8)
                region = base[y : y + 6, x : x + block.shape[1]]
                actual = min(region.shape[1], block.shape[1])
                base[y : y + 6, x : x + actual] = block[:, :actual]
        return base

    @staticmethod
    def _rotate_scene(
        scene: np.ndarray, quad: list[tuple[float, float]], angle: float
    ) -> tuple[np.ndarray, list[tuple[float, float]]]:
        """Rotate the scene around its centre and transform the quad with it.

        The image is padded before rotation and cropped back so no dark
        rotation wedges enter the frame.
        """
        h, w = scene.shape[:2]
        pad = int(max(w, h) * 0.12)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        matrix[0, 2] += pad
        matrix[1, 2] += pad
        rotated = cv2.warpAffine(
            scene,
            matrix,
            (w + 2 * pad, h + 2 * pad),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        result = rotated[pad : pad + h, pad : pad + w]

        quad_np = np.array(quad, dtype=np.float32).reshape(-1, 1, 2)
        # transform yields padded-frame coordinates; the result was cropped
        # back to the original frame, so undo the pad offset.
        rotated_quad = cv2.transform(quad_np, matrix).reshape(-1, 2) - float(pad)
        return result, [(float(x), float(y)) for x, y in rotated_quad]

    def _degrade(
        self, scene: np.ndarray, rng: random.Random, *, include_rotation: bool = True
    ) -> np.ndarray:
        """Apply the configured degradation chain to the whole scene."""
        cfg = self._config
        image = Image.fromarray(cv2.cvtColor(scene, cv2.COLOR_BGR2RGB))

        if include_rotation and cfg.rotation_max_deg > 0:
            angle = rng.uniform(-cfg.rotation_max_deg, cfg.rotation_max_deg)
            # upscale -> rotate -> center-crop keeps dark rotation wedges out of frame
            w, h = image.size
            pad = int(max(w, h) * 0.12)
            padded = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (24, 24, 24))
            padded.paste(image, (pad, pad))
            rotated = padded.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
            image = rotated.crop((pad, pad, pad + w, pad + h))

        if cfg.blur and rng.random() < 0.6:
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, cfg.max_blur_px)))

        if cfg.night_probability and rng.random() < cfg.night_probability:
            dark = ImageEnhance.Brightness(image).enhance(0.42)
            blue_shift = ImageEnhance.Color(dark).enhance(0.55)
            image = Image.blend(image, blue_shift, 0.85)

        if cfg.shadow_probability and rng.random() < cfg.shadow_probability:
            image = self._add_shadow(image, rng)

        if cfg.dirt_probability and rng.random() < cfg.dirt_probability:
            image = self._add_dirt(image, rng)

        if cfg.brightness_jitter:
            image = ImageEnhance.Brightness(image).enhance(
                1 + rng.uniform(-cfg.brightness_jitter, cfg.brightness_jitter)
            )
        if cfg.contrast_jitter:
            image = ImageEnhance.Contrast(image).enhance(
                1 + rng.uniform(-cfg.contrast_jitter, cfg.contrast_jitter)
            )

        out = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

        if cfg.noise:
            gen = np.random.default_rng(rng.randint(0, 2**30))
            sigma = cfg.noise_sigma * rng.uniform(0.3, 1.0)
            base = np.asarray(out, dtype=np.float32)
            noise = gen.normal(0, sigma, base.shape).astype(np.float32)
            out = np.clip(base + noise, 0, 255).astype(np.uint8)

        if cfg.compression:
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, cfg.compression_quality])
            if ok:
                decoded = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
                out = np.asarray(decoded) if decoded is not None else out

        return out

    @staticmethod
    def _add_shadow(image: Image.Image, rng: random.Random) -> Image.Image:
        """Diagonal soft shadow overlay."""
        w, h = image.size
        shadow = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(shadow)
        x0 = rng.randint(-w // 3, w)
        draw.polygon(
            [(x0, 0), (x0 + w // 2, 0), (x0 - w // 3 + w // 2, h), (x0 - w // 3, h)], fill=90
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(24))
        black = Image.new("RGB", (w, h), (0, 0, 0))
        return Image.composite(black, image, shadow.point(lambda p: p // 3))

    @staticmethod
    def _add_dirt(image: Image.Image, rng: random.Random) -> Image.Image:
        """Semi-transparent smudges."""
        w, h = image.size
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for _ in range(rng.randint(2, 5)):
            cx, cy = rng.randint(0, w), rng.randint(0, h)
            r = rng.randint(8, 30)
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=(40, 34, 26, rng.randint(60, 130)),
            )
        layer = layer.filter(ImageFilter.GaussianBlur(2))
        base = image.convert("RGBA")
        return Image.alpha_composite(base, layer).convert("RGB")


def generate_dataset(
    output_dir: str | Path,
    count: int,
    seed: int = 42,
    config: GenerationConfig | None = None,
) -> list[GroundTruth]:
    """Write ``count`` PNG images + a labels.json manifest to a directory."""
    import json

    gen = SyntheticPlateGenerator(config)
    out = Path(output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)

    labels: list[dict[str, object]] = []
    truths: list[GroundTruth] = []
    for i in range(count):
        scene, truth = gen.generate(seed, index=i)
        name = f"sample_{i:04d}.png"
        cv2.imwrite(str(out / "images" / name), scene)
        truths.append(truth)
        labels.append(
            {
                "file": f"images/{name}",
                "two_digit": truth.two_digit,
                "letter": truth.letter,
                "three_digit": truth.three_digit,
                "province_code": truth.province_code,
                "plate_type": truth.plate_type,
                "quad": truth.quad,
            }
        )

    with (out / "labels.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "seed": seed,
                "count": count,
                "note": "Synthetic samples generated by Pelak — not real-world data.",
                "items": labels,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    return truths


__all__ = [
    "GenerationConfig",
    "GroundTruth",
    "SyntheticPlateGenerator",
    "generate_dataset",
]
