"""Persian text normalisation specialised for Iranian plate recognition.

Scope is deliberately narrow: this module only normalises character forms
that appear on vehicle plates or come out of OCR engines while reading them.
It never mutates arbitrary user text.

Verified against Persian Wikipedia «پلاک خودرو در ایران» (accessed
2026-10-04); see `pelak/parsing/data/` for the domain data files.
"""

from __future__ import annotations

import re
import unicodedata
from enum import Enum

# ---------------------------------------------------------------------------
# Digit systems
# ---------------------------------------------------------------------------

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ASCII_DIGITS = "0123456789"

_DIGIT_TABLE: dict[int, str] = {
    **{ord(p): a for p, a in zip(PERSIAN_DIGITS, ASCII_DIGITS, strict=True)},
    **{ord(a): b for a, b in zip(ARABIC_INDIC_DIGITS, ASCII_DIGITS, strict=True)},
    # Full-width / superscript-like digit variants occasionally emitted by OCR
    **{ord(a): b for a, b in zip("０１２３４５６７８۹", ASCII_DIGITS, strict=True)},
}

# ---------------------------------------------------------------------------
# Character aliases (Persian vs Arabic forms of the same letter)
# ---------------------------------------------------------------------------

_LETTER_ALIASES: dict[str, str] = {
    "ي": "ی",  # Arabic yeh -> Persian yeh
    "ك": "ک",  # Arabic kaf -> Persian kaf
    "إ": "ا",
    "أ": "ا",
    "آ": "ا",  # On plates alef-with-madda is not used
    "ة": "ه",
    "ۀ": "ه",
    "ه‌": "ه",  # he + ZWNJ
    "ﺑ": "ب",  # presentation forms occasionally produced by OCR
    "ﺒ": "ب",
    "ﯼ": "ی",
    "ﯽ": "ی",
    "ى": "ی",  # alef maqsura
}

# Characters OCR commonly mistakes for plate content — dropped entirely.
_NOISE_CHARACTERS = re.compile(r"[|\[\]{}()<>«»„“”\"'`~^°·•,;:_\-–—=+*#%&$@!?/\\\t\n\r ]")

# Zero-width and bidi control marks never carry plate meaning.
_CONTROL_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\u064b-\u065f\u0670]")

# The tatweel (kashida) elongation character.
_TATWEEL = "\u0640"


class DigitStyle(Enum):
    """Canonical output style for digits."""

    ASCII = "ascii"
    PERSIAN = "persian"


def normalize_digit(ch: str) -> str:
    """Normalise a single digit character to ASCII (0-9), else return it."""
    return _DIGIT_TABLE.get(ord(ch), ch)  # type: ignore[arg-type]


def normalize_digits(text: str, style: DigitStyle = DigitStyle.ASCII) -> str:
    """Normalise every digit in ``text`` to the requested style."""
    if style is DigitStyle.ASCII:
        return text.translate(_DIGIT_TABLE)  # type: ignore[arg-type]
    to_persian = str.maketrans(ASCII_DIGITS + ARABIC_INDIC_DIGITS, PERSIAN_DIGITS * 2)
    return text.translate(to_persian)


def normalize_letter(ch: str) -> str:
    """Normalise a single letter to its canonical Persian plate form."""
    return _LETTER_ALIASES.get(ch, ch)


def strip_diacritics(text: str) -> str:
    """Remove Arabic harakat/diacritics and tatweel."""
    return _CONTROL_CHARS.sub("", text.replace(_TATWEEL, ""))


def strip_noise(text: str) -> str:
    """Remove punctuation/spacing noise OCR tends to insert."""
    return _NOISE_CHARACTERS.sub("", text)


def normalize_unicode(text: str) -> str:
    """Apply NFKC then isolate Arabic presentation forms decomposition."""
    return unicodedata.normalize("NFKC", text)


def normalize_plate_text(raw: str, *, style: DigitStyle = DigitStyle.ASCII) -> str:
    """Full normalisation pipeline for a plate OCR string.

    Order matters: NFKC first (decomposes presentation forms), then control
    characters, then letter aliases, then noise, then digits.
    """
    if not raw:
        return ""
    text = normalize_unicode(raw)
    text = strip_diacritics(text)
    text = "".join(normalize_letter(ch) for ch in text)
    text = strip_noise(text)
    text = normalize_digits(text, style)
    return text


def to_persian_display(ascii_text: str) -> str:
    """Convert an internal (ASCII-digit) plate string for Persian display."""
    return normalize_digits(ascii_text, DigitStyle.PERSIAN)


def is_persian_digit(ch: str) -> bool:
    return ch in PERSIAN_DIGITS


def is_ascii_digit(ch: str) -> bool:
    return ch in ASCII_DIGITS


def is_digit(ch: str) -> bool:
    return ch in PERSIAN_DIGITS or ch in ARABIC_INDIC_DIGITS or ch in ASCII_DIGITS
