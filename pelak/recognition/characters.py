"""Character inventory helpers for the constrained Iranian plate grammar."""

from __future__ import annotations

from pelak.normalization import ASCII_DIGITS, PERSIAN_DIGITS
from pelak.parsing.iranian_plate import load_domain_data

# Digits: internal canonical form is ASCII; Persian forms are for rendering.
DIGITS_ASCII = ASCII_DIGITS
DIGITS_PERSIAN = PERSIAN_DIGITS


def plate_letters() -> tuple[str, ...]:
    """All letters used on Iranian plates (any category), canonical forms."""
    return tuple(sorted(load_domain_data().all_letters))


def private_letters() -> tuple[str, ...]:
    """Letters used on private-car plates only."""
    return tuple(sorted(load_domain_data().private_letters))


def recognition_alphabet(persian_digits: bool = True) -> tuple[str, ...]:
    """The closed glyph set the OCR engine has to discriminate.

    A constrained alphabet (10 digits + ~25 letters) is the key advantage of
    domain-specific OCR over generic text recognition.
    """
    digits = DIGITS_PERSIAN if persian_digits else DIGITS_ASCII
    return tuple(digits) + plate_letters()
