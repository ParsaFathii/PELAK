"""Standalone validators reusable outside the parser.

While `IranianPlateParser.validate` grades a full outcome, these functions
validate individual structural facts and are used by tests, the API layer,
and quality tooling.
"""

from __future__ import annotations

from pelak.domain.enums import PlateType, ValidationState
from pelak.parsing.iranian_plate import load_domain_data
from pelak.parsing.schema import PlateComponents


def is_valid_letter(letter: str) -> bool:
    """True when ``letter`` is used on Iranian plates (any category)."""
    return letter in load_domain_data().all_letters


def is_private_letter(letter: str) -> bool:
    """True when ``letter`` belongs to the ordinary private-car set."""
    return letter in load_domain_data().private_letters


def province_candidates(code: str) -> list[str]:
    """Province names that share the given 2-digit code (may be several)."""
    if not code.isdigit():
        return []
    return load_domain_data().code_to_provinces.get(int(code), [])


def letter_category(letter: str) -> str | None:
    """Category string for a plate letter, or None."""
    return load_domain_data().letter_categories.get(letter)


def category_plate_type(letter: str) -> PlateType:
    """`PlateType` for a middle letter (UNKNOWN when not mapped)."""
    category = letter_category(letter)
    return PlateType(category) if category else PlateType.UNKNOWN


def components_state(components: PlateComponents) -> ValidationState:
    """Validation grade for components without running the full parser."""
    if components.two_digit and components.letter and components.three_digit:
        if components.province_code:
            return ValidationState.VALID
        return ValidationState.UNCERTAIN
    if components.two_digit or components.three_digit:
        return ValidationState.UNCERTAIN
    return ValidationState.INVALID
