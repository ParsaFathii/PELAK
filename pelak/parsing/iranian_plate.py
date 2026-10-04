"""Iranian plate parser.

Converts normalised OCR output into `PlateComponents`, validates it against
the real Iranian plate grammar, and resolves category/province metadata.

Grammar (verified against Persian Wikipedia «پلاک خودرو در ایران»):

    [2 digits] [letter] [3 digits] [2-digit province code]

The letter set is category-specific — see `pelak/parsing/data/letters.yaml`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from pelak.domain.enums import PlateType, ValidationState
from pelak.domain.models import OCRCharacter
from pelak.normalization import normalize_letter, normalize_plate_text
from pelak.parsing.schema import PROVINCE_CODE_MAX, PROVINCE_CODE_MIN, PlateComponents
from pelak.utils.paths import asset_path

# ---------------------------------------------------------------------------
# Data loading (package data, cached)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlateDomainData:
    """Immutable domain reference data loaded from YAML."""

    private_letters: frozenset[str]
    letter_categories: dict[str, str]
    code_to_provinces: dict[int, list[str]]

    @property
    def all_letters(self) -> frozenset[str]:
        return frozenset(self.letter_categories) | self.private_letters


@lru_cache(maxsize=1)
def load_domain_data() -> PlateDomainData:
    """Load and cache letters/provinces reference data."""
    with (asset_path("parsing", "data", "letters.yaml")).open(encoding="utf-8") as fh:
        letters_doc = yaml.safe_load(fh)
    with (asset_path("parsing", "data", "provinces.yaml")).open(encoding="utf-8") as fh:
        provinces_doc = yaml.safe_load(fh)

    letter_categories = {
        normalize_letter(str(k)): str(v) for k, v in letters_doc["letter_categories"].items()
    }
    private_letters = frozenset(normalize_letter(ch) for ch in letters_doc["private_letters"])
    # private letters implicitly map to the private category
    for ch in private_letters:
        letter_categories.setdefault(ch, "private")

    code_to_provinces: dict[int, list[str]] = {}
    for province, codes in provinces_doc["provinces"].items():
        for code in codes:
            code_to_provinces.setdefault(int(code), []).append(str(province))

    return PlateDomainData(
        private_letters=private_letters,
        letter_categories=letter_categories,
        code_to_provinces=code_to_provinces,
    )


# ---------------------------------------------------------------------------
# Parse outcome
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ParseOutcome:
    """Result of parsing + validating one OCR reading."""

    components: PlateComponents
    validation: ValidationState = ValidationState.UNCERTAIN
    parser_confidence: float = 0.0
    plate_type: PlateType = PlateType.UNKNOWN
    type_inferred: bool = False
    issues: list[str] = field(default_factory=list)

    @property
    def canonical(self) -> str:
        return self.components.canonical()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_FULL_PATTERN = re.compile(r"^(\d{2,})([^\d]{1,2})(\d{3})(\d{2})$")
_MAIN_PATTERN = re.compile(r"^(\d{2})([^\d]{1})(\d{3})$")
_DIGITS_ONLY = re.compile(r"^\d+$")


class IranianPlateParser:
    """Stateless, thread-safe parser for Iranian car plates."""

    def __init__(self) -> None:
        self._data = load_domain_data()

    # -- public API ---------------------------------------------------------

    def parse_text(self, raw_text: str) -> ParseOutcome:
        """Parse, classify and validate a flat OCR'd string in one call."""
        normalized = normalize_plate_text(raw_text)
        if not normalized:
            outcome = ParseOutcome(components=PlateComponents())
            outcome.issues.append("empty input")
            outcome.validation = ValidationState.INVALID
            return outcome
        return self.validate(self.classify_type(self._parse_flat(normalized)))

    def parse_characters(self, characters: list[OCRCharacter]) -> ParseOutcome:
        """Parse, classify and validate zone-tagged OCR characters in one call.

        Characters are split into `main` and `province` zones by the OCR
        backend; each zone is parsed independently which avoids the ambiguity
        of flat concatenation.
        """
        main = [c for c in characters if c.zone == "main"]
        province = [c for c in characters if c.zone == "province"]

        main_text = "".join(c.char for c in sorted(main, key=lambda c: c.x_center))
        province_text = "".join(c.char for c in sorted(province, key=lambda c: c.x_center))

        main_norm = normalize_plate_text(main_text)
        province_norm = normalize_plate_text(province_text)

        outcome = self._parse_main(main_norm)
        if province_norm:
            self._apply_province(outcome, province_norm)
        elif not outcome.issues:
            outcome.issues.append("province code missing")
        return self.validate(self.classify_type(outcome))

    # -- internals -----------------------------------------------------------

    def _parse_flat(self, text: str) -> ParseOutcome:
        """Parse a flat string where main body and province are concatenated."""
        match = _FULL_PATTERN.match(text)
        if match:
            two_digit, letter, three_digit, province = match.groups()
            if len(two_digit) != 2:
                return self._invalid(f"digit group too long: {two_digit}")
            components = PlateComponents(
                two_digit=two_digit,
                letter=normalize_letter(letter),
                three_digit=three_digit,
            )
            outcome = ParseOutcome(components=components)
            self._apply_province(outcome, province)
            return outcome
        match = _MAIN_PATTERN.match(text)
        if match:
            two_digit, letter, three_digit = match.groups()
            components = PlateComponents(
                two_digit=two_digit,
                letter=normalize_letter(letter),
                three_digit=three_digit,
            )
            outcome = ParseOutcome(components=components)
            outcome.issues.append("province code missing")
            return outcome
        return self._parse_main(text)

    def _parse_main(self, text: str) -> ParseOutcome:
        """Parse only the main body (``NN L NNN``)."""
        match = _MAIN_PATTERN.match(text)
        if not match:
            return self._invalid(f"unparsable plate body: {text!r}")
        two_digit, letter, three_digit = match.groups()
        components = PlateComponents(
            two_digit=two_digit,
            letter=normalize_letter(letter),
            three_digit=three_digit,
        )
        return ParseOutcome(components=components)

    def _apply_province(self, outcome: ParseOutcome, province_text: str) -> None:
        if not _DIGITS_ONLY.match(province_text) or len(province_text) != 2:
            outcome.issues.append(f"invalid province code: {province_text!r}")
            return
        outcome.components.province_code = province_text
        names = self._data.code_to_provinces.get(int(province_text), [])
        outcome.components.province_names = names
        if not names:
            outcome.issues.append(f"unknown province code: {province_text}")

    def _invalid(self, reason: str) -> ParseOutcome:
        outcome = ParseOutcome(components=PlateComponents())
        outcome.validation = ValidationState.INVALID
        outcome.issues.append(reason)
        return outcome

    # -- classification ------------------------------------------------------

    def classify_type(
        self, outcome: ParseOutcome, *, color_hint: PlateType | None = None
    ) -> ParseOutcome:
        """Attach plate category from the middle letter (authoritative).

        A colour hint (from the detector/OCR stage) may refine military-style
        subcategories but is always marked as inferred.
        """
        outcome.plate_type = PlateType.UNKNOWN
        outcome.type_inferred = False

        letter = outcome.components.letter
        if not letter:
            if color_hint is not None:
                outcome.plate_type = color_hint
                outcome.type_inferred = True
            return outcome

        category = self._data.letter_categories.get(letter)
        if category is None:
            if color_hint is not None:
                outcome.plate_type = color_hint
                outcome.type_inferred = True
            return outcome
        outcome.plate_type = PlateType(category)
        return outcome

    # -- validation ----------------------------------------------------------

    def validate(self, outcome: ParseOutcome) -> ParseOutcome:
        """Grade an outcome as VALID / UNCERTAIN / INVALID with reasons.

        Deliberately non-destructive: uncertain results are kept, not rejected.
        """
        issues: list[str] = list(outcome.issues)
        components = outcome.components

        if not components.two_digit:
            issues.append("missing 2-digit group")
        if not components.letter:
            issues.append("missing middle letter")
        elif components.letter not in self._data.all_letters:
            issues.append(f"letter not used on Iranian plates: {components.letter!r}")
        if not components.three_digit:
            issues.append("missing 3-digit group")
        if not components.province_code:
            issues.append("missing province code")
        elif (
            not PROVINCE_CODE_MIN <= int(components.province_code) <= PROVINCE_CODE_MAX
            if components.province_code.isdigit()
            else False
        ):
            issues.append(f"province code out of range: {components.province_code}")

        hard_fail_keywords = ("unparsable", "not used on Iranian plates", "invalid province")
        hard_fail = any(kw in issue for issue in issues for kw in hard_fail_keywords)
        if hard_fail or not (components.two_digit or components.three_digit):
            outcome.validation = ValidationState.INVALID
        elif issues:
            outcome.validation = ValidationState.UNCERTAIN
        else:
            outcome.validation = ValidationState.VALID

        outcome.issues = issues
        outcome.parser_confidence = self._parser_confidence(outcome)
        return outcome

    @staticmethod
    def _parser_confidence(outcome: ParseOutcome) -> float:
        """Explainable structural completeness score in [0, 1]."""
        components = outcome.components
        score = 0.0
        if components.two_digit:
            score += 0.25
        if components.letter:
            score += 0.25
        if components.three_digit:
            score += 0.30
        if components.province_code:
            score += 0.20
        if outcome.validation is ValidationState.VALID:
            score = min(score, 1.0)
        elif outcome.validation is ValidationState.INVALID:
            # Structurally filled but grammatically broken: halve the score
            # so downstream confidence aggregation can react to it.
            score = min(score * 0.5, 0.5)
        return round(score, 4)
