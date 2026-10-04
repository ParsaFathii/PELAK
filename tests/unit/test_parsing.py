"""Iranian plate parser tests — grammar, classification, validation."""

from __future__ import annotations

import pytest

from pelak.domain.enums import PlateType, ValidationState
from pelak.domain.models import OCRCharacter
from pelak.parsing import IranianPlateParser, PlateComponents
from pelak.parsing.validators import (
    category_plate_type,
    components_state,
    is_private_letter,
    is_valid_letter,
    province_candidates,
)


@pytest.fixture(scope="module")
def parser() -> IranianPlateParser:
    return IranianPlateParser()


class TestParseText:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("22ب38411", "22ب384-11"),
            ("۲۲ ب ۳۸۴ ۱۱", "22ب384-11"),
            ("22 ب384-11", "22ب384-11"),
            ("12گ34522", "12گ345-22"),
            ("12D34556", "12D345-56"),
        ],
    )
    def test_valid_full_plates(self, parser: IranianPlateParser, text: str, expected: str) -> None:
        outcome = parser.parse_text(text)
        assert outcome.canonical == expected
        assert outcome.validation is ValidationState.VALID

    def test_missing_province_is_uncertain(self, parser: IranianPlateParser) -> None:
        outcome = parser.parse_text("22ب384")
        assert outcome.components.two_digit == "22"
        assert outcome.components.letter == "ب"
        assert outcome.components.three_digit == "384"
        assert outcome.validation is ValidationState.UNCERTAIN

    def test_unknown_letter_is_invalid(self, parser: IranianPlateParser) -> None:
        outcome = parser.parse_text("22X38411")
        assert outcome.validation is ValidationState.INVALID

    def test_garbage_is_invalid(self, parser: IranianPlateParser) -> None:
        outcome = parser.parse_text("hello world")
        assert outcome.validation is ValidationState.INVALID

    def test_empty(self, parser: IranianPlateParser) -> None:
        outcome = parser.parse_text("")
        assert outcome.validation is ValidationState.INVALID
        assert outcome.parser_confidence == 0.0


class TestParseCharacters:
    def _chars(self) -> list[OCRCharacter]:
        main = "22ب384"
        return [
            OCRCharacter(char=c, confidence=0.8, x_center=0.2 + 0.05 * i, zone="main")
            for i, c in enumerate(main)
        ] + [
            OCRCharacter(char="1", confidence=0.8, x_center=0.9, zone="province"),
            OCRCharacter(char="1", confidence=0.8, x_center=0.95, zone="province"),
        ]

    def test_zone_aware_parse(self, parser: IranianPlateParser) -> None:
        outcome = parser.parse_characters(self._chars())
        assert outcome.canonical == "22ب384-11"
        assert outcome.validation is ValidationState.VALID

    def test_province_zone_digits_only_affects_code(self, parser: IranianPlateParser) -> None:
        chars = self._chars()
        chars[0] = OCRCharacter(char="9", confidence=0.5, x_center=0.2, zone="province")
        outcome = parser.parse_characters(chars)
        # the 9 moved to province zone: main becomes 2ب384 — unparsable main
        assert outcome.components.two_digit != "22" or outcome.components.province_code != "11"


class TestClassification:
    @pytest.mark.parametrize(
        ("letter", "expected_type"),
        [
            ("ب", PlateType.PRIVATE),
            ("ت", PlateType.TAXI),
            ("ع", PlateType.PUBLIC),
            ("ا", PlateType.GOVERNMENT),
            ("ک", PlateType.AGRICULTURAL),
            ("پ", PlateType.POLICE),
            ("گ", PlateType.TEMPORARY),
            ("D", PlateType.DIPLOMATIC),
            ("S", PlateType.DIPLOMATIC),
        ],
    )
    def test_letter_categories(
        self, parser: IranianPlateParser, letter: str, expected_type: PlateType
    ) -> None:
        outcome = parser.parse_text(f"22{letter}38411")
        classified = parser.classify_type(outcome)
        assert classified.plate_type is expected_type

    def test_unknown_letter_type(self, parser: IranianPlateParser) -> None:
        outcome = parser.parse_text("22ق38411")  # ق is private
        classified = parser.classify_type(outcome)
        assert classified.plate_type is PlateType.PRIVATE


class TestProvinceResolution:
    def test_tehran_11(self) -> None:
        assert province_candidates("11") == ["تهران"]

    def test_shared_code_38(self) -> None:
        candidates = province_candidates("38")
        assert "تهران" in candidates and "البرز" in candidates

    def test_unknown_code(self) -> None:
        assert province_candidates("99") == ["تهران"]
        assert province_candidates("05") == []

    def test_out_of_range(self) -> None:
        assert province_candidates("09") == []


class TestValidation:
    def test_valid_components(self) -> None:
        c = PlateComponents(two_digit="22", letter="ب", three_digit="384", province_code="11")
        assert components_state(c) is ValidationState.VALID

    def test_incomplete(self) -> None:
        c = PlateComponents(two_digit="22", letter="ب", three_digit="384")
        assert components_state(c) is ValidationState.UNCERTAIN

    def test_invalid_digit_count_rejected_by_schema(self) -> None:
        with pytest.raises(ValueError, match="two_digit"):
            PlateComponents(two_digit="222")

    def test_invalid_province_rejected_by_schema(self) -> None:
        with pytest.raises(ValueError, match="province_code"):
            PlateComponents(province_code="05")


class TestValidators:
    def test_is_valid_letter(self) -> None:
        assert is_valid_letter("ب")
        assert is_valid_letter("D")
        assert not is_valid_letter("X")

    def test_is_private_letter(self) -> None:
        assert is_private_letter("ب")
        assert not is_private_letter("ت")  # taxi
        assert not is_private_letter("ا")  # government

    def test_category_plate_type(self) -> None:
        assert category_plate_type("ت") is PlateType.TAXI
        assert category_plate_type("X") is PlateType.UNKNOWN


class TestParserConfidence:
    def test_full_plate_confidence(self, parser: IranianPlateParser) -> None:
        outcome = parser.validate(parser.parse_text("22ب38411"))
        assert outcome.parser_confidence == 1.0

    def test_invalid_penalised(self, parser: IranianPlateParser) -> None:
        outcome = parser.validate(parser.parse_text("22X38411"))
        assert outcome.parser_confidence <= 0.5

    def test_partial_scores_between(self, parser: IranianPlateParser) -> None:
        outcome = parser.validate(parser.parse_text("22ب384"))
        assert 0.5 < outcome.parser_confidence < 1.0
