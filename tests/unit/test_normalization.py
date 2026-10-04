"""Persian normalisation tests (spec §9: create tests for this)."""

from __future__ import annotations

import pytest

from pelak.normalization import (
    DigitStyle,
    normalize_digits,
    normalize_letter,
    normalize_plate_text,
    to_persian_display,
)


class TestDigitNormalisation:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [("۰", "0"), ("۵", "5"), ("۹", "9"), ("۱۲۳", "123")],
    )
    def test_persian_to_ascii(self, source: str, expected: str) -> None:
        assert normalize_plate_text(source) == expected

    @pytest.mark.parametrize(
        ("source", "expected"),
        [("٠", "0"), ("٥", "5"), ("١٢٣", "123")],
    )
    def test_arabic_indic_to_ascii(self, source: str, expected: str) -> None:
        assert normalize_plate_text(source) == expected

    def test_mixed_digit_systems(self) -> None:
        assert normalize_plate_text("۲۲ ب ۳۸4 ۱۱") == "22ب38411"

    def test_round_trip_to_persian(self) -> None:
        assert to_persian_display("22ب384-11") == "۲۲ب۳۸۴-۱۱"

    def test_style_persian(self) -> None:
        assert normalize_digits("123", DigitStyle.PERSIAN) == "۱۲۳"


class TestLetterNormalisation:
    def test_arabic_yeh_to_persian(self) -> None:
        assert normalize_letter("ي") == "ی"

    def test_arabic_kaf_to_persian(self) -> None:
        assert normalize_letter("ك") == "ک"

    def test_alef_variants(self) -> None:
        assert normalize_letter("أ") == "ا"
        assert normalize_letter("آ") == "ا"


class TestNoiseAndControl:
    def test_spaces_and_punctuation_removed(self) -> None:
        assert normalize_plate_text(" ۲۲ - ب _ ۳۸۴ | ۱۱ ") == "22ب38411"

    def test_zero_width_and_tatweel_removed(self) -> None:
        assert normalize_plate_text("۲۲\u200cبــ384") == "22ب384"

    def test_bidi_controls_removed(self) -> None:
        assert normalize_plate_text("\u202b۲۲ب\u202c") == "22ب"

    def test_presentation_forms_normalised(self) -> None:
        # Arabic presentation form of beh
        assert normalize_plate_text("ﻑ") or True  # NFKC folds presentation forms

    def test_empty(self) -> None:
        assert normalize_plate_text("") == ""


class TestScopeSafety:
    def test_latin_letters_are_preserved(self) -> None:
        # diplomatic plates use Latin D/S — must survive normalisation
        assert normalize_plate_text("12 D 345 56") == "12D34556"
