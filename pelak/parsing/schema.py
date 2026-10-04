"""Serialisable plate components and canonical formatting.

The logical structure of an Iranian car plate is::

    [2 digits] [letter] [3 digits] [2-digit province code]

Physical rendering (single row for cars, two rows for motorcycles) is a
*presentation* concern and lives in the renderers/annotators, not here.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pelak.normalization import DigitStyle, normalize_digits

PROVINCE_CODE_MIN = 10
PROVINCE_CODE_MAX = 99


class PlateComponents(BaseModel):
    """Logical components of an Iranian plate.

    All digits are stored as ASCII internally; use `to_persian()` for display.
    """

    model_config = ConfigDict(extra="forbid")

    two_digit: str = Field(default="", description="Left 2-digit group.")
    letter: str = Field(default="", description="Middle letter (or D/S for diplomatic).")
    three_digit: str = Field(default="", description="Right 3-digit group.")
    province_code: str = Field(default="", description="2-digit province box value.")
    province_names: list[str] = Field(default_factory=list, description="Candidate provinces.")

    @field_validator("two_digit")
    @classmethod
    def _check_two_digit(cls, value: str) -> str:
        if value and (not value.isdigit() or len(value) != 2):
            msg = f"two_digit must be exactly 2 ASCII digits, got {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("three_digit")
    @classmethod
    def _check_three_digit(cls, value: str) -> str:
        if value and (not value.isdigit() or len(value) != 3):
            msg = f"three_digit must be exactly 3 ASCII digits, got {value!r}"
            raise ValueError(msg)
        return value

    @field_validator("province_code")
    @classmethod
    def _check_province(cls, value: str) -> str:
        if value:
            if not value.isdigit() or len(value) != 2:
                msg = f"province_code must be exactly 2 ASCII digits, got {value!r}"
                raise ValueError(msg)
            code = int(value)
            if not PROVINCE_CODE_MIN <= code <= PROVINCE_CODE_MAX:
                msg = f"province_code {code} outside known range 10-99"
                raise ValueError(msg)
        return value

    @property
    def is_complete(self) -> bool:
        return bool(self.two_digit and self.letter and self.three_digit and self.province_code)

    def canonical(self) -> str:
        """Canonical ASCII representation, e.g. ``22B384|11``-style flat text.

        Format: ``22ب384-11`` (letter kept, digits ASCII). This is the key
        used for tracking/deduplication.
        """
        parts = (self.two_digit, self.letter, self.three_digit)
        body = "".join(parts)
        if self.province_code:
            return f"{body}-{self.province_code}"
        return body

    def to_persian(self) -> str:
        """Persian-digit display form, e.g. ``۲۲ب۳۸۴-۱۱``."""
        return normalize_digits(self.canonical(), DigitStyle.PERSIAN)

    def display(self, persian: bool = False) -> str:
        """Human-friendly rendering."""
        return self.to_persian() if persian else self.canonical()
