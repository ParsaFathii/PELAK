"""Temporal voting tests: synthetic sequences with planted per-frame errors."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pelak.config.schemas import TrackingConfig
from pelak.domain.models import BBox, Detection
from pelak.tracking.iou_tracker import Track, stabilised_reading
from pelak.tracking.voting import best_frame_vote, char_position_vote


def _det(conf: float = 0.9) -> Detection:
    return Detection(bbox=BBox(0, 0, 100, 30), confidence=conf)


def _track(readings: list[tuple[str, float]]) -> Track:
    track = Track(track_id=1, last_detection=_det(), first_frame=1, last_frame=1)
    for text, conf in readings:
        track.register_reading(text, conf)
    return track


# Issue #8 scenario: the plate is "22ب384-11"; frames disagree on one or
# two characters. >=2 frames are wrong but the majority is right.
SCATTERED = [
    ("22ب384-11", 0.7),
    ("22ب384-11", 0.8),
    ("22ن384-11", 0.6),
    ("22ب385-11", 0.65),
]


class TestCharPositionVote:
    def test_majority_recovers_scattered_errors(self) -> None:
        text, agreement = char_position_vote(SCATTERED)
        assert text == "22ب384-11"
        assert agreement == 0.9495

    def test_confidence_weight_beats_plain_majority(self) -> None:
        # One high-confidence correct read vs two low-confidence wrong
        # reads: an unweighted vote would pick ن, the weighted one must not.
        readings = [("22ب384-11", 0.95), ("22ن384-11", 0.30), ("22ن384-11", 0.30)]
        text, agreement = char_position_vote(readings)
        assert text == "22ب384-11"
        assert agreement == 0.957

    def test_dropped_character_is_pooled_out(self) -> None:
        # A frame that dropped the '-' must not shift every later position;
        # it is excluded via the modal-length pool, so the unanimous reads
        # vote to full agreement.
        readings = [
            ("22ب384-11", 0.8),
            ("22ب384-11", 0.75),
            ("22ب3841", 0.6),
            ("22ب384-11", 0.7),
        ]
        text, agreement = char_position_vote(readings)
        assert text == "22ب384-11"
        assert agreement == 1.0

    def test_ties_are_deterministic(self) -> None:
        text, _ = char_position_vote([("11", 0.5), ("1ن", 0.5)])
        assert text == "11"

    def test_zero_weights_fall_back_to_unweighted(self) -> None:
        text, agreement = char_position_vote([("22ب384-11", 0.0), ("22ن384-11", 0.0)])
        assert text == "22ب384-11"
        assert agreement == 0.9444

    def test_empty_and_single_read(self) -> None:
        assert char_position_vote([]) == ("", 0.0)
        assert char_position_vote([("", 0.9)]) == ("", 0.0)
        assert char_position_vote([("22ب384-11", 0.9)]) == ("22ب384-11", 1.0)


class TestPerFrameVote:
    def test_best_confidence_frame_wins(self) -> None:
        readings = [("22ب384-11", 0.55), ("22ن384-11", 0.90), ("22ب384-11", 0.60)]
        text, agreement = best_frame_vote(readings)
        assert text == "22ن384-11"
        assert agreement == 0.439

    def test_ties_keep_the_earliest_frame(self) -> None:
        text, _ = best_frame_vote([("22ب384-11", 0.7), ("22ن384-11", 0.7)])
        assert text == "22ب384-11"

    def test_empty(self) -> None:
        assert best_frame_vote([]) == ("", 0.0)
        assert best_frame_vote([("", 0.9)]) == ("", 0.0)


class TestStabilisedReadingModes:
    def test_default_mode_is_track(self) -> None:
        text, agreement = stabilised_reading(_track(SCATTERED))
        assert text == "22ب384-11"
        assert agreement == 0.9495

    def test_per_frame_mode_takes_best_single_frame(self) -> None:
        readings = [("22ب384-11", 0.55), ("22ن384-11", 0.90), ("22ب384-11", 0.60)]
        text, _ = stabilised_reading(_track(readings), mode="per-frame")
        assert text == "22ن384-11"

    def test_legacy_exact_majority_still_passes(self) -> None:
        # The pre-voting-module behaviour (consistent reads win outright)
        # must survive unchanged for identical strings.
        readings = [("22ب384-11", 0.7), ("22ب384-11", 0.8), ("22ب384-11", 0.9)]
        text, agreement = stabilised_reading(_track(readings))
        assert text == "22ب384-11"
        assert agreement == 1.0


class TestConfig:
    def test_vote_defaults_to_track(self) -> None:
        assert TrackingConfig().vote == "track"

    def test_unknown_mode_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TrackingConfig(vote="median")
