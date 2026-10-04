"""Tracker tests: matching, lifecycle, temporal voting."""

from __future__ import annotations

from pelak.config.schemas import TrackingConfig
from pelak.domain.models import BBox, Detection
from pelak.tracking.iou_tracker import IoUTracker, Track, stabilised_reading


def _det(x: float, y: float, conf: float = 0.9) -> Detection:
    return Detection(bbox=BBox(x, y, x + 100, y + 30), confidence=conf)


class TestMatching:
    def test_track_follows_motion(self) -> None:
        tracker = IoUTracker(TrackingConfig())
        tracker.update([_det(100, 100)], frame_index=1)
        tracker.update([_det(108, 102)], frame_index=2)
        assert len(tracker.tracks) == 1
        assert tracker.tracks[0].hits == 2
        assert tracker.tracks[0].state == "confirmed"

    def test_far_detections_spawn_new_tracks(self) -> None:
        tracker = IoUTracker(TrackingConfig())
        tracker.update([_det(0, 0)], frame_index=1)
        tracker.update([_det(500, 400)], frame_index=2)
        assert len(tracker.tracks) == 2

    def test_one_to_one_within_frame(self) -> None:
        tracker = IoUTracker(TrackingConfig())
        matches = tracker.update([_det(0, 0), _det(5, 5)], frame_index=1)
        # two detections heavily overlapping must not share a track
        assert len(matches) == 2

    def test_lost_tracks_expire(self) -> None:
        tracker = IoUTracker(TrackingConfig(max_lost_frames=2))
        tracker.update([_det(100, 100)], frame_index=1)
        for frame in range(2, 6):
            tracker.update([], frame_index=frame)
        assert tracker.tracks == []


class TestTemporalVoting:
    def test_majority_wins(self) -> None:
        track = Track(track_id=1, last_detection=_det(0, 0), first_frame=1, last_frame=1)
        track.register_reading("22ب384-11", 0.7)
        track.register_reading("22ب384-11", 0.8)
        track.register_reading("22ب384-11", 0.9)
        track.register_reading("22ن384-11", 0.6)
        text, agreement = stabilised_reading(track)
        assert text == "22ب384-11"
        assert agreement > 0.75

    def test_no_readings(self) -> None:
        track = Track(track_id=1, last_detection=_det(0, 0), first_frame=1, last_frame=1)
        assert stabilised_reading(track) == ("", 0.0)

    def test_empty_readings_ignored(self) -> None:
        track = Track(track_id=1, last_detection=_det(0, 0), first_frame=1, last_frame=1)
        track.register_reading("", 0.9)
        track.register_reading("22ب384-11", 0.5)
        text, _ = stabilised_reading(track)
        assert text == "22ب384-11"
