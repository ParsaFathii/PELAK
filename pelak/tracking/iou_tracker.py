"""IoU-based multi-object tracker with temporal plate voting.

Design (ADR-006, docs/architecture/tracking.md):

* greedy IoU matching between last-known boxes and new detections;
* track lifecycle: TENTATIVE -> CONFIRMED -> LOST (removed after
  `max_lost_frames` without a match);
* every OCR reading of a track is recorded and the final stabilised text is
  the majority vote over normalised readings, weighted by confidence.

A full ByteTrack-style motion model is deliberately NOT used: plate motion
between sampled frames is dominated by camera/vehicle geometry, and greedy
IoU on consecutive sampled frames is sufficient for the documented
frame-sampling rates. Keeping the tracker dependency-free also avoids
licensing/weight of external trackers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from pelak.config.schemas import TrackingConfig
from pelak.domain.models import Detection


@dataclass(slots=True)
class Track:
    """Internal mutable track state."""

    track_id: int
    last_detection: Detection
    first_frame: int
    last_frame: int
    hits: int = 1
    lost_frames: int = 0
    readings: list[tuple[str, float]] = field(default_factory=list)
    best_confidence: float = 0.0
    state: str = "tentative"
    best_plate: object | None = None
    """Best PlateResult observed on this track (video mode)."""
    best_frame: int = -1

    def register_reading(self, text: str, confidence: float) -> None:
        if text:
            self.readings.append((text, confidence))
            if confidence > self.best_confidence:
                self.best_confidence = confidence


def stabilised_reading(track: Track) -> tuple[str, float]:
    """Confidence-weighted majority vote over a track's readings.

    Returns (text, agreement_ratio). Agreement is the confidence-weighted
    share of the winning reading — usable directly as the temporal
    confidence component in `pelak.recognition.confidence.aggregate`.
    """
    if not track.readings:
        return "", 0.0
    scores: Counter[str] = Counter()
    total = 0.0
    for text, confidence in track.readings:
        scores[text] += confidence
        total += confidence
    if total <= 0:
        top, count = scores.most_common(1)[0]
        return top, count / len(track.readings)
    top, weight = scores.most_common(1)[0]
    return top, round(weight / total, 4)


class IoUTracker:
    """Greedy IoU tracker producing stabilised plate readings."""

    def __init__(self, config: TrackingConfig) -> None:
        self._config = config
        self._next_id = 1
        self._tracks: list[Track] = []

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    def update(self, detections: list[Detection], frame_index: int) -> dict[int, list[Detection]]:
        """Match detections to tracks.

        Returns a mapping ``track_id -> detections`` for this frame so the
        video pipeline can associate OCR results with tracks.
        """
        matches: dict[int, list[Detection]] = {}
        unmatched: list[Detection] = []

        available = list(self._tracks)
        for detection in detections:
            best_track: Track | None = None
            best_iou: float = self._config.iou_match_threshold
            for track in available:
                iou = track.last_detection.bbox.iou(detection.bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_track = track
            if best_track is not None:
                best_track.last_detection = detection
                best_track.last_frame = frame_index
                best_track.hits += 1
                best_track.lost_frames = 0
                if (
                    best_track.state == "tentative"
                    and best_track.hits >= self._config.min_observations
                ):
                    best_track.state = "confirmed"
                matches[best_track.track_id] = [detection]
                available.remove(best_track)
            else:
                unmatched.append(detection)

        # Age unmatched tracks
        for track in self._tracks:
            if frame_index > track.last_frame:
                track.lost_frames += 1
        self._tracks = [t for t in self._tracks if t.lost_frames <= self._config.max_lost_frames]

        # Spawn new tracks
        for detection in unmatched:
            track = Track(
                track_id=self._next_id,
                last_detection=detection,
                first_frame=frame_index,
                last_frame=frame_index,
            )
            self._next_id += 1
            self._tracks.append(track)
            matches.setdefault(track.track_id, []).append(detection)

        return matches

    def stabilised(self, track: Track) -> tuple[str, float]:
        """Delegate to the module-level vote (kept for API convenience)."""
        return stabilised_reading(track)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
