"""Video processing pipeline with tracking and temporal aggregation."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from pelak.config.schemas import VideoConfig
from pelak.domain.models import (
    Detection,
    FrameResult,
    InferenceMetadata,
    TrackedPlate,
    TrackObservation,
    VideoResult,
)
from pelak.logging import get_logger
from pelak.tracking.iou_tracker import IoUTracker, Track, stabilised_reading
from pelak.utils.io import open_video_capture
from pelak.utils.paths import safe_output_path

if TYPE_CHECKING:  # pragma: no cover
    from pelak.config.schemas import TrackingConfig
    from pelak.pipeline.image import ImagePipeline

    Array = np.ndarray

FrameCallback = Callable[[int, "FrameResult", "Array"], None]

logger = get_logger("pipeline.video")


class VideoPipeline:
    """Frame-sampled recognition with track-consistent re-OCR.

    Strategy (docs/architecture.md):

    * frames are sampled every ``sample_stride`` frames;
    * detection runs on every *processed* frame; tracked boxes are re-used
      between re-detections to save compute;
    * every OCR reading updates its track; the track's final text is the
      confidence-weighted majority vote — repeated consistent readings
      increase the final confidence (temporal agreement).
    """

    def __init__(
        self,
        image_pipeline: ImagePipeline,
        video_config: VideoConfig,
        tracking_config: TrackingConfig,
    ) -> None:
        self._image = image_pipeline
        self._config = video_config
        self._tracking_config = tracking_config

    # ------------------------------------------------------------------

    def process_file(
        self,
        path: str | Path,
        *,
        on_frame: FrameCallback | None = None,
        annotated_dir: str | Path | None = None,
    ) -> VideoResult:
        """Process a video file from beginning to end."""
        capture = open_video_capture(path)
        try:
            return self._run(
                capture, source=str(path), on_frame=on_frame, annotated_dir=annotated_dir
            )
        finally:
            capture.release()

    def process_stream(
        self,
        source: str | int,
        *,
        max_frames: int = 0,
        on_frame: FrameCallback | None = None,
    ) -> VideoResult:
        """Process a live stream (webcam index or RTSP URL) until closed."""
        capture = open_video_capture(source)
        try:
            return self._run(
                capture, source=str(source), on_frame=on_frame, max_frames_override=max_frames
            )
        finally:
            capture.release()

    # ------------------------------------------------------------------

    def _run(
        self,
        capture: cv2.VideoCapture,
        *,
        source: str,
        on_frame: FrameCallback | None = None,
        annotated_dir: str | Path | None = None,
        max_frames_override: int = 0,
    ) -> VideoResult:
        from pelak.exporters.visual import annotate_frame

        tracker = IoUTracker(self._tracking_config)
        stride = max(1, self._config.sample_stride)
        max_frames = max_frames_override or self._config.max_frames

        frames_total = 0
        frames_processed = 0
        frames_with_detections = 0
        timeline: list[FrameResult] = []
        best_per_track: dict[int, tuple[float, int]] = {}
        processed_ms: list[float] = []
        writer: cv2.VideoWriter | None = None

        t_start = time.perf_counter()

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames_total += 1
            if max_frames and frames_total > max_frames:
                break

            if frames_total % stride and frames_total != 1:
                continue

            frame = self._maybe_downscale(frame)
            frames_processed += 1

            detections = self._detect(frame)
            matches = (
                tracker.update(detections, frames_total)
                if self._tracking_config.enabled
                else {-i: [d] for i, d in enumerate(detections)}
            )

            observations: dict[int, list[tuple[str, float]]] = {}
            for track_id, track_detections in matches.items():
                track = self._find_track(tracker, track_id)
                if track is None:
                    continue
                for det_index, _ in enumerate(track_detections):
                    observations[det_index] = list(track.readings)

            frame_result = self._image.process(
                frame,
                source=source,
                extra_observations=observations or None,
                detections_override=detections,
            )
            # only OCR fresh: feed this frame's readings into tracks
            for det_index, plate in enumerate(frame_result.results):
                text = plate.plate.canonical()
                confidence = plate.confidence.final
                track_id = self._track_for_index(matches, det_index)
                track = self._find_track(tracker, track_id)
                if track is not None:
                    track.register_reading(text, confidence)
                    previous = best_per_track.get(track.track_id, (0.0, -1))
                    if confidence >= previous[0]:
                        best_per_track[track.track_id] = (confidence, det_index)
                        self._remember_best(track, plate, frames_total)

            processed_ms.append(frame_result.timing_ms.get("total_ms", 0.0))
            if frame_result.results:
                frames_with_detections += 1
            if self._tracking_config.keep_history:
                timeline.append(frame_result)

            if on_frame is not None:
                on_frame(frames_total, frame_result, frame)

            if annotated_dir is not None or self._config.output_annotated:
                if writer is None and annotated_dir is not None:
                    writer = self._open_writer(annotated_dir, frame)
                if writer is not None:
                    writer.write(annotate_frame(frame, frame_result))

        if writer is not None:
            writer.release()

        total_ms = (time.perf_counter() - t_start) * 1000.0
        tracks = [
            self._summarise_track(track) for track in tracker.tracks if track.state == "confirmed"
        ]

        return VideoResult(
            source=source,
            metadata=frame_result.metadata if frame_result else self._fallback_metadata(),
            frames_total=frames_total,
            frames_processed=frames_processed,
            frames_with_detections=frames_with_detections,
            tracks=tracks,
            timeline=timeline,
            timing_ms={
                "total_ms": round(total_ms, 3),
                "mean_frame_ms": round(sum(processed_ms) / len(processed_ms), 3)
                if processed_ms
                else 0.0,
            },
        )

    # ------------------------------------------------------------------

    def _detect(self, frame: Array) -> list[Detection]:
        detector = getattr(self._image, "_detector", None)
        if detector is None:  # pragma: no cover - wired in engine
            return []
        return detector.detect(frame)

    def _maybe_downscale(self, frame: Array) -> Array:
        h, w = frame.shape[:2]
        max_side = self._config.max_side_px
        if max(h, w) <= max_side:
            return frame
        scale = max_side / max(h, w)
        return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _find_track(tracker: IoUTracker, track_id: int) -> Track | None:
        if track_id < 0:
            return None
        for track in tracker.tracks:
            if track.track_id == track_id:
                return track
        return None

    @staticmethod
    def _track_for_index(matches: dict[int, list[Detection]], index: int) -> int:
        offset = 0
        for track_id, dets in matches.items():
            if offset <= index < offset + len(dets):
                return track_id
            offset += len(dets)
        return -1

    @staticmethod
    def _remember_best(track: Track, plate: object, frame_index: int) -> None:
        track.best_plate = plate
        track.best_frame = frame_index

    def _summarise_track(self, track: Track) -> TrackedPlate:
        best_plate: object | None = getattr(track, "best_plate", None)
        final_text, agreement = stabilised_reading(track, self._tracking_config.vote)
        observations = (
            [
                TrackObservation(
                    frame_index=track.first_frame + i,
                    normalized_text=text,
                    confidence=confidence,
                    valid=True,
                )
                for i, (text, confidence) in enumerate(track.readings)
            ]
            if self._tracking_config.keep_history
            else []
        )

        return TrackedPlate(
            track_id=track.track_id,
            first_frame=track.first_frame,
            last_frame=track.last_frame,
            observation_count=len(track.readings),
            best_result=best_plate,
            final_text=final_text,
            temporal_confidence=agreement,
            observations=observations,
        )

    def _open_writer(self, annotated_dir: str | Path, frame: Array) -> cv2.VideoWriter | None:
        try:
            out_path = safe_output_path(Path(annotated_dir), "annotated.mp4")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fps = 25.0
            fourcc = int(cv2.VideoWriter.fourcc(*"mp4v"))
            writer = cv2.VideoWriter(
                str(out_path),
                fourcc,
                fps,
                (frame.shape[1], frame.shape[0]),
            )
            return writer if writer.isOpened() else None
        except (OSError, ValueError) as exc:
            logger.warning("cannot open annotated video writer: %s", exc)
            return None

    @staticmethod
    def _fallback_metadata() -> InferenceMetadata:
        from pelak.domain.models import InferenceMetadata
        from pelak.version import get_version

        return InferenceMetadata(
            engine_version=get_version(),
            detector="unknown",
            ocr_backend="unknown",
            device="unknown",
        )
