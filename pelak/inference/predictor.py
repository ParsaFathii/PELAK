"""The high-level inference engine — the public Python API.

Example:
    from pelak import PelakEngine

    engine = PelakEngine.from_config("configs/default.yaml")
    result = engine.predict("image.jpg")          # FrameResult
    for plate in result.results:
        print(plate.plate.canonical(), plate.confidence.final)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pelak.config.settings import apply_performance_mode, load_settings
from pelak.detection.base import build_detector
from pelak.domain.models import FrameResult, VideoResult
from pelak.exceptions import PelakError, UnsupportedSourceError
from pelak.inference.device import resolve_device
from pelak.inference.runtime import Timer
from pelak.logging import configure_logging, get_logger
from pelak.ocr.base import build_ocr
from pelak.parsing.iranian_plate import IranianPlateParser
from pelak.pipeline.image import ImagePipeline
from pelak.pipeline.video import VideoPipeline
from pelak.utils.io import image_files_in, read_image
from pelak.version import get_version

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

    from pelak.config.schemas import PelakSettings

    Array = NDArray[np.uint8]

logger = get_logger("engine")


class PelakEngine:
    """Facade over the full recognition stack.

    Owns the detector/OCR/parser/pipelines; safe to share across calls and
    threads for `predict` (stateless per call). Video/stream calls keep
    per-call state internally.
    """

    def __init__(self, settings: PelakSettings, *, apply_mode: bool = True) -> None:
        self.settings = apply_performance_mode(settings) if apply_mode else settings
        configure_logging(
            level=self.settings.logging.level,
            log_file=self.settings.logging.file_path,
            rich_console=self.settings.logging.rich_console,
        )

        self._device = resolve_device(self.settings.detector.device)
        self._detector = build_detector(self.settings.detector)
        self._ocr = build_ocr(self.settings.ocr)  # type: ignore[arg-type]
        self._parser = IranianPlateParser()

        self._image_pipeline = ImagePipeline(
            self._detector,
            self._ocr,
            self._parser,
            detector_name=str(self.settings.detector.backend.value),
            ocr_name=str(self.settings.ocr.backend.value),
            device=self._device,
            engine_version=get_version(),
            rectify_plates=self.settings.preprocessing.perspective_correction,
            preprocessing_config=self.settings.preprocessing,
            min_plate_height_px=max(12, self.settings.detector.min_plate_height_px),
        )
        self._video_pipeline = VideoPipeline(
            self._image_pipeline, self.settings.video, self.settings.tracking
        )
        self._load_ms: float | None = None

    # -- construction ----------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        *,
        overrides: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PelakEngine:
        """Build an engine from YAML + overrides (see `pelak.config`)."""
        return cls(load_settings(config_path, overrides, **kwargs))

    @classmethod
    def default(cls) -> PelakEngine:
        """Engine with library defaults (classical detector + template OCR)."""
        return cls(load_settings())

    # -- image inference -------------------------------------------------------

    def warmup(self) -> float:
        """Run a dummy inference to prime caches. Returns load+warmup ms."""
        t0 = time.perf_counter()
        dummy = np.full((240, 320, 3), 127, dtype=np.uint8)
        self.predict_array(dummy)
        self._load_ms = (time.perf_counter() - t0) * 1000.0
        return self._load_ms

    def predict(self, source: str | Path | Array) -> FrameResult:
        """Recognise plates in one image (path or BGR ndarray)."""
        if isinstance(source, str | Path):
            image = read_image(source)
            label = str(source)
        else:
            image = source
            label = "<ndarray>"
        return self.predict_array(image, source=label)

    def predict_array(self, image: Array, source: str = "<ndarray>") -> FrameResult:
        """Recognise plates in an in-memory BGR image."""
        return self._image_pipeline.process(image, source=source)

    def predict_batch(
        self, sources: list[str | Path | Array], *, on_result: Any = None
    ) -> list[FrameResult]:
        """Recognise plates over many images sequentially."""
        results: list[FrameResult] = []
        for source in sources:
            try:
                result = self.predict(source)
            except PelakError as exc:
                if on_result is not None:
                    on_result(source, exc)
                continue
            results.append(result)
            if on_result is not None:
                on_result(source, result)
        return results

    def predict_directory(self, directory: str | Path) -> list[FrameResult]:
        """All supported images in a directory (recursive)."""
        files = image_files_in(directory)
        if not files:
            msg = f"No supported images found in: {directory}"
            raise UnsupportedSourceError(msg)
        return self.predict_batch([str(f) for f in files])

    # -- video / streams -------------------------------------------------------

    def process_video(
        self,
        path: str | Path,
        *,
        on_frame: Any = None,
        annotated_dir: str | Path | None = None,
    ) -> VideoResult:
        """Process a video file end to end (tracking + aggregation)."""
        return self._video_pipeline.process_file(
            path, on_frame=on_frame, annotated_dir=annotated_dir
        )

    def process_stream(
        self,
        source: str | int,
        *,
        max_frames: int = 0,
        on_frame: Any = None,
    ) -> VideoResult:
        """Process a live stream (webcam index, RTSP URL) until closed."""
        return self._video_pipeline.process_stream(source, max_frames=max_frames, on_frame=on_frame)

    # -- introspection ----------------------------------------------------------

    @property
    def device(self) -> str:
        return self._device

    @property
    def detector_name(self) -> str:
        return str(self.settings.detector.backend.value)

    @property
    def ocr_name(self) -> str:
        return str(self.settings.ocr.backend.value)

    @property
    def load_ms(self) -> float | None:
        """Engine init+warmup time in ms (None until `warmup()` was called)."""
        return self._load_ms

    def describe(self) -> dict[str, Any]:
        """Human-readable engine description (used by `pelak doctor`)."""
        return {
            "version": get_version(),
            "detector": self.detector_name,
            "ocr": self.ocr_name,
            "device": self._device,
            "tracking": self.settings.tracking.enabled,
            "performance_mode": self.settings.performance.mode.value,
        }

    def release(self) -> None:  # pragma: no cover - nothing persistent yet
        """Free heavyweight resources (models, caches)."""


__all__ = ["PelakEngine", "Timer", "get_version"]
