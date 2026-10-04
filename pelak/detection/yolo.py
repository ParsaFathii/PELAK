"""YOLO detector adapter (optional `ultralytics` dependency).

The project deliberately ships no pretrained weights:

* redistribution rights of third-party ANPR weights are usually unclear;
* the Ultralytics package is AGPL-3.0 licensed, so it is kept an *optional*
  extra and never imported by default (see THIRD_PARTY_LICENSES.md).

Bring your own trained weights and point `detector.weights_path` at them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pelak.config.schemas import DetectorConfig
from pelak.detection.postprocess import attach_geometry
from pelak.domain.enums import DetectorKind
from pelak.domain.models import BBox, Detection
from pelak.exceptions import ModelNotAvailableError
from pelak.logging import get_logger
from pelak.utils.hashing import verify_sha256

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

    Array = NDArray

logger = get_logger("detection.yolo")


class YoloDetector:
    """Adapter around `ultralytics.YOLO` for plate detection."""

    kind = DetectorKind.YOLO

    def __init__(self, config: DetectorConfig) -> None:
        self._config = config
        self._model: Any | None = None

        if not config.weights_path:
            msg = "YOLO backend selected but `detector.weights_path` is not set."
            raise ModelNotAvailableError(
                msg,
                hint=(
                    "Provide a path to your trained YOLO weights in the config, "
                    "or use the built-in `classical` backend (no weights needed)."
                ),
            )
        path = Path(config.weights_path).expanduser()
        if not path.is_file():
            msg = f"YOLO weights file not found: {path}"
            raise ModelNotAvailableError(msg)
        if config.weights_sha256 and not verify_sha256(path, config.weights_sha256):
            msg = f"YOLO weights failed checksum verification: {path}"
            raise ModelNotAvailableError(msg, hint="Re-download or fix the sha256 in config.")

    def warmup(self) -> None:
        """Load model weights eagerly and run a dummy inference."""
        model = self._load_model()
        import numpy as np

        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), verbose=False)

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                msg = "ultralytics is not installed."
                raise ModelNotAvailableError(
                    msg, hint="Install the optional extra: pip install 'pelak[yolo]'"
                ) from exc
            self._model = YOLO(str(self._config.weights_path))
        return self._model

    def detect(self, image: Array) -> list[Detection]:
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "conf": self._config.confidence_threshold,
            "iou": self._config.iou_threshold,
            "imgsz": self._config.image_size,
            "verbose": False,
        }
        device = self._config.device
        if device and device != "auto":
            kwargs["device"] = device
        if self._config.half_precision and device == "cuda":
            kwargs["half"] = True

        predictions = model.predict(image, **kwargs)

        detections: list[Detection] = []
        for result in predictions:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for xyxy, conf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), strict=False):
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                detection = Detection(
                    bbox=BBox(x1, y1, x2, y2),
                    confidence=float(conf),
                    source="yolo",
                )
                detections.append(attach_geometry(detection))

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections[: self._config.max_detections]
