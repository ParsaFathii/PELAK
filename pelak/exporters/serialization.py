"""JSON/CSV serialisation of results.

Persian text is preserved: `ensure_ascii=False` everywhere and CSV is
written with a UTF-8 BOM so Excel opens it without mangling the Persian
column values.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pelak.exceptions import ExportError

if TYPE_CHECKING:  # pragma: no cover
    from pelak.domain.models import FrameResult, VideoResult


def frame_to_dict(frame: FrameResult) -> dict[str, Any]:
    """Pydantic dump of a FrameResult (schema-stable)."""
    return frame.model_dump(mode="json")


def video_to_dict(video: VideoResult) -> dict[str, Any]:
    return video.model_dump(mode="json")


def write_json(payload: Any, path: str | Path) -> Path:
    """Write pretty JSON preserving Unicode. Fails with a typed error."""
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
    except OSError as exc:
        msg = f"Cannot write JSON to {target}: {exc}"
        raise ExportError(msg) from exc
    return target


_CSV_COLUMNS = [
    "source",
    "index",
    "raw_text",
    "plate_canonical",
    "plate_persian",
    "two_digit",
    "letter",
    "three_digit",
    "province_code",
    "province_candidates",
    "type",
    "validation",
    "final_confidence",
    "detection_confidence",
    "ocr_confidence",
    "parsing_confidence",
    "quality_overall",
    "sharpness",
    "brightness",
    "contrast",
    "angle_degrees",
]


def write_frames_csv(frames: list[FrameResult], path: str | Path) -> Path:
    """Flatten frame results into one CSV row per detected plate."""
    target = Path(path)
    rows: list[list[Any]] = []
    for frame in frames:
        for index, plate in enumerate(frame.results):
            rows.append(_plate_row(frame.source, index, plate))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(_CSV_COLUMNS)
            writer.writerows(rows)
    except OSError as exc:
        msg = f"Cannot write CSV to {target}: {exc}"
        raise ExportError(msg) from exc
    return target


def _plate_row(source: str, index: int, plate: Any) -> list[Any]:
    q = plate.quality
    return [
        source,
        index,
        plate.ocr.get("raw_text", ""),
        plate.plate.canonical(),
        plate.plate.to_persian(),
        plate.plate.two_digit,
        plate.plate.letter,
        plate.plate.three_digit,
        plate.plate.province_code,
        " / ".join(plate.plate.province_names),
        plate.type.value,
        plate.validation.value,
        plate.confidence.final,
        plate.confidence.detection,
        plate.confidence.ocr,
        plate.confidence.parsing,
        q.overall if q else "",
        q.sharpness if q else "",
        q.brightness if q else "",
        q.contrast if q else "",
        q.angle_degrees if q else "",
    ]
