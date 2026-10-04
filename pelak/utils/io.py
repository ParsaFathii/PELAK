"""Safe image/video I/O with clear failures and anti-decompression-bomb guards."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from pelak.exceptions import UnsupportedSourceError

if TYPE_CHECKING:  # pragma: no cover
    from numpy.typing import NDArray

Image.MAX_IMAGE_PIXELS = 250_000_000  # guard against decompression bombs

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}


def sniff_image_format(data: bytes) -> str | None:
    """Return canonical format name from magic bytes, or None if unknown."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if data[:2] == b"\xff\xd8":
        return "JPEG"
    if data[:2] == b"BM":
        return "BMP"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    return None


def read_image(path: str | Path, *, max_side_px: int = 4000) -> NDArray[np.uint8]:
    """Read an image as a BGR ndarray.

    Raises:
        UnsupportedSourceError: missing/corrupt/oversized files.
    """
    p = Path(path)
    if not p.is_file():
        msg = f"Image file not found: {p}"
        raise UnsupportedSourceError(msg)
    if p.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        msg = f"Unsupported image extension '{p.suffix}' for {p.name}"
        raise UnsupportedSourceError(msg, hint="Use JPEG/PNG/BMP/WEBP/TIFF.")

    with Image.open(p) as im:
        im.load()
        rgb = im.convert("RGB")

    if max(rgb.size) > max_side_px:
        scale = max_side_px / max(rgb.size)
        rgb = rgb.resize((max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))))

    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return bgr


def read_image_from_bytes(data: bytes) -> NDArray[np.uint8]:
    """Decode an in-memory image (upload path) with sniffing + size guard."""
    fmt = sniff_image_format(data)
    if fmt is None:
        msg = "Unrecognised image format (magic-byte sniff failed)."
        raise UnsupportedSourceError(msg, hint="Upload JPEG or PNG.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        msg = f"Cannot decode image: {exc}"
        raise UnsupportedSourceError(msg) from exc
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    return bgr


def image_files_in(directory: str | Path) -> list[Path]:
    """All supported image files in a directory (recursive), sorted."""
    d = Path(directory)
    if not d.is_dir():
        msg = f"Not a directory: {d}"
        raise UnsupportedSourceError(msg)
    return sorted(
        p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def write_image(path: str | Path, image: NDArray[np.uint8]) -> Path:
    """Write a BGR image via PIL (keeps Unicode/Persian paths working on Windows)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with Image.fromarray(rgb) as im:
        im.save(p)
    return p


def open_video_capture(source: str | Path | int) -> cv2.VideoCapture:
    """Open a video file / camera index / RTSP URL with a friendly error."""
    cap = cv2.VideoCapture(_normalise_capture_source(source))
    if not cap.isOpened():
        kind = "camera" if isinstance(source, int) else "video/stream"
        msg = f"Could not open {kind} source: {source}"
        raise UnsupportedSourceError(
            msg,
            hint="Check the path/URL, codec availability (ffmpeg), or camera permissions.",
        )
    return cap


def _normalise_capture_source(source: str | Path | int) -> str | int:
    if isinstance(source, int | bool):
        return int(source)
    text = str(source)
    # Camera index passed as text ("0")
    if text.isdigit():
        return int(text)
    if text.isdigit() is False and text.startswith("/dev/video"):
        return text
    return text
