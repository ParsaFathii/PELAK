"""Filesystem path helpers.

All path handling goes through `pathlib` for cross-platform (Windows
included) correctness.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def asset_path(*parts: str) -> Path:
    """Absolute path to a bundled asset inside the package (fonts, configs...)."""
    return PACKAGE_ROOT.joinpath(*parts)


def fonts_dir() -> Path:
    """Directory containing bundled Vazirmatn fonts (SIL OFL 1.1)."""
    return asset_path("assets", "fonts")


def font_path(bold: bool = False) -> Path:
    """Path of the bundled Vazirmatn font file."""
    name = "Vazirmatn-Bold.ttf" if bold else "Vazirmatn-Regular.ttf"
    return fonts_dir() / name


def default_cache_dir() -> Path:
    """Per-user cache directory for model downloads (XDG on Linux)."""
    if sys.platform.startswith("win"):
        base = Path.home() / "AppData" / "Local" / "pelak" / "cache"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "pelak"
    else:
        xdg = Path.home() / ".cache"
        base = xdg / "pelak"
    return base


@lru_cache(maxsize=128)
def resolve_writable_dir(path: str | Path) -> Path:
    """Resolve and create a directory, raising informative errors."""
    target = Path(path).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    return target


def safe_output_path(base: str | Path, name: str) -> Path:
    """Join an output filename while rejecting path-traversal payloads.

    A user-supplied ``name`` containing ``..`` segments or absolute paths is
    rejected — it must be a plain file name.
    """
    candidate = Path(name)
    if candidate.is_absolute() or ".." in candidate.parts:
        msg = f"Unsafe output name rejected: {name!r}"
        raise ValueError(msg)
    if candidate.drive or candidate.root:
        msg = f"Unsafe output name rejected: {name!r}"
        raise ValueError(msg)
    return Path(base) / candidate
