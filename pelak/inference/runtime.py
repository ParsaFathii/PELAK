"""Timing utilities used across pipelines."""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager


@contextmanager
def Timer(  # noqa: N802 - documented public context-manager name
    label: str = "", *, store: dict[str, float] | None = None
) -> Generator[None]:
    """Context manager measuring wall time in milliseconds.

    Example:
        with Timer("ocr", store=timings):
            run_ocr()
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if store is not None:
            store[label or "elapsed_ms"] = round(elapsed_ms, 3)


__all__ = ["Timer"]
