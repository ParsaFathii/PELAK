"""Latency smoke tests — non-flaky thresholds on the classical backend."""

from __future__ import annotations

import statistics
import time

import numpy as np
import pytest

from pelak import PelakEngine


@pytest.mark.performance
class TestLatencyBudget:
    def test_typical_image_latency(self, engine: PelakEngine) -> None:
        """A 640x480 frame must process well under a second on CPU."""
        rng = np.random.default_rng(7)
        latencies: list[float] = []
        for _ in range(5):
            frame = np.ascontiguousarray(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8))
            started = time.perf_counter()
            engine.predict_array(frame, source="perf")
            latencies.append(time.perf_counter() - started)
        median = statistics.median(latencies)
        assert median < 1.0, f"median latency {median:.2f}s exceeds 1s budget"

    def test_engine_construction_reasonable(self) -> None:
        started = time.perf_counter()
        PelakEngine.default()
        elapsed = time.perf_counter() - started
        assert elapsed < 10.0
