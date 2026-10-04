"""Shared fixtures — deterministic, no network, no model downloads."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def generator():
    from pelak.datasets.synthetic import GenerationConfig, SyntheticPlateGenerator

    return SyntheticPlateGenerator(
        GenerationConfig(
            perspective=False,
            blur=False,
            noise=False,
            rotation_max_deg=0.0,
            night_probability=0.0,
            shadow_probability=0.0,
            dirt_probability=0.0,
            brightness_jitter=0.0,
            contrast_jitter=0.0,
            compression=False,
        )
    )


@pytest.fixture(scope="session")
def clean_sample(generator):
    scene, truth = generator.generate(seed=7, index=3)
    return scene, truth


@pytest.fixture(scope="session")
def engine():
    from pelak import PelakEngine

    return PelakEngine.default()
