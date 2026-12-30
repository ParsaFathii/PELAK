"""Determinism and degradation-locality tests for the synthetic generator.

The generator's core promise is that a sample is a pure function of
(seed, index). These tests pin the contract the benchmark relies on:

* the v2 knobs default to off and draw nothing from the rng when off, so
  every legacy configuration keeps its exact random stream;
* motion blur is photometric — the quad never moves;
* skew is geometric — the quad tracks the homography exactly;
* skew replaces the random perspective warp, never mixes with it.
"""

from __future__ import annotations

import numpy as np

from pelak.datasets.synthetic import GenerationConfig, SyntheticPlateGenerator


def _quiet(**overrides: object) -> GenerationConfig:
    """Config with every randomness-consuming degradation disabled.

    With this base the quad is a pure function of the placement draws, which
    makes locality assertions about a single knob exact.
    """
    fields: dict[str, object] = {
        "perspective": False,
        "rotation_max_deg": 0.0,
        "blur": False,
        "noise": False,
        "compression": False,
        "brightness_jitter": 0.0,
        "contrast_jitter": 0.0,
        "night_probability": 0.0,
        "shadow_probability": 0.0,
        "dirt_probability": 0.0,
    }
    fields.update(overrides)
    return GenerationConfig(**fields)  # type: ignore[arg-type]


def _render(config: GenerationConfig, seed: int = 7, index: int = 3):
    return SyntheticPlateGenerator(config).generate(seed=seed, index=index)


def _is_rect(quad: list[list[float]]) -> bool:
    """True when the quad is the axis-aligned placement rectangle."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    return y0 == y1 and y2 == y3 and x0 == x3 and x1 == x2 and x0 < x1


def test_same_inputs_are_byte_identical():
    config = _quiet(motion_blur_max=12.0, skew_max=0.2)
    scene_a, truth_a = _render(config)
    scene_b, truth_b = _render(config)
    assert np.array_equal(scene_a, scene_b)
    assert truth_a.quad == truth_b.quad


def test_zeroed_knobs_do_not_disturb_the_legacy_stream():
    legacy = GenerationConfig(perspective=True, rotation_max_deg=4.0)
    zeroed = GenerationConfig(
        perspective=True, rotation_max_deg=4.0, motion_blur_max=0.0, skew_max=0.0
    )
    scene_a, truth_a = _render(legacy)
    scene_b, truth_b = _render(zeroed)
    assert np.array_equal(scene_a, scene_b)
    assert truth_a.quad == truth_b.quad


def test_motion_blur_is_photometric():
    scene_off, truth_off = _render(_quiet())
    scene_on, truth_on = _render(_quiet(motion_blur_max=16.0))
    # the knob draws only after placement, so the quad is identical...
    assert truth_on.quad == truth_off.quad
    assert _is_rect(truth_on.quad)
    # ...while the plate pixels themselves are blurred
    assert not np.array_equal(scene_off, scene_on)


def test_skew_moves_the_quad():
    scene_off, _ = _render(_quiet())
    scene_on, truth_on = _render(_quiet(skew_max=0.25))
    assert not _is_rect(truth_on.quad)
    assert not np.array_equal(scene_off, scene_on)
    (x0, _), (x1, _), (x2, _), (x3, _) = truth_on.quad
    # tilt: the top edge is strictly narrower than the bottom edge
    assert x1 - x0 < x2 - x3
    # slant: the top edge is shifted sideways relative to the bottom edge
    assert x0 > x3
    # the warped plate never clips: the quad stays inside the scene
    h, w = scene_on.shape[:2]
    assert all(0 <= x < w and 0 <= y < h for x, y in truth_on.quad)


def test_skew_replaces_the_random_warp():
    skewed_a = _quiet(perspective=True, max_perspective=0.0, skew_max=0.25)
    skewed_b = _quiet(perspective=True, max_perspective=0.5, skew_max=0.25)
    scene_a, truth_a = _render(skewed_a)
    scene_b, truth_b = _render(skewed_b)
    assert np.array_equal(scene_a, scene_b)
    assert truth_a.quad == truth_b.quad
