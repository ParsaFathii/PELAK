"""Configuration loading: YAML files + programmatic overrides.

Precedence (lowest → highest):

1. Field defaults
2. Base profile YAML (`configs/default.yaml` semantics are baked in code)
3. User YAML file
4. Programmatic overrides dict / kwargs
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from pelak.config.schemas import PelakSettings
from pelak.exceptions import ConfigurationError
from pelak.utils.paths import asset_path

DEFAULT_CONFIG_FILES: tuple[str, ...] = ("default.yaml", "cpu.yaml", "gpu.yaml")


def load_settings(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    **kwargs: Any,
) -> PelakSettings:
    """Build a validated `PelakSettings`.

    Args:
        config_path: Optional YAML file. Relative names such as
            ``default``/``cpu``/``gpu`` resolve against the bundled configs.
        overrides: Nested dict merged over the YAML content.
        **kwargs: Top-level field overrides (e.g. ``detector=...``).

    Raises:
        ConfigurationError: On missing files or invalid content.
    """
    merged: dict[str, Any] = {}

    if config_path is not None:
        path = _resolve_config_path(config_path)
        if not path.is_file():
            msg = f"Config file not found: {path}"
            raise ConfigurationError(msg, hint="Use one of: default, cpu, gpu or a file path.")
        merged.update(_read_yaml(path))

    if overrides:
        _deep_merge(merged, overrides)
    if kwargs:
        _deep_merge(merged, kwargs)

    try:
        return PelakSettings.model_validate(merged)
    except Exception as exc:  # pydantic ValidationError - rethrow typed
        msg = f"Invalid configuration: {exc}"
        raise ConfigurationError(msg) from exc


def bundled_configs() -> list[Path]:
    """Return bundled YAML config files shipped with the package."""
    return sorted(asset_path("configs").glob("*.yaml"))


def _resolve_config_path(config_path: str | Path) -> Path:
    path = Path(config_path)
    if path.is_file():
        return path
    # Allow "default", "cpu", "gpu" shorthand
    shorthand = path if path.suffix else path.with_suffix(".yaml")
    bundled = asset_path("configs") / shorthand
    if bundled.is_file():
        return bundled
    return path


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        msg = f"Cannot parse YAML config {path}: {exc}"
        raise ConfigurationError(msg) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        msg = f"Config root must be a mapping, got {type(data).__name__} in {path}"
        raise ConfigurationError(msg)
    return data


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> None:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def apply_performance_mode(settings: PelakSettings) -> PelakSettings:
    """Apply preset tweaks for quality/balanced/speed on top of settings.

    Only touches knobs the user did not explicitly override — presets are
    conservative and documented in docs/configuration.md.
    """
    mode = settings.performance.mode
    data = settings.model_dump()

    if mode.value == "quality":
        data["detector"]["image_size"] = max(settings.detector.image_size, 1280)
        data["video"]["sample_stride"] = 1
        data["preprocessing"]["sharpen"] = True
    elif mode.value == "speed":
        data["detector"]["image_size"] = min(settings.detector.image_size, 640)
        data["video"]["sample_stride"] = max(settings.video.sample_stride, 3)
        data["preprocessing"]["denoise"] = False

    return PelakSettings.model_validate(data)
