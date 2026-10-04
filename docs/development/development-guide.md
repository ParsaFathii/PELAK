# Development guide

## Layout & flow

Feature branch → tests → quality gates → PR (template) → CI. Conventional
Commits. See [CONTRIBUTING.md](../../CONTRIBUTING.md) for ground rules.

## Quality gates (all must pass)

```bash
ruff check pelak api web scripts tests
ruff format --check pelak api web scripts tests
mypy
pytest
python scripts/verify_release.py --fast
```

`pre-commit install` wires the same checks locally.

## Typing policy

Full annotations on `pelak/`; cv2's loose ndarray typing is handled with a
documented per-module override set in `pyproject.toml` (see rationale in
`testing.md`) — the alternative (hundreds of casts) would harm readability
without adding safety.

## Adding an OCR/detector backend

1. Implement the protocol (`PlateDetector` / `OCRBackend`).
2. Register it in the factory (`base.py`).
3. Add the config enum + schema entry.
4. Tests: unit for logic + an integration case on synthetic fixtures.

## Configuration

Pydantic v2 models (`pelak/config/schemas.py`) + YAML profiles
(`pelak/configs/`). Precedence: defaults < YAML < programmatic overrides.
`performance.mode` presets adjust knobs conservatively (explicit wins).
