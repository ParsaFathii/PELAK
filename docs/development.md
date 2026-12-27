# Development

```bash
git clone https://github.com/ParsaFathii/pelak.git
cd pelak
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api,ui]"
pre-commit install
```

## Before you push

```bash
ruff check . && ruff format --check .
mypy
pytest -q
```

CI runs exactly these, plus the package build. `python scripts/verify_release.py`
chains all of them locally if you prefer one command.

## Tests

- `tests/unit/` — parsing, normalisation, geometry, metrics, tracking. Fast,
  no I/O.
- `tests/integration/` — full pipeline over synthetic samples, CLI invocations,
  API round-trips, exporter formats.
- `tests/regression/` — known failure modes pinned so they can't silently
  regress.
- `tests/performance/` — latency smoke tests; they assert "not absurdly slow",
  not exact timings.

Optional-dependency tests (`requires_yolo`, `requires_tesseract`) are skipped
automatically when the package isn't installed.

## CI

Five workflows: **CI** (lint + types + tests + build on Python 3.10–3.13),
**Lint** (pre-commit over all files), **Release** (tag `v*` → verify, build,
draft release), **Security** (secret scan on every push; CodeQL and
dependency review activate themselves when the repo is public) and **Demo**
(deploys the browser demo to GitHub Pages — skips itself while the repo is
private). Windows gets one job (3.12) to keep the minute bill sane; the full
matrix runs on Linux.

`constraints/ci.txt` pins the known-good set the CI installs should resolve
against — verified together in clean venvs on 3.10, 3.12 and 3.13 (see the
file header). The ranges in `pyproject.toml` stay open for real users; the
pins are bumped deliberately, one bump per PR, with the suite run locally
first. The Install step consumes the file with
`pip install -c constraints/ci.txt -e ".[dev]"` (see #15 for the wiring).

## Conventions

- Type hints everywhere; mypy strict-ish (`disallow_untyped_defs`).
- Public API changes need a test. Bug fixes need a regression test that fails
  without the fix.
- No new hard dependencies without a discussion first — the zero-dependency
  core is a feature.
