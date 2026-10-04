# Contributing to Pelak

PRs are welcome. The bar is simple: tests pass, types check, and the claim
you're making is one you measured.

## Setup

```bash
git clone https://github.com/ParsaFathii/PELAK.git
cd PELAK
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
python scripts/verify_release.py --fast
```

## Before you open the PR

```bash
ruff check .
ruff format --check .
mypy
pytest
```

CI runs exactly these plus the package build.

## Ground rules

1. **Bug fixes need a regression test** that fails without the fix. Features
   need unit tests; CV features need deterministic synthetic fixtures
   (seeded).
2. **Measured claims only.** Any accuracy number in a PR must be
   reproducible: seed, dataset, config, hardware documented.
3. **Persian correctness matters.** Changes touching normalisation, parsing
   or rendering include Persian Unicode test cases.
4. **No new hard dependencies** without opening a discussion first — the
   zero-dependency core is a feature. Optional extras go behind extras.
5. No secrets, no telemetry, no model binaries in the repo.

## Workflow

1. Branch (`feat/...`, `fix/...`).
2. Change + tests.
3. Docs updated if behaviour changed.
4. `python scripts/verify_release.py` green.
5. Focused PR using the template.

Commits: Conventional Commits (`feat:`, `fix:`, `docs:`, ...).

## Reporting issues

Use the issue templates. Include the `pelak doctor` output, the config you
ran with, and a sample image or a seed that reproduces the problem.

By contributing you agree your contributions are licensed under the
project's MIT license.
