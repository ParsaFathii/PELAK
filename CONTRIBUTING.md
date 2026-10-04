# Contributing to Pelak

Thank you for considering a contribution — Pelak improves through careful,
tested engineering.

## Getting started

```bash
git clone https://github.com/ParsaFathii/pelak.git
cd pelak
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/verify_release.py --fast
```

## Ground rules

1. **Honesty about capabilities.** Never claim accuracy or features that are
   not measured. Every metric in a PR must be reproducible (seed, dataset,
   config, hardware documented).
2. **Tests are mandatory.** Bug fixes require a regression test that fails
   before the fix. Features require unit tests; CV features require
   deterministic synthetic fixtures.
3. **Quality gates must pass locally** before you open a PR:

```bash
ruff check pelak api web scripts tests
ruff format --check pelak api web scripts tests
mypy
pytest
```

4. **Persian text correctness matters.** Any change touching normalisation,
   parsing or rendering must include Persian Unicode test cases.
5. **No secrets, no telemetry, no model binaries** in the repository.

## Workflow

1. Fork / create a feature branch (`feat/...`, `fix/...`).
2. Make your change with tests.
3. Update documentation if behaviour changed.
4. Run the full verification: `python scripts/verify_release.py`.
5. Open a pull request using the template. Keep PRs focused.

## Commit style

Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`).

## Reporting issues

Use the issue templates — include the `pelak doctor` output, the config you
used, and (when relevant) a sample image or seed to reproduce.

## Licensing

By contributing you agree that your contributions are licensed under the
project's MIT license. Third-party code must carry its own compatible
license notice.
