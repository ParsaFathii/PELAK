# CI

Workflows (`.github/workflows/`), all pinned by action SHA:

| Workflow | Purpose |
|---|---|
| `ci.yml` | matrix install + lint + mypy + tests + package build (ubuntu × 3.10–3.13, windows × 3.12) |
| `lint.yml` | pre-commit hooks on all files |
| `security.yml` | secret-pattern scan; CodeQL + dependency review when the repo is public (GHAS-gated on private repos — documented) |
| `release.yml` | tag-triggered: full verification, build, **draft** GitHub release |

Notes:
- No GPU in CI (by design).
- Dependabot: pip weekly, actions monthly.
- Draft releases only — nothing auto-publishes (spec §53).
