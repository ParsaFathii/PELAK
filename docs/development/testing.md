# Testing

141 tests, four suites, all deterministic and offline:

| Suite | What it covers |
|---|---|
| `tests/unit` | normalisation (Persian/Arabic digits, aliases, controls), parser grammar/classification/provinces, domain geometry & serialisation, confidence maths, tracker lifecycle/voting, metric implementations |
| `tests/integration` | engine end-to-end on deterministic synthetic scenes, detection sanity, API endpoints via TestClient, CLI invocations, exporters round-trips |
| `tests/regression` | documented known-failure cases (REG-0001..0009): garbage inputs, corner ordering, blank crops, bounds |
| `tests/performance` | latency smoke budgets (non-flaky thresholds) |

Run: `pytest` (all) · `pytest -m "not integration"` (fast) ·
`pytest -m performance`.

Fixtures come from the deterministic generator — no binary test data is
committed; identical seeds guarantee identical scenes across platforms.

CI adds mypy + ruff + build (see [ci.md](ci.md)) and runs on
ubuntu/windows × Python 3.10–3.13 (windows restricted to 3.12 to keep free
minutes reasonable).
