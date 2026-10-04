## Summary

<!-- What does this PR change and why? -->

## Type of change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking)
- [ ] Breaking change
- [ ] Documentation only
- [ ] Test / CI only

## Verification

<!-- Required: how you verified this change -->

- [ ] `ruff check pelak api web scripts tests` passes
- [ ] `ruff format --check pelak api web scripts tests` passes
- [ ] `mypy` passes
- [ ] `pytest` passes (new tests included for new behaviour)
- [ ] `python scripts/verify_release.py --fast` passes

## Measurements (if touching CV behaviour)

<!-- Any accuracy/latency claim must include: dataset, seed, config,
hardware, and how to reproduce. No estimated numbers. -->

| Metric | Before | After |
|--------|--------|-------|

## Checklist

- [ ] Documentation updated if behaviour changed
- [ ] No secrets, no model binaries committed
- [ ] Persian Unicode cases covered (if touching normalisation/parsing)
