# Engineering Audit — initial state (Phase 0)

**Date:** 2026-10-04 · **Auditor:** project bootstrap · **State at audit:**
repository existed with a single placeholder `README.md` (`# PELAK`, 7 bytes)
and one initial commit.

## Classification of the pre-existing repository

| Area | Status |
|------|--------|
| Source code | MISSING |
| Tests | MISSING |
| Documentation | MISSING (placeholder only) |
| CI/CD | MISSING |
| Security policy | MISSING |
| Packaging | MISSING |

There was no prototype code to preserve — the build therefore started
from an empty tree on top of the existing commit, with the specification
(`docs/`) as the requirement source.

## Requirement analysis (from the build specification)

- Production-grade Iranian ANPR: detection, rectification, OCR, parsing,
  tracking, structured outputs, benchmarking, CLI, API, web demo.
- Non-negotiable honesty rules: no fabricated metrics, no unverified
  claims, limitations documented.

## Constraints identified before implementation

1. **No verified, redistributable pretrained weights** are available to
   bundle → the default detector/OCR must be dependency-free (classical
   CV + template matching), with YOLO/trained-OCR as explicit upgrade
   paths. Recorded as ADR-001/ADR-002.
2. **Ultralytics is AGPL-3.0** → keep it an optional extra, never a core
   import. Recorded in THIRD_PARTY_LICENSES.md.
3. **No legally redistributable real-world dataset** at bootstrap → a
   deterministic synthetic generator powers tests/benchmarks, explicitly
   labelled as NOT a substitute for real data (per the specification).
4. **Persian font licensing** → bundle Vazirmatn (SIL OFL 1.1) with its
   license text; templates render from it deterministically.

## Risk register

| Risk | Mitigation |
|------|-----------|
| Template OCR discriminates weakly between similar glyphs (e.g. ۳/۴) | Measured honestly in benchmarks; grammar-constrained re-ranking; documented upgrade path |
| Classical detector precision on cluttered scenes | Multiplicative text-structure scoring; benchmark numbers recorded |
| Province codes shared by multiple provinces | Multi-mapping data model, documented |
| Private-repo CI/security features gated by GitHub plan | Workflows skip CodeQL on private repos; documented in SECURITY.md |

## Decision

Proceed with the modular architecture exactly as specified; every metric
that ships must come from `pelak benchmark` runs recorded in
`benchmarks/results/`.
