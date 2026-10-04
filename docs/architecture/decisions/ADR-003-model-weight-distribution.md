# ADR-003 — Model weight distribution

**Status:** accepted (2026-10-04)

## Context
Bundling third-party ANPR weights has unclear redistribution rights, and
pointing users at arbitrary internet downloads without integrity pins is
unsafe.

## Decision
Ship **no** weights. `pelak/models/registry.yaml` documents local paths,
pins URLs and SHA-256 checksums for anything a user registers;
`pelak models download` only fetches entries carrying BOTH a pinned URL and
a checksum and deletes files that fail verification.

## Consequences
+ Legally safe, integrity-verified, honest.
− First-run accuracy is the classical baseline (measured, documented).
