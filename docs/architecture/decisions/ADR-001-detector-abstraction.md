# ADR-001 — Detector abstraction

**Status:** accepted (2026-10-04)

## Context
The spec requires YOLO-family detection but no redistributable weights
exist, and Ultralytics is AGPL-3.0.

## Decision
Define a `PlateDetector` protocol with a classical zero-dependency
implementation as the default, and a `YoloDetector` adapter as an optional
extra. The adapter requires user-supplied weights (path + optional pinned
checksum) and never imports ultralytics unless selected.

## Consequences
+ Works out of the box; licensing stays clean; upgrade path is config-only.
− The default is less accurate than a trained detector — accepted and
  measured openly in the benchmark.
