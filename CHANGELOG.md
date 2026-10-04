# Changelog

All notable changes to Pelak are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] — 2026-10-04

First public-quality release of the full architecture.

### Added
- Modular package: config, domain models, detection, preprocessing, OCR,
  recognition, parsing, tracking, pipelines, evaluation, exporters,
  datasets, CLI.
- Classical plate detector (edge-density + colour-uniformity paths,
  explainable scoring, rotated-rect box refinement) — zero dependencies,
  no bundled weights.
- YOLO detector adapter (optional `pelak[yolo]`; AGPL considerations
  documented).
- Template OCR engine: contour segmentation with frame-line removal,
  grammar-constrained re-ranking, distance-transform (chamfer) matching
  against bundled Vazirmatn templates, Persian-zero dot handling.
- Tesseract adapter (optional) with the same result contract.
- Iranian plate parser with verified letter set, 31-province code map
  (multi-mapping aware), category classification, and
  valid/invalid/uncertain grading.
- Persian normalisation: Persian/Arabic-Indic/ASCII digits, letter
  aliases, noise/diacritics/control-character stripping.
- Explainable confidence aggregation (detection/OCR/parsing/quality/
  temporal components; documented weights).
- Image / video / stream pipelines; IoU tracker with confidence-weighted
  temporal voting.
- CLI: `pelak image|video|stream|benchmark|dataset|models|doctor|version`.
- FastAPI service with upload sniffing, size caps, optional bearer auth
  and a dependency-free Prometheus exposition endpoint.
- Streamlit web demo with Persian RTL display.
- Deterministic synthetic dataset generator (16 degradation knobs, honest
  per-condition blocks).
- Benchmark subsystem with recorded results (see
  `benchmarks/results/synthetic_v1/`).
- Test suite: 141 tests (unit / integration / regression / performance).
- Community files, CI workflows, Docker packaging, bilingual docs.

### Known limitations
- The zero-dependency classical stack is a baseline: end-to-end exact
  match on the synthetic benchmark is modest (see the honest numbers in
  `benchmarks/` and `docs/benchmarking/`); the documented upgrade path is
  a trained YOLO detector and a trained OCR model.
- No pretrained weights ship with the project.
- Motorcycle (two-row) plates are not supported yet.
