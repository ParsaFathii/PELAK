# Changelog

## Unreleased — v0.2.0 work in progress

### Added
- Temporal read voting for video tracks: the track's final read now comes
  from a character-position-wise vote weighted by each frame's confidence,
  pooled to the modal reading length (`TrackingConfig.vote`, CLI
  `pelak video --vote {per-frame,track}`, default `track`).

### Changed
- The track-level whole-read majority vote is replaced by the position-wise
  vote — a frame that differs from the majority in one character now
  contributes its agreeing positions instead of being discarded whole.
  `--vote per-frame` opts out of temporal aggregation entirely (best single
  frame read).

## 0.1.0 — October 2026

First release that I'd hand to someone else.

### Added
- Core library: config, domain models, detection, preprocessing, OCR,
  recognition, parsing, tracking, pipelines, evaluation, exporters, CLI.
- Classical plate detector — edge-density and plate-colour candidate paths,
  explainable scoring, rotated-rect refinement. No weights, no downloads.
- Template OCR engine: contour segmentation, frame-line removal, chamfer
  matching against Vazirmatn templates, grammar-constrained reranking,
  Persian-zero dot handling. Tesseract adapter as optional second opinion.
- Iranian plate parser: letter→category tables, province codes with the
  shared-code reality (38 = Tehran and Alborz) handled by returning all
  candidates, valid/invalid/uncertain grading.
- Persian normalisation (digits, letter aliases, noise and diacritics).
- Image / video / stream pipelines with an IoU tracker and temporal voting.
- CLI (`pelak image|video|stream|benchmark|dataset|models|doctor`).
- FastAPI service (upload sniffing, size caps, optional bearer auth,
  Prometheus endpoint) and a Streamlit demo with Persian RTL output.
- Browser demo — the pipeline ported to OpenCV.js, runs client-side.
- Deterministic synthetic dataset generator and a benchmark subsystem with
  recorded results ([docs/benchmarking.md](docs/benchmarking.md)).
- 141 tests: unit / integration / regression / performance.
- CI (3.10–3.13), pre-commit hooks, Docker packaging, bilingual docs.

### Known limitations
- The classical stack is a baseline, not a production reader: end-to-end
  exact match on the synthetic benchmark is modest, and single-character
  substitutions dominate the errors. The YOLO adapter exists for when you
  need better.
- No pretrained weights ship (licensing); motorcycle two-row plates aren't
  supported yet.
