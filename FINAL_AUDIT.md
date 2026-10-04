# FINAL_AUDIT.md

**Project:** Pelak | پلاک‌یاب — Iranian License Plate Recognition
**Version audited:** 0.1.0 · **Date:** 2026-10-04 · **Auditor:** release QA pass

---

## Implemented (real, verified by tests)

| Feature | Evidence |
|---|---|
| Modular package architecture (16 modules, protocol seams) | `pelak/`, imports verified by `verify_release.py` |
| Classical plate detector (edge + colour paths, explainable scoring, rotated-rect snug) | unit + integration tests; benchmark metrics |
| YOLO detector adapter (optional extra, user weights, checksum verification) | `pelak/detection/yolo.py` (runtime requires user weights — by design) |
| Perspective rectification with corner ordering + safe fallbacks | `tests/unit/test_geometry.py` (incl. rotation regression REG-0005) |
| Template OCR engine (frame-line removal, adaptive zoning, valley split, overlap merge, zero-dot pass, distance-transform matching, grammar re-ranking) | integration tests on deterministic scenes |
| Tesseract adapter | optional; code-tested paths (backend requires optional binary) |
| Iranian plate parser: verified letters, 31-province multi-map, category classification, valid/uncertain/invalid grading | `tests/unit/test_parsing.py` (60+ cases) |
| Persian normalisation (digits ×3 systems, aliases, noise, controls) | `tests/unit/test_normalization.py` |
| Explainable confidence aggregation + image quality metrics | `tests/unit/test_domain.py` |
| Image / video / stream pipelines | integration tests |
| IoU tracker + confidence-weighted temporal voting | `tests/unit/test_tracking.py`, demo run |
| CLI: image / video / stream / benchmark / dataset / models / doctor / version | `tests/integration/test_cli.py` |
| REST API: multipart-only, sniffing, caps, optional auth, metrics | `tests/integration/test_api.py` |
| Streamlit web demo (Persian RTL) | `web/app.py` (manual smoke run) |
| Deterministic synthetic generator (16 documented degradations) | determinism tests |
| Benchmark subsystem with recorded run | `benchmarks/results/synthetic_v1/` |
| Model registry (no bundled weights, checksum-enforced downloads) | `tests` + `pelak models` CLI |
| Exporters: JSON (Unicode-safe), CSV (BOM), HTML, annotated images | `tests/integration/test_exporters.py` |

## Partially implemented

| Area | Status | Notes |
|---|---|---|
| OCR accuracy | functional baseline | measured exact match 7.5% (synthetic); dominant error = single-character substitutions; trained model is the upgrade path (`training/`) |
| Detection accuracy | functional baseline | P/R 0.59/0.66 on the synthetic set |
| Plate-type classification | letter-based (authoritative) works; colour-hint path not wired | documented |
| Stream/RTSP | basic (OpenCV capture) | no reconnect/edge hardening (roadmap) |

## Not implemented (documented, intentional)

- Pretrained model weights (licensing; ADR-003).
- Trained OCR / training runs (no redistributable dataset at bootstrap).
- Motorcycle two-row plates (roadmap).
- ONNX/TensorRT export (roadmap; no untested claims made).
- Real-world benchmark dataset (roadmap; provenance rules in place).

## Tested

- **141 tests passing** (unit: 99 · integration: 34 · regression: 9+ ·
  performance: 2; some multi-class).
- Suites: normalisation, parsing, domain/geometry, tracking, metrics,
  engine E2E, detection sanity, determinism, API (TestClient), CLI
  (typer runner), exporters, regression REG-0001..0009, latency budgets.
- Quality gates: `ruff check` clean · `ruff format` clean (79 files) ·
  `mypy` clean (63 files).

## Benchmarked (measured, recorded)

Synthetic v1 · 160 samples · seed 2026 · CPU · 2026-10-04
(`benchmarks/results/synthetic_v1/results.json`):

- Detection: precision 0.5909 · recall 0.6500 · AP@0.5 0.4555
- OCR: exact 0.0750 · char accuracy 0.1958 · NED 0.7694
- End-to-end exact: 0.0750 · failure rate 0.6438
- Runtime: mean 24.6 ms · p95 53.3 ms · 40.67 fps · load 138 ms
- Per-condition exact: day 7/40 · angled 3/40 · night 1/40 · blur 1/40

## Known limitations

1. Synthetic benchmark shares the OCR template font — absolute numbers are
   optimistic vs photographs (documented in methodology).
2. Single-stroke glyph confusions (۳/۴، ه/و) dominate OCR errors.
3. Province codes map to multiple provinces — all candidates reported.
4. Classical detector precision drops on cluttered bright scenes (distractor
   suppression via multiplicative text-structure factor is a heuristic).
5. CodeQL/dependency-review workflows only run once the repository is public
   (GHAS gating on private repos) — documented in SECURITY.md.

## Security review

- No secrets in tree (verified by scan; CI enforces pattern scan).
- API: multipart-only, magic-byte sniffing, chunked size caps, temp-file
  isolation, optional bearer auth, CORS off by default, no URL fetching,
  no arbitrary path access.
- No `eval`/`exec`/`shell=True`; YAML `safe_load`; PIL decompression-bomb
  guard; Persian filenames safe (pathlib + PIL IO).
- Model downloads: pinned URL + SHA-256 mandatory; mismatches deleted.
- Privacy: local-only inference; no telemetry; outputs user-controlled.

## Dependency review

Runtime deps: numpy (BSD), opencv-python-headless (Apache-2.0), pydantic
(MIT), PyYAML (MIT), Pillow (HPND), typer (MIT), rich (MIT),
arabic-reshaper (MIT), python-bidi (Apache-2.0) — all MIT-compatible.
Optional: fastapi/uvicorn/streamlit permissive; **ultralytics AGPL-3.0**
(kept optional, never imported by core). Bundled font: Vazirmatn SIL OFL 1.1
with license text retained. Full table: THIRD_PARTY_LICENSES.md.

## Release readiness

**READY WITH LIMITATIONS**

- Architecture, packaging, CI, security files, docs: complete and verified.
- The classical/template CV stack is an honest baseline, not a
  production-grade recogniser — its measured accuracy is recorded above and
  the upgrade paths (YOLO detector, trained OCR) are engineered and
  documented. The project makes no claim beyond what is measured.
