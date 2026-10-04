# Roadmap

Only completed items are checked — verified by tests or recorded
measurements, never assumptions.

## Completed

- [x] Plate detection (classical, zero-dependency backend)
- [x] YOLO detector adapter (bring-your-own weights)
- [x] Perspective rectification
- [x] Pluggable OCR architecture (template + tesseract backends)
- [x] Iranian plate grammar parser (verified letter/province data)
- [x] Persian text normalisation
- [x] Explainable confidence aggregation
- [x] Image / video / stream pipelines
- [x] IoU tracking with temporal aggregation
- [x] CLI (image, video, stream, benchmark, dataset, models, doctor)
- [x] REST API (FastAPI) with upload hardening
- [x] Streamlit web demo (RTL Persian)
- [x] Deterministic synthetic dataset generator
- [x] Benchmark subsystem with recorded, reproducible results
- [x] Model registry with checksum verification
- [x] Full test suite (unit/integration/regression/performance)

## In progress / next

- [ ] Custom OCR training infrastructure (training/ scaffolding exists)
- [ ] ONNX export path for the detector
- [ ] TensorRT support (after ONNX, with measurements)
- [ ] Advanced tracker (motion model beyond greedy IoU)
- [ ] RTSP hardening (reconnect logic, frame drops under load)
- [ ] Motorcycle plate support (two-row physical layout)
- [ ] Real-world benchmark dataset (legally redistributable)
- [ ] Expanded plate-type classification from colour signatures
- [ ] PyPI release (after public review)
