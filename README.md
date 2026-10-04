# 🇮🇷 Pelak | پلاک‌یاب

### Iranian License Plate Recognition & Analytics

**Detection • Rectification • OCR • Parsing • Tracking • Benchmarking**

Pelak is an open-source Iranian license plate recognition (ANPR) system built
for real-world computer vision workloads: plate detection, perspective
correction, OCR, Iranian plate-format parsing, tracking, structured outputs,
benchmarking, and developer-friendly interfaces.

```text
Input image ─▶ Detection ─▶ Rectification ─▶ OCR ─▶ Normalisation ─▶ Parsing ─▶ Validation
                                                │
                     JSON/CSV/HTML ◀─ Confidence ◀─ Quality Assessment ──┘
```

- **Zero mandatory downloads** — the bundled classical detector + template
  OCR run out of the box on a normal CPU; no weights ship with the project.
- **Honest engineering** — every metric in this repository is measured and
  reproducible; limitations are documented, not hidden.
- **Pluggable by design** — detector, OCR engine, tracker and exporters are
  interfaces: bring a YOLO detector or a trained OCR model without touching
  the pipelines.

---

## Why Iranian plates are a hard problem

1. **Non-Latin script** — Persian digits (۰-۹) and letters that generic OCR
   handles poorly, with visually confusable pairs (۳/۴، ه/و).
2. **A grammar, not free text** — `[2 digits][letter][3 digits][province code]`
   with a category-specific letter set and shared province codes (e.g. `38`
   maps to both Tehran and Alborz counties).
3. **Domain-specific layout** — a blue identity strip, a boxed province panel,
   and a Persian zero rendered as a small dot.
4. **Real-world degradation** — blur, perspective, night shots, dirt.

Pelak treats all of this as a **domain problem** (normalisation, grammar
parsing, grammar-constrained OCR) rather than generic OCR with a Persian
language pack bolted on.

## Results (measured, reproducible)

Numbers below come from `pelak benchmark` on the bundled deterministic
synthetic set (160 samples, seed 2026, 4 condition blocks) — **not** real
photographs. Absolute values are optimistic because the generator and the
template OCR share the same font; relative condition ordering is meaningful.
Reproduce with:

```bash
pelak benchmark --config configs/benchmark.yaml
```

| Metric | Value (synthetic v1) |
|---|---|
| Detection precision / recall / AP@0.5 | 0.591 / 0.650 / 0.456 |
| OCR character accuracy | 0.196 |
| End-to-end exact match | 0.075 |
| Latency mean / p95 (CPU) | 24.59 / 53.29 ms |
| Throughput | 40.67 fps |

Per-condition exact match: **day 17.5% · angled 7.5% · night 2.5% · blur 2.5%**

> These are the honest numbers of the zero-dependency baseline stack. The
> documented upgrade path — a trained YOLO detector and a trained OCR model —
> exists precisely because of them (`ROADMAP.md`).

## Project structure

```text
pelak/
├── pelak/            the library (config, detection, ocr, parsing, tracking,
│                     pipelines, evaluation, exporters, datasets, cli)
├── api/              FastAPI service (multipart-only, hardened uploads)
├── web/              Streamlit demo (Persian RTL)
├── configs/          default / cpu / gpu / benchmark profiles
├── datasets/         dataset sources + generator documentation
├── benchmarks/       methodology, configs, recorded results
├── docs/             architecture, guides, ADRs, fa/ (فارسی)
├── examples/         Python API snippets
├── models/           registry for your own weights (none bundled)
├── scripts/          verify_release.py, benchmark builder, demo builder
├── tests/            unit / integration / regression / performance
├── training/         reusable training scaffolding
└── .github/          CI, security workflows, issue templates
```

## Installation

Python **3.10+**.

```bash
git clone https://github.com/ParsaFathii/pelak.git
cd pelak
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pelak doctor
```

Optional extras keep the core lean (spec: no FastAPI/Streamlit needed for
inference):

```bash
pip install "pelak[api]"            # FastAPI service
pip install "pelak[ui]"            # Streamlit demo
pip install "pelak[yolo]"         # YOLO detector adapter (AGPL — see THIRD_PARTY_LICENSES.md)
pip install "pelak[ocr-tesseract]"# tesseract backend
```

## Quickstart

### Python API

```python
from pelak import PelakEngine

engine = PelakEngine.from_config("configs/default.yaml")
result = engine.predict("traffic.jpg")     # FrameResult
for plate in result.results:
    print(plate.plate.canonical(),         # e.g. 22ب384-11
          plate.plate.to_persian(),        # ۲۲ب۳۸۴-۱۱
          plate.confidence.final)
```

### CLI

```bash
pelak image samples/images/sample_0000.png --output out --annotated --csv
pelak image ./photos/                       # batch a directory
pelak video traffic.mp4                     # tracking + temporal aggregation
pelak stream 0                              # webcam
pelak benchmark --config configs/benchmark.yaml
pelak dataset generate-synthetic mydata --count 100 --seed 42
pelak models list
pelak doctor
```

### REST API

```bash
pip install "pelak[api]"
uvicorn api.main:app --reload
# POST /api/v1/predict/image  (multipart), GET /api/v1/health|version|models|metrics
```

### Web demo

```bash
pip install "pelak[ui]"
streamlit run web/app.py
```

## Architecture

```mermaid
flowchart LR
    A[Input image / video / stream] --> B[Detector<br/>classical | YOLO]
    B --> C[Rectification<br/>perspective warp]
    C --> D[Quality assessment]
    C --> E[OCR backend<br/>template | tesseract]
    E --> F[Persian normalisation]
    F --> G[Plate parser<br/>grammar + provinces]
    D --> H[Confidence aggregation]
    G --> H
    H --> I[JSON / CSV / HTML / annotated image]
    A --> J[Tracker<br/>IoU + temporal voting]
    J --> I
```

Read the details in [`docs/architecture/`](docs/architecture/overview.md) —
including five ADRs covering the detector abstraction, OCR strategy, weight
distribution, CLI framework and API shape.

## What is (and is not) included

| Included | Not included (documented) |
|---|---|
| Working detection → OCR → parsing → tracking pipeline | Pretrained model weights (licensing; bring your own) |
| Honest, reproducible benchmarks | Real-world benchmark datasets (no redistribution rights) |
| 141 tests (unit/integration/regression/performance) | Trained OCR model (scaffolding in `training/`) |
| CLI, REST API, Streamlit demo | Motorcycle two-row plates (roadmap) |
| Deterministic synthetic generator | Hidden telemetry of any kind |

## Limitations

- The **classical + template stack is a baseline**. Single-character OCR
  substitutions (e.g. ۳/۴) are the dominant error mode on degraded input;
  the benchmark numbers above quantify it honestly.
- **No weights ship** — YOLO integration requires your own trained weights
  in `models/registry.yaml`.
- Synthetic benchmarks **overstate** photographic accuracy (shared font).
- Province codes map to multiple provinces — Pelak reports all candidates.
- Extreme occlusion, very small plates and severe motion blur remain hard.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) — quality gates, test requirements,
and the no-fabricated-metrics rule. Security reports: [`SECURITY.md`](SECURITY.md).

## License

MIT © 2026 [Parsa Fathi](https://github.com/ParsaFathii). Third-party
components remain under their own licenses — see
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Citation

```bibtex
@software{fathi_pelak_2026,
  author = {Fathi, Parsa},
  title = {Pelak — Iranian License Plate Recognition},
  year = {2026},
  url = {https://github.com/ParsaFathii/pelak}
}
```

Maintained by **Parsa Fathi** · با کیفیت و صداقت ساخته شد 🇮🇷
