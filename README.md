# Pelak — پلاک‌یاب

Iranian license plate recognition in Python and OpenCV. It detects the plate,
fixes the perspective, reads the characters, parses the plate format, tracks
plates across video, and hands you structured output — without downloading
any model weights.

![demo](docs/assets/demo.gif)

Everything runs on a normal CPU with the bundled classical detector and
template OCR. If you have your own YOLO weights, there's an adapter for that
too.

**[Try it in your browser](https://parsafathii.github.io/PELAK/)** — the same
classical pipeline compiled to OpenCV.js, running client-side. Your photos
never leave your machine. (While the repo is private, run it locally instead:
`python -m http.server` inside `demo/`.)

## What it looks like

| Web demo (OpenCV.js, client-side) | Streamlit UI |
|---|---|
| ![web demo](docs/assets/demo-web.png) | ![streamlit](docs/assets/streamlit.png) |

The CLI is equally direct:

![cli](docs/assets/cli.svg)

## Why this isn't "just OCR"

I've watched generic OCR faceplant on Iranian plates often enough to build
this. The problem is more specific than it looks:

- Persian digits (۰-۹), several of which are near-twins of each other (۳/۴)
  or of Latin characters
- a fixed grammar — `[2 digits][letter][3 digits][province code]` — where
  the letter encodes the vehicle category (ت taxi, ا government, پ police, …)
- province codes that are shared between provinces (38 is Tehran *and*
  Alborz), so "the" province can't always be resolved
- the Persian zero, which prints as a dot
- a blue identity strip on the left and a boxed province panel on the right
  that love to confuse segmentation

So Pelak is a domain pipeline, not a wrapper around tesseract with a Persian
language pack. Normalisation, grammar-constrained matching, zone-aware
parsing — all of it assumes the plate format and uses it.

## Install

Python 3.10+.

```bash
git clone https://github.com/ParsaFathii/PELAK.git
cd PELAK
python -m venv .venv && source .venv/bin/activate
pip install -e .
pelak doctor
```

Optional extras — the core stays lean, pull only what you need:

```bash
pip install "pelak[api]"             # FastAPI service
pip install "pelak[ui]"              # Streamlit demo
pip install "pelak[yolo]"            # ultralytics adapter (AGPL)
pip install "pelak[ocr-tesseract]"   # tesseract as second opinion
```

## Usage

CLI:

```bash
pelak image traffic.jpg --output out --annotated --csv
pelak image ./photos/                     # whole directory
pelak video dashcam.mp4                   # tracking + temporal voting
pelak stream 0                            # webcam
pelak benchmark --config configs/benchmark.yaml
pelak dataset generate-synthetic mydata --count 100 --seed 42
pelak doctor
```

Python:

```python
from pelak import PelakEngine

engine = PelakEngine.from_config("configs/default.yaml")
result = engine.predict("traffic.jpg")
for plate in result.results:
    print(
        plate.plate.canonical(),  # 22b384-11
        plate.plate.to_persian(),  # ۲۲ب۳۸۴-۱۱
        plate.confidence.final,
    )
```

REST API:

```bash
pip install "pelak[api]"
uvicorn api.main:app --reload
# POST /api/v1/predict/image (multipart) | predict/video
# GET  /api/v1/health | version | models | metrics
```

Web UI:

```bash
pip install "pelak[ui]"
streamlit run web/app.py
```

## Measured numbers

From `pelak benchmark` on the synthetic set (240 samples, seed 2026, six
condition blocks):

| Metric | Value |
|---|---|
| Detection precision / recall / AP@0.5 | 0.62 / 0.70 / 0.56 |
| OCR character accuracy | 0.22 |
| End-to-end exact match | 0.10 |
| Latency mean / p95 (CPU) | 25 / 54 ms |
| Throughput | 39 fps |

Read these with the caveats in [docs/benchmarking.md](docs/benchmarking.md).
Short version: the generator and the OCR share a font, so absolute OCR numbers
are optimistic; skew is fatal to the classical stack (0/40 exact), night and
blur nearly so, and motion-blur scores *above* day — a counter-intuitive but
reproducible result documented in docs/benchmarking.md. The recorded numbers
are why the YOLO adapter and the training scaffolding exist — the classical
stack is a baseline, not the end state.

## How it works

```
image ─▶ detection ─▶ rectification ─▶ OCR ─▶ normalisation ─▶ parsing
                                                              │
                     JSON / CSV / HTML ◀─ confidence ◀─ quality
```

- **Detection** — classical CV: edge-density and plate-colour candidate paths,
  geometry filtering, explainable scoring, NMS, then a `minAreaRect` snug onto
  the plate body. Swap in YOLO via config when you have weights.
- **Rectification** — quad ordering robust to rotation, perspective warp to a
  canonical 602×128 crop, with a bail-out for implausible geometry.
- **OCR** — contour segmentation (holes are letter interiors, merged blobs
  split at low-ink valleys), zone classification, then chamfer matching
  against Vazirmatn-rendered templates, with a grammar-constrained second
  pass for the digit/letter slots.
- **Parsing** — the grammar plus letter→category and province-code tables in
  `pelak/parsing/data/` (source cited). Ambiguous province codes return all
  candidates instead of a guess.
- **Tracking** — greedy IoU matching with temporal majority voting for video.

Details: [docs/architecture.md](docs/architecture.md) ·
فارسی: [docs/fa/README.md](docs/fa/README.md)

## Limitations

- No pretrained weights ship with the repo (licensing). Detection and OCR
  numbers above are the zero-dependency baseline; bring a YOLO model if you
  need production-grade accuracy.
- Motorcycle two-row plates are not supported yet.
- Single-character substitutions (۳/۴ and friends) are the dominant OCR error
  mode on degraded input — visible in the per-condition numbers.
- Severe occlusion, tiny plates and heavy motion blur remain hard.

## Repository layout

```
pelak/       the library — detection, ocr, parsing, tracking, pipeline, cli
api/         FastAPI service
web/         Streamlit demo (Persian RTL)
demo/        browser demo — the pipeline ported to OpenCV.js
configs/     default / cpu / gpu / benchmark profiles
samples/     a dozen synthetic samples with labels
scripts/     release verification, demo asset builders
docs/        architecture, benchmarking, deployment, development, فارسی
tests/       unit / integration / regression / performance
```

## Contributing

PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). The bar is simple:
tests pass, types check, no new hard dependencies without a discussion.
Security issues: [SECURITY.md](SECURITY.md).

## License

MIT. The bundled Vazirmatn font is SIL OFL 1.1 (`pelak/assets/fonts/OFL.txt`).
The optional YOLO extra pulls in ultralytics, which is AGPL-3.0 — that's your
call to make, not mine.

---

Maintained by [Parsa Fathi](https://github.com/ParsaFathii) — از مشهد، با وسواس 🇮🇷
