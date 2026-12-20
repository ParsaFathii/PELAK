# Architecture

Pelak is a layered library. Every replaceable part sits behind a protocol, so
the pipelines never talk to a concrete detector or OCR engine directly.

```
Interfaces      CLI (typer) · REST API (FastAPI) · web demo (Streamlit)
Facade          PelakEngine
Pipelines       ImagePipeline · VideoPipeline · IoUTracker
Components      detector · OCR backend · parser · confidence · quality
Foundation      domain models · config · logging · utils
```

## The recognition path

```
image ─▶ detector ─▶ rectification ─▶ OCR ─▶ normalisation ─▶ parser ─▶ validation
                                          │
                 JSON / CSV / HTML ◀── confidence ◀── quality assessment
```

Each stage is small enough to reason about on its own:

**Detection** (`pelak/detection/`) — the default backend is a classical CV
detector with no weights to download. It runs two candidate generators in
parallel: an edge-density path (glyphs create dense edge energy; a wide
horizontal close merges them into one blob) and a colour path (Iranian plates
have a bright, low-saturation background, which recovers plates the edge path
loses to clutter). Candidates are filtered by geometry, scored with
explainable components (edge density, border uniformity, contrast, aspect fit,
text structure, plate-colour coverage), NMS'd, then tightened onto the plate
body via `minAreaRect` and widened a little on the left for the blue strip.

The YOLO adapter speaks the same protocol if you have weights — see
[deployment](deployment.md) for when that's worth it.

**Rectification** (`pelak/preprocessing/perspective.py`) — the detected quad is
ordered TL/TR/BR/BL (sums and differences of coordinates, robust to rotation),
then warped to a 602×128 canvas. If the quad's aspect ratio is more than 1.8
away from the nominal 4.7, the geometry is probably wrong and the box is
cropped without warping instead of producing garbage.

**OCR** (`pelak/ocr/`) — the default engine segments glyphs by contour (holes
inside glyph-sized parents are letter interiors and get skipped; merged blobs
split at low-ink valleys), tags each glyph as `main` or `province` zone, and
matches it against templates rendered from the bundled Vazirmatn font. Matching
runs on distance transforms of the binary shapes (chamfer matching) rather than
raw pixels — stroke-width differences between the real plate font and Vazirmatn
would otherwise kill plain template matching.

A second pass re-matches glyphs against class-constrained banks when the plate
grammar says the slot must be a digit (or the letter). No characters are ever
inserted, only re-scored.

The tesseract adapter exists as a second opinion and for debugging.

**Parsing** (`pelak/parsing/`) — the Iranian plate grammar is
`[2 digits][letter][3 digits][province code]`. The letter encodes the vehicle
category, and the mapping lives in `pelak/parsing/data/letters.yaml` with the
source cited. Province codes are *not* unique — 38 is both Tehran and Alborz —
so the parser returns every candidate province instead of guessing.

**Confidence** (`pelak/recognition/confidence.py`) — the final score is a
weighted product of detection, OCR and parsing components plus a quality
factor. It's a heuristic, not a probability; the decomposition is exposed in
the output so you can apply your own thresholds.

**Tracking** (`pelak/tracking/`) — greedy IoU matching with a lost-frame
tolerance and a temporal vote across a track's reads. Two modes
(`TrackingConfig.vote` / `pelak video --vote`): `track` (default) votes per
character position, weighted by each frame's confidence, over the modal
reading length — a frame with one misread character no longer loses its whole
vote, and a dropped character cannot shift every later position; `per-frame`
takes the best single frame read instead. The video pipeline redetects only
every N frames by default (`redetect_interval`) and propagates boxes in
between.

## Module map

| Module | What it does |
|---|---|
| `pelak.config` | pydantic v2 settings + YAML profiles |
| `pelak.domain` | enums, typed models, geometry |
| `pelak.normalization` | Persian text normalisation |
| `pelak.detection` | detector protocol, classical backend, YOLO adapter |
| `pelak.preprocessing` | crop ops, perspective rectification |
| `pelak.ocr` | template engine, tesseract adapter |
| `pelak.parsing` | plate grammar + province/letter data |
| `pelak.recognition` | quality assessment, confidence aggregation |
| `pelak.tracking` | IoU tracker + temporal voting |
| `pelak.pipeline` | image / video orchestrators |
| `pelak.inference` | `PelakEngine` facade |
| `pelak.evaluation` | metrics + benchmark runner |
| `pelak.exporters` | JSON/CSV/HTML + visual annotation |
| `pelak.datasets` | deterministic synthetic generator |
| `pelak.models` | model registry + checksum verification |

## Design rules that matter

1. Protocols over classes at every seam — you can swap the detector or the OCR
   backend without touching pipeline code.
2. Typed objects cross module boundaries; serialised output carries a
   `schema_version`.
3. Optional heavy deps stay optional. The core never imports
   ultralytics/fastapi/streamlit; `pelak doctor` tells you what's missing.
4. Nothing phones home. No telemetry, no downloads at runtime.
