# Quality & confidence

## Image quality metrics (exact meanings)

| Field | Meaning | Range |
|---|---|---|
| `sharpness` | Laplacian variance mapped to [0,1] (400+ = crisp) | 0 blur → 1 sharp |
| `brightness` | mean luminance / 255 | 0 black → 1 white |
| `contrast` | grey std-dev / 64, clipped | 0 flat → 1 high |
| `resolution_ok` | crop height ≥ 24 px | bool |
| `clipping_ratio` | share of pure black/white pixels | 0 → 1 |
| `angle_degrees` | in-plane rotation estimate | -180 → 180 |

`overall` = mean of sharpness, brightness-suitability (distance from 0.55)
and contrast — deliberately simple and explainable.

## Confidence aggregation

```text
base    = 0.20·detection + 0.45·ocr + 0.35·parsing
final   = clamp(base · quality_factor · temporal_factor)

quality_factor  ∈ [0.75, 1.00]  (linear in quality.overall)
temporal_factor ∈ [0.80, 1.05]  (linear in temporal agreement; images = 1.0)
```

Weights: OCR dominates (it reads the plate), parsing is a strong secondary,
detection only gates. All components are reported separately in every result
so any final score is decomposable and explainable — no black-box number.
