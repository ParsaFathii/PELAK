# Plate detection

## Why a classical default

No verified, freely redistributable Iranian ANPR weights exist to bundle
(licensing is usually unclear), and Ultralytics is AGPL-3.0. The default
backend therefore has **zero dependencies and zero downloads**; the YOLO
adapter (ADR-001) is the accuracy upgrade path for users with their own
weights.

## The classical backend

Two complementary candidate paths:

1. **Edge-density path** — Sobel gradient magnitude → Otsu threshold →
   morphological close with a wide kernel (glyphs of one plate merge into
   one blob) → open → contours.
2. **Colour-uniformity path** — Iranian plate backgrounds are bright and
   low-saturation (white) or saturated yellow; HSV masks recover plates the
   edge path merges with clutter.

Candidates pass geometry gates (aspect window around the nominal ~4.7:1,
minimum height), then an **explainable six-component score**:

| Component | Meaning |
|---|---|
| edge density | text-rich interior (Canny) |
| border uniformity | background ring consistency |
| contrast | interior grey spread |
| aspect fit | gaussian around nominal plate ratio |
| colour coverage | plate-colour mask fill |
| text structure | binarised crop has a balanced minority class — **multiplicative**: solid bars/lines score 0.3 and cannot masquerade as plates |

Post-processing:

- **NMS** (greedy IoU).
- **Snug** — the largest plate-coloured contour's `minAreaRect` becomes the
  new bbox *and* rectification quad (works for rotated plates).
- **Expansion** — documented margins left (blue strip ~13% of width) and
  right (province-box border ~5%), clamped to the frame.

## YOLO adapter

`detector.backend: yolo` + `weights_path` (+ optional `weights_sha256`).
See `models/registry.yaml`. The adapter never downloads anything itself;
checksum verification is enforced when provided.
