# OCR architecture

## Two backends, one contract

| | Template engine (default) | Tesseract adapter |
|---|---|---|
| Dependencies | none (bundled font) | tesseract binary + `fas` data + pytesseract |
| Strategy | segmentation + distance-transform template matching | generic OCR words |
| Output | per-char confidences + zone tags | word confidences mapped to chars |
| Sweet spot | the constrained plate alphabet | debugging, second opinion |

## Template engine pipeline

```text
rectified crop
 → Otsu binarisation (glyphs white)
 → close small glyph gaps
 → remove frame lines (morphological opening subtraction — the province-box
   border can otherwise merge with adjacent digits)
 → RETR_TREE contour segmentation
     • holes inside glyph-sized parents skipped (letter interiors)
     • children of large containers kept (province digits)
     • merged blobs split at low-ink valleys
     • overlapping boxes merged (۱ flag + stem)
 → main/province boundary = longest low-ink column band (right 62% of crop)
 → Persian-zero dot pass (solid blobs, matched against ۰ only)
 → per-glyph distance-transform (chamfer) matching
 → grammar-constrained re-ranking (6-glyph bodies: slot 3 = letters, others
   = digits; alternatives win at ≥0.8× the original score)
```

## Why distance-transform matching

Binary `TM_CCOEFF_NORMED` is brittle against stroke-width differences
between the plate font and the template font. Distance fields tolerate
exactly that; this doubled clean-set accuracy during development (measured
before/after, see `benchmarks/`).

## Known confusions (measured)

۳↔۴، ه↔و/ن، ی↔گ dominate the error budget on degraded input. These are
single-stroke pairs in Vazirmatn; a trained classifier is the fix
(`training/`).

## What the tesseract adapter is for

Not accuracy — coverage and debugging. It normalises Tesseract output with
the same `pelak.normalization` pipeline, so results compare like-for-like.
